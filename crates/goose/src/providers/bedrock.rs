use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::base::{ConfigKey, Provider, ProviderDef, ProviderMetadata, ProviderUsage};
use super::errors::ProviderError;
use super::retry::{should_retry, RetryConfig};
use crate::subprocess::SubprocessExt;
use crate::conversation::message::Message;
use crate::model::ModelConfig;
use crate::providers::utils::RequestLog;
use anyhow::Result;
use async_trait::async_trait;
use aws_sdk_bedrockruntime::config::ProvideCredentials;
use aws_sdk_bedrockruntime::operation::converse::ConverseError;
use aws_sdk_bedrockruntime::{types as bedrock, Client};
use futures::future::BoxFuture;
use reqwest::header::HeaderValue;
use rmcp::model::Tool;
use serde_json::Value;

// Import the migrated helper functions from providers/formats/bedrock.rs
use super::formats::bedrock::{
    from_bedrock_message, from_bedrock_usage, to_bedrock_message, to_bedrock_tool_config,
};
use crate::session_context::SESSION_ID_HEADER;

const BEDROCK_PROVIDER_NAME: &str = "aws_bedrock";
pub const BEDROCK_DOC_LINK: &str =
    "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html";

pub const BEDROCK_DEFAULT_MODEL: &str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0";
pub const BEDROCK_KNOWN_MODELS: &[&str] = &[
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    "us.anthropic.claude-opus-4-20250514-v1:0",
    "us.anthropic.claude-opus-4-1-20250805-v1:0",
];

pub const BEDROCK_DEFAULT_MAX_RETRIES: usize = 6;
pub const BEDROCK_DEFAULT_INITIAL_RETRY_INTERVAL_MS: u64 = 2000;
pub const BEDROCK_DEFAULT_BACKOFF_MULTIPLIER: f64 = 2.0;
pub const BEDROCK_DEFAULT_MAX_RETRY_INTERVAL_MS: u64 = 120_000;

#[derive(Debug, serde::Serialize)]
pub struct BedrockProvider {
    #[serde(skip)]
    client: tokio::sync::RwLock<Client>,
    model: ModelConfig,
    #[serde(skip)]
    retry_config: RetryConfig,
    #[serde(skip)]
    name: String,
    #[serde(skip)]
    auth_refresh_cmd: Option<String>,
    #[serde(skip)]
    refresh_attempts: AtomicUsize,
    #[serde(skip)]
    max_refresh_attempts: usize,
    /// Stored region for client recreation after credential refresh
    #[serde(skip)]
    region: Option<String>,
    /// Stored profile name for client recreation
    #[serde(skip)]
    profile_name: Option<String>,
}

impl BedrockProvider {
    pub async fn from_env(model: ModelConfig) -> Result<Self> {
        let config = crate::config::Config::global();

        // Attempt to load config and secrets to get AWS_ prefixed keys
        // to re-export them into the environment for aws_config to use as fallback
        let set_aws_env_vars = |res: Result<HashMap<String, Value>, _>| {
            if let Ok(map) = res {
                map.into_iter()
                    .filter(|(key, _)| key.starts_with("AWS_"))
                    .filter_map(|(key, value)| value.as_str().map(|s| (key, s.to_string())))
                    .for_each(|(key, s)| std::env::set_var(key, s));
            }
        };

        let filtered_secrets = config.all_secrets().map(|map| {
            map.into_iter()
                .filter(|(key, _)| key != "AWS_BEARER_TOKEN_BEDROCK")
                .collect()
        });

        set_aws_env_vars(config.all_values());
        set_aws_env_vars(filtered_secrets);

        // Check for bearer token first to determine if region is required
        let bearer_token = match config.get_secret::<String>("AWS_BEARER_TOKEN_BEDROCK") {
            Ok(token) => {
                let token = token.trim().to_string();
                if token.is_empty() {
                    None
                } else {
                    Some(token)
                }
            }
            Err(_) => None,
        };

        // Get AWS_REGION from config if explicitly set (optional - SDK can resolve from other sources)
        let region = match config.get_param::<String>("AWS_REGION") {
            Ok(r) if !r.is_empty() => Some(r),
            Ok(_) => None,
            Err(_) => None,
        };

        // Use load_defaults() which supports AWS SSO, profiles, and environment variables
        let mut loader = aws_config::defaults(aws_config::BehaviorVersion::latest());

        if let Ok(profile_name) = config.get_param::<String>("AWS_PROFILE") {
            if !profile_name.is_empty() {
                loader = loader.profile_name(&profile_name);
            }
        }

        // Apply region to loader if explicitly configured
        if let Some(ref region) = region {
            loader = loader.region(aws_config::Region::new(region.clone()));
        }

        let sdk_config = loader.load().await;

        // Validate region requirement for bearer token auth after SDK config is loaded
        // This allows region to be resolved from ~/.aws/config, AWS_DEFAULT_REGION, etc.
        if bearer_token.is_some() && sdk_config.region().is_none() {
            return Err(anyhow::anyhow!(
                "AWS region is required when using AWS_BEARER_TOKEN_BEDROCK authentication. \
                Set AWS_REGION, AWS_DEFAULT_REGION, or configure region in your AWS profile."
            ));
        }

        // Load auth refresh configuration first (needed for client creation)
        let auth_refresh_cmd = config
            .get_param::<String>("AWS_AUTH_REFRESH_CMD")
            .ok()
            .filter(|s| !s.is_empty());
        let max_refresh_attempts = config
            .get_param::<usize>("AWS_MAX_AUTH_REFRESH_ATTEMPTS")
            .unwrap_or(3);

        let client = if let Some(bearer_token) = bearer_token {
            // Build from sdk_config to inherit all settings (endpoint overrides, timeouts, etc.)
            // then override authentication with bearer token
            let bedrock_config = aws_sdk_bedrockruntime::Config::new(&sdk_config)
                .to_builder()
                .bearer_token(aws_sdk_bedrockruntime::config::Token::new(
                    bearer_token,
                    None,
                ))
                .build();

            Client::from_conf(bedrock_config)
        } else {
            Self::create_client_with_credentials(&sdk_config, auth_refresh_cmd.is_some()).await?
        };

        let retry_config = Self::load_retry_config(config);

        // Store profile name for client recreation
        let profile_name = config
            .get_param::<String>("AWS_PROFILE")
            .ok()
            .filter(|s| !s.is_empty());

        Ok(Self {
            client: tokio::sync::RwLock::new(client),
            model,
            retry_config,
            name: BEDROCK_PROVIDER_NAME.to_string(),
            auth_refresh_cmd,
            refresh_attempts: AtomicUsize::new(0),
            max_refresh_attempts,
            region: region.clone(),
            profile_name,
        })
    }

    async fn create_client_with_credentials(
        sdk_config: &aws_config::SdkConfig,
        has_refresh_cmd: bool,
    ) -> Result<Client> {
        // If a credential refresh command is configured, skip upfront validation
        // and let the retry mechanism handle auth failures at request time
        if !has_refresh_cmd {
            sdk_config
                .credentials_provider()
                .ok_or_else(|| anyhow::anyhow!("No AWS credentials provider configured"))?
                .provide_credentials()
                .await
                .map_err(|e| {
                    anyhow::anyhow!(
                        "Failed to load AWS credentials: {}. Make sure to run 'aws sso login --profile <your-profile>' if using SSO",
                        e
                    )
                })?;
        }

        Ok(Client::new(sdk_config))
    }

    fn load_retry_config(config: &crate::config::Config) -> RetryConfig {
        let max_retries = config
            .get_param::<usize>("BEDROCK_MAX_RETRIES")
            .unwrap_or(BEDROCK_DEFAULT_MAX_RETRIES);

        let initial_interval_ms = config
            .get_param::<u64>("BEDROCK_INITIAL_RETRY_INTERVAL_MS")
            .unwrap_or(BEDROCK_DEFAULT_INITIAL_RETRY_INTERVAL_MS);

        let backoff_multiplier = config
            .get_param::<f64>("BEDROCK_BACKOFF_MULTIPLIER")
            .unwrap_or(BEDROCK_DEFAULT_BACKOFF_MULTIPLIER);

        let max_interval_ms = config
            .get_param::<u64>("BEDROCK_MAX_RETRY_INTERVAL_MS")
            .unwrap_or(BEDROCK_DEFAULT_MAX_RETRY_INTERVAL_MS);

        RetryConfig {
            max_retries,
            initial_interval_ms,
            backoff_multiplier,
            max_interval_ms,
        }
    }

    /// Attempt to refresh AWS credentials by running the configured refresh command.
    /// Returns true if refresh succeeded, false otherwise.
    async fn try_refresh_credentials(&self) -> bool {
        let Some(ref cmd) = self.auth_refresh_cmd else {
            return false;
        };

        let attempts = self.refresh_attempts.fetch_add(1, Ordering::SeqCst);
        if attempts >= self.max_refresh_attempts {
            tracing::warn!(
                "AWS auth refresh limit exceeded ({}/{})",
                attempts,
                self.max_refresh_attempts
            );
            return false;
        }

        tracing::info!(
            "Attempting AWS credential refresh (attempt {}/{}): {}",
            attempts + 1,
            self.max_refresh_attempts,
            cmd
        );

        let shell = if cfg!(windows) { "cmd" } else { "sh" };
        let shell_arg = if cfg!(windows) { "/C" } else { "-c" };

        match tokio::process::Command::new(shell)
            .args([shell_arg, cmd])
            .set_no_window()
            .output()
            .await
        {
            Ok(output) if output.status.success() => {
                tracing::info!("AWS credential refresh command succeeded, recreating client");

                // Recreate the AWS client to pick up new credentials
                match self.recreate_client().await {
                    Ok(new_client) => {
                        let mut client_guard = self.client.write().await;
                        *client_guard = new_client;
                        tracing::info!("AWS client recreated with fresh credentials");
                        true
                    }
                    Err(e) => {
                        tracing::error!("Failed to recreate AWS client after credential refresh: {}", e);
                        false
                    }
                }
            }
            Ok(output) => {
                tracing::warn!(
                    "AWS credential refresh command failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                false
            }
            Err(e) => {
                tracing::error!("Failed to execute AWS credential refresh command: {}", e);
                false
            }
        }
    }

    /// Recreate the AWS Bedrock client with fresh credentials.
    /// This is called after a successful credential refresh to ensure
    /// the new credentials are used.
    async fn recreate_client(&self) -> Result<Client> {
        // Rebuild the AWS SDK config
        let mut loader = aws_config::defaults(aws_config::BehaviorVersion::latest());

        if let Some(ref profile_name) = self.profile_name {
            loader = loader.profile_name(profile_name);
        }

        if let Some(ref region) = self.region {
            loader = loader.region(aws_config::Region::new(region.clone()));
        }

        let sdk_config = loader.load().await;

        // Validate that credentials are now available
        sdk_config
            .credentials_provider()
            .ok_or_else(|| anyhow::anyhow!("No AWS credentials provider configured after refresh"))?
            .provide_credentials()
            .await
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to load AWS credentials after refresh: {}",
                    e
                )
            })?;

        Ok(Client::new(&sdk_config))
    }

    /// Retry an operation with auth refresh support.
    /// On authentication errors, attempts to refresh credentials before retrying.
    /// For other retryable errors, uses standard exponential backoff.
    async fn with_retry_and_auth_refresh<F, Fut, T>(&self, operation: F) -> Result<T, ProviderError>
    where
        F: Fn() -> Fut + Send,
        Fut: std::future::Future<Output = Result<T, ProviderError>> + Send,
        T: Send,
    {
        let config = self.retry_config.clone();
        let mut attempts = 0;

        loop {
            match operation().await {
                Ok(result) => return Ok(result),
                Err(error) => {
                    // Check for authentication errors first
                    if matches!(&error, ProviderError::Authentication(_)) {
                        if self.try_refresh_credentials().await {
                            tracing::info!("Retrying request after credential refresh");
                            continue;
                        }
                        // Auth refresh failed or not configured, return the error
                        return Err(error);
                    }

                    // Standard retry logic for other retryable errors
                    if should_retry(&error) && attempts < config.max_retries {
                        attempts += 1;
                        tracing::warn!(
                            "Request failed, retrying ({}/{}): {:?}",
                            attempts,
                            config.max_retries,
                            error
                        );

                        let delay = match &error {
                            ProviderError::RateLimitExceeded {
                                retry_delay: Some(provider_delay),
                                ..
                            } => *provider_delay,
                            _ => config.delay_for_attempt(attempts),
                        };

                        let skip_backoff = std::env::var("GOOSE_PROVIDER_SKIP_BACKOFF")
                            .unwrap_or_default()
                            .parse::<bool>()
                            .unwrap_or(false);

                        if skip_backoff {
                            tracing::info!("Skipping backoff due to GOOSE_PROVIDER_SKIP_BACKOFF");
                        } else {
                            tracing::info!("Backing off for {:?} before retry", delay);
                            tokio::time::sleep(delay).await;
                        }
                        continue;
                    }

                    return Err(error);
                }
            }
        }
    }

    async fn converse(
        &self,
        session_id: Option<&str>,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(bedrock::Message, Option<bedrock::TokenUsage>), ProviderError> {
        let model_name = &self.model.model_name;

        // Acquire read lock on client
        let client = self.client.read().await;

        let mut request = client
            .converse()
            .system(bedrock::SystemContentBlock::Text(system.to_string()))
            .model_id(model_name.to_string())
            .set_messages(Some(
                messages
                    .iter()
                    .filter(|m| m.is_agent_visible())
                    .map(to_bedrock_message)
                    .collect::<Result<_>>()?,
            ));

        if !tools.is_empty() {
            request = request.tool_config(to_bedrock_tool_config(tools)?);
        }

        let mut request = request.customize();

        if let Some(session_id) = session_id.filter(|id| !id.is_empty()) {
            let session_id = session_id.to_string();
            request = request.mutate_request(move |req| {
                if let Ok(value) = HeaderValue::from_str(&session_id) {
                    req.headers_mut().insert(SESSION_ID_HEADER, value);
                }
            });
        }

        let response = request
            .send()
            .await
            .map_err(|err| match err.into_service_error() {
                ConverseError::ThrottlingException(throttle_err) => {
                    ProviderError::RateLimitExceeded {
                        details: format!("Bedrock throttling error: {:?}", throttle_err),
                        retry_delay: None,
                    }
                }
                ConverseError::AccessDeniedException(err) => {
                    ProviderError::Authentication(format!("Failed to call Bedrock: {:?}", err))
                }
                ConverseError::ValidationException(err)
                    if err
                        .message()
                        .unwrap_or_default()
                        .contains("Input is too long for requested model.") =>
                {
                    ProviderError::ContextLengthExceeded(format!(
                        "Failed to call Bedrock: {:?}",
                        err
                    ))
                }
                ConverseError::ModelErrorException(err) => {
                    ProviderError::ExecutionError(format!("Failed to call Bedrock: {:?}", err))
                }
                err => {
                    // Check for authentication-related errors in unhandled cases
                    // These include UnrecognizedClientException, ExpiredTokenException, etc.
                    let err_str = format!("{:?}", err);
                    if err_str.contains("UnrecognizedClientException")
                        || err_str.contains("ExpiredTokenException")
                        || err_str.contains("InvalidSignatureException")
                        || err_str.contains("security token")
                        || err_str.contains("credentials")
                    {
                        ProviderError::Authentication(format!("Failed to call Bedrock: {}", err_str))
                    } else {
                        ProviderError::ServerError(format!("Failed to call Bedrock: {:?}", err))
                    }
                }
            })?;

        match response.output {
            Some(bedrock::ConverseOutput::Message(message)) => Ok((message, response.usage)),
            _ => Err(ProviderError::RequestFailed(
                "No output from Bedrock".to_string(),
            )),
        }
    }
}

impl ProviderDef for BedrockProvider {
    type Provider = Self;

    fn metadata() -> ProviderMetadata {
        ProviderMetadata::new(
            BEDROCK_PROVIDER_NAME,
            "Amazon Bedrock",
            "Run models through Amazon Bedrock. Supports AWS SSO profiles - run 'aws sso login --profile <profile-name>' before using. Configure with AWS_PROFILE and AWS_REGION, use environment variables/credentials, or use AWS_BEARER_TOKEN_BEDROCK for bearer token authentication. Region is required for bearer token auth (can be set via AWS_REGION, AWS_DEFAULT_REGION, or AWS profile). Set AWS_AUTH_REFRESH_CMD to automatically refresh credentials when they expire (e.g., 'aws sso login --profile myprofile').",
            BEDROCK_DEFAULT_MODEL,
            BEDROCK_KNOWN_MODELS.to_vec(),
            BEDROCK_DOC_LINK,
            vec![
                ConfigKey::new("AWS_PROFILE", false, false, Some("default")),
                ConfigKey::new("AWS_REGION", false, false, None),
                ConfigKey::new("AWS_BEARER_TOKEN_BEDROCK", false, true, None),
                ConfigKey::new("AWS_AUTH_REFRESH_CMD", false, false, None),
                ConfigKey::new("AWS_MAX_AUTH_REFRESH_ATTEMPTS", false, false, Some("3")),
            ],
        )
    }

    fn from_env(
        model: ModelConfig,
        _extensions: Vec<crate::config::ExtensionConfig>,
    ) -> BoxFuture<'static, Result<Self::Provider>> {
        Box::pin(Self::from_env(model))
    }
}

#[async_trait]
impl Provider for BedrockProvider {
    fn get_name(&self) -> &str {
        &self.name
    }

    fn retry_config(&self) -> RetryConfig {
        self.retry_config.clone()
    }

    fn get_model_config(&self) -> ModelConfig {
        self.model.clone()
    }

    async fn fetch_supported_models(&self) -> Result<Vec<String>, ProviderError> {
        Ok(BEDROCK_KNOWN_MODELS.iter().map(|s| s.to_string()).collect())
    }

    #[tracing::instrument(
        skip(self, model_config, system, messages, tools),
        fields(model_config, input, output, input_tokens, output_tokens, total_tokens)
    )]
    async fn complete_with_model(
        &self,
        session_id: Option<&str>,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let model_name = model_config.model_name.clone();

        let (bedrock_message, bedrock_usage) = self
            .with_retry_and_auth_refresh(|| self.converse(session_id, system, messages, tools))
            .await?;

        let usage = bedrock_usage
            .as_ref()
            .map(from_bedrock_usage)
            .unwrap_or_default();

        let message = from_bedrock_message(&bedrock_message)?;

        // Add debug trace with input context
        let debug_payload = serde_json::json!({
            "system": system,
            "messages": messages,
            "tools": tools
        });
        let mut log = RequestLog::start(&self.model, &debug_payload)?;
        log.write(
            &serde_json::to_value(&message).unwrap_or_default(),
            Some(&usage),
        )?;

        let provider_usage = ProviderUsage::new(model_name.to_string(), usage);
        Ok((message, provider_usage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metadata_config_keys_have_expected_flags() {
        let meta = BedrockProvider::metadata();

        let aws_profile = meta
            .config_keys
            .iter()
            .find(|k| k.name == "AWS_PROFILE")
            .expect("AWS_PROFILE config key should exist");
        assert!(!aws_profile.required, "AWS_PROFILE should not be required");
        assert!(
            !aws_profile.secret,
            "AWS_PROFILE should not be marked as secret"
        );

        let aws_region = meta
            .config_keys
            .iter()
            .find(|k| k.name == "AWS_REGION")
            .expect("AWS_REGION config key should exist");
        assert!(!aws_region.required, "AWS_REGION should not be required");
        assert!(
            !aws_region.secret,
            "AWS_REGION should not be marked as secret"
        );

        let bearer_token = meta
            .config_keys
            .iter()
            .find(|k| k.name == "AWS_BEARER_TOKEN_BEDROCK")
            .expect("AWS_BEARER_TOKEN_BEDROCK config key should exist");
        assert!(
            !bearer_token.required,
            "AWS_BEARER_TOKEN_BEDROCK should not be required"
        );
        assert!(
            bearer_token.secret,
            "AWS_BEARER_TOKEN_BEDROCK should be marked as secret"
        );

        // Test AWS_AUTH_REFRESH_CMD config key
        let auth_refresh_cmd = meta
            .config_keys
            .iter()
            .find(|k| k.name == "AWS_AUTH_REFRESH_CMD")
            .expect("AWS_AUTH_REFRESH_CMD config key should exist");
        assert!(
            !auth_refresh_cmd.required,
            "AWS_AUTH_REFRESH_CMD should not be required"
        );
        assert!(
            !auth_refresh_cmd.secret,
            "AWS_AUTH_REFRESH_CMD should not be marked as secret"
        );
    }

    #[test]
    fn test_refresh_attempts_counter() {
        // Test that AtomicUsize properly tracks attempts
        let counter = AtomicUsize::new(0);
        assert_eq!(counter.fetch_add(1, Ordering::SeqCst), 0);
        assert_eq!(counter.fetch_add(1, Ordering::SeqCst), 1);
        assert_eq!(counter.fetch_add(1, Ordering::SeqCst), 2);
        assert_eq!(counter.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn test_refresh_command_executes_successfully() {
        // Test that a simple successful command returns true
        let provider = MockRefreshProvider {
            // Use a command that always succeeds
            auth_refresh_cmd: Some(if cfg!(windows) {
                "echo ok".to_string()
            } else {
                "echo ok".to_string()
            }),
            refresh_attempts: AtomicUsize::new(0),
            max_refresh_attempts: 3,
        };

        let result = provider.try_refresh_credentials().await;
        assert!(result, "Simple echo command should succeed");

        // Verify attempt counter incremented
        assert_eq!(provider.refresh_attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_refresh_command_failure_returns_false() {
        // Test that a failing command returns false
        let provider = MockRefreshProvider {
            // Use a command that always fails
            auth_refresh_cmd: Some(if cfg!(windows) {
                "cmd /c exit 1".to_string()
            } else {
                "exit 1".to_string()
            }),
            refresh_attempts: AtomicUsize::new(0),
            max_refresh_attempts: 3,
        };

        let result = provider.try_refresh_credentials().await;
        assert!(!result, "Failing command should return false");
    }

    #[tokio::test]
    async fn test_refresh_respects_max_attempts() {
        let provider = MockRefreshProvider {
            auth_refresh_cmd: Some("echo test".to_string()),
            refresh_attempts: AtomicUsize::new(0),
            max_refresh_attempts: 2,
        };

        // First two attempts should succeed
        assert!(provider.try_refresh_credentials().await);
        assert!(provider.try_refresh_credentials().await);

        // Third attempt should be blocked
        assert!(!provider.try_refresh_credentials().await);
    }

    #[tokio::test]
    async fn test_no_refresh_when_command_not_configured() {
        let provider = MockRefreshProvider {
            auth_refresh_cmd: None,
            refresh_attempts: AtomicUsize::new(0),
            max_refresh_attempts: 3,
        };

        assert!(!provider.try_refresh_credentials().await);
    }

    /// Mock provider for testing credential refresh logic
    struct MockRefreshProvider {
        auth_refresh_cmd: Option<String>,
        refresh_attempts: AtomicUsize,
        max_refresh_attempts: usize,
    }

    impl MockRefreshProvider {
        async fn try_refresh_credentials(&self) -> bool {
            let Some(ref cmd) = self.auth_refresh_cmd else {
                return false;
            };

            let attempts = self.refresh_attempts.fetch_add(1, Ordering::SeqCst);
            if attempts >= self.max_refresh_attempts {
                return false;
            }

            let shell = if cfg!(windows) { "cmd" } else { "sh" };
            let shell_arg = if cfg!(windows) { "/C" } else { "-c" };

            match tokio::process::Command::new(shell)
                .args([shell_arg, cmd])
                .output()
                .await
            {
                Ok(output) if output.status.success() => true,
                _ => false,
            }
        }
    }
}
