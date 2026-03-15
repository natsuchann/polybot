//! Sentiment analysis abstraction layer.
//!
//! Provides a trait-based abstraction for sentiment analysis providers.
//! Since ONNX Runtime integration is complex, this module defines clean
//! interfaces that can be backed by HTTP-based or mock providers.

use serde::{Deserialize, Serialize};
use tracing::warn;

// ---------------------------------------------------------------------------
// Sentiment provider — concrete types with async methods
// ---------------------------------------------------------------------------

/// Configuration for an HTTP-based sentiment provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentConfig {
    pub name: String,
    pub endpoint_url: String,
    pub model_name: String,
}

/// Result from a sentiment analysis call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentResult {
    pub label: String,
    pub score: f64,
}

// ---------------------------------------------------------------------------
// HTTP Sentiment Provider
// ---------------------------------------------------------------------------

/// Calls an external sentiment API endpoint.
///
/// Sends text via POST, expects a JSON response with `label` and `score`,
/// then maps the sentiment to a probability adjustment relative to `current_odds`.
#[derive(Debug, Clone)]
pub struct HttpSentimentProvider {
    pub config: SentimentConfig,
    client: reqwest::Client,
}

/// Request body sent to the sentiment API.
#[derive(Serialize)]
struct SentimentRequest {
    text: String,
    model: String,
}

impl HttpSentimentProvider {
    /// Create a new HTTP sentiment provider.
    pub fn new(config: SentimentConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
        }
    }

    /// Name of this provider.
    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// Analyze the given text and return a probability estimate.
    ///
    /// The returned value is `current_odds` adjusted by the sentiment direction
    /// and strength. Positive sentiment increases the probability; negative
    /// sentiment decreases it; neutral returns `current_odds` unchanged.
    pub async fn analyze(&self, text: &str, current_odds: f64) -> Option<f64> {
        let body = SentimentRequest {
            text: text.chars().take(512).collect(),
            model: self.config.model_name.clone(),
        };

        let response = self
            .client
            .post(&self.config.endpoint_url)
            .json(&body)
            .send()
            .await;

        match response {
            Ok(resp) => {
                if !resp.status().is_success() {
                    warn!(
                        provider = %self.config.name,
                        status = %resp.status(),
                        "sentiment.http_error"
                    );
                    return None;
                }
                match resp.json::<SentimentResult>().await {
                    Ok(result) => Some(map_sentiment_to_probability(
                        &result.label,
                        result.score,
                        current_odds,
                    )),
                    Err(e) => {
                        warn!(
                            provider = %self.config.name,
                            error = %e,
                            "sentiment.parse_error"
                        );
                        None
                    }
                }
            }
            Err(e) => {
                warn!(
                    provider = %self.config.name,
                    error = %e,
                    "sentiment.request_error"
                );
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mock Sentiment Provider
// ---------------------------------------------------------------------------

/// Mock sentiment provider for testing. Returns a configurable fixed value.
#[derive(Debug, Clone)]
pub struct MockSentimentProvider {
    provider_name: String,
    fixed_value: Option<f64>,
}

impl MockSentimentProvider {
    /// Create a mock provider that always returns the given value.
    pub fn new(name: impl Into<String>, value: Option<f64>) -> Self {
        Self {
            provider_name: name.into(),
            fixed_value: value,
        }
    }

    /// Name of this provider.
    pub fn name(&self) -> &str {
        &self.provider_name
    }

    /// Returns the configured fixed value, ignoring input text and odds.
    pub async fn analyze(&self, _text: &str, _current_odds: f64) -> Option<f64> {
        self.fixed_value
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Map a sentiment label and score to a probability adjustment.
///
/// - `positive` / `yes`: increases `current_odds` by up to 0.2
/// - `negative` / `no`: decreases `current_odds` by up to 0.2
/// - `neutral` / anything else: returns `current_odds` unchanged
pub fn map_sentiment_to_probability(label: &str, score: f64, current_odds: f64) -> f64 {
    let lower = label.to_lowercase();
    if lower.contains("positive") || lower.contains("yes") {
        (current_odds + score * 0.2).min(1.0)
    } else if lower.contains("negative") || lower.contains("no") {
        (current_odds - score * 0.2).max(0.0)
    } else {
        current_odds
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_map_positive_sentiment() {
        let result = map_sentiment_to_probability("positive", 0.9, 0.5);
        assert!((result - 0.68).abs() < 1e-10);
    }

    #[test]
    fn test_map_negative_sentiment() {
        let result = map_sentiment_to_probability("negative", 0.8, 0.5);
        assert!((result - 0.34).abs() < 1e-10);
    }

    #[test]
    fn test_map_neutral_sentiment() {
        let result = map_sentiment_to_probability("neutral", 0.9, 0.6);
        assert!((result - 0.6).abs() < 1e-10);
    }

    #[test]
    fn test_map_positive_clamped() {
        let result = map_sentiment_to_probability("positive", 1.0, 0.95);
        assert!((result - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_map_negative_clamped() {
        let result = map_sentiment_to_probability("negative", 1.0, 0.05);
        assert!((result - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_map_yes_label() {
        let result = map_sentiment_to_probability("yes", 0.5, 0.5);
        assert!((result - 0.6).abs() < 1e-10);
    }

    #[test]
    fn test_map_no_label() {
        let result = map_sentiment_to_probability("no", 0.5, 0.5);
        assert!((result - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_mock_provider_returns_value() {
        let provider = MockSentimentProvider::new("test", Some(0.75));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result = rt.block_on(provider.analyze("test text", 0.5));
        assert_eq!(result, Some(0.75));
    }

    #[test]
    fn test_mock_provider_returns_none() {
        let provider = MockSentimentProvider::new("test", None);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result = rt.block_on(provider.analyze("test text", 0.5));
        assert_eq!(result, None);
    }

    #[test]
    fn test_mock_provider_name() {
        let provider = MockSentimentProvider::new("finbert", Some(0.5));
        assert_eq!(provider.name(), "finbert");
    }

    #[test]
    fn test_sentiment_config() {
        let config = SentimentConfig {
            name: "finbert".to_string(),
            endpoint_url: "http://localhost:8080/sentiment".to_string(),
            model_name: "ProsusAI/finbert".to_string(),
        };
        assert_eq!(config.name, "finbert");
    }

    #[test]
    fn test_http_provider_name() {
        let config = SentimentConfig {
            name: "finbert".to_string(),
            endpoint_url: "http://localhost:8080/sentiment".to_string(),
            model_name: "ProsusAI/finbert".to_string(),
        };
        let provider = HttpSentimentProvider::new(config);
        assert_eq!(provider.name(), "finbert");
    }
}
