//! Multi-provider LLM ensemble for probability estimation.
//!
//! Port of `python/strategy/llm_ensemble.py`. Queries multiple OpenAI-compatible
//! chat endpoints concurrently and aggregates their probability estimates via
//! temperature-scaled weighted median.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

use crate::models::EnsembleResult;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default temperature scaling factor for logit-based calibration.
const DEFAULT_TEMPERATURE_SCALE: f64 = 1.15;

/// Chain-of-thought prompt template sent to each LLM provider.
const COT_PROMPT: &str = "\
You are a superforecaster. Think step-by-step.

Question: {question}

Relevant context / recent news:
{context}

The current market-implied probability is {current_odds}.

Instructions:
1. List the 3-5 most important factors.
2. For each factor, estimate its directional impact on the probability.
3. Combine into a final calibrated probability (0.00 - 1.00).
4. Report ONLY the final probability on the last line in the format: PROBABILITY: 0.XX
";

// ---------------------------------------------------------------------------
// Provider config
// ---------------------------------------------------------------------------

/// Per-provider proxy configuration for VPN split routing.
/// Groq/Cerebras APIs block VPN IPs, so route them direct while
/// keeping Polymarket traffic through VPN.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyConfig {
    /// Bypass VPN/system proxy — route directly to the internet.
    Direct,
    /// Route through a specific SOCKS5/HTTP proxy.
    Proxy(String),
    /// Use whatever the OS/system configures (default).
    SystemDefault,
}

/// Configuration for a single LLM provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub name: String,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub weight: f64,
    pub proxy: ProxyConfig,
}

impl ProviderConfig {
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        weight: f64,
    ) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into(),
            model: model.into(),
            api_key: api_key.into(),
            weight,
            proxy: ProxyConfig::SystemDefault,
        }
    }

    /// Set the proxy configuration (builder pattern).
    pub fn with_proxy(mut self, proxy: ProxyConfig) -> Self {
        self.proxy = proxy;
        self
    }
}

/// Default provider configurations.
pub fn default_providers(groq_api_key: &str, cerebras_api_key: &str) -> Vec<ProviderConfig> {
    vec![
        ProviderConfig::new(
            "groq",
            "https://api.groq.com/openai/v1",
            "llama-3.3-70b-versatile",
            if groq_api_key.is_empty() {
                "not-needed"
            } else {
                groq_api_key
            },
            0.35,
        )
        .with_proxy(ProxyConfig::Direct),
        ProviderConfig::new(
            "ollama",
            "http://localhost:11434/v1",
            "mistral",
            "not-needed",
            0.15,
        ),
        ProviderConfig::new(
            "cerebras",
            "https://api.cerebras.ai/v1",
            "llama3.1-8b",
            if cerebras_api_key.is_empty() {
                "not-needed"
            } else {
                cerebras_api_key
            },
            0.15,
        )
        .with_proxy(ProxyConfig::Direct),
    ]
}

/// Default weights for all signal sources (including non-LLM sources).
pub fn default_weights() -> HashMap<String, f64> {
    let mut w = HashMap::new();
    w.insert("groq".to_string(), 0.35);
    w.insert("ollama".to_string(), 0.15);
    w.insert("cerebras".to_string(), 0.15);
    w.insert("finbert".to_string(), 0.15);
    w.insert("polymarket_sentiment".to_string(), 0.20);
    w
}

// ---------------------------------------------------------------------------
// LLM Provider
// ---------------------------------------------------------------------------

/// Wraps an OpenAI-compatible chat endpoint.
#[derive(Debug, Clone)]
pub struct LLMProvider {
    pub config: ProviderConfig,
    client: reqwest::Client,
}

/// OpenAI chat completion request body.
#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f64,
    max_tokens: u32,
}

/// A single chat message.
#[derive(Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// OpenAI chat completion response (subset).
#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatResponseMessage,
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    content: Option<String>,
}

impl LLMProvider {
    /// Create a new LLM provider.
    pub fn new(config: ProviderConfig) -> Self {
        let client = match &config.proxy {
            ProxyConfig::Direct => reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            ProxyConfig::Proxy(url) => reqwest::Client::builder()
                .proxy(reqwest::Proxy::all(url).expect("invalid proxy URL"))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            ProxyConfig::SystemDefault => reqwest::Client::new(),
        };
        Self { config, client }
    }

    /// Query the provider for a probability estimate.
    pub async fn query(&self, question: &str, context: &str, current_odds: f64) -> Option<f64> {
        let prompt = COT_PROMPT
            .replace("{question}", question)
            .replace("{context}", context)
            .replace("{current_odds}", &format!("{:.1}%", current_odds * 100.0));

        let url = format!("{}/chat/completions", self.config.base_url);
        let body = ChatRequest {
            model: self.config.model.clone(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: prompt,
            }],
            temperature: DEFAULT_TEMPERATURE_SCALE,
            max_tokens: 1024,
        };

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await;

        match response {
            Ok(resp) => {
                if !resp.status().is_success() {
                    warn!(
                        provider = %self.config.name,
                        status = %resp.status(),
                        "llm_provider.http_error"
                    );
                    return None;
                }
                match resp.json::<ChatResponse>().await {
                    Ok(chat_resp) => {
                        let text = chat_resp
                            .choices
                            .first()
                            .and_then(|c| c.message.content.as_deref())
                            .unwrap_or("");
                        parse_probability(text)
                    }
                    Err(e) => {
                        warn!(
                            provider = %self.config.name,
                            error = %e,
                            "llm_provider.parse_error"
                        );
                        None
                    }
                }
            }
            Err(e) => {
                warn!(
                    provider = %self.config.name,
                    error = %e,
                    "llm_provider.request_error"
                );
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Probability parsing
// ---------------------------------------------------------------------------

/// Extract `PROBABILITY: 0.XX` from text.
///
/// Falls back to the last float between 0 and 1 found in the text.
pub fn parse_probability(text: &str) -> Option<f64> {
    // Primary: look for "PROBABILITY:" followed by a float
    let lower = text.to_lowercase();
    if let Some(idx) = lower.find("probability:") {
        let after = &text[idx + "probability:".len()..];
        let trimmed = after.trim_start();
        if let Some(val) = extract_leading_float(trimmed)
            && (0.0..=1.0).contains(&val)
        {
            return Some(val.clamp(0.0, 1.0));
        }
    }

    // Fallback: grab the last float between 0 and 1
    let mut last_valid: Option<f64> = None;
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'0'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'.'
            && let Some(val) = extract_leading_float(&text[i..])
        {
            if (0.0..=1.0).contains(&val) {
                last_valid = Some(val);
            }
            // Skip past the parsed number
            let len = float_str_len(&text[i..]);
            i += len;
            continue;
        }
        i += 1;
    }

    last_valid
}

/// Extract a leading float from a string slice (e.g. "0.75 foo" -> 0.75).
fn extract_leading_float(s: &str) -> Option<f64> {
    let end = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let candidate = &s[..end];
    candidate.parse::<f64>().ok()
}

/// Return the length of the leading float substring.
fn float_str_len(s: &str) -> usize {
    s.find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len())
        .max(1)
}

// ---------------------------------------------------------------------------
// LLM Ensemble
// ---------------------------------------------------------------------------

/// Multi-provider LLM ensemble that queries several endpoints and
/// aggregates their probability estimates.
#[derive(Debug)]
pub struct LLMEnsemble {
    pub providers: Vec<LLMProvider>,
    pub weights: HashMap<String, f64>,
    pub temperature_scale: f64,
}

impl LLMEnsemble {
    /// Create a new ensemble with explicit providers and weights.
    pub fn new(
        providers: Vec<LLMProvider>,
        weights: HashMap<String, f64>,
        temperature_scale: f64,
    ) -> Self {
        Self {
            providers,
            weights,
            temperature_scale,
        }
    }

    /// Create an ensemble with default providers.
    pub fn with_defaults(groq_api_key: &str, cerebras_api_key: &str) -> Self {
        let configs = default_providers(groq_api_key, cerebras_api_key);
        let providers = configs.into_iter().map(LLMProvider::new).collect();
        Self {
            providers,
            weights: default_weights(),
            temperature_scale: DEFAULT_TEMPERATURE_SCALE,
        }
    }

    /// Query all providers concurrently and return an aggregated result.
    pub async fn get_probability(
        &self,
        question: &str,
        context: &str,
        current_odds: f64,
    ) -> EnsembleResult {
        // Build futures for all providers
        let mut handles = Vec::with_capacity(self.providers.len());
        for provider in &self.providers {
            let name = provider.config.name.clone();
            let q = question.to_string();
            let ctx = context.to_string();
            // We need to clone the provider for the spawned task
            let prov = provider.clone();
            handles.push(tokio::spawn(async move {
                let result = prov.query(&q, &ctx, current_odds).await;
                (name, result)
            }));
        }

        let mut probabilities: HashMap<String, f64> = HashMap::new();
        for handle in handles {
            match handle.await {
                Ok((name, Some(raw))) => {
                    let scaled = temperature_scale(raw, current_odds, self.temperature_scale);
                    probabilities.insert(name, scaled);
                }
                Ok((name, None)) => {
                    warn!(provider = %name, "ensemble.provider_failed");
                }
                Err(e) => {
                    warn!(error = %e, "ensemble.task_join_error");
                }
            }
        }

        if probabilities.is_empty() {
            error!("ensemble.all_failed");
            return EnsembleResult {
                probabilities: HashMap::new(),
                weighted_median: current_odds,
                confidence: 0.0,
                disagreement: 1.0,
            };
        }

        let wm = weighted_median(&probabilities, &self.weights);
        let disag = disagreement(&probabilities);
        let confidence = (1.0 - disag).max(0.0);

        info!(
            weighted_median = %format!("{:.4}", wm),
            confidence = %format!("{:.4}", confidence),
            disagreement = %format!("{:.4}", disag),
            n_providers = probabilities.len(),
            "ensemble.result"
        );

        EnsembleResult {
            probabilities,
            weighted_median: wm,
            confidence,
            disagreement: disag,
        }
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Apply logit-based temperature scaling to a probability.
///
/// Transforms `prob` through logit space, divides by temperature `t`,
/// then applies the inverse logit (sigmoid). Higher temperatures push
/// probabilities toward 0.5; lower temperatures sharpen them.
pub fn temperature_scale(prob: f64, _base: f64, t: f64) -> f64 {
    if prob <= 0.0 || prob >= 1.0 {
        return prob;
    }
    let logit = (prob / (1.0 - prob)).ln();
    let scaled_logit = logit / t;
    let scaled = 1.0 / (1.0 + (-scaled_logit).exp());
    scaled.clamp(0.0, 1.0)
}

/// Compute the weighted median of provider probabilities.
///
/// Items are sorted by probability value and we return the probability
/// at which cumulative weight first crosses half the total weight.
pub fn weighted_median(probs: &HashMap<String, f64>, weights: &HashMap<String, f64>) -> f64 {
    if probs.is_empty() {
        return 0.5;
    }

    // Sort by probability value (not by weight)
    let mut items: Vec<(&String, &f64)> = probs.iter().collect();
    items.sort_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));

    let total_weight: f64 = items
        .iter()
        .map(|(name, _)| weights.get(*name).copied().unwrap_or(0.1))
        .sum();

    let half = total_weight / 2.0;
    let mut cumulative = 0.0;
    for (name, prob) in &items {
        let w = weights.get(*name).copied().unwrap_or(0.1);
        cumulative += w;
        if cumulative > half {
            return **prob;
        }
    }

    // If no item strictly crosses half (e.g. all weight on last item or
    // cumulative lands exactly on half), return the last item's probability.
    items.last().map(|(_, p)| **p).unwrap_or(0.5)
}

/// Compute standard deviation of probabilities as a measure of disagreement.
pub fn disagreement(probs: &HashMap<String, f64>) -> f64 {
    if probs.len() < 2 {
        return 0.0;
    }
    let vals: Vec<f64> = probs.values().copied().collect();
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let variance = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
    variance.sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_probability_standard() {
        assert_eq!(parse_probability("PROBABILITY: 0.75"), Some(0.75));
    }

    #[test]
    fn test_parse_probability_case_insensitive() {
        assert_eq!(parse_probability("probability: 0.42"), Some(0.42));
        assert_eq!(parse_probability("Probability: 0.88"), Some(0.88));
    }

    #[test]
    fn test_parse_probability_with_surrounding_text() {
        let text = "Based on my analysis...\nPROBABILITY: 0.65\nEnd.";
        assert_eq!(parse_probability(text), Some(0.65));
    }

    #[test]
    fn test_parse_probability_fallback_last_float() {
        let text = "The chance is about 0.30 to 0.45, settling around 0.40";
        assert_eq!(parse_probability(text), Some(0.40));
    }

    #[test]
    fn test_parse_probability_no_match() {
        assert_eq!(parse_probability("no numbers here"), None);
    }

    #[test]
    fn test_parse_probability_out_of_range_ignored() {
        // 1.5 is out of range, should not match as a 0.X float
        assert_eq!(parse_probability("value is 1.5"), None);
    }

    #[test]
    fn test_parse_probability_zero_point() {
        assert_eq!(parse_probability("PROBABILITY: 0.01"), Some(0.01));
    }

    #[test]
    fn test_temperature_scale_identity() {
        // Temperature of 1.0 should return the input probability
        let result = temperature_scale(0.7, 0.5, 1.0);
        assert!((result - 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_temperature_scale_moves_toward_half() {
        // Higher temperature (>1) should push probability toward 0.5
        let result = temperature_scale(0.8, 0.5, 2.0);
        assert!(result < 0.8, "should be less extreme: got {}", result);
        assert!(result > 0.5, "should still be above 0.5: got {}", result);
    }

    #[test]
    fn test_temperature_scale_boundary_zero() {
        assert_eq!(temperature_scale(0.0, 0.5, 1.15), 0.0);
    }

    #[test]
    fn test_temperature_scale_boundary_one() {
        assert_eq!(temperature_scale(1.0, 0.5, 1.15), 1.0);
    }

    #[test]
    fn test_temperature_scale_default() {
        let result = temperature_scale(0.75, 0.5, DEFAULT_TEMPERATURE_SCALE);
        assert!(result > 0.5 && result < 1.0);
        // Should be less extreme than 0.75 due to t > 1
        assert!(result < 0.75);
    }

    #[test]
    fn test_weighted_median_single() {
        let mut probs = HashMap::new();
        probs.insert("groq".to_string(), 0.7);
        let weights = default_weights();
        let result = weighted_median(&probs, &weights);
        assert!((result - 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_median_two_equal_weights() {
        let mut probs = HashMap::new();
        probs.insert("a".to_string(), 0.3);
        probs.insert("b".to_string(), 0.7);
        let mut weights = HashMap::new();
        weights.insert("a".to_string(), 0.5);
        weights.insert("b".to_string(), 0.5);
        let result = weighted_median(&probs, &weights);
        // With equal weights (0.5 each), sorted by prob: [0.3, 0.7].
        // Cumulative after 0.3 = 0.5 (not > 0.5), after 0.7 = 1.0 (> 0.5).
        // Weighted median is 0.7.
        assert!((result - 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_median_empty() {
        let probs = HashMap::new();
        let weights = HashMap::new();
        assert!((weighted_median(&probs, &weights) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_disagreement_no_disagreement() {
        let mut probs = HashMap::new();
        probs.insert("a".to_string(), 0.5);
        probs.insert("b".to_string(), 0.5);
        assert!((disagreement(&probs) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_disagreement_high() {
        let mut probs = HashMap::new();
        probs.insert("a".to_string(), 0.1);
        probs.insert("b".to_string(), 0.9);
        let d = disagreement(&probs);
        assert!(d > 0.3, "should have high disagreement: got {}", d);
    }

    #[test]
    fn test_disagreement_single() {
        let mut probs = HashMap::new();
        probs.insert("a".to_string(), 0.5);
        assert_eq!(disagreement(&probs), 0.0);
    }

    #[test]
    fn test_default_providers() {
        let providers = default_providers("test-key", "test-key2");
        assert_eq!(providers.len(), 3);
        assert_eq!(providers[0].name, "groq");
        assert_eq!(providers[1].name, "ollama");
        assert_eq!(providers[2].name, "cerebras");
    }

    #[test]
    fn test_default_weights() {
        let w = default_weights();
        let total: f64 = w.values().sum();
        assert!(
            (total - 1.0).abs() < 1e-10,
            "weights should sum to 1.0, got {}",
            total
        );
    }

    #[test]
    fn test_provider_config_new() {
        let cfg = ProviderConfig::new("test", "http://localhost", "gpt-4", "key123", 0.5);
        assert_eq!(cfg.name, "test");
        assert_eq!(cfg.base_url, "http://localhost");
        assert_eq!(cfg.model, "gpt-4");
        assert_eq!(cfg.api_key, "key123");
        assert!((cfg.weight - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_cot_prompt_contains_placeholders() {
        assert!(COT_PROMPT.contains("{question}"));
        assert!(COT_PROMPT.contains("{context}"));
        assert!(COT_PROMPT.contains("{current_odds}"));
        assert!(COT_PROMPT.contains("PROBABILITY:"));
    }

    #[test]
    fn test_weighted_median_heavy_weight() {
        let mut probs = HashMap::new();
        probs.insert("a".to_string(), 0.2);
        probs.insert("b".to_string(), 0.8);
        let mut weights = HashMap::new();
        weights.insert("a".to_string(), 0.9);
        weights.insert("b".to_string(), 0.1);
        // "a" has dominant weight, so median should be 0.2
        let result = weighted_median(&probs, &weights);
        assert!((result - 0.2).abs() < 1e-10);
    }
}
