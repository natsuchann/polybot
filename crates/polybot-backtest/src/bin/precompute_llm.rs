//! Pre-compute LLM probability estimates for historical markets.
//!
//! The live AI Arb strategy uses LLM inference (Groq/Ollama), but backtesting
//! can't call LLMs (too slow, non-deterministic). This binary pre-computes
//! probability estimates and caches them in a parquet file for offline use.
//!
//! Usage:
//! ```sh
//! # Mock mode (no API keys needed, deterministic):
//! cargo run --release --bin precompute-llm -- --provider mock
//!
//! # Groq mode (requires GROQ_API_KEY):
//! cargo run --release --bin precompute-llm -- --provider groq --batch-size 20
//!
//! # Limit markets for testing:
//! cargo run --release --bin precompute-llm -- --provider mock --max-markets 100
//! ```

use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::Parser;
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(name = "precompute-llm")]
#[command(about = "Pre-compute LLM probability estimates for backtest use")]
struct Cli {
    /// Path to input markets parquet file.
    #[arg(long, default_value = "data/hf_polymarket/markets.parquet")]
    markets: PathBuf,

    /// Path to output LLM cache parquet file.
    #[arg(long, default_value = "data/llm_cache.parquet")]
    output: PathBuf,

    /// LLM provider: "groq", "ollama", "mock".
    #[arg(long, default_value = "groq")]
    provider: String,

    /// Maximum number of markets to process (0 = all).
    #[arg(long, default_value_t = 0)]
    max_markets: usize,

    /// Number of concurrent requests per batch.
    #[arg(long, default_value_t = 50)]
    batch_size: usize,
}

// ---------------------------------------------------------------------------
// LLM response types (OpenAI-compatible)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f64,
    max_tokens: u32,
}

#[derive(Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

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

// ---------------------------------------------------------------------------
// Provider configuration
// ---------------------------------------------------------------------------

struct ProviderEndpoint {
    base_url: String,
    model: String,
    api_key: String,
}

fn get_provider_endpoint(provider: &str) -> Result<ProviderEndpoint> {
    match provider {
        "groq" => {
            let api_key = std::env::var("GROQ_API_KEY")
                .context("GROQ_API_KEY not set — required for groq provider")?;
            Ok(ProviderEndpoint {
                base_url: "https://api.groq.com/openai/v1".to_string(),
                model: "llama-3.3-70b-versatile".to_string(),
                api_key,
            })
        }
        "ollama" => Ok(ProviderEndpoint {
            base_url: "http://localhost:11434/v1".to_string(),
            model: "mistral".to_string(),
            api_key: "not-needed".to_string(),
        }),
        other => anyhow::bail!(
            "Unknown provider '{}' — expected groq, ollama, or mock",
            other
        ),
    }
}

// ---------------------------------------------------------------------------
// Prompt construction
// ---------------------------------------------------------------------------

fn build_prompt(question: &str, event_title: &str) -> String {
    format!(
        "You are a superforecaster. Estimate the probability that the following \
         prediction market question resolves YES. Think step-by-step, then on the \
         LAST line output ONLY: PROBABILITY: 0.XX\n\n\
         Event: {event_title}\n\
         Question: {question}\n\n\
         Instructions:\n\
         1. List the 2-3 most important factors.\n\
         2. Combine into a final calibrated probability (0.00 - 1.00).\n\
         3. Report ONLY the final probability on the last line: PROBABILITY: 0.XX"
    )
}

// ---------------------------------------------------------------------------
// Mock mode — deterministic keyword-based heuristic
// ---------------------------------------------------------------------------

fn mock_llm_probability(question: &str) -> f64 {
    // Simple keyword-based heuristic for deterministic testing
    let lower = question.to_lowercase();
    let mut score: f64 = 0.5;
    // Bullish/high-probability keywords
    for kw in ["will", "exceed", "above", "win", "pass", "surpass", "reach"] {
        if lower.contains(kw) {
            score += 0.05;
        }
    }
    // Bearish/low-probability keywords
    for kw in ["crash", "fail", "below", "lose", "reject", "decline"] {
        if lower.contains(kw) {
            score -= 0.05;
        }
    }
    score.clamp(0.05, 0.95)
}

// ---------------------------------------------------------------------------
// LLM probability via HTTP (Groq / Ollama)
// ---------------------------------------------------------------------------

async fn llm_probability(
    client: &reqwest::Client,
    endpoint: &ProviderEndpoint,
    question: &str,
    event_title: &str,
) -> Option<f64> {
    let prompt = build_prompt(question, event_title);
    let url = format!("{}/chat/completions", endpoint.base_url);

    let body = ChatRequest {
        model: endpoint.model.clone(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }],
        temperature: 0.3,
        max_tokens: 512,
    };

    let response = client
        .post(&url)
        .header("Authorization", format!("Bearer {}", endpoint.api_key))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await;

    match response {
        Ok(resp) => {
            if !resp.status().is_success() {
                warn!(
                    status = %resp.status(),
                    "precompute_llm.http_error"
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
                    warn!(error = %e, "precompute_llm.parse_error");
                    None
                }
            }
        }
        Err(e) => {
            warn!(error = %e, "precompute_llm.request_error");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Probability parsing (mirrors llm_ensemble.rs logic)
// ---------------------------------------------------------------------------

/// Extract `PROBABILITY: 0.XX` from LLM response text.
/// Falls back to the last float between 0 and 1 found in the text.
fn parse_probability(text: &str) -> Option<f64> {
    // Primary: look for "probability:" followed by a float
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
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'0'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'.'
            && let Some(val) = extract_leading_float(&text[i..])
        {
            if (0.0..=1.0).contains(&val) {
                last_valid = Some(val);
            }
            let len = float_str_len(&text[i..]);
            i += len;
            continue;
        }
        i += 1;
    }

    last_valid
}

fn extract_leading_float(s: &str) -> Option<f64> {
    let end = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    s[..end].parse::<f64>().ok()
}

fn float_str_len(s: &str) -> usize {
    s.chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .count()
        .max(1)
}

// ---------------------------------------------------------------------------
// Market record extracted from parquet
// ---------------------------------------------------------------------------

struct MarketRecord {
    condition_id: String,
    question: String,
    event_title: String,
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    info!(
        markets = %cli.markets.display(),
        output = %cli.output.display(),
        provider = %cli.provider,
        max_markets = cli.max_markets,
        batch_size = cli.batch_size,
        "precompute_llm.start"
    );

    // -----------------------------------------------------------------
    // 1. Load markets
    // -----------------------------------------------------------------
    let markets_df = LazyFrame::scan_parquet(&cli.markets, Default::default())
        .with_context(|| format!("Failed to scan {}", cli.markets.display()))?
        .select([col("condition_id"), col("question"), col("event_title")])
        .collect()
        .context("Failed to collect markets dataframe")?;

    let total_markets = markets_df.height();
    info!(total_markets, "precompute_llm.markets_loaded");

    // Extract columns
    let condition_ids = markets_df
        .column("condition_id")
        .context("Missing condition_id column")?
        .str()
        .context("condition_id is not string type")?;
    let questions = markets_df
        .column("question")
        .context("Missing question column")?
        .str()
        .context("question is not string type")?;
    let event_titles = markets_df
        .column("event_title")
        .context("Missing event_title column")?
        .str()
        .context("event_title is not string type")?;

    // Build records
    let limit = if cli.max_markets > 0 {
        cli.max_markets.min(total_markets)
    } else {
        total_markets
    };

    let mut markets: Vec<MarketRecord> = Vec::with_capacity(limit);
    for i in 0..limit {
        let cid = condition_ids.get(i).unwrap_or("").to_string();
        let q = questions.get(i).unwrap_or("").to_string();
        let et = event_titles.get(i).unwrap_or("").to_string();
        if cid.is_empty() || q.is_empty() {
            continue;
        }
        markets.push(MarketRecord {
            condition_id: cid,
            question: q,
            event_title: et,
        });
    }

    info!(
        markets_to_process = markets.len(),
        "precompute_llm.filtered"
    );

    // -----------------------------------------------------------------
    // 2. Process markets in batches
    // -----------------------------------------------------------------
    let provider_name = cli.provider.clone();
    let is_mock = provider_name == "mock";
    let timestamp = Utc::now().timestamp();

    // Build HTTP client + endpoint for non-mock providers
    let (client, endpoint) = if !is_mock {
        let ep = get_provider_endpoint(&provider_name)?;
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .context("Failed to build HTTP client")?;
        (Some(client), Some(ep))
    } else {
        (None, None)
    };

    let mut out_condition_ids: Vec<String> = Vec::with_capacity(markets.len());
    let mut out_probabilities: Vec<f64> = Vec::with_capacity(markets.len());
    let mut out_providers: Vec<String> = Vec::with_capacity(markets.len());
    let mut out_timestamps: Vec<i64> = Vec::with_capacity(markets.len());

    let mut processed = 0usize;
    let mut failed = 0usize;

    for batch_start in (0..markets.len()).step_by(cli.batch_size) {
        let batch_end = (batch_start + cli.batch_size).min(markets.len());
        let batch = &markets[batch_start..batch_end];

        if is_mock {
            // Mock mode: synchronous, deterministic
            for m in batch {
                let prob = mock_llm_probability(&m.question);
                out_condition_ids.push(m.condition_id.clone());
                out_probabilities.push(prob);
                out_providers.push(provider_name.clone());
                out_timestamps.push(timestamp);
                processed += 1;
            }
        } else {
            // HTTP mode: concurrent requests within the batch
            let client = client.as_ref().unwrap();
            let endpoint = endpoint.as_ref().unwrap();

            let futures: Vec<_> = batch
                .iter()
                .map(|m| {
                    let cid = m.condition_id.clone();
                    let q = m.question.clone();
                    let et = m.event_title.clone();
                    async move {
                        let prob = llm_probability(client, endpoint, &q, &et).await;
                        (cid, prob)
                    }
                })
                .collect();

            let results = futures::future::join_all(futures).await;

            for (cid, prob) in results {
                match prob {
                    Some(p) => {
                        out_condition_ids.push(cid);
                        out_probabilities.push(p);
                        out_providers.push(provider_name.clone());
                        out_timestamps.push(timestamp);
                        processed += 1;
                    }
                    None => {
                        error!(condition_id = %cid, "precompute_llm.failed_market");
                        failed += 1;
                    }
                }
            }
        }

        info!(
            batch_start,
            batch_end,
            processed,
            failed,
            total = markets.len(),
            "precompute_llm.batch_done"
        );
    }

    // -----------------------------------------------------------------
    // 3. Write results to parquet
    // -----------------------------------------------------------------
    if out_condition_ids.is_empty() {
        warn!("precompute_llm.no_results — nothing to write");
        return Ok(());
    }

    let mut df = DataFrame::new(vec![
        Column::new("condition_id".into(), &out_condition_ids),
        Column::new("llm_probability".into(), &out_probabilities),
        Column::new("provider".into(), &out_providers),
        Column::new("timestamp".into(), &out_timestamps),
    ])
    .context("Failed to build output DataFrame")?;

    // Ensure output directory exists
    if let Some(parent) = cli.output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create output directory: {}", parent.display()))?;
    }

    let file = std::fs::File::create(&cli.output)
        .with_context(|| format!("Failed to create output file: {}", cli.output.display()))?;

    polars::io::parquet::write::ParquetWriter::new(file)
        .finish(&mut df)
        .context("Failed to write parquet")?;

    info!(
        output = %cli.output.display(),
        rows = processed,
        failed,
        provider = %provider_name,
        "precompute_llm.done"
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_llm_probability_neutral() {
        // No keywords -> 0.5
        let p = mock_llm_probability("What happens next?");
        assert!((p - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_mock_llm_probability_bullish() {
        let p = mock_llm_probability("Will BTC exceed 100k and reach new highs?");
        // "will" + "exceed" + "reach" = 0.5 + 0.15 = 0.65
        assert!((p - 0.65).abs() < 1e-9);
    }

    #[test]
    fn test_mock_llm_probability_bearish() {
        let p = mock_llm_probability("Will the market crash and fail to recover?");
        // "will" + "crash" + "fail" = 0.5 + 0.05 - 0.05 - 0.05 = 0.45
        assert!((p - 0.45).abs() < 1e-9);
    }

    #[test]
    fn test_mock_llm_probability_clamped() {
        // Many bullish keywords should clamp at 0.95
        let p = mock_llm_probability(
            "Will it exceed above, win, pass, surpass, reach and exceed again?",
        );
        assert!(p <= 0.95);
        assert!(p >= 0.05);
    }

    #[test]
    fn test_parse_probability_explicit() {
        assert_eq!(parse_probability("PROBABILITY: 0.73"), Some(0.73));
        assert_eq!(
            parse_probability("some text\nProbability: 0.42\n"),
            Some(0.42)
        );
    }

    #[test]
    fn test_parse_probability_fallback() {
        assert_eq!(parse_probability("I think it's about 0.65"), Some(0.65));
    }

    #[test]
    fn test_parse_probability_empty() {
        assert_eq!(parse_probability("no numbers here"), None);
    }

    #[test]
    fn test_build_prompt() {
        let prompt = build_prompt("Will BTC hit 100k?", "Bitcoin price prediction");
        assert!(prompt.contains("Will BTC hit 100k?"));
        assert!(prompt.contains("Bitcoin price prediction"));
        assert!(prompt.contains("PROBABILITY:"));
    }
}
