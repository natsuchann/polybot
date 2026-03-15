//! Kalshi API client for cross-platform arbitrage data collection.
//!
//! Fetches historical markets, candlesticks, and trades from the Kalshi
//! prediction market exchange. No authentication required for market data.
//!
//! Rate limits: Basic tier = 20 reads/sec (free with signup).
//! Base URL: `https://api.elections.kalshi.com/trade-api/v2`

use std::collections::HashMap;
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::info;

const BASE_URL: &str = "https://api.elections.kalshi.com/trade-api/v2";
const RATE_LIMIT_DELAY_MS: u64 = 55; // ~18 req/s (safe under 20/s limit)

// ---------------------------------------------------------------------------
// API response types
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct MarketsResponse {
    markets: Vec<KalshiMarket>,
    cursor: Option<String>,
}

/// A Kalshi market (subset of fields we need).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalshiMarket {
    pub ticker: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub status: String,
    pub result: Option<String>,
    pub yes_ask: Option<i64>,
    pub yes_bid: Option<i64>,
    pub no_ask: Option<i64>,
    pub no_bid: Option<i64>,
    pub volume: Option<i64>,
    pub open_interest: Option<i64>,
    pub close_time: Option<String>,
    pub category: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CandlestickResponse {
    candles: Vec<KalshiCandlestick>,
    #[allow(dead_code)]
    cursor: Option<String>,
}

/// A single candlestick from Kalshi.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalshiCandlestick {
    pub ticker: String,
    pub period: Option<String>,
    pub yes_price: KalshiOHLC,
    pub volume: Option<i64>,
    pub open_interest: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalshiOHLC {
    pub open: Option<i64>,
    pub high: Option<i64>,
    pub low: Option<i64>,
    pub close: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct TradesResponse {
    trades: Vec<KalshiTrade>,
    cursor: Option<String>,
}

/// A single Kalshi trade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalshiTrade {
    pub ticker: String,
    pub yes_price: i64,
    pub no_price: i64,
    pub count: i64,
    pub created_time: String,
    pub taker_side: Option<String>,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Client for Kalshi's public market data API (no auth required).
#[derive(Debug, Clone)]
pub struct KalshiClient {
    client: reqwest::Client,
    base_url: String,
}

impl Default for KalshiClient {
    fn default() -> Self {
        Self::new()
    }
}

impl KalshiClient {
    /// Create a new Kalshi client.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            base_url: BASE_URL.to_string(),
        }
    }

    /// Fetch all settled markets (paginated).
    pub async fn fetch_settled_markets(&self, limit: usize) -> Result<Vec<KalshiMarket>> {
        let mut all_markets = Vec::new();
        let mut cursor: Option<String> = None;

        loop {
            let mut url = format!("{}/markets?status=settled&limit=200", self.base_url);
            if let Some(ref c) = cursor {
                url.push_str(&format!("&cursor={}", c));
            }

            let resp: MarketsResponse = self
                .client
                .get(&url)
                .send()
                .await
                .context("Kalshi markets request failed")?
                .json()
                .await
                .context("Kalshi markets parse failed")?;

            let batch_size = resp.markets.len();
            all_markets.extend(resp.markets);

            info!(
                fetched = batch_size,
                total = all_markets.len(),
                "kalshi.markets.batch"
            );

            if batch_size == 0 || resp.cursor.is_none() || all_markets.len() >= limit {
                break;
            }
            cursor = resp.cursor;
            tokio::time::sleep(Duration::from_millis(RATE_LIMIT_DELAY_MS)).await;
        }

        all_markets.truncate(limit);
        info!(n_markets = all_markets.len(), "kalshi.markets.complete");
        Ok(all_markets)
    }

    /// Fetch candlesticks for a market ticker.
    pub async fn fetch_candlesticks(
        &self,
        ticker: &str,
        interval_minutes: u32,
    ) -> Result<Vec<KalshiCandlestick>> {
        let url = format!(
            "{}/markets/{}/candlesticks?period_interval={}",
            self.base_url, ticker, interval_minutes
        );

        let resp: CandlestickResponse = self
            .client
            .get(&url)
            .send()
            .await
            .context("Kalshi candlesticks request failed")?
            .json()
            .await
            .context("Kalshi candlesticks parse failed")?;

        Ok(resp.candles)
    }

    /// Fetch recent trades for a market ticker (paginated).
    pub async fn fetch_trades(&self, ticker: &str, limit: usize) -> Result<Vec<KalshiTrade>> {
        let mut all_trades = Vec::new();
        let mut cursor: Option<String> = None;

        loop {
            let mut url = format!("{}/markets/{}/trades?limit=1000", self.base_url, ticker);
            if let Some(ref c) = cursor {
                url.push_str(&format!("&cursor={}", c));
            }

            let resp: TradesResponse = self
                .client
                .get(&url)
                .send()
                .await
                .context("Kalshi trades request failed")?
                .json()
                .await
                .context("Kalshi trades parse failed")?;

            let batch_size = resp.trades.len();
            all_trades.extend(resp.trades);

            if batch_size == 0 || resp.cursor.is_none() || all_trades.len() >= limit {
                break;
            }
            cursor = resp.cursor;
            tokio::time::sleep(Duration::from_millis(RATE_LIMIT_DELAY_MS)).await;
        }

        all_trades.truncate(limit);
        Ok(all_trades)
    }
}

// ---------------------------------------------------------------------------
// Market matching (Polymarket <-> Kalshi)
// ---------------------------------------------------------------------------

/// Simple Jaccard similarity on lowercased title tokens.
pub fn title_similarity(a: &str, b: &str) -> f64 {
    let tokenize = |s: &str| -> std::collections::HashSet<String> {
        s.to_lowercase()
            .split_whitespace()
            .filter(|w| w.len() > 2) // skip short words like "a", "to", etc.
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| !w.is_empty())
            .collect()
    };

    let set_a = tokenize(a);
    let set_b = tokenize(b);

    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }

    let intersection = set_a.intersection(&set_b).count();
    let union = set_a.union(&set_b).count();

    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// Match Kalshi markets to Polymarket questions by title similarity.
/// Returns Vec of (kalshi_ticker, polymarket_condition_id, similarity_score).
pub fn match_markets(
    kalshi_markets: &[KalshiMarket],
    polymarket_questions: &HashMap<String, String>, // condition_id -> question text
    min_similarity: f64,
) -> Vec<(String, String, f64)> {
    let mut matches = Vec::new();

    for km in kalshi_markets {
        let kalshi_title = &km.title;
        let mut best_match: Option<(&str, f64)> = None;

        for (cid, question) in polymarket_questions {
            let sim = title_similarity(kalshi_title, question);
            if sim >= min_similarity
                && (best_match.is_none() || sim > best_match.unwrap().1)
            {
                best_match = Some((cid.as_str(), sim));
            }
        }

        if let Some((cid, score)) = best_match {
            matches.push((km.ticker.clone(), cid.to_string(), score));
        }
    }

    matches.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    info!(n_matches = matches.len(), "kalshi.market_matching.complete");
    matches
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_title_similarity_exact() {
        assert!((title_similarity("Will Bitcoin hit 100k?", "Will Bitcoin hit 100k?") - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_title_similarity_partial() {
        let sim = title_similarity(
            "Will Bitcoin exceed $100,000 by end of 2025?",
            "Bitcoin price above 100000 end 2025",
        );
        assert!(sim > 0.2, "Should have partial match: got {}", sim);
    }

    #[test]
    fn test_title_similarity_no_match() {
        let sim = title_similarity("Federal Reserve rate decision", "Super Bowl winner 2025");
        assert!(sim < 0.1, "Should have low match: got {}", sim);
    }

    #[test]
    fn test_title_similarity_empty() {
        assert_eq!(title_similarity("", "something"), 0.0);
        assert_eq!(title_similarity("something", ""), 0.0);
    }

    #[test]
    fn test_match_markets_basic() {
        let kalshi = vec![KalshiMarket {
            ticker: "KXBTC100K".to_string(),
            title: "Will Bitcoin exceed 100000 by December 2025?".to_string(),
            subtitle: None,
            status: "settled".to_string(),
            result: Some("yes".to_string()),
            yes_ask: Some(75),
            yes_bid: Some(73),
            no_ask: Some(27),
            no_bid: Some(25),
            volume: Some(10000),
            open_interest: Some(5000),
            close_time: None,
            category: Some("Crypto".to_string()),
        }];

        let mut poly = HashMap::new();
        poly.insert(
            "0xabc123".to_string(),
            "Bitcoin price above 100000 end of December 2025".to_string(),
        );
        poly.insert(
            "0xdef456".to_string(),
            "Super Bowl 2025 winner".to_string(),
        );

        let matches = match_markets(&kalshi, &poly, 0.2);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].0, "KXBTC100K");
        assert_eq!(matches[0].1, "0xabc123");
    }

    #[test]
    fn test_kalshi_client_creation() {
        let client = KalshiClient::new();
        assert_eq!(client.base_url, BASE_URL);
    }
}
