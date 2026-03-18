//! Polymarket Gamma API client for market discovery.
//!
//! The Gamma API provides market metadata, categories, and resolution criteria.
//! Free, no authentication required.

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// Default Gamma API base URL.
pub const GAMMA_BASE_URL: &str = "https://gamma-api.polymarket.com";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Market metadata as returned by the Gamma API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GammaMarket {
    pub market_id: String,
    pub question: String,
    pub yes_price: f64,
    pub no_price: f64,
    pub volume: f64,
    pub liquidity: f64,
    pub category: String,
    pub platform: String,
    pub slug: String,
    pub end_date: String,
    pub description: String,
    pub tags: Vec<String>,
    pub fee_rate_bps: i64,
    pub token_ids: [String; 2],
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Client for the Polymarket Gamma REST API.
pub struct GammaClient {
    base_url: String,
    http: Client,
}

/// Send a request with automatic retry on HTTP 429 (Too Many Requests).
///
/// Retries up to 3 times, respecting the `Retry-After` header (defaults to 2s).
async fn rate_limited_request(
    builder: reqwest::RequestBuilder,
) -> reqwest::Result<reqwest::Response> {
    // We must clone the builder for retries since `send()` consumes it.
    // `RequestBuilder::try_clone()` returns None for streaming bodies,
    // but all our requests are simple GET/POST with JSON — always cloneable.
    let mut retries = 0u32;
    loop {
        let cloned = builder
            .try_clone()
            .expect("request must be cloneable for retry logic");
        let resp = cloned.send().await?;
        if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS && retries < 3 {
            let delay = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2);
            warn!(
                retry_after_secs = delay,
                attempt = retries + 1,
                "gamma_api rate limited, backing off"
            );
            tokio::time::sleep(std::time::Duration::from_secs(delay)).await;
            retries += 1;
            continue;
        }
        return Ok(resp);
    }
}

impl GammaClient {
    /// Create a new client pointed at the given base URL.
    pub fn new(base_url: &str) -> Self {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .default_headers({
                let mut h = reqwest::header::HeaderMap::new();
                h.insert(
                    reqwest::header::ACCEPT,
                    reqwest::header::HeaderValue::from_static("application/json"),
                );
                h
            })
            .build()
            .expect("failed to build reqwest client");

        Self {
            base_url: base_url.to_string(),
            http,
        }
    }

    /// Create a client using the default Gamma API URL.
    pub fn default_url() -> Self {
        Self::new(GAMMA_BASE_URL)
    }

    /// Fetch markets with optional filters.
    pub async fn get_markets(
        &self,
        active: bool,
        closed: bool,
        limit: u32,
        offset: u32,
        order: &str,
    ) -> Result<Vec<GammaMarket>> {
        let mut params: Vec<(&str, String)> = vec![
            ("limit", limit.to_string()),
            ("offset", offset.to_string()),
            ("order", order.to_string()),
            ("ascending", "false".to_string()),
        ];
        if active {
            params.push(("active", "true".to_string()));
        }
        if closed {
            params.push(("closed", "true".to_string()));
        } else {
            params.push(("closed", "false".to_string()));
        }

        let resp = rate_limited_request(
            self.http
                .get(format!("{}/markets", self.base_url))
                .query(&params),
        )
        .await
        .context("gamma get_markets request failed")?;

        resp.error_for_status_ref()
            .context("gamma get_markets returned error status")?;

        let raw_markets: Vec<serde_json::Value> = resp
            .json()
            .await
            .context("gamma get_markets failed to parse JSON")?;

        let mut markets = Vec::new();
        for raw in &raw_markets {
            if let Some(m) = parse_market(raw) {
                markets.push(m);
            }
        }

        info!(count = markets.len(), active, "gamma.get_markets");
        Ok(markets)
    }

    /// Fetch a single market by condition ID.
    pub async fn get_market(&self, condition_id: &str) -> Result<Option<GammaMarket>> {
        let resp = rate_limited_request(
            self.http
                .get(format!("{}/markets/{}", self.base_url, condition_id)),
        )
        .await
        .context("gamma get_market request failed")?;

        resp.error_for_status_ref()
            .context("gamma get_market returned error status")?;

        let raw: serde_json::Value = resp
            .json()
            .await
            .context("gamma get_market failed to parse JSON")?;

        Ok(parse_market(&raw))
    }

    /// Fetch events (groups of related markets).
    pub async fn get_events(&self, limit: u32) -> Result<Vec<serde_json::Value>> {
        let resp = rate_limited_request(
            self.http
                .get(format!("{}/events", self.base_url))
                .query(&[("limit", limit.to_string())]),
        )
        .await
        .context("gamma get_events request failed")?;

        resp.error_for_status_ref()
            .context("gamma get_events returned error status")?;

        let events: Vec<serde_json::Value> = resp
            .json()
            .await
            .context("gamma get_events failed to parse JSON")?;
        Ok(events)
    }

    /// Search markets by keyword tag.
    pub async fn search_markets(&self, query: &str, limit: u32) -> Result<Vec<GammaMarket>> {
        let params = [
            ("tag", query.to_string()),
            ("limit", limit.to_string()),
            ("active", "true".to_string()),
        ];

        let resp = rate_limited_request(
            self.http
                .get(format!("{}/markets", self.base_url))
                .query(&params),
        )
        .await
        .context("gamma search_markets request failed")?;

        resp.error_for_status_ref()
            .context("gamma search_markets returned error status")?;

        let raw_markets: Vec<serde_json::Value> = resp
            .json()
            .await
            .context("gamma search_markets failed to parse JSON")?;

        let markets: Vec<GammaMarket> = raw_markets.iter().filter_map(parse_market).collect();
        Ok(markets)
    }
}

// ---------------------------------------------------------------------------
// Parsing helper
// ---------------------------------------------------------------------------

/// Parse a raw JSON value into a [`GammaMarket`].
///
/// Returns `None` if the required fields are missing or malformed.
fn parse_market(raw: &serde_json::Value) -> Option<GammaMarket> {
    let obj = raw.as_object()?;

    // Parse outcome prices (with NaN/Inf/range validation)
    let (yes_price, no_price) = {
        let outcomes = obj.get("outcomePrices").and_then(|v| v.as_str());
        if let Some(prices_str) = outcomes {
            match serde_json::from_str::<Vec<String>>(prices_str) {
                Ok(prices) => {
                    let yes = prices
                        .first()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0)
                        .unwrap_or(0.5);
                    let no = prices
                        .get(1)
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0)
                        .unwrap_or(1.0 - yes);
                    (yes, no)
                }
                Err(_) => (0.5, 0.5),
            }
        } else {
            (0.5, 0.5)
        }
    };

    // Parse clob token IDs
    let clob_token_ids: Vec<String> = obj
        .get("clobTokenIds")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let token_ids = [
        clob_token_ids.first().cloned().unwrap_or_default(),
        clob_token_ids.get(1).cloned().unwrap_or_default(),
    ];

    let market_id = obj
        .get("conditionId")
        .or_else(|| obj.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let question = obj
        .get("question")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let volume = obj
        .get("volume")
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(0.0);

    let liquidity = obj
        .get("liquidity")
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(0.0);

    let category = obj
        .get("groupItemTitle")
        .or_else(|| obj.get("category"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let slug = obj
        .get("slug")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let end_date = obj
        .get("endDate")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let description = obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let tags: Vec<String> = obj
        .get("tags")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let fee_rate_bps = obj.get("feeRateBps").and_then(|v| v.as_i64()).unwrap_or(0);

    Some(GammaMarket {
        market_id,
        question,
        yes_price,
        no_price,
        volume,
        liquidity,
        category,
        platform: "polymarket".to_string(),
        slug,
        end_date,
        description,
        tags,
        fee_rate_bps,
        token_ids,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_parse_market_full() {
        let raw = json!({
            "conditionId": "0xabc123",
            "question": "Will BTC hit 100k?",
            "outcomePrices": "[\"0.65\", \"0.35\"]",
            "volume": 50000.0,
            "liquidity": 12000.0,
            "groupItemTitle": "Crypto",
            "slug": "btc-100k",
            "endDate": "2025-12-31",
            "description": "Whether BTC reaches 100k USD",
            "tags": ["crypto", "bitcoin"],
            "feeRateBps": 200,
            "clobTokenIds": ["token_yes_123", "token_no_456"],
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.market_id, "0xabc123");
        assert_eq!(m.question, "Will BTC hit 100k?");
        assert!((m.yes_price - 0.65).abs() < 1e-9);
        assert!((m.no_price - 0.35).abs() < 1e-9);
        assert!((m.volume - 50000.0).abs() < 1e-9);
        assert!((m.liquidity - 12000.0).abs() < 1e-9);
        assert_eq!(m.category, "Crypto");
        assert_eq!(m.slug, "btc-100k");
        assert_eq!(m.end_date, "2025-12-31");
        assert_eq!(m.description, "Whether BTC reaches 100k USD");
        assert_eq!(m.tags, vec!["crypto", "bitcoin"]);
        assert_eq!(m.fee_rate_bps, 200);
        assert_eq!(m.token_ids[0], "token_yes_123");
        assert_eq!(m.token_ids[1], "token_no_456");
        assert_eq!(m.platform, "polymarket");
    }

    #[test]
    fn test_parse_market_uses_id_fallback() {
        let raw = json!({
            "id": "fallback-id",
            "question": "Test?",
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.market_id, "fallback-id");
    }

    #[test]
    fn test_parse_market_missing_outcome_prices_defaults() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
        });

        let m = parse_market(&raw).unwrap();
        assert!((m.yes_price - 0.5).abs() < 1e-9);
        assert!((m.no_price - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_single_outcome_price() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "outcomePrices": "[\"0.70\"]",
        });

        let m = parse_market(&raw).unwrap();
        assert!((m.yes_price - 0.70).abs() < 1e-9);
        assert!((m.no_price - 0.30).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_empty_token_ids() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.token_ids[0], "");
        assert_eq!(m.token_ids[1], "");
    }

    #[test]
    fn test_parse_market_volume_as_string() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "volume": "12345.67",
        });

        let m = parse_market(&raw).unwrap();
        assert!((m.volume - 12345.67).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_null_volume() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "volume": null,
        });

        let m = parse_market(&raw).unwrap();
        assert!((m.volume).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_category_fallback() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "category": "Politics",
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.category, "Politics");
    }

    #[test]
    fn test_parse_market_not_an_object() {
        let raw = json!("just a string");
        assert!(parse_market(&raw).is_none());
    }

    #[test]
    fn test_parse_market_invalid_outcome_prices_json() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "outcomePrices": "not valid json",
        });

        let m = parse_market(&raw).unwrap();
        // Should fall back to 0.5 / 0.5
        assert!((m.yes_price - 0.5).abs() < 1e-9);
        assert!((m.no_price - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_gamma_client_new() {
        let client = GammaClient::new("https://example.com");
        assert_eq!(client.base_url, "https://example.com");
    }

    #[test]
    fn test_gamma_client_default_url() {
        let client = GammaClient::default_url();
        assert_eq!(client.base_url, GAMMA_BASE_URL);
    }

    #[test]
    fn test_gamma_market_serialization() {
        let m = GammaMarket {
            market_id: "0x1".to_string(),
            question: "Test?".to_string(),
            yes_price: 0.6,
            no_price: 0.4,
            volume: 1000.0,
            liquidity: 500.0,
            category: "crypto".to_string(),
            platform: "polymarket".to_string(),
            slug: "test-market".to_string(),
            end_date: "2025-01-01".to_string(),
            description: "A test".to_string(),
            tags: vec!["test".to_string()],
            fee_rate_bps: 100,
            token_ids: ["t1".to_string(), "t2".to_string()],
        };

        let json_str = serde_json::to_string(&m).unwrap();
        let deserialized: GammaMarket = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.market_id, m.market_id);
        assert_eq!(deserialized.question, m.question);
        assert!((deserialized.yes_price - m.yes_price).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_empty_clob_token_ids_array() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "clobTokenIds": [],
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.token_ids[0], "");
        assert_eq!(m.token_ids[1], "");
    }

    #[test]
    fn test_parse_market_single_clob_token_id() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "clobTokenIds": ["only_yes"],
        });

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.token_ids[0], "only_yes");
        assert_eq!(m.token_ids[1], "");
    }

    #[test]
    fn test_parse_market_defaults() {
        let raw = json!({});

        let m = parse_market(&raw).unwrap();
        assert_eq!(m.market_id, "");
        assert_eq!(m.question, "");
        assert!((m.volume).abs() < 1e-9);
        assert!((m.liquidity).abs() < 1e-9);
        assert_eq!(m.category, "");
        assert_eq!(m.slug, "");
        assert_eq!(m.end_date, "");
    }
}
