//! Polymarket CLOB API wrapper with authentication and token ID resolution.
//!
//! Supports three authentication levels:
//! - **L0**: No credentials, read-only public endpoints.
//! - **L1**: Private key only, can sign orders.
//! - **L2**: Private key + API credentials, full access.

use std::collections::HashMap;

use anyhow::{Context, Result};
use reqwest::Client;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Authentication level for the Polymarket CLOB API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthLevel {
    /// No credentials, read-only.
    L0,
    /// Private key only, can sign.
    L1,
    /// Full API credentials.
    L2,
}

/// A market as returned by the Polymarket CLOB API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClobMarket {
    pub market_id: String,
    pub question: String,
    pub yes_price: f64,
    pub no_price: f64,
    pub volume: f64,
    pub liquidity: f64,
    pub platform: String,
    pub token_ids: [String; 2],
    pub fee_rate_bps: i64,
    pub description: String,
    pub end_date: String,
}

/// A single level in the order book.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClobOrderbookLevel {
    pub price: Decimal,
    pub size: Decimal,
}

/// Order book snapshot from the CLOB API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClobOrderbook {
    pub market_id: String,
    pub bids: Vec<ClobOrderbookLevel>,
    pub asks: Vec<ClobOrderbookLevel>,
}

/// A trade from the CLOB API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClobTrade {
    pub market_id: String,
    pub side: String,
    pub price: Decimal,
    pub size: Decimal,
}

/// A historical price point from the CLOB prices-history endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceHistoryPoint {
    pub timestamp: i64,
    pub price: f64,
}

/// A trade from the Polymarket Data API (richer than CLOB trades).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataTrade {
    pub condition_id: String,
    pub side: String,
    pub price: f64,
    pub size: f64,
    pub timestamp: String,
    pub title: String,
    pub outcome: String,
}

/// A market holder from the Data API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketHolder {
    pub address: String,
    pub name: String,
    pub amount: f64,
    pub outcome_index: u8,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Wrapper around the Polymarket CLOB REST API.
///
/// The Rust port does not wrap the Python `py-clob-client` SDK; instead it
/// makes direct HTTP calls.  Authentication (L1/L2 signing) would need
/// additional integration with the `polybot-execution` crate for EIP-712
/// signing.
pub struct PolymarketClient {
    host: String,
    auth_level: AuthLevel,
    http: Client,
    /// Token ID cache: condition_id -> { "yes": token_id, "no": token_id }
    token_cache: HashMap<String, HashMap<String, String>>,
}

impl PolymarketClient {
    /// Create a new client at L0 (public, no auth).
    pub fn new(host: &str) -> Self {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("failed to build reqwest client");

        Self {
            host: host.to_string(),
            auth_level: AuthLevel::L0,
            http,
            token_cache: HashMap::new(),
        }
    }

    /// Create a client using the default CLOB host.
    pub fn default_host() -> Self {
        Self::new("https://clob.polymarket.com")
    }

    /// Return the current authentication level.
    pub fn auth_level(&self) -> AuthLevel {
        self.auth_level
    }

    // ------------------------------------------------------------------
    // Token ID resolution
    // ------------------------------------------------------------------

    /// Resolve a condition_id to YES and NO token IDs.
    ///
    /// Results are cached. Returns a map with keys `"yes"` and `"no"`.
    pub async fn resolve_token_ids(
        &mut self,
        condition_id: &str,
    ) -> Result<HashMap<String, String>> {
        if let Some(cached) = self.token_cache.get(condition_id) {
            return Ok(cached.clone());
        }

        let resp = self
            .http
            .get(format!("{}/markets/{}", self.host, condition_id))
            .send()
            .await
            .context("polymarket resolve_token_ids request failed")?;

        resp.error_for_status_ref()
            .context("polymarket resolve_token_ids returned error status")?;

        let raw: serde_json::Value = resp.json().await?;
        let tokens = extract_token_ids(&raw);

        if !tokens["yes"].is_empty() || !tokens["no"].is_empty() {
            info!(
                condition_id,
                yes_token = %truncate_id(&tokens["yes"]),
                no_token = %truncate_id(&tokens["no"]),
                "polymarket_api.tokens_resolved"
            );
            self.token_cache
                .insert(condition_id.to_string(), tokens.clone());
        } else {
            warn!(condition_id, "polymarket_api.tokens_not_found");
        }

        Ok(tokens)
    }

    // ------------------------------------------------------------------
    // Markets
    // ------------------------------------------------------------------

    /// Fetch available markets from the CLOB API.
    pub async fn get_markets(&self, next_cursor: &str) -> Result<Vec<ClobMarket>> {
        let mut url = format!("{}/markets", self.host);
        if !next_cursor.is_empty() {
            url = format!("{}?next_cursor={}", url, next_cursor);
        }

        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .context("polymarket get_markets request failed")?;

        resp.error_for_status_ref()
            .context("polymarket get_markets returned error status")?;

        let body: serde_json::Value = resp.json().await?;

        // The API returns {"data": [...], "next_cursor": "..."} or a plain list
        let raw_list = if let Some(data) = body.get("data").and_then(|v| v.as_array()) {
            data.clone()
        } else if let Some(arr) = body.as_array() {
            arr.clone()
        } else {
            Vec::new()
        };

        let mut markets = Vec::new();
        for raw in &raw_list {
            if let Some(m) = parse_clob_market(raw) {
                markets.push(m);
            }
        }

        info!(count = markets.len(), "polymarket.get_markets");
        Ok(markets)
    }

    /// Fetch a single market by its condition ID.
    pub async fn get_market(&self, condition_id: &str) -> Result<Option<ClobMarket>> {
        let resp = self
            .http
            .get(format!("{}/markets/{}", self.host, condition_id))
            .send()
            .await
            .context("polymarket get_market request failed")?;

        resp.error_for_status_ref()
            .context("polymarket get_market returned error status")?;

        let raw: serde_json::Value = resp.json().await?;
        Ok(parse_clob_market(&raw))
    }

    // ------------------------------------------------------------------
    // Orderbook
    // ------------------------------------------------------------------

    /// Fetch the current order book for a token.
    pub async fn get_orderbook(&self, token_id: &str) -> Result<ClobOrderbook> {
        let resp = self
            .http
            .get(format!("{}/book", self.host))
            .query(&[("token_id", token_id)])
            .send()
            .await
            .context("polymarket get_orderbook request failed")?;

        resp.error_for_status_ref()
            .context("polymarket get_orderbook returned error status")?;

        let raw: serde_json::Value = resp.json().await?;

        let bids = parse_levels(raw.get("bids"));
        let asks = parse_levels(raw.get("asks"));

        Ok(ClobOrderbook {
            market_id: token_id.to_string(),
            bids,
            asks,
        })
    }

    // ------------------------------------------------------------------
    // Trades
    // ------------------------------------------------------------------

    /// Fetch recent trades for a token.
    pub async fn get_trades(&self, token_id: &str, limit: u32) -> Result<Vec<ClobTrade>> {
        let resp = self
            .http
            .get(format!("{}/trades", self.host))
            .query(&[
                ("token_id", token_id.to_string()),
                ("limit", limit.to_string()),
            ])
            .send()
            .await
            .context("polymarket get_trades request failed")?;

        resp.error_for_status_ref()
            .context("polymarket get_trades returned error status")?;

        let raw: serde_json::Value = resp.json().await?;
        let arr = raw.as_array().cloned().unwrap_or_default();

        let mut trades = Vec::new();
        for t in &arr {
            let side = t
                .get("side")
                .and_then(|v| v.as_str())
                .unwrap_or("buy")
                .to_string();
            let price = t
                .get("price")
                .and_then(|v| v.as_str().or_else(|| v.as_f64().map(|_| "0")))
                .and_then(|s| s.parse::<Decimal>().ok())
                .unwrap_or_default();
            let size = t
                .get("size")
                .and_then(|v| v.as_str().or_else(|| v.as_f64().map(|_| "0")))
                .and_then(|s| s.parse::<Decimal>().ok())
                .unwrap_or_default();

            trades.push(ClobTrade {
                market_id: token_id.to_string(),
                side,
                price,
                size,
            });
        }

        Ok(trades)
    }

    /// Fetch the current price for a token.
    pub async fn get_price(&self, token_id: &str) -> Result<Decimal> {
        let book = self.get_orderbook(token_id).await?;
        let best_bid = book.bids.first().map(|l| l.price).unwrap_or_default();
        let best_ask = book.asks.first().map(|l| l.price).unwrap_or_default();
        let two = Decimal::new(2, 0);
        if best_bid.is_zero() && best_ask.is_zero() {
            return Ok(Decimal::ZERO);
        }
        if best_bid.is_zero() {
            return Ok(best_ask);
        }
        if best_ask.is_zero() {
            return Ok(best_bid);
        }
        Ok((best_bid + best_ask) / two)
    }

    // ------------------------------------------------------------------
    // Bulk pricing (single HTTP call for multiple tokens)
    // ------------------------------------------------------------------

    /// Fetch prices for multiple tokens in a single call.
    /// Uses the CLOB `/prices` endpoint.
    pub async fn get_bulk_prices(&self, token_ids: &[String]) -> Result<HashMap<String, f64>> {
        if token_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let params: Vec<serde_json::Value> = token_ids
            .iter()
            .map(|tid| serde_json::json!({"token_id": tid, "side": "buy"}))
            .collect();

        let resp = self
            .http
            .post(format!("{}/prices", self.host))
            .json(&params)
            .send()
            .await
            .context("polymarket get_bulk_prices failed")?;

        resp.error_for_status_ref()
            .context("polymarket get_bulk_prices error status")?;

        let raw: serde_json::Value = resp.json().await?;
        let mut prices = HashMap::new();

        if let Some(obj) = raw.as_object() {
            for (tid, val) in obj {
                if let Some(p) = val.as_str().and_then(|s| s.parse::<f64>().ok()) {
                    prices.insert(tid.clone(), p);
                } else if let Some(p) = val.as_f64() {
                    prices.insert(tid.clone(), p);
                }
            }
        }

        Ok(prices)
    }

    // ------------------------------------------------------------------
    // Midpoint & Spread
    // ------------------------------------------------------------------

    /// Get the midpoint price for a token.
    pub async fn get_midpoint(&self, token_id: &str) -> Result<f64> {
        let resp = self
            .http
            .get(format!("{}/midpoint", self.host))
            .query(&[("token_id", token_id)])
            .send()
            .await
            .context("polymarket get_midpoint failed")?;

        resp.error_for_status_ref()?;
        let raw: serde_json::Value = resp.json().await?;
        let mid = raw
            .get("mid")
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| s.parse::<f64>().ok())
                    .or(v.as_f64())
            })
            .unwrap_or(0.5);
        Ok(mid)
    }

    /// Get the bid-ask spread for a token.
    pub async fn get_spread(&self, token_id: &str) -> Result<f64> {
        let resp = self
            .http
            .get(format!("{}/spread", self.host))
            .query(&[("token_id", token_id)])
            .send()
            .await
            .context("polymarket get_spread failed")?;

        resp.error_for_status_ref()?;
        let raw: serde_json::Value = resp.json().await?;
        let spread = raw
            .get("spread")
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| s.parse::<f64>().ok())
                    .or(v.as_f64())
            })
            .unwrap_or(0.0);
        Ok(spread)
    }

    // ------------------------------------------------------------------
    // Price History
    // ------------------------------------------------------------------

    /// Fetch historical prices for a token.
    pub async fn get_price_history(
        &self,
        token_id: &str,
        interval: &str,
        fidelity: u32,
    ) -> Result<Vec<PriceHistoryPoint>> {
        let resp = self
            .http
            .get(format!("{}/prices-history", self.host))
            .query(&[
                ("market", token_id),
                ("interval", interval),
                ("fidelity", &fidelity.to_string()),
            ])
            .send()
            .await
            .context("polymarket get_price_history failed")?;

        resp.error_for_status_ref()?;
        let raw: serde_json::Value = resp.json().await?;
        let history = raw
            .get("history")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let points: Vec<PriceHistoryPoint> = history
            .iter()
            .filter_map(|item| {
                let t = item.get("t")?.as_i64()?;
                let p = item
                    .get("p")
                    .and_then(|v| v.as_f64().or(v.as_str().and_then(|s| s.parse().ok())))?;
                Some(PriceHistoryPoint {
                    timestamp: t,
                    price: p,
                })
            })
            .collect();

        Ok(points)
    }

    // ------------------------------------------------------------------
    // Data API (positions, trades, open interest)
    // ------------------------------------------------------------------

    /// Fetch recent trades from the Data API (all markets).
    pub async fn get_data_trades(
        &self,
        limit: u32,
        market: Option<&str>,
    ) -> Result<Vec<DataTrade>> {
        let data_host = "https://data-api.polymarket.com";
        let mut url = format!("{}/trades?limit={}", data_host, limit);
        if let Some(m) = market {
            url.push_str(&format!("&market={}", m));
        }

        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .context("data api get_trades failed")?;

        resp.error_for_status_ref()?;
        let raw: Vec<serde_json::Value> = resp.json().await.unwrap_or_default();

        let trades: Vec<DataTrade> = raw
            .iter()
            .filter_map(|t| {
                Some(DataTrade {
                    condition_id: t.get("conditionId")?.as_str()?.to_string(),
                    side: t.get("side")?.as_str()?.to_string(),
                    price: t
                        .get("price")
                        .and_then(|v| v.as_f64().or(v.as_str().and_then(|s| s.parse().ok())))
                        .unwrap_or(0.0),
                    size: t
                        .get("size")
                        .and_then(|v| v.as_f64().or(v.as_str().and_then(|s| s.parse().ok())))
                        .unwrap_or(0.0),
                    timestamp: t.get("timestamp")?.as_str()?.to_string(),
                    title: t
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    outcome: t
                        .get("outcome")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                })
            })
            .collect();

        info!(count = trades.len(), "data_api.trades");
        Ok(trades)
    }

    /// Fetch top holders for a market from the Data API.
    pub async fn get_holders(&self, condition_id: &str, limit: u32) -> Result<Vec<MarketHolder>> {
        let data_host = "https://data-api.polymarket.com";
        let resp = self
            .http
            .get(format!(
                "{}/holders?market={}&limit={}",
                data_host, condition_id, limit
            ))
            .send()
            .await
            .context("data api get_holders failed")?;

        resp.error_for_status_ref()?;
        let raw: serde_json::Value = resp.json().await?;

        let mut holders = Vec::new();
        // Response has nested token -> holders structure
        if let Some(arr) = raw.as_array() {
            for token_group in arr {
                if let Some(h_arr) = token_group.get("holders").and_then(|v| v.as_array()) {
                    for h in h_arr {
                        holders.push(MarketHolder {
                            address: h
                                .get("proxyWallet")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            name: h
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            amount: h
                                .get("amount")
                                .and_then(|v| {
                                    v.as_f64().or(v.as_str().and_then(|s| s.parse().ok()))
                                })
                                .unwrap_or(0.0),
                            outcome_index: h
                                .get("outcomeIndex")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0) as u8,
                        });
                    }
                }
            }
        }

        info!(count = holders.len(), "data_api.holders");
        Ok(holders)
    }
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

/// Extract token IDs from a CLOB get_market response.
fn extract_token_ids(raw: &serde_json::Value) -> HashMap<String, String> {
    let mut result = HashMap::new();
    result.insert("yes".to_string(), String::new());
    result.insert("no".to_string(), String::new());

    let obj = match raw.as_object() {
        Some(o) => o,
        None => return result,
    };

    // Try "tokens" array first
    if let Some(tokens) = obj.get("tokens").and_then(|v| v.as_array()) {
        for tok in tokens {
            let outcome = tok
                .get("outcome")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_uppercase();
            let token_id = tok
                .get("token_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            match outcome.as_str() {
                "YES" => {
                    result.insert("yes".to_string(), token_id);
                }
                "NO" => {
                    result.insert("no".to_string(), token_id);
                }
                _ => {}
            }
        }
    }

    // Fallback: clobTokenIds
    if result["yes"].is_empty()
        && result["no"].is_empty()
        && let Some(clob_ids) = obj.get("clobTokenIds").and_then(|v| v.as_array())
    {
        if let Some(first) = clob_ids.first().and_then(|v| v.as_str()) {
            result.insert("yes".to_string(), first.to_string());
        }
        if let Some(second) = clob_ids.get(1).and_then(|v| v.as_str()) {
            result.insert("no".to_string(), second.to_string());
        }
    }

    result
}

/// Parse orderbook levels from a JSON array of `{price, size}` objects.
fn parse_levels(val: Option<&serde_json::Value>) -> Vec<ClobOrderbookLevel> {
    let arr = match val.and_then(|v| v.as_array()) {
        Some(a) => a,
        None => return Vec::new(),
    };

    arr.iter()
        .filter_map(|item| {
            let price_str = item.get("price")?.as_str()?;
            let size_str = item.get("size")?.as_str()?;
            Some(ClobOrderbookLevel {
                price: price_str.parse().ok()?,
                size: size_str.parse().ok()?,
            })
        })
        .collect()
}

/// Parse a raw JSON object into a [`ClobMarket`].
fn parse_clob_market(raw: &serde_json::Value) -> Option<ClobMarket> {
    let obj = raw.as_object()?;

    // Parse prices
    let (yes_price, no_price) = parse_prices(obj);

    // Parse token IDs
    let token_ids = parse_token_ids(obj);

    let market_id = obj
        .get("condition_id")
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

    let fee_rate_bps = obj.get("feeRateBps").and_then(|v| v.as_i64()).unwrap_or(0);

    let description = obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let end_date = obj
        .get("end_date_iso")
        .or_else(|| obj.get("endDate"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Some(ClobMarket {
        market_id,
        question,
        yes_price,
        no_price,
        volume,
        liquidity,
        platform: "polymarket".to_string(),
        token_ids,
        fee_rate_bps,
        description,
        end_date,
    })
}

/// Parse prices from various formats (tokens array, outcomePrices, yes_price).
fn parse_prices(obj: &serde_json::Map<String, serde_json::Value>) -> (f64, f64) {
    // Try "tokens" array
    if let Some(tokens) = obj.get("tokens").and_then(|v| v.as_array()) {
        let mut yes = 0.5_f64;
        let mut no = 0.5_f64;
        let mut found = false;
        for tok in tokens {
            let outcome = tok
                .get("outcome")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_uppercase();
            let price = tok
                .get("price")
                .and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                })
                .unwrap_or(0.5);
            match outcome.as_str() {
                "YES" => {
                    yes = price;
                    found = true;
                }
                "NO" => {
                    no = price;
                    found = true;
                }
                _ => {}
            }
        }
        if found {
            return (yes, no);
        }
    }

    // Try outcomePrices
    if let Some(op) = obj.get("outcomePrices") {
        let prices_str = if let Some(s) = op.as_str() {
            s.to_string()
        } else {
            String::new()
        };

        if !prices_str.is_empty()
            && let Ok(prices) = serde_json::from_str::<Vec<serde_json::Value>>(&prices_str)
            && !prices.is_empty()
        {
            let yes = prices[0]
                .as_f64()
                .or_else(|| prices[0].as_str().and_then(|s| s.parse().ok()))
                .unwrap_or(0.5);
            let no = prices
                .get(1)
                .and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                })
                .unwrap_or(1.0 - yes);
            return (yes, no);
        }
    }

    // Try yes_price
    if let Some(yp) = obj.get("yes_price").and_then(|v| v.as_f64()) {
        let np = obj
            .get("no_price")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0 - yp);
        return (yp, np);
    }

    (0.5, 0.5)
}

/// Parse token IDs from tokens array or clobTokenIds.
fn parse_token_ids(obj: &serde_json::Map<String, serde_json::Value>) -> [String; 2] {
    let mut token_ids = [String::new(), String::new()];

    if let Some(tokens) = obj.get("tokens").and_then(|v| v.as_array()) {
        for tok in tokens {
            let outcome = tok
                .get("outcome")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_uppercase();
            let tid = tok
                .get("token_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            match outcome.as_str() {
                "YES" => token_ids[0] = tid,
                "NO" => token_ids[1] = tid,
                _ => {}
            }
        }
    } else if let Some(clob_ids) = obj.get("clobTokenIds").and_then(|v| v.as_array()) {
        if let Some(first) = clob_ids.first().and_then(|v| v.as_str()) {
            token_ids[0] = first.to_string();
        }
        if let Some(second) = clob_ids.get(1).and_then(|v| v.as_str()) {
            token_ids[1] = second.to_string();
        }
    }

    token_ids
}

/// Truncate an ID for logging (first 12 chars + "...").
fn truncate_id(id: &str) -> String {
    if id.len() > 12 {
        format!("{}...", &id[..12])
    } else {
        id.to_string()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use serde_json::json;

    #[test]
    fn test_client_creation() {
        let client = PolymarketClient::new("https://example.com");
        assert_eq!(client.host, "https://example.com");
        assert_eq!(client.auth_level(), AuthLevel::L0);
    }

    #[test]
    fn test_client_default_host() {
        let client = PolymarketClient::default_host();
        assert_eq!(client.host, "https://clob.polymarket.com");
    }

    #[test]
    fn test_extract_token_ids_from_tokens_array() {
        let raw = json!({
            "tokens": [
                {"outcome": "Yes", "token_id": "yes_123"},
                {"outcome": "No", "token_id": "no_456"},
            ]
        });
        let ids = extract_token_ids(&raw);
        assert_eq!(ids["yes"], "yes_123");
        assert_eq!(ids["no"], "no_456");
    }

    #[test]
    fn test_extract_token_ids_from_clob_ids_fallback() {
        let raw = json!({
            "clobTokenIds": ["clob_yes", "clob_no"]
        });
        let ids = extract_token_ids(&raw);
        assert_eq!(ids["yes"], "clob_yes");
        assert_eq!(ids["no"], "clob_no");
    }

    #[test]
    fn test_extract_token_ids_empty() {
        let raw = json!({});
        let ids = extract_token_ids(&raw);
        assert_eq!(ids["yes"], "");
        assert_eq!(ids["no"], "");
    }

    #[test]
    fn test_extract_token_ids_null() {
        let raw = json!(null);
        let ids = extract_token_ids(&raw);
        assert_eq!(ids["yes"], "");
        assert_eq!(ids["no"], "");
    }

    #[test]
    fn test_parse_clob_market_tokens_format() {
        let raw = json!({
            "condition_id": "cond_1",
            "question": "Will it rain?",
            "volume": 5000.0,
            "liquidity": 2000.0,
            "tokens": [
                {"outcome": "Yes", "token_id": "t_yes", "price": 0.6},
                {"outcome": "No", "token_id": "t_no", "price": 0.4},
            ],
            "feeRateBps": 100,
        });

        let m = parse_clob_market(&raw).unwrap();
        assert_eq!(m.market_id, "cond_1");
        assert_eq!(m.question, "Will it rain?");
        assert!((m.yes_price - 0.6).abs() < 1e-9);
        assert!((m.no_price - 0.4).abs() < 1e-9);
        assert_eq!(m.token_ids[0], "t_yes");
        assert_eq!(m.token_ids[1], "t_no");
        assert_eq!(m.fee_rate_bps, 100);
    }

    #[test]
    fn test_parse_clob_market_outcome_prices() {
        let raw = json!({
            "id": "id_2",
            "question": "Test?",
            "outcomePrices": "[\"0.7\", \"0.3\"]",
        });

        let m = parse_clob_market(&raw).unwrap();
        assert_eq!(m.market_id, "id_2");
        assert!((m.yes_price - 0.7).abs() < 1e-9);
        assert!((m.no_price - 0.3).abs() < 1e-9);
    }

    #[test]
    fn test_parse_clob_market_yes_price_field() {
        let raw = json!({
            "id": "id_3",
            "question": "Test?",
            "yes_price": 0.8,
            "no_price": 0.2,
        });

        let m = parse_clob_market(&raw).unwrap();
        assert!((m.yes_price - 0.8).abs() < 1e-9);
        assert!((m.no_price - 0.2).abs() < 1e-9);
    }

    #[test]
    fn test_parse_clob_market_defaults() {
        let raw = json!({
            "id": "id_4",
            "question": "Test?",
        });

        let m = parse_clob_market(&raw).unwrap();
        assert!((m.yes_price - 0.5).abs() < 1e-9);
        assert!((m.no_price - 0.5).abs() < 1e-9);
        assert_eq!(m.volume, 0.0);
    }

    #[test]
    fn test_parse_clob_market_not_object() {
        let raw = json!("string");
        assert!(parse_clob_market(&raw).is_none());
    }

    #[test]
    fn test_parse_levels_valid() {
        let raw = json!([
            {"price": "0.55", "size": "200"},
            {"price": "0.50", "size": "300"},
        ]);
        let levels = parse_levels(Some(&raw));
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].price, dec!(0.55));
        assert_eq!(levels[0].size, dec!(200));
        assert_eq!(levels[1].price, dec!(0.50));
    }

    #[test]
    fn test_parse_levels_empty() {
        let raw = json!([]);
        let levels = parse_levels(Some(&raw));
        assert!(levels.is_empty());
    }

    #[test]
    fn test_parse_levels_none() {
        let levels = parse_levels(None);
        assert!(levels.is_empty());
    }

    #[test]
    fn test_parse_levels_invalid_entries() {
        let raw = json!([
            {"price": "not_a_number", "size": "200"},
            {"price": "0.50", "size": "300"},
        ]);
        let levels = parse_levels(Some(&raw));
        assert_eq!(levels.len(), 1);
        assert_eq!(levels[0].price, dec!(0.50));
    }

    #[test]
    fn test_truncate_id_short() {
        assert_eq!(truncate_id("short"), "short");
    }

    #[test]
    fn test_truncate_id_long() {
        assert_eq!(truncate_id("1234567890abcdef"), "1234567890ab...");
    }

    #[test]
    fn test_truncate_id_empty() {
        assert_eq!(truncate_id(""), "");
    }

    #[test]
    fn test_auth_level_serialization() {
        let json_str = serde_json::to_string(&AuthLevel::L2).unwrap();
        let deserialized: AuthLevel = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized, AuthLevel::L2);
    }

    #[test]
    fn test_clob_market_serialization() {
        let m = ClobMarket {
            market_id: "0x1".to_string(),
            question: "Test?".to_string(),
            yes_price: 0.6,
            no_price: 0.4,
            volume: 1000.0,
            liquidity: 500.0,
            platform: "polymarket".to_string(),
            token_ids: ["t1".to_string(), "t2".to_string()],
            fee_rate_bps: 100,
            description: "A market".to_string(),
            end_date: "2025-01-01".to_string(),
        };
        let json_str = serde_json::to_string(&m).unwrap();
        let deserialized: ClobMarket = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.market_id, "0x1");
    }

    #[test]
    fn test_clob_trade_struct() {
        let trade = ClobTrade {
            market_id: "0x1".to_string(),
            side: "buy".to_string(),
            price: dec!(0.65),
            size: dec!(100),
        };
        assert_eq!(trade.side, "buy");
        assert_eq!(trade.price, dec!(0.65));
    }

    #[test]
    fn test_parse_clob_market_end_date_iso() {
        let raw = json!({
            "id": "id_5",
            "question": "?",
            "end_date_iso": "2025-06-30T00:00:00Z",
        });
        let m = parse_clob_market(&raw).unwrap();
        assert_eq!(m.end_date, "2025-06-30T00:00:00Z");
    }

    #[test]
    fn test_parse_clob_market_end_date_fallback() {
        let raw = json!({
            "id": "id_6",
            "question": "?",
            "endDate": "2025-12-31",
        });
        let m = parse_clob_market(&raw).unwrap();
        assert_eq!(m.end_date, "2025-12-31");
    }
}
