//! Polymarket subgraph client for bulk resolution data via The Graph.
//!
//! Queries on-chain market resolution outcomes in bulk via GraphQL,
//! providing ground-truth labels for backtesting without individual API calls.

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// Default subgraph URL for the Polymarket CTF Exchange.
pub const DEFAULT_SUBGRAPH_URL: &str =
    "https://gateway.thegraph.com/api/subgraphs/id/81Dm16JjuFSrqz2bfvbMRR7x5NR168iek3sEFLEPCsem";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A resolved market condition from the subgraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedCondition {
    pub id: String,
    #[serde(rename = "questionId")]
    pub question_id: String,
    pub resolved: bool,
    #[serde(rename = "payoutNumerators")]
    pub payout_numerators: Vec<String>,
    #[serde(rename = "payoutDenominator")]
    pub payout_denominator: String,
}

/// A processed resolution row ready for tabular storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolutionRow {
    pub condition_id: String,
    pub resolved: bool,
    pub outcome: String,
    pub resolution_price: f64,
}

/// A user position from the subgraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserPosition {
    pub id: String,
    pub user: String,
    pub balance: String,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Client for querying Polymarket resolution data from The Graph.
pub struct SubgraphClient {
    url: String,
    http: Client,
}

impl SubgraphClient {
    /// Create a new subgraph client.
    pub fn new(url: &str, api_key: &str) -> Self {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/json"),
        );
        if !api_key.is_empty()
            && let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", api_key))
        {
            headers.insert(reqwest::header::AUTHORIZATION, val);
        }

        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .default_headers(headers)
            .build()
            .expect("failed to build reqwest client");

        Self {
            url: url.to_string(),
            http,
        }
    }

    /// Create a client using the default subgraph URL.
    pub fn default_url() -> Self {
        Self::new(DEFAULT_SUBGRAPH_URL, "")
    }

    // ------------------------------------------------------------------
    // Internal query helper
    // ------------------------------------------------------------------

    async fn query(
        &self,
        graphql_query: &str,
        variables: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let mut payload = serde_json::json!({ "query": graphql_query });
        if let Some(vars) = variables {
            payload
                .as_object_mut()
                .unwrap()
                .insert("variables".to_string(), vars);
        }

        let resp = self
            .http
            .post(&self.url)
            .json(&payload)
            .send()
            .await
            .context("subgraph query request failed")?;

        resp.error_for_status_ref()
            .context("subgraph returned error status")?;

        let result: serde_json::Value = resp
            .json()
            .await
            .context("failed to parse subgraph response")?;

        if let Some(errors) = result.get("errors")
            && let Some(arr) = errors.as_array()
        {
            let preview: Vec<_> = arr.iter().take(3).collect();
            warn!(?preview, "subgraph.query_errors");
        }

        Ok(result
            .get("data")
            .cloned()
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new())))
    }

    // ------------------------------------------------------------------
    // Public methods
    // ------------------------------------------------------------------

    /// Fetch resolved markets with their outcomes.
    pub async fn fetch_resolved_markets(
        &self,
        first: u32,
        skip: u32,
    ) -> Result<Vec<serde_json::Value>> {
        let graphql = r#"
        query ResolvedMarkets($first: Int!, $skip: Int!) {
            conditions(
                first: $first
                skip: $skip
                where: { resolved: true }
                orderBy: questionId
                orderDirection: desc
            ) {
                id
                questionId
                resolved
                payoutNumerators
                payoutDenominator
            }
        }
        "#;

        let variables = serde_json::json!({
            "first": first,
            "skip": skip,
        });

        let data = self.query(graphql, Some(variables)).await?;
        let conditions = data
            .get("conditions")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(conditions)
    }

    /// Fetch ALL resolved market outcomes via paginated queries.
    ///
    /// Returns a vector of [`ResolutionRow`] structs containing the
    /// condition ID, outcome, and resolution price.
    pub async fn fetch_all_resolutions(&self, max_markets: u32) -> Result<Vec<ResolutionRow>> {
        let mut all_results: Vec<serde_json::Value> = Vec::new();
        let mut skip: u32 = 0;
        let page_size: u32 = 1000;

        while skip < max_markets {
            let batch = self.fetch_resolved_markets(page_size, skip).await?;
            if batch.is_empty() {
                break;
            }

            let batch_len = batch.len() as u32;
            all_results.extend(batch);
            skip += page_size;

            if batch_len < page_size {
                break;
            }

            info!(fetched = all_results.len(), "subgraph.resolutions.progress");
        }

        if all_results.is_empty() {
            info!("subgraph.resolutions.empty");
            return Ok(Vec::new());
        }

        let mut rows = Vec::new();
        for r in &all_results {
            let payouts: Vec<String> = r
                .get("payoutNumerators")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let denom: i64 = r
                .get("payoutDenominator")
                .and_then(|v| {
                    v.as_str()
                        .and_then(|s| s.parse::<i64>().ok())
                        .or_else(|| v.as_i64())
                })
                .unwrap_or(1)
                .max(1);

            let (outcome, resolution_price) = if !payouts.is_empty() && denom > 0 {
                let yes_payout = payouts[0].parse::<f64>().unwrap_or(0.0) / denom as f64;
                let outcome = if yes_payout > 0.5 { "YES" } else { "NO" };
                (outcome.to_string(), yes_payout)
            } else {
                ("UNKNOWN".to_string(), -1.0)
            };

            let condition_id = r
                .get("questionId")
                .or_else(|| r.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let resolved = r.get("resolved").and_then(|v| v.as_bool()).unwrap_or(false);

            rows.push(ResolutionRow {
                condition_id,
                resolved,
                outcome,
                resolution_price,
            });
        }

        info!(total = rows.len(), "subgraph.resolutions.complete");
        Ok(rows)
    }

    /// Fetch open positions for a specific market.
    pub async fn fetch_market_positions(
        &self,
        condition_id: &str,
        first: u32,
    ) -> Result<Vec<serde_json::Value>> {
        let graphql = r#"
        query MarketPositions($conditionId: String!, $first: Int!) {
            userPositions(
                first: $first
                where: { condition: $conditionId }
                orderBy: balance
                orderDirection: desc
            ) {
                id
                user
                balance
                condition {
                    id
                }
            }
        }
        "#;

        let variables = serde_json::json!({
            "conditionId": condition_id,
            "first": first,
        });

        let data = self.query(graphql, Some(variables)).await?;
        let positions = data
            .get("userPositions")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(positions)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_subgraph_client_creation() {
        let client = SubgraphClient::new("https://example.com/subgraph", "test_key");
        assert_eq!(client.url, "https://example.com/subgraph");
    }

    #[test]
    fn test_subgraph_client_default_url() {
        let client = SubgraphClient::default_url();
        assert_eq!(client.url, DEFAULT_SUBGRAPH_URL);
    }

    #[test]
    fn test_resolution_row_yes_outcome() {
        let row = ResolutionRow {
            condition_id: "0xabc".to_string(),
            resolved: true,
            outcome: "YES".to_string(),
            resolution_price: 1.0,
        };
        assert_eq!(row.outcome, "YES");
        assert!((row.resolution_price - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_resolution_row_no_outcome() {
        let row = ResolutionRow {
            condition_id: "0xdef".to_string(),
            resolved: true,
            outcome: "NO".to_string(),
            resolution_price: 0.0,
        };
        assert_eq!(row.outcome, "NO");
        assert!((row.resolution_price).abs() < 1e-9);
    }

    #[test]
    fn test_resolution_row_serialization() {
        let row = ResolutionRow {
            condition_id: "0x1".to_string(),
            resolved: true,
            outcome: "YES".to_string(),
            resolution_price: 0.75,
        };
        let json_str = serde_json::to_string(&row).unwrap();
        let deserialized: ResolutionRow = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.condition_id, "0x1");
        assert_eq!(deserialized.outcome, "YES");
        assert!((deserialized.resolution_price - 0.75).abs() < 1e-9);
    }

    #[test]
    fn test_resolved_condition_deserialization() {
        let json = serde_json::json!({
            "id": "0x123",
            "questionId": "0xabc",
            "resolved": true,
            "payoutNumerators": ["1", "0"],
            "payoutDenominator": "1"
        });
        let cond: ResolvedCondition = serde_json::from_value(json).unwrap();
        assert_eq!(cond.id, "0x123");
        assert_eq!(cond.question_id, "0xabc");
        assert!(cond.resolved);
        assert_eq!(cond.payout_numerators, vec!["1", "0"]);
        assert_eq!(cond.payout_denominator, "1");
    }

    #[test]
    fn test_resolution_logic_yes_wins() {
        // Simulate: payoutNumerators = ["1", "0"], payoutDenominator = "1"
        let yes_payout: f64 = 1.0 / 1.0;
        let outcome = if yes_payout > 0.5 { "YES" } else { "NO" };
        assert_eq!(outcome, "YES");
    }

    #[test]
    fn test_resolution_logic_no_wins() {
        // payoutNumerators = ["0", "1"], payoutDenominator = "1"
        let yes_payout: f64 = 0.0 / 1.0;
        let outcome = if yes_payout > 0.5 { "YES" } else { "NO" };
        assert_eq!(outcome, "NO");
    }

    #[test]
    fn test_resolution_logic_partial_payout() {
        // payoutNumerators = ["3", "1"], payoutDenominator = "4"
        let yes_payout: f64 = 3.0 / 4.0;
        let outcome = if yes_payout > 0.5 { "YES" } else { "NO" };
        assert_eq!(outcome, "YES");
        assert!((yes_payout - 0.75).abs() < 1e-9);
    }

    #[test]
    fn test_resolution_logic_edge_half() {
        // payoutNumerators = ["1", "1"], payoutDenominator = "2"
        let yes_payout: f64 = 1.0 / 2.0;
        // Exactly 0.5 => not > 0.5 => "NO"
        let outcome = if yes_payout > 0.5 { "YES" } else { "NO" };
        assert_eq!(outcome, "NO");
    }

    #[test]
    fn test_resolution_logic_empty_payouts() {
        let payouts: Vec<String> = vec![];
        let denom: i64 = 1;
        let (outcome, price) = if !payouts.is_empty() && denom > 0 {
            let yes_payout = payouts[0].parse::<f64>().unwrap_or(0.0) / denom as f64;
            let o = if yes_payout > 0.5 { "YES" } else { "NO" };
            (o.to_string(), yes_payout)
        } else {
            ("UNKNOWN".to_string(), -1.0)
        };
        assert_eq!(outcome, "UNKNOWN");
        assert!((price - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn test_user_position_serialization() {
        let pos = UserPosition {
            id: "pos_1".to_string(),
            user: "0xuser".to_string(),
            balance: "1000000".to_string(),
        };
        let json_str = serde_json::to_string(&pos).unwrap();
        let deserialized: UserPosition = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.user, "0xuser");
        assert_eq!(deserialized.balance, "1000000");
    }
}
