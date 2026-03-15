//! Extended ClickHouse client for trade storage and strategy metrics.
//!
//! Builds on the basic `storage.rs` ClickHouseStore to add:
//! - Schema bootstrapping (CREATE TABLE)
//! - Batch trade insertion
//! - Filtered trade queries
//! - Strategy metric insertion and retrieval

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use clickhouse::Client;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, instrument};

// ---------------------------------------------------------------------------
// Row types
// ---------------------------------------------------------------------------

/// ClickHouse row for the `trades_ext` table (extended trades with strategy).
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChExtTradeRow {
    market_id: String,
    side: String,
    price: f64,
    quantity: f64,
    fee: f64,
    strategy: String,
    timestamp: i64, // epoch millis
}

/// ClickHouse row for the `strategy_metrics` table.
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChMetricRow {
    strategy: String,
    metric_name: String,
    value: f64,
    timestamp: i64, // epoch millis
}

/// Query result row for latest strategy metrics.
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChMetricQueryRow {
    metric_name: String,
    latest_value: f64,
}

/// Query result row for reading trades back.
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChExtTradeQueryRow {
    market_id: String,
    side: String,
    price: f64,
    quantity: f64,
    fee: f64,
    strategy: String,
    timestamp: i64,
}

// ---------------------------------------------------------------------------
// Trade struct (local, to avoid circular dep)
// ---------------------------------------------------------------------------

/// A trade record for the extended ClickHouse client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtTrade {
    pub market_id: String,
    pub side: String,
    pub price: Decimal,
    pub quantity: Decimal,
    pub fee: Decimal,
    pub strategy: String,
    pub timestamp: DateTime<Utc>,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Extended ClickHouse client with schema management, batch inserts,
/// filtered queries, and strategy metric tracking.
pub struct ClickHouseExtClient {
    client: Client,
}

impl ClickHouseExtClient {
    /// Create a new extended client pointing at the given ClickHouse URL.
    pub fn new(url: &str) -> Self {
        info!(url = %url, "initializing ClickHouseExtClient");
        let client = Client::default().with_url(url);
        Self { client }
    }

    /// Create a client with a specific database.
    pub fn with_database(url: &str, database: &str) -> Self {
        info!(url = %url, database, "initializing ClickHouseExtClient");
        let client = Client::default().with_url(url).with_database(database);
        Self { client }
    }

    // ------------------------------------------------------------------
    // Schema bootstrap
    // ------------------------------------------------------------------

    /// Create the trades and metrics tables if they don't exist.
    #[instrument(skip(self))]
    pub async fn create_tables(&self) -> Result<()> {
        self.client
            .query(
                "CREATE TABLE IF NOT EXISTS trades_ext (
                    market_id    String,
                    side         String,
                    price        Float64,
                    quantity     Float64,
                    fee          Float64,
                    strategy     String,
                    timestamp    Int64
                ) ENGINE = MergeTree()
                ORDER BY (market_id, timestamp)",
            )
            .execute()
            .await
            .context("failed to create trades_ext table")?;

        self.client
            .query(
                "CREATE TABLE IF NOT EXISTS strategy_metrics (
                    strategy     String,
                    metric_name  String,
                    value        Float64,
                    timestamp    Int64
                ) ENGINE = MergeTree()
                ORDER BY (strategy, timestamp)",
            )
            .execute()
            .await
            .context("failed to create strategy_metrics table")?;

        info!("clickhouse.tables_created");
        Ok(())
    }

    // ------------------------------------------------------------------
    // Trades
    // ------------------------------------------------------------------

    /// Batch-insert trades. Returns the number inserted.
    #[instrument(skip(self, trades), fields(count = trades.len()))]
    pub async fn insert_trades(&self, trades: &[ExtTrade]) -> Result<usize> {
        if trades.is_empty() {
            return Ok(0);
        }

        let mut insert = self
            .client
            .insert::<ChExtTradeRow>("trades_ext")
            .await
            .context("failed to start ClickHouse insert for trades_ext")?;

        for t in trades {
            let row = ChExtTradeRow {
                market_id: t.market_id.clone(),
                side: t.side.clone(),
                price: decimal_to_f64(t.price),
                quantity: decimal_to_f64(t.quantity),
                fee: decimal_to_f64(t.fee),
                strategy: t.strategy.clone(),
                timestamp: t.timestamp.timestamp_millis(),
            };
            insert
                .write(&row)
                .await
                .context("failed to write trade row")?;
        }

        insert.end().await.context("failed to end trade insert")?;

        info!(count = trades.len(), "clickhouse.insert_trades");
        Ok(trades.len())
    }

    /// Query trades with optional filters.
    #[instrument(skip(self))]
    pub async fn query_trades(
        &self,
        market_id: Option<&str>,
        strategy: Option<&str>,
        since: Option<DateTime<Utc>>,
        limit: u32,
    ) -> Result<Vec<ExtTrade>> {
        let mut conditions: Vec<String> = Vec::new();

        if let Some(mid) = market_id {
            conditions.push(format!("market_id = '{}'", escape_sql(mid)));
        }
        if let Some(strat) = strategy {
            conditions.push(format!("strategy = '{}'", escape_sql(strat)));
        }
        if let Some(since_dt) = since {
            conditions.push(format!("timestamp >= {}", since_dt.timestamp_millis()));
        }

        let where_clause = if conditions.is_empty() {
            "1".to_string()
        } else {
            conditions.join(" AND ")
        };

        let query_str = format!(
            "SELECT ?fields FROM trades_ext WHERE {} ORDER BY timestamp DESC LIMIT {}",
            where_clause, limit
        );

        let mut cursor = self
            .client
            .query(&query_str)
            .fetch::<ChExtTradeQueryRow>()
            .context("failed to execute trade query")?;

        let mut trades = Vec::new();
        while let Some(row) = cursor.next().await.context("failed to read trade row")? {
            trades.push(ExtTrade {
                market_id: row.market_id,
                side: row.side,
                price: f64_to_decimal(row.price),
                quantity: f64_to_decimal(row.quantity),
                fee: f64_to_decimal(row.fee),
                strategy: row.strategy,
                timestamp: DateTime::from_timestamp_millis(row.timestamp).unwrap_or_else(Utc::now),
            });
        }

        debug!(count = trades.len(), "clickhouse.query_trades");
        Ok(trades)
    }

    // ------------------------------------------------------------------
    // Metrics
    // ------------------------------------------------------------------

    /// Insert a batch of metric name/value pairs for a strategy.
    #[instrument(skip(self, metrics), fields(strategy, count = metrics.len()))]
    pub async fn insert_metrics(
        &self,
        strategy: &str,
        metrics: &std::collections::HashMap<String, f64>,
    ) -> Result<()> {
        if metrics.is_empty() {
            return Ok(());
        }

        let now = Utc::now().timestamp_millis();

        let mut insert = self
            .client
            .insert::<ChMetricRow>("strategy_metrics")
            .await
            .context("failed to start ClickHouse insert for strategy_metrics")?;

        for (name, &value) in metrics {
            let row = ChMetricRow {
                strategy: strategy.to_string(),
                metric_name: name.clone(),
                value,
                timestamp: now,
            };
            insert
                .write(&row)
                .await
                .context("failed to write metric row")?;
        }

        insert.end().await.context("failed to end metric insert")?;

        info!(strategy, count = metrics.len(), "clickhouse.insert_metrics");
        Ok(())
    }

    /// Return the latest value for each metric of a strategy.
    #[instrument(skip(self))]
    pub async fn get_strategy_performance(
        &self,
        strategy: &str,
        since: Option<DateTime<Utc>>,
    ) -> Result<std::collections::HashMap<String, f64>> {
        let since_clause = if let Some(dt) = since {
            format!("AND timestamp >= {}", dt.timestamp_millis())
        } else {
            String::new()
        };

        let query_str = format!(
            "SELECT ?fields FROM (\
                SELECT metric_name, argMax(value, timestamp) AS latest_value \
                FROM strategy_metrics \
                WHERE strategy = '{}' {} \
                GROUP BY metric_name\
            )",
            escape_sql(strategy),
            since_clause
        );

        let mut cursor = self
            .client
            .query(&query_str)
            .fetch::<ChMetricQueryRow>()
            .context("failed to execute metric query")?;

        let mut result = std::collections::HashMap::new();
        while let Some(row) = cursor.next().await.context("failed to read metric row")? {
            result.insert(row.metric_name, row.latest_value);
        }

        debug!(
            strategy,
            count = result.len(),
            "clickhouse.strategy_performance"
        );
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn decimal_to_f64(d: Decimal) -> f64 {
    use std::str::FromStr;
    f64::from_str(&d.to_string()).unwrap_or(0.0)
}

fn f64_to_decimal(v: f64) -> Decimal {
    use std::str::FromStr;
    Decimal::from_str(&format!("{:.6}", v)).unwrap_or_default()
}

/// Minimal SQL string escaping (single quotes).
fn escape_sql(s: &str) -> String {
    s.replace('\'', "''")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_decimal_to_f64_basic() {
        assert!((decimal_to_f64(dec!(0.65)) - 0.65).abs() < 1e-9);
        assert!((decimal_to_f64(dec!(100)) - 100.0).abs() < 1e-9);
        assert!((decimal_to_f64(dec!(0)) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_f64_to_decimal_basic() {
        let d = f64_to_decimal(0.65);
        assert_eq!(d, dec!(0.650000));
    }

    #[test]
    fn test_f64_to_decimal_roundtrip() {
        let original = dec!(123.456789);
        let f = decimal_to_f64(original);
        let back = f64_to_decimal(f);
        assert!((decimal_to_f64(original) - decimal_to_f64(back)).abs() < 1e-5);
    }

    #[test]
    fn test_escape_sql_clean() {
        assert_eq!(escape_sql("hello"), "hello");
    }

    #[test]
    fn test_escape_sql_with_quotes() {
        assert_eq!(escape_sql("it's"), "it''s");
    }

    #[test]
    fn test_escape_sql_multiple_quotes() {
        assert_eq!(escape_sql("a'b'c"), "a''b''c");
    }

    #[test]
    fn test_ext_trade_struct() {
        let trade = ExtTrade {
            market_id: "0xabc".to_string(),
            side: "buy".to_string(),
            price: dec!(0.65),
            quantity: dec!(100),
            fee: dec!(0.5),
            strategy: "momentum".to_string(),
            timestamp: Utc::now(),
        };
        assert_eq!(trade.market_id, "0xabc");
        assert_eq!(trade.side, "buy");
        assert_eq!(trade.price, dec!(0.65));
    }

    #[test]
    fn test_ext_trade_serialization() {
        let trade = ExtTrade {
            market_id: "0x1".to_string(),
            side: "sell".to_string(),
            price: dec!(0.30),
            quantity: dec!(50),
            fee: dec!(0.1),
            strategy: "arb".to_string(),
            timestamp: Utc::now(),
        };
        let json_str = serde_json::to_string(&trade).unwrap();
        let deserialized: ExtTrade = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.market_id, "0x1");
        assert_eq!(deserialized.side, "sell");
    }

    #[test]
    fn test_client_creation() {
        let client = ClickHouseExtClient::new("http://localhost:8123");
        // Just verifying it doesn't panic
        let _ = client;
    }

    #[test]
    fn test_client_with_database() {
        let client = ClickHouseExtClient::with_database("http://localhost:8123", "polybot_test");
        let _ = client;
    }

    #[test]
    fn test_ch_ext_trade_row_fields() {
        let row = ChExtTradeRow {
            market_id: "test".to_string(),
            side: "BUY".to_string(),
            price: 0.65,
            quantity: 100.0,
            fee: 0.5,
            strategy: "momentum".to_string(),
            timestamp: 1700000000000,
        };
        assert_eq!(row.market_id, "test");
        assert!((row.price - 0.65).abs() < 1e-9);
    }

    #[test]
    fn test_ch_metric_row_fields() {
        let row = ChMetricRow {
            strategy: "arb".to_string(),
            metric_name: "sharpe".to_string(),
            value: 1.5,
            timestamp: 1700000000000,
        };
        assert_eq!(row.strategy, "arb");
        assert_eq!(row.metric_name, "sharpe");
        assert!((row.value - 1.5).abs() < 1e-9);
    }
}
