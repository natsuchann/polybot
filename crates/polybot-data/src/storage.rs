use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use clickhouse::Client;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, instrument};
use uuid::Uuid;

use polybot_core::types::{OrderSide, Orderbook, OrderbookLevel, Trade};

// ---------------------------------------------------------------------------
// ClickHouse Row types
// ---------------------------------------------------------------------------
// These intermediate structs map 1:1 to the ClickHouse table schemas defined
// in `infra/clickhouse/init.sql`.  They handle the type conversions required
// by the clickhouse crate's RowBinary format:
//
//   Decimal(18,6) -> i64  (value * 10^6)
//   DateTime64(3) -> i64  (epoch milliseconds)

/// Target scale for `Decimal(18, 6)` columns.
const CH_DECIMAL_SCALE: u32 = 6;

/// ClickHouse row for the `trades` table.
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChTradeRow {
    market_id: String,
    token_id: String,
    side: String,
    price: i64,
    quantity: i64,
    timestamp: i64,
    maker: u8,
}

/// ClickHouse row for the `orderbook_snapshots` table.
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChOrderbookRow {
    market_id: String,
    timestamp: i64,
    bids: Vec<(i64, i64)>,
    asks: Vec<(i64, i64)>,
}

/// ClickHouse row used when reading back trades from a query.
/// Mirrors `ChTradeRow` but is kept separate for clarity (read vs write).
#[derive(Debug, Clone, Serialize, Deserialize, clickhouse::Row)]
struct ChTradeQueryRow {
    market_id: String,
    token_id: String,
    side: String,
    price: i64,
    quantity: i64,
    timestamp: i64,
    maker: u8,
}

// ---------------------------------------------------------------------------
// Decimal helpers
// ---------------------------------------------------------------------------

/// Convert a `rust_decimal::Decimal` to the i64 representation used by
/// ClickHouse `Decimal(18, 6)` (value * 10^6).
fn decimal_to_ch(d: Decimal) -> i64 {
    // Rescale to exactly 6 decimal places, then extract the mantissa as i64.
    let mut rescaled = d;
    rescaled.rescale(CH_DECIMAL_SCALE);
    // mantissa() returns i128 but Decimal(18,6) fits in i64.
    rescaled.mantissa() as i64
}

/// Convert a ClickHouse `Decimal(18, 6)` i64 back to `rust_decimal::Decimal`.
fn ch_to_decimal(v: i64) -> Decimal {
    Decimal::new(v, 6)
}

// ---------------------------------------------------------------------------
// ClickHouseStore
// ---------------------------------------------------------------------------

/// Persistent storage backed by ClickHouse.
pub struct ClickHouseStore {
    client: Client,
}

impl ClickHouseStore {
    /// Create a new store pointing at the given ClickHouse URL.
    pub fn new(url: &str) -> Self {
        info!(url = %url, "initializing ClickHouse store");
        let client = Client::default().with_url(url);
        Self { client }
    }

    /// Insert a single trade record.
    #[instrument(skip(self, trade), fields(market_id = %trade.market_id))]
    pub async fn insert_trade(&self, trade: &Trade) -> Result<()> {
        let row = ChTradeRow {
            market_id: trade.market_id.clone(),
            // Use market_id as token_id when no separate token identifier exists.
            token_id: trade.market_id.clone(),
            side: match trade.side {
                OrderSide::Buy => "BUY".to_string(),
                OrderSide::Sell => "SELL".to_string(),
            },
            price: decimal_to_ch(trade.price),
            quantity: decimal_to_ch(trade.quantity),
            timestamp: trade.timestamp.timestamp_millis(),
            maker: 0, // taker by default for WebSocket stream trades
        };

        let mut insert = self
            .client
            .insert::<ChTradeRow>("trades")
            .await
            .context("failed to start ClickHouse insert for trades")?;

        insert
            .write(&row)
            .await
            .context("failed to write trade row")?;

        insert.end().await.context("failed to end trade insert")?;

        debug!(market_id = %trade.market_id, "trade inserted into ClickHouse");
        Ok(())
    }

    /// Insert an order book snapshot.
    #[instrument(skip(self, orderbook), fields(market_id = %orderbook.market_id))]
    pub async fn insert_orderbook(&self, orderbook: &Orderbook) -> Result<()> {
        let convert_levels = |levels: &[OrderbookLevel]| -> Vec<(i64, i64)> {
            levels
                .iter()
                .map(|l| (decimal_to_ch(l.price), decimal_to_ch(l.quantity)))
                .collect()
        };

        let row = ChOrderbookRow {
            market_id: orderbook.market_id.clone(),
            timestamp: orderbook.timestamp.timestamp_millis(),
            bids: convert_levels(&orderbook.bids),
            asks: convert_levels(&orderbook.asks),
        };

        let mut insert = self
            .client
            .insert::<ChOrderbookRow>("orderbook_snapshots")
            .await
            .context("failed to start ClickHouse insert for orderbook_snapshots")?;

        insert
            .write(&row)
            .await
            .context("failed to write orderbook row")?;

        insert
            .end()
            .await
            .context("failed to end orderbook insert")?;

        debug!(
            market_id = %orderbook.market_id,
            bids = orderbook.bids.len(),
            asks = orderbook.asks.len(),
            "orderbook snapshot inserted into ClickHouse"
        );
        Ok(())
    }

    /// Query trades for a market within a time range.
    ///
    /// Returns trades ordered by timestamp ascending.
    #[instrument(skip(self))]
    pub async fn query_trades(
        &self,
        market_id: &str,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<Trade>> {
        let from_ms = from.timestamp_millis();
        let to_ms = to.timestamp_millis();

        let mut cursor = self
            .client
            .query(
                "SELECT ?fields FROM trades \
                 WHERE market_id = ? AND timestamp >= ? AND timestamp <= ? \
                 ORDER BY timestamp ASC",
            )
            .bind(market_id)
            .bind(from_ms)
            .bind(to_ms)
            .fetch::<ChTradeQueryRow>()
            .context("failed to execute ClickHouse trade query")?;

        let mut trades = Vec::new();
        while let Some(row) = cursor
            .next()
            .await
            .context("failed to read trade row from ClickHouse")?
        {
            let side = match row.side.to_uppercase().as_str() {
                "BUY" => OrderSide::Buy,
                "SELL" => OrderSide::Sell,
                other => {
                    debug!(side = other, "skipping trade with unknown side");
                    continue;
                }
            };

            let price = ch_to_decimal(row.price);
            let quantity = ch_to_decimal(row.quantity);
            let fee = polybot_core::types::calculate_fee(price, quantity);

            let timestamp = DateTime::from_timestamp_millis(row.timestamp).unwrap_or_else(Utc::now);

            trades.push(Trade {
                id: Uuid::new_v4(),
                market_id: row.market_id,
                side,
                price,
                quantity,
                fee,
                timestamp,
            });
        }

        debug!(count = trades.len(), "queried trades from ClickHouse");
        Ok(trades)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_decimal_to_ch_roundtrip() {
        let original = dec!(123.456789);
        let ch_val = decimal_to_ch(original);
        assert_eq!(ch_val, 123_456_789);

        let recovered = ch_to_decimal(ch_val);
        assert_eq!(recovered, original);
    }

    #[test]
    fn test_decimal_to_ch_zero() {
        assert_eq!(decimal_to_ch(dec!(0)), 0);
        assert_eq!(ch_to_decimal(0), dec!(0));
    }

    #[test]
    fn test_decimal_to_ch_whole_number() {
        let val = dec!(42);
        let ch_val = decimal_to_ch(val);
        assert_eq!(ch_val, 42_000_000);
        assert_eq!(ch_to_decimal(ch_val), dec!(42.000000));
    }

    #[test]
    fn test_decimal_to_ch_small_fraction() {
        let val = dec!(0.000001);
        let ch_val = decimal_to_ch(val);
        assert_eq!(ch_val, 1);
        assert_eq!(ch_to_decimal(ch_val), dec!(0.000001));
    }

    #[test]
    fn test_ch_trade_row_fields() {
        let trade = Trade {
            id: Uuid::new_v4(),
            market_id: "test-market".to_string(),
            side: OrderSide::Buy,
            price: dec!(0.65),
            quantity: dec!(100),
            fee: dec!(0),
            timestamp: Utc::now(),
        };

        let row = ChTradeRow {
            market_id: trade.market_id.clone(),
            token_id: trade.market_id.clone(),
            side: "BUY".to_string(),
            price: decimal_to_ch(trade.price),
            quantity: decimal_to_ch(trade.quantity),
            timestamp: trade.timestamp.timestamp_millis(),
            maker: 0,
        };

        assert_eq!(row.market_id, "test-market");
        assert_eq!(row.side, "BUY");
        assert_eq!(row.price, 650_000);
        assert_eq!(row.quantity, 100_000_000);
    }

    #[test]
    fn test_ch_orderbook_row_conversion() {
        let levels = vec![
            OrderbookLevel {
                price: dec!(0.55),
                quantity: dec!(200),
            },
            OrderbookLevel {
                price: dec!(0.54),
                quantity: dec!(150),
            },
        ];

        let ch_levels: Vec<(i64, i64)> = levels
            .iter()
            .map(|l| (decimal_to_ch(l.price), decimal_to_ch(l.quantity)))
            .collect();

        assert_eq!(ch_levels.len(), 2);
        assert_eq!(ch_levels[0], (550_000, 200_000_000));
        assert_eq!(ch_levels[1], (540_000, 150_000_000));
    }
}
