use anyhow::Result;
use chrono::{DateTime, Utc};
use clickhouse::Client;
use tracing::{info, instrument};

use polybot_core::types::{Orderbook, Trade};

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
    #[instrument(skip(self, _trade))]
    pub async fn insert_trade(&self, _trade: &Trade) -> Result<()> {
        todo!("implement ClickHouse trade insertion")
    }

    /// Insert an order book snapshot.
    #[instrument(skip(self, _orderbook))]
    pub async fn insert_orderbook(&self, _orderbook: &Orderbook) -> Result<()> {
        todo!("implement ClickHouse orderbook insertion")
    }

    /// Query trades for a market within a time range.
    #[instrument(skip(self))]
    pub async fn query_trades(
        &self,
        market_id: &str,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<Trade>> {
        todo!("implement ClickHouse trade query")
    }
}
