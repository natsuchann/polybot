use anyhow::Result;
use dashmap::DashMap;
use rust_decimal::Decimal;
use std::sync::Arc;
use tracing::{info, instrument};

use polybot_core::types::{Order, OrderSide, OrderType, Position};
use polybot_core::Config;

/// The order execution engine.
///
/// Manages the lifecycle of orders: placement, cancellation, and position
/// tracking. Designed to be shared across async tasks via `Arc`.
pub struct ExecutionEngine {
    config: Config,
    /// Open orders indexed by their string ID.
    open_orders: Arc<DashMap<String, Order>>,
    /// Current positions indexed by market ID.
    positions: Arc<DashMap<String, Position>>,
}

impl ExecutionEngine {
    /// Create a new execution engine with the given configuration.
    pub fn new(config: Config) -> Self {
        info!(mode = %config.trading_mode, "initializing execution engine");
        Self {
            config,
            open_orders: Arc::new(DashMap::new()),
            positions: Arc::new(DashMap::new()),
        }
    }

    /// Place an order on the specified market.
    ///
    /// In paper mode the order is tracked locally; in live mode it is
    /// submitted to the exchange after EIP-712 signing.
    #[instrument(skip(self))]
    pub async fn place_order(
        &self,
        market_id: &str,
        side: OrderSide,
        order_type: OrderType,
        price: Decimal,
        quantity: Decimal,
    ) -> Result<Order> {
        todo!("implement order placement (paper vs live)")
    }

    /// Cancel an open order by its ID.
    #[instrument(skip(self))]
    pub async fn cancel_order(&self, order_id: &str) -> Result<()> {
        todo!("implement order cancellation")
    }

    /// Return a snapshot of all current positions.
    pub async fn get_positions(&self) -> Result<Vec<Position>> {
        let positions: Vec<Position> = self
            .positions
            .iter()
            .map(|entry| entry.value().clone())
            .collect();
        Ok(positions)
    }
}
