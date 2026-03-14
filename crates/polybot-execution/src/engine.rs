use anyhow::{Context, Result, bail};
use chrono::Utc;
use dashmap::DashMap;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use std::sync::Arc;
use tracing::{info, instrument, warn};
use uuid::Uuid;

use polybot_core::Config;
use polybot_core::types::{Order, OrderSide, OrderStatus, OrderType, Position};

use crate::signing;

/// The order execution engine.
///
/// Manages the lifecycle of orders: placement, cancellation, and position
/// tracking. Supports paper mode (local simulation) and live mode (Polymarket
/// CLOB via signed HTTP requests).
pub struct ExecutionEngine {
    config: Config,
    /// Open orders indexed by their string ID.
    open_orders: Arc<DashMap<String, Order>>,
    /// Current positions indexed by market ID.
    positions: Arc<DashMap<String, Position>>,
    /// CLOB API base URL.
    clob_base_url: String,
    /// HTTP client for API calls.
    http: reqwest::Client,
    /// Private key hex for signing (live mode only).
    private_key: Option<String>,
}

impl ExecutionEngine {
    /// Create a new execution engine with the given configuration.
    pub fn new(config: Config) -> Self {
        info!(mode = %config.trading_mode, "initializing execution engine");
        Self {
            config,
            open_orders: Arc::new(DashMap::new()),
            positions: Arc::new(DashMap::new()),
            clob_base_url: "https://clob.polymarket.com".to_string(),
            http: reqwest::Client::new(),
            private_key: None,
        }
    }

    /// Set the private key for live order signing.
    pub fn with_private_key(mut self, key: String) -> Self {
        self.private_key = Some(key);
        self
    }

    /// Set the CLOB API base URL (for testing).
    pub fn with_clob_url(mut self, url: String) -> Self {
        self.clob_base_url = url;
        self
    }

    /// Returns true if the engine is in paper trading mode.
    pub fn is_paper(&self) -> bool {
        self.config.trading_mode == "paper"
    }

    /// Place an order on the specified market.
    ///
    /// In paper mode the order is filled immediately at the requested price.
    /// In live mode the order is signed and submitted to the Polymarket CLOB.
    #[instrument(skip(self))]
    pub async fn place_order(
        &self,
        market_id: &str,
        side: OrderSide,
        order_type: OrderType,
        price: Decimal,
        quantity: Decimal,
    ) -> Result<Order> {
        let now = Utc::now();
        let order = Order {
            id: Uuid::new_v4(),
            market_id: market_id.to_string(),
            side,
            order_type,
            price,
            quantity,
            status: OrderStatus::Pending,
            created_at: now,
            updated_at: now,
        };

        if self.is_paper() {
            self.paper_fill(order).await
        } else {
            self.live_submit(order).await
        }
    }

    /// Paper mode: immediately "fill" the order locally.
    async fn paper_fill(&self, mut order: Order) -> Result<Order> {
        order.status = OrderStatus::Filled;
        order.updated_at = Utc::now();

        info!(
            id = %order.id,
            market = %order.market_id,
            side = ?order.side,
            price = %order.price,
            qty = %order.quantity,
            "paper fill"
        );

        // Update position
        self.update_position(&order);

        Ok(order)
    }

    /// Live mode: sign the order and submit to Polymarket CLOB.
    async fn live_submit(&self, mut order: Order) -> Result<Order> {
        let private_key = self
            .private_key
            .as_ref()
            .context("private key required for live trading")?;

        // Derive the maker address from the private key
        let maker = signing::address_from_key(private_key)
            .context("failed to derive address from private key")?;

        // Convert the market_id (token ID hex string) to U256.
        // Polymarket token IDs are large integers, typically passed as decimal strings.
        let token_id = alloy::primitives::U256::from_str_radix(
            order.market_id.trim_start_matches("0x"),
            if order.market_id.starts_with("0x") {
                16
            } else {
                10
            },
        )
        .unwrap_or(alloy::primitives::U256::ZERO);

        // Convert Decimal amounts to U256 (scale to 6 decimal places for USDC).
        // Polymarket uses USDC with 6 decimals, so 1.0 USDC = 1_000_000.
        let scale = Decimal::new(1_000_000, 0);
        let maker_amount_scaled = (order.quantity * scale)
            .to_u64()
            .context("maker_amount overflow: quantity too large for u64")?;
        let taker_amount_scaled = (order.price * order.quantity * scale)
            .to_u64()
            .context("taker_amount overflow: price*quantity too large for u64")?;

        let signable = signing::SignableOrder {
            salt: alloy::primitives::U256::from(order.id.as_u128()),
            maker,
            signer: maker,
            taker: alloy::primitives::Address::ZERO,
            token_id,
            maker_amount: alloy::primitives::U256::from(maker_amount_scaled),
            taker_amount: alloy::primitives::U256::from(taker_amount_scaled),
            expiration: alloy::primitives::U256::ZERO,
            nonce: alloy::primitives::U256::ZERO,
            fee_rate_bps: alloy::primitives::U256::from(0_u64),
            side: match order.side {
                OrderSide::Buy => signing::OrderSide::Buy,
                OrderSide::Sell => signing::OrderSide::Sell,
            },
            signature_type: signing::SignatureType::Eoa,
        };

        // Sign the order
        let sig_hex =
            signing::sign_order_hex(&signable, private_key).context("failed to sign order")?;

        // Build the CLOB API payload
        let payload = serde_json::json!({
            "order": {
                "tokenID": order.market_id,
                "makerAmount": order.quantity.to_string(),
                "takerAmount": (order.price * order.quantity).to_string(),
                "side": match order.side {
                    OrderSide::Buy => "BUY",
                    OrderSide::Sell => "SELL",
                },
                "feeRateBps": "0",
                "nonce": "0",
                "expiration": "0",
                "signatureType": 0,
            },
            "signature": sig_hex,
            "owner": format!("{:?}", maker),
            "orderType": match order.order_type {
                OrderType::Limit => "GTC",
                OrderType::Market => "FOK",
                OrderType::Fok => "FOK",
            },
        });

        let url = format!("{}/order", self.clob_base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .context("failed to submit order to CLOB")?;

        if resp.status().is_success() {
            order.status = OrderStatus::Open;
            order.updated_at = Utc::now();
            self.open_orders.insert(order.id.to_string(), order.clone());

            info!(
                id = %order.id,
                market = %order.market_id,
                side = ?order.side,
                price = %order.price,
                qty = %order.quantity,
                "live order submitted"
            );
        } else {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            warn!(
                id = %order.id,
                status = %status,
                body = %body,
                "CLOB order rejected"
            );
            order.status = OrderStatus::Rejected;
            order.updated_at = Utc::now();
            bail!("order rejected: {} {}", status, body);
        }

        Ok(order)
    }

    /// Cancel an open order by its ID.
    #[instrument(skip(self))]
    pub async fn cancel_order(&self, order_id: &str) -> Result<()> {
        if self.is_paper() {
            // Paper mode: just remove from tracking
            if let Some((_, mut order)) = self.open_orders.remove(order_id) {
                order.status = OrderStatus::Cancelled;
                info!(id = %order_id, "paper cancel");
            } else {
                warn!(id = %order_id, "cancel: order not found");
            }
            return Ok(());
        }

        // Live mode: send cancel to CLOB API
        let url = format!("{}/order/{}", self.clob_base_url, order_id);
        let resp = self
            .http
            .delete(&url)
            .send()
            .await
            .context("failed to cancel order on CLOB")?;

        if resp.status().is_success() {
            if let Some((_, mut order)) = self.open_orders.remove(order_id) {
                order.status = OrderStatus::Cancelled;
            }
            info!(id = %order_id, "live cancel confirmed");
        } else {
            let body = resp.text().await.unwrap_or_default();
            bail!("cancel rejected: {}", body);
        }

        Ok(())
    }

    /// Cancel all open orders. Used by kill switch.
    pub async fn cancel_all(&self) -> Result<usize> {
        let order_ids: Vec<String> = self
            .open_orders
            .iter()
            .map(|entry| entry.key().clone())
            .collect();

        let count = order_ids.len();
        for id in &order_ids {
            if let Err(e) = self.cancel_order(id).await {
                warn!(id = %id, error = %e, "failed to cancel order");
            }
        }

        info!(cancelled = count, "cancel_all complete");
        Ok(count)
    }

    /// Return a snapshot of all current positions.
    pub fn get_positions(&self) -> Vec<Position> {
        self.positions
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Return a snapshot of all open orders.
    pub fn get_open_orders(&self) -> Vec<Order> {
        self.open_orders
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Update position tracking after a fill.
    fn update_position(&self, order: &Order) {
        let signed_qty = match order.side {
            OrderSide::Buy => order.quantity,
            OrderSide::Sell => -order.quantity,
        };

        self.positions
            .entry(order.market_id.clone())
            .and_modify(|pos| {
                let old_qty = pos.quantity;
                pos.quantity += signed_qty;

                // Update average entry price for additions
                if (old_qty >= Decimal::ZERO && signed_qty > Decimal::ZERO)
                    || (old_qty <= Decimal::ZERO && signed_qty < Decimal::ZERO)
                {
                    let total_cost =
                        pos.avg_entry_price * old_qty.abs() + order.price * signed_qty.abs();
                    let total_qty = old_qty.abs() + signed_qty.abs();
                    if total_qty > Decimal::ZERO {
                        pos.avg_entry_price = total_cost / total_qty;
                    }
                }

                // Reset if position is closed
                if pos.quantity == Decimal::ZERO {
                    pos.avg_entry_price = Decimal::ZERO;
                }

                pos.side = if pos.quantity >= Decimal::ZERO {
                    OrderSide::Buy
                } else {
                    OrderSide::Sell
                };
            })
            .or_insert_with(|| Position {
                market_id: order.market_id.clone(),
                side: order.side,
                quantity: signed_qty,
                avg_entry_price: order.price,
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: Decimal::ZERO,
            });

        // Remove zero positions
        if let Some(entry) = self.positions.get(&order.market_id) {
            if entry.quantity == Decimal::ZERO {
                drop(entry);
                self.positions.remove(&order.market_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn paper_engine() -> ExecutionEngine {
        ExecutionEngine::new(Config::default())
    }

    fn live_engine() -> ExecutionEngine {
        let mut config = Config::default();
        config.trading_mode = "live".to_string();
        ExecutionEngine::new(config).with_private_key(
            "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80".to_string(),
        )
    }

    #[tokio::test]
    async fn test_paper_fill_returns_filled_order() {
        let engine = paper_engine();
        let order = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(10),
            )
            .await
            .unwrap();

        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(order.market_id, "mkt-1");
        assert_eq!(order.price, dec!(0.50));
        assert_eq!(order.quantity, dec!(10));
    }

    #[tokio::test]
    async fn test_paper_fill_updates_position() {
        let engine = paper_engine();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.40),
                dec!(5),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].quantity, dec!(5));
        assert_eq!(positions[0].avg_entry_price, dec!(0.40));
    }

    #[tokio::test]
    async fn test_paper_buy_then_sell_closes_position() {
        let engine = paper_engine();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(10),
            )
            .await
            .unwrap();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Sell,
                OrderType::Limit,
                dec!(0.60),
                dec!(10),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        assert!(positions.is_empty(), "position should be closed");
    }

    #[tokio::test]
    async fn test_paper_cancel_order() {
        let engine = paper_engine();
        // Paper fills are immediate, so there's nothing to cancel.
        // But cancel_order should not error on unknown IDs.
        let result = engine.cancel_order("nonexistent").await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_cancel_all_on_empty() {
        let engine = paper_engine();
        let count = engine.cancel_all().await.unwrap();
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn test_paper_multiple_buys_average_entry() {
        let engine = paper_engine();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.40),
                dec!(10),
            )
            .await
            .unwrap();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.60),
                dec!(10),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].quantity, dec!(20));
        assert_eq!(positions[0].avg_entry_price, dec!(0.50));
    }

    #[tokio::test]
    async fn test_paper_partial_close() {
        let engine = paper_engine();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(10),
            )
            .await
            .unwrap();
        engine
            .place_order(
                "mkt-1",
                OrderSide::Sell,
                OrderType::Limit,
                dec!(0.60),
                dec!(5),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].quantity, dec!(5));
    }

    #[tokio::test]
    async fn test_is_paper() {
        assert!(paper_engine().is_paper());
        assert!(!live_engine().is_paper());
    }

    #[tokio::test]
    async fn test_get_open_orders_empty() {
        let engine = paper_engine();
        assert!(engine.get_open_orders().is_empty());
    }

    #[tokio::test]
    async fn test_live_requires_private_key() {
        let mut config = Config::default();
        config.trading_mode = "live".to_string();
        let engine = ExecutionEngine::new(config);
        // No private key set — should fail
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(1),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("private key"));
    }
}
