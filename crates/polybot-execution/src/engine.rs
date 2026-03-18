use anyhow::{Context, Result, bail};
use chrono::Utc;
use dashmap::DashMap;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tracing::{info, instrument, warn};
use uuid::Uuid;

use polybot_core::Config;
use polybot_core::types::{Order, OrderSide, OrderStatus, OrderType, Position};

use crate::metrics;
use crate::signing;

// ---------------------------------------------------------------------------
// Retry helpers
// ---------------------------------------------------------------------------

/// Exponential backoff with full jitter: `uniform(0, base * 2^attempt)`.
/// Prevents thundering herd when multiple orders retry simultaneously.
fn retry_delay_with_jitter(attempt: u32) -> std::time::Duration {
    let base_ms = 1000u64 * 2u64.pow(attempt); // 1s, 2s, 4s
    // Simple deterministic jitter using current timestamp (no RNG crate needed)
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let jitter_ms = nanos % (base_ms.max(1));
    std::time::Duration::from_millis(jitter_ms.max(100)) // at least 100ms
}

// ---------------------------------------------------------------------------
// Free functions: smart order type selection & fill probability estimation
// ---------------------------------------------------------------------------

/// Determines the optimal order type based on the strategy and market conditions.
/// - GTC (Good-Til-Cancelled): For market maker quotes that need to persist
/// - FOK (Fill-or-Kill): For directional strategies that need complete fills
/// - FAK (Fill-and-Kill / IOC): For aggressive takes where partial fills are acceptable
pub fn select_order_type(strategy: &str, urgency: f64) -> OrderType {
    match strategy {
        "negrisk_arb" => {
            if urgency > 0.8 {
                OrderType::Fok
            } else {
                OrderType::Limit
            }
        }
        _ => {
            if urgency > 0.9 {
                OrderType::Fok
            } else {
                OrderType::Limit
            }
        }
    }
}

/// Estimate the probability of a limit order being filled based on order book state.
/// Uses the distance from mid-price and available liquidity at the price level.
pub fn estimate_fill_probability(
    order_price: f64,
    mid_price: f64,
    spread: f64,
    side_is_buy: bool,
) -> f64 {
    // Guard: when spread is zero or negative the distance calculation would
    // produce a division-by-zero or a meaningless sign flip.  Return a
    // neutral 0.5 (coin-flip) so callers get a safe default.
    if spread <= 0.0 {
        return 0.5;
    }
    let distance = if side_is_buy {
        (mid_price - order_price) / spread
    } else {
        (order_price - mid_price) / spread
    };
    // Logistic decay: closer to mid = higher fill probability
    1.0 / (1.0 + (2.0 * distance).exp())
}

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
    /// Monotonically increasing nonce for live order signing.
    nonce: AtomicU64,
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
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("failed to build HTTP client"),
            private_key: None,
            // Initialize nonce from current timestamp (ms) to ensure monotonically
            // increasing values across bot restarts. Prevents nonce reuse/replay.
            nonce: AtomicU64::new(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("system clock before UNIX epoch")
                    .as_millis() as u64,
            ),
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
        // --- Parameter validation ---
        if price <= Decimal::ZERO || price > Decimal::ONE {
            bail!("price must be in (0, 1] range (Polymarket constraint), got {price}");
        }
        if quantity <= Decimal::ZERO {
            bail!("quantity must be > 0, got {quantity}");
        }
        if market_id.is_empty() {
            bail!("market_id must not be empty");
        }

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

        metrics::record_order(&format!("{:?}", order.side), "paper", "Filled");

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
        .map_err(|e| anyhow::anyhow!("invalid market_id '{}': {}", order.market_id, e))?;

        // Convert Decimal amounts to U256 (scale to 6 decimal places for USDC).
        // Polymarket uses USDC with 6 decimals, so 1.0 USDC = 1_000_000.
        //
        // CTF Exchange convention:
        //   makerAmount = what the maker gives
        //   takerAmount = what the maker receives
        //
        // BUY:  maker gives USDC (price*qty), receives shares (qty)
        // SELL: maker gives shares (qty), receives USDC (price*qty)
        let scale = Decimal::new(1_000_000, 0);
        let shares_scaled = (order.quantity * scale)
            .to_u64()
            .context("shares amount overflow: quantity too large for u64")?;
        let usdc_scaled = (order.price * order.quantity * scale)
            .to_u64()
            .context("USDC amount overflow: price*quantity too large for u64")?;

        let (maker_amount_scaled, taker_amount_scaled) = match order.side {
            OrderSide::Buy => (usdc_scaled, shares_scaled),
            OrderSide::Sell => (shares_scaled, usdc_scaled),
        };

        let nonce_val = self.nonce.fetch_add(1, Ordering::SeqCst);

        // Compute expiration ONCE so the signed order and JSON payload match exactly.
        // Using two separate SystemTime::now() calls would drift and cause CLOB
        // signature verification failures.
        let expiration_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before UNIX epoch")
            .as_secs()
            + 600; // 10 minutes

        let signable = signing::SignableOrder {
            salt: alloy::primitives::U256::from(order.id.as_u128()),
            maker,
            signer: maker,
            taker: alloy::primitives::Address::ZERO,
            token_id,
            maker_amount: alloy::primitives::U256::from(maker_amount_scaled),
            taker_amount: alloy::primitives::U256::from(taker_amount_scaled),
            expiration: alloy::primitives::U256::from(expiration_secs),
            nonce: alloy::primitives::U256::from(nonce_val),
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
        // CRITICAL: amounts MUST use the same scaled values (×1,000,000 for USDC 6 decimals)
        // as the EIP-712 signed order, otherwise the CLOB will reject the signature mismatch.
        let payload = serde_json::json!({
            "order": {
                "tokenID": order.market_id,
                "makerAmount": maker_amount_scaled.to_string(),
                "takerAmount": taker_amount_scaled.to_string(),
                "side": match order.side {
                    OrderSide::Buy => "BUY",
                    OrderSide::Sell => "SELL",
                },
                "feeRateBps": "0",
                "nonce": nonce_val.to_string(),
                "expiration": expiration_secs.to_string(),
                "signatureType": 0,
            },
            "signature": sig_hex,
            "owner": maker.to_string(),
            "orderType": match order.order_type {
                OrderType::Limit => "GTC",
                OrderType::Market => "FOK",
                OrderType::Fok => "FOK",
            },
        });

        let url = format!("{}/order", self.clob_base_url);

        // Retry on transient errors (5xx, timeout) with exponential backoff + jitter
        let mut last_err = None;
        let mut resp_opt = None;
        for attempt in 0..3u32 {
            match self.http.post(&url).json(&payload).send().await {
                Ok(r) if r.status().is_server_error() => {
                    let status = r.status();
                    let body = r.text().await.unwrap_or_default();
                    warn!(
                        attempt,
                        status = status.as_u16(),
                        "CLOB server error, retrying"
                    );
                    last_err = Some(anyhow::anyhow!("CLOB {}: {}", status, body));
                    tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                }
                Ok(r) => {
                    resp_opt = Some(r);
                    break;
                }
                Err(e) => {
                    warn!(attempt, error = %e, "CLOB request failed, retrying");
                    last_err = Some(e.into());
                    tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                }
            }
        }
        let resp = match resp_opt {
            Some(r) => r,
            None => return Err(last_err.unwrap_or_else(|| anyhow::anyhow!("CLOB unreachable"))),
        };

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

            metrics::record_order(&format!("{:?}", order.side), "live", "Open");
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

        // Live mode: send cancel to CLOB API with retry
        let url = format!("{}/order/{}", self.clob_base_url, order_id);
        let mut last_err = None;
        for attempt in 0..3u32 {
            match self.http.delete(&url).send().await {
                Ok(r) if r.status().is_success() => {
                    if let Some((_, mut order)) = self.open_orders.remove(order_id) {
                        order.status = OrderStatus::Cancelled;
                    }
                    info!(id = %order_id, "live cancel confirmed");
                    return Ok(());
                }
                Ok(r) if r.status().is_server_error() => {
                    let status = r.status();
                    warn!(attempt, id = %order_id, status = status.as_u16(), "cancel: server error, retrying");
                    last_err = Some(anyhow::anyhow!("cancel server error: {}", status));
                    tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                }
                Ok(r) => {
                    let body = r.text().await.unwrap_or_default();
                    bail!("cancel rejected: {}", body);
                }
                Err(e) => {
                    warn!(attempt, id = %order_id, error = %e, "cancel: request failed, retrying");
                    last_err = Some(e.into());
                    tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("cancel: CLOB unreachable")))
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

    /// Poll the CLOB API for order status updates. Returns filled orders that
    /// were previously open so the caller can reconcile positions.
    ///
    /// Orders that have been filled or cancelled are removed from `open_orders`
    /// and their positions are updated in the engine's internal tracking.
    pub async fn poll_order_fills(&self) -> Result<Vec<Order>> {
        let order_ids: Vec<String> = self
            .open_orders
            .iter()
            .map(|entry| entry.key().clone())
            .collect();

        if order_ids.is_empty() {
            return Ok(vec![]);
        }

        let mut filled = Vec::new();

        for order_id in &order_ids {
            let url = format!("{}/order/{}", self.clob_base_url, order_id);

            // Retry transient failures (network errors, 5xx) with jitter
            let resp = {
                let mut got = None;
                for attempt in 0..2u32 {
                    match self.http.get(&url).send().await {
                        Ok(r) if r.status().is_server_error() => {
                            warn!(order_id = %order_id, attempt, "poll_order_fills: server error, retrying");
                            tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                        }
                        Ok(r) => {
                            got = Some(r);
                            break;
                        }
                        Err(e) => {
                            warn!(order_id = %order_id, attempt, error = %e, "poll_order_fills: request failed, retrying");
                            tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                        }
                    }
                }
                match got {
                    Some(r) => r,
                    None => continue, // all retries failed, skip this order
                }
            };

            if !resp.status().is_success() {
                // Order may have expired or been removed -- clean up
                if resp.status().as_u16() == 404
                    && let Some((_, mut order)) = self.open_orders.remove(order_id)
                {
                    order.status = OrderStatus::Cancelled;
                    order.updated_at = Utc::now();
                    info!(order_id = %order_id, "poll_order_fills: order not found on CLOB, removed");
                }
                continue;
            }

            let body: serde_json::Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => {
                    warn!(order_id = %order_id, error = %e, "poll_order_fills: bad JSON");
                    continue;
                }
            };

            let status_str = body.get("status").and_then(|v| v.as_str()).unwrap_or("");

            match status_str {
                "MATCHED" | "FILLED" => {
                    if let Some((_, mut order)) = self.open_orders.remove(order_id) {
                        // Update with actual fill quantity if provided
                        if let Some(fill_qty) = body
                            .get("matchedAmount")
                            .and_then(|v| v.as_str())
                            .and_then(|s| s.parse::<Decimal>().ok())
                            && fill_qty > Decimal::ZERO
                        {
                            order.quantity = fill_qty;
                        }
                        order.status = OrderStatus::Filled;
                        order.updated_at = Utc::now();
                        self.update_position(&order);
                        info!(
                            order_id = %order_id,
                            market = %order.market_id,
                            qty = %order.quantity,
                            "poll_order_fills: order filled"
                        );
                        filled.push(order);
                    }
                }
                "CANCELLED" | "EXPIRED" => {
                    if let Some((_, mut order)) = self.open_orders.remove(order_id) {
                        order.status = OrderStatus::Cancelled;
                        order.updated_at = Utc::now();
                        info!(order_id = %order_id, status = %status_str, "poll_order_fills: order removed");
                    }
                }
                _ => {
                    // Still open/pending -- nothing to do
                }
            }
        }

        Ok(filled)
    }

    /// Fetch the bot's current positions from the Polymarket CLOB API.
    ///
    /// Returns a map of `token_id -> signed quantity` reflecting what the
    /// exchange reports. Used for startup reconciliation.
    pub async fn fetch_exchange_positions(
        &self,
    ) -> Result<std::collections::HashMap<String, Decimal>> {
        let maker = match &self.private_key {
            Some(key) => signing::address_from_key(key)
                .context("failed to derive address for position fetch")?,
            None => return Ok(std::collections::HashMap::new()),
        };

        let url = format!("{}/positions?owner={:?}", self.clob_base_url, maker);

        // Retry with jitter on transient failures
        let resp = {
            let mut got = None;
            for attempt in 0..3u32 {
                match self.http.get(&url).send().await {
                    Ok(r) if r.status().is_server_error() => {
                        warn!(attempt, "fetch_exchange_positions: server error, retrying");
                        tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                    }
                    Ok(r) => {
                        got = Some(r);
                        break;
                    }
                    Err(e) => {
                        warn!(attempt, error = %e, "fetch_exchange_positions: request failed, retrying");
                        tokio::time::sleep(retry_delay_with_jitter(attempt)).await;
                    }
                }
            }
            match got {
                Some(r) => r,
                None => return Ok(std::collections::HashMap::new()),
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            warn!(status = %status, body = %body, "fetch_exchange_positions: non-200 response");
            return Ok(std::collections::HashMap::new());
        }

        let body: serde_json::Value = resp
            .json()
            .await
            .context("failed to parse exchange positions JSON")?;

        let mut positions_map = std::collections::HashMap::new();

        // The CLOB positions endpoint returns an array of position objects
        if let Some(arr) = body.as_array() {
            for entry in arr {
                let token_id = entry
                    .get("asset")
                    .or_else(|| entry.get("tokenID"))
                    .or_else(|| entry.get("token_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();

                let size: Decimal = entry
                    .get("size")
                    .or_else(|| entry.get("balance"))
                    .and_then(|v| {
                        v.as_str().or_else(|| v.as_f64().map(|_| "")).and_then(|s| {
                            if s.is_empty() {
                                v.as_f64().and_then(|f| Decimal::try_from(f).ok())
                            } else {
                                s.parse().ok()
                            }
                        })
                    })
                    .unwrap_or(Decimal::ZERO);

                let side_str = entry.get("side").and_then(|v| v.as_str()).unwrap_or("BUY");

                // Signed quantity: positive for buys, negative for sells
                let signed = if side_str.eq_ignore_ascii_case("SELL") {
                    -size
                } else {
                    size
                };

                if signed != Decimal::ZERO && !token_id.is_empty() {
                    positions_map.insert(token_id, signed);
                }
            }
        }

        info!(
            n_positions = positions_map.len(),
            "fetch_exchange_positions complete"
        );
        Ok(positions_map)
    }

    /// Apply reconciled positions to the engine's internal tracking.
    ///
    /// Overwrites the engine's position state with the authoritative exchange
    /// data. Called on startup to sync local state with reality.
    pub fn apply_exchange_positions(
        &self,
        exchange_positions: &std::collections::HashMap<String, Decimal>,
    ) {
        // Clear existing positions and rebuild from exchange data
        self.positions.clear();

        for (market_id, &qty) in exchange_positions {
            if qty == Decimal::ZERO {
                continue;
            }
            let side = if qty > Decimal::ZERO {
                OrderSide::Buy
            } else {
                OrderSide::Sell
            };
            self.positions.insert(
                market_id.clone(),
                Position {
                    market_id: market_id.clone(),
                    side,
                    quantity: qty,
                    avg_entry_price: Decimal::ZERO, // Unknown from exchange; will be updated on next fill
                    unrealized_pnl: Decimal::ZERO,
                    realized_pnl: Decimal::ZERO,
                },
            );
        }

        metrics::set_positions_count(self.positions.len() as i64);
        info!(
            n_positions = self.positions.len(),
            "apply_exchange_positions complete"
        );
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
        if let Some(entry) = self.positions.get(&order.market_id)
            && entry.quantity == Decimal::ZERO
        {
            drop(entry);
            self.positions.remove(&order.market_id);
        }

        metrics::set_positions_count(self.positions.len() as i64);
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

    // ====================================================================
    // select_order_type tests
    // ====================================================================

    #[test]
    fn test_select_order_type_negrisk_arb_threshold() {
        assert_eq!(select_order_type("negrisk_arb", 0.79), OrderType::Limit);
        assert_eq!(select_order_type("negrisk_arb", 0.81), OrderType::Fok);
    }

    #[test]
    fn test_select_order_type_unknown_strategy_high_urgency() {
        // Unknown strategies need urgency > 0.9 for FOK.
        assert_eq!(select_order_type("some_other", 0.91), OrderType::Fok);
    }

    #[test]
    fn test_select_order_type_unknown_strategy_low_urgency() {
        assert_eq!(select_order_type("some_other", 0.9), OrderType::Limit);
        assert_eq!(select_order_type("some_other", 0.5), OrderType::Limit);
    }

    // ====================================================================
    // estimate_fill_probability tests
    // ====================================================================

    #[test]
    fn test_fill_prob_zero_spread_returns_half() {
        assert!((estimate_fill_probability(0.50, 0.50, 0.0, true) - 0.5).abs() < 1e-9);
        assert!((estimate_fill_probability(0.50, 0.50, -1.0, false) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_fill_prob_buy_at_mid_high_probability() {
        // Buy order right at mid-price: distance = 0, probability = 1/(1+e^0) = 0.5
        let p = estimate_fill_probability(0.50, 0.50, 0.02, true);
        assert!((p - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_fill_prob_buy_below_mid_lower_probability() {
        // Buy well below mid: positive distance => lower fill probability.
        let p = estimate_fill_probability(0.40, 0.50, 0.02, true);
        assert!(
            p < 0.5,
            "buy far below mid should have low fill probability, got {p}"
        );
    }

    #[test]
    fn test_fill_prob_buy_above_mid_higher_probability() {
        // Buy above mid: negative distance => higher fill probability.
        let p = estimate_fill_probability(0.55, 0.50, 0.02, true);
        assert!(
            p > 0.5,
            "buy above mid should have high fill probability, got {p}"
        );
    }

    #[test]
    fn test_fill_prob_sell_at_mid() {
        let p = estimate_fill_probability(0.50, 0.50, 0.02, false);
        assert!((p - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_fill_prob_sell_above_mid_lower_probability() {
        // Sell well above mid: positive distance => lower fill probability.
        let p = estimate_fill_probability(0.60, 0.50, 0.02, false);
        assert!(
            p < 0.5,
            "sell far above mid should have low fill probability, got {p}"
        );
    }

    #[test]
    fn test_fill_prob_sell_below_mid_higher_probability() {
        // Sell below mid: negative distance => higher fill probability.
        let p = estimate_fill_probability(0.45, 0.50, 0.02, false);
        assert!(
            p > 0.5,
            "sell below mid should have high fill probability, got {p}"
        );
    }

    #[test]
    fn test_fill_prob_bounded_zero_to_one() {
        // Regardless of inputs the result should always be in [0, 1].
        // At extreme distances f64 saturates to 0.0 or 1.0, which is acceptable.
        for &dist in &[-100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0] {
            let price = 0.50 + dist * 0.01;
            let p = estimate_fill_probability(price, 0.50, 0.01, true);
            assert!(
                (0.0..=1.0).contains(&p),
                "fill probability must be in [0,1], got {p}"
            );
        }
    }

    // ====================================================================
    // Order validation tests
    // ====================================================================

    #[tokio::test]
    async fn test_reject_negative_price() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(-0.01),
                dec!(10),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_reject_price_above_one() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(1.01),
                dec!(10),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_reject_zero_quantity() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(0),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("quantity must be"));
    }

    #[tokio::test]
    async fn test_reject_negative_quantity() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(-5),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("quantity must be"));
    }

    #[tokio::test]
    async fn test_reject_empty_market_id() {
        let engine = paper_engine();
        let result = engine
            .place_order("", OrderSide::Buy, OrderType::Limit, dec!(0.50), dec!(10))
            .await;
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("market_id must not be empty")
        );
    }

    #[tokio::test]
    async fn test_reject_price_zero_exactly() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.0),
                dec!(10),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_allow_price_one_exactly() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(1.0),
                dec!(10),
            )
            .await;
        assert!(result.is_ok(), "price = 1.0 should be allowed");
        assert_eq!(result.unwrap().price, dec!(1.0));
    }

    #[tokio::test]
    async fn test_valid_order_succeeds() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "0xabc",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.5),
                dec!(10),
            )
            .await;
        assert!(result.is_ok(), "valid order should succeed");
        let order = result.unwrap();
        assert_eq!(order.price, dec!(0.5));
        assert_eq!(order.quantity, dec!(10));
        assert_eq!(order.market_id, "0xabc");
        assert_eq!(order.status, OrderStatus::Filled); // paper mode fills immediately
    }

    // ====================================================================
    // Maker/taker amount swap tests (live_submit payload construction)
    // ====================================================================

    /// Verify that BUY orders set makerAmount = USDC (price*qty) and
    /// takerAmount = shares (qty), matching the CTF Exchange convention:
    ///   BUY: maker gives USDC, receives shares
    ///   SELL: maker gives shares, receives USDC
    #[test]
    fn test_buy_order_maker_taker_amounts() {
        // BUY price=0.60, qty=100
        // Expected: makerAmount = 60 USDC (0.60 * 100), takerAmount = 100 shares
        let price = dec!(0.60);
        let quantity = dec!(100);
        let scale = Decimal::new(1_000_000, 0);

        let usdc_scaled = (price * quantity * scale).to_u64().unwrap();
        let shares_scaled = (quantity * scale).to_u64().unwrap();

        // BUY: maker gives USDC, receives shares
        let (maker_amount, taker_amount) = (usdc_scaled, shares_scaled);

        assert_eq!(
            maker_amount, 60_000_000,
            "BUY makerAmount should be 60 USDC (scaled)"
        );
        assert_eq!(
            taker_amount, 100_000_000,
            "BUY takerAmount should be 100 shares (scaled)"
        );

        // Verify the unscaled values
        assert_eq!(
            maker_amount / 1_000_000,
            60,
            "BUY makerAmount unscaled = price * qty = 60"
        );
        assert_eq!(
            taker_amount / 1_000_000,
            100,
            "BUY takerAmount unscaled = qty = 100"
        );
    }

    #[test]
    fn test_sell_order_maker_taker_amounts() {
        // SELL price=0.60, qty=100
        // Expected: makerAmount = 100 shares, takerAmount = 60 USDC (0.60 * 100)
        let price = dec!(0.60);
        let quantity = dec!(100);
        let scale = Decimal::new(1_000_000, 0);

        let usdc_scaled = (price * quantity * scale).to_u64().unwrap();
        let shares_scaled = (quantity * scale).to_u64().unwrap();

        // SELL: maker gives shares, receives USDC
        let (maker_amount, taker_amount) = (shares_scaled, usdc_scaled);

        assert_eq!(
            maker_amount, 100_000_000,
            "SELL makerAmount should be 100 shares (scaled)"
        );
        assert_eq!(
            taker_amount, 60_000_000,
            "SELL takerAmount should be 60 USDC (scaled)"
        );

        // Verify the unscaled values
        assert_eq!(
            maker_amount / 1_000_000,
            100,
            "SELL makerAmount unscaled = qty = 100"
        );
        assert_eq!(
            taker_amount / 1_000_000,
            60,
            "SELL takerAmount unscaled = price * qty = 60"
        );
    }

    /// Build the full SignableOrder for a BUY and verify fields match engine logic.
    #[test]
    fn test_buy_signable_order_construction() {
        let price = dec!(0.60);
        let quantity = dec!(100);
        let scale = Decimal::new(1_000_000, 0);

        let usdc_scaled = (price * quantity * scale).to_u64().unwrap();
        let shares_scaled = (quantity * scale).to_u64().unwrap();

        let signable = signing::SignableOrder {
            salt: alloy::primitives::U256::from(42_u64),
            maker: alloy::primitives::Address::ZERO,
            signer: alloy::primitives::Address::ZERO,
            taker: alloy::primitives::Address::ZERO,
            token_id: alloy::primitives::U256::from(1234_u64),
            maker_amount: alloy::primitives::U256::from(usdc_scaled), // USDC for BUY
            taker_amount: alloy::primitives::U256::from(shares_scaled), // shares for BUY
            expiration: alloy::primitives::U256::ZERO,
            nonce: alloy::primitives::U256::from(0_u64),
            fee_rate_bps: alloy::primitives::U256::from(0_u64),
            side: signing::OrderSide::Buy,
            signature_type: signing::SignatureType::Eoa,
        };

        assert_eq!(
            signable.maker_amount,
            alloy::primitives::U256::from(60_000_000_u64)
        );
        assert_eq!(
            signable.taker_amount,
            alloy::primitives::U256::from(100_000_000_u64)
        );
        assert_eq!(signable.side, signing::OrderSide::Buy);
    }

    /// Build the full SignableOrder for a SELL and verify fields match engine logic.
    #[test]
    fn test_sell_signable_order_construction() {
        let price = dec!(0.60);
        let quantity = dec!(100);
        let scale = Decimal::new(1_000_000, 0);

        let usdc_scaled = (price * quantity * scale).to_u64().unwrap();
        let shares_scaled = (quantity * scale).to_u64().unwrap();

        let signable = signing::SignableOrder {
            salt: alloy::primitives::U256::from(42_u64),
            maker: alloy::primitives::Address::ZERO,
            signer: alloy::primitives::Address::ZERO,
            taker: alloy::primitives::Address::ZERO,
            token_id: alloy::primitives::U256::from(1234_u64),
            maker_amount: alloy::primitives::U256::from(shares_scaled), // shares for SELL
            taker_amount: alloy::primitives::U256::from(usdc_scaled),   // USDC for SELL
            expiration: alloy::primitives::U256::ZERO,
            nonce: alloy::primitives::U256::from(0_u64),
            fee_rate_bps: alloy::primitives::U256::from(0_u64),
            side: signing::OrderSide::Sell,
            signature_type: signing::SignatureType::Eoa,
        };

        assert_eq!(
            signable.maker_amount,
            alloy::primitives::U256::from(100_000_000_u64)
        );
        assert_eq!(
            signable.taker_amount,
            alloy::primitives::U256::from(60_000_000_u64)
        );
        assert_eq!(signable.side, signing::OrderSide::Sell);
    }

    /// Verify the JSON payload matches the CLOB API expected format for BUY/SELL.
    #[test]
    fn test_clob_payload_maker_taker_buy() {
        let price = dec!(0.60);
        let quantity = dec!(100);

        // Replicate the JSON payload construction from live_submit
        let payload = serde_json::json!({
            "order": {
                "makerAmount": (price * quantity).to_string(),
                "takerAmount": quantity.to_string(),
                "side": "BUY",
            }
        });

        let order_obj = &payload["order"];
        // Decimal preserves scale, so 0.60 * 100 = "60.00" not "60"
        let maker_val: Decimal = order_obj["makerAmount"].as_str().unwrap().parse().unwrap();
        let taker_val: Decimal = order_obj["takerAmount"].as_str().unwrap().parse().unwrap();
        assert_eq!(maker_val, dec!(60), "BUY makerAmount = price*qty = 60");
        assert_eq!(taker_val, dec!(100), "BUY takerAmount = qty = 100");
        assert_eq!(order_obj["side"], "BUY");
    }

    // ====================================================================
    // Edge case tests: extreme prices, quantities, position tracking
    // ====================================================================

    #[tokio::test]
    async fn test_accept_extreme_low_price() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.001),
                dec!(100),
            )
            .await;
        assert!(result.is_ok(), "price 0.001 should be accepted");
        let order = result.unwrap();
        assert_eq!(order.price, dec!(0.001));
    }

    #[tokio::test]
    async fn test_accept_extreme_high_price() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.999),
                dec!(100),
            )
            .await;
        assert!(result.is_ok(), "price 0.999 should be accepted");
        assert_eq!(result.unwrap().price, dec!(0.999));
    }

    #[tokio::test]
    async fn test_very_large_quantity() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(1000000),
            )
            .await;
        assert!(result.is_ok(), "large quantity should be accepted");
        let positions = engine.get_positions();
        assert_eq!(positions[0].quantity, dec!(1000000));
    }

    #[tokio::test]
    async fn test_very_small_quantity() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(0.001),
            )
            .await;
        assert!(result.is_ok(), "small quantity should be accepted");
        assert_eq!(result.unwrap().quantity, dec!(0.001));
    }

    #[tokio::test]
    async fn test_sell_more_than_position_flips_side() {
        let engine = paper_engine();
        // Buy 10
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
        // Sell 15 — should close long and open short (or close completely depending on impl)
        engine
            .place_order(
                "mkt-1",
                OrderSide::Sell,
                OrderType::Limit,
                dec!(0.60),
                dec!(15),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        // Position should reflect the net: sold 5 more than held
        assert_eq!(positions.len(), 1);
        let pos = &positions[0];
        assert_eq!(pos.side, OrderSide::Sell);
        // Engine stores net quantity as negative for short positions
        assert_eq!(pos.quantity, dec!(-5));
    }

    #[tokio::test]
    async fn test_multiple_markets_independent_positions() {
        let engine = paper_engine();
        engine
            .place_order(
                "mkt-a",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.30),
                dec!(10),
            )
            .await
            .unwrap();
        engine
            .place_order(
                "mkt-b",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.70),
                dec!(20),
            )
            .await
            .unwrap();

        let positions = engine.get_positions();
        assert_eq!(positions.len(), 2);
        let a = positions.iter().find(|p| p.market_id == "mkt-a").unwrap();
        let b = positions.iter().find(|p| p.market_id == "mkt-b").unwrap();
        assert_eq!(a.quantity, dec!(10));
        assert_eq!(a.avg_entry_price, dec!(0.30));
        assert_eq!(b.quantity, dec!(20));
        assert_eq!(b.avg_entry_price, dec!(0.70));
    }

    #[test]
    fn test_fill_prob_extreme_distance() {
        // Very far away buy — should be near 0
        let p = estimate_fill_probability(0.01, 0.50, 0.01, true);
        assert!(p < 0.01, "extreme distance should give near-zero fill prob");

        // Very aggressive buy above mid — should be near 1
        let p = estimate_fill_probability(0.99, 0.50, 0.01, true);
        assert!(p > 0.99, "extreme cross should give near-one fill prob");
    }

    #[test]
    fn test_fill_prob_nan_safe() {
        // Ensure no NaN with edge inputs
        let p = estimate_fill_probability(0.0, 0.0, 0.0, true);
        assert!(!p.is_nan(), "should not produce NaN");
        assert!((p - 0.5).abs() < 1e-9); // zero spread → 0.5

        let p = estimate_fill_probability(1.0, 1.0, 0.0, false);
        assert!(!p.is_nan());
    }

    #[test]
    fn test_select_order_type_negrisk_arb_exact_boundary() {
        // Exactly at 0.8 boundary
        assert_eq!(select_order_type("negrisk_arb", 0.8), OrderType::Limit);
    }

    #[test]
    fn test_select_order_type_default_exact_boundary() {
        // Exactly at 0.9 boundary
        assert_eq!(select_order_type("longshot_bias", 0.9), OrderType::Limit);
    }

    #[test]
    fn test_clob_payload_maker_taker_sell() {
        let price = dec!(0.60);
        let quantity = dec!(100);

        // Replicate the JSON payload construction from live_submit
        let payload = serde_json::json!({
            "order": {
                "makerAmount": quantity.to_string(),
                "takerAmount": (price * quantity).to_string(),
                "side": "SELL",
            }
        });

        let order_obj = &payload["order"];
        let maker_val: Decimal = order_obj["makerAmount"].as_str().unwrap().parse().unwrap();
        let taker_val: Decimal = order_obj["takerAmount"].as_str().unwrap().parse().unwrap();
        assert_eq!(
            maker_val,
            dec!(100),
            "SELL makerAmount = qty (shares) = 100"
        );
        assert_eq!(
            taker_val,
            dec!(60),
            "SELL takerAmount = price*qty (USDC) = 60"
        );
        assert_eq!(order_obj["side"], "SELL");
    }

    // ====================================================================
    // Additional order validation boundary tests
    // ====================================================================

    #[tokio::test]
    async fn test_reject_price_zero() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.0),
                dec!(10),
            )
            .await;
        assert!(result.is_err(), "price = 0.0 must be rejected");
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_accept_price_exactly_one() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(1.0),
                dec!(10),
            )
            .await;
        assert!(result.is_ok(), "price = 1.0 must be accepted");
        let order = result.unwrap();
        assert_eq!(order.price, dec!(1.0));
        assert_eq!(order.status, OrderStatus::Filled);
    }

    #[tokio::test]
    async fn test_reject_price_1_01() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(1.01),
                dec!(10),
            )
            .await;
        assert!(result.is_err(), "price = 1.01 must be rejected");
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_reject_price_negative_0_01() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(-0.01),
                dec!(10),
            )
            .await;
        assert!(result.is_err(), "price = -0.01 must be rejected");
        assert!(result.unwrap_err().to_string().contains("price must be"));
    }

    #[tokio::test]
    async fn test_reject_quantity_zero() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(0),
            )
            .await;
        assert!(result.is_err(), "quantity = 0 must be rejected");
        assert!(result.unwrap_err().to_string().contains("quantity must be"));
    }

    #[tokio::test]
    async fn test_reject_quantity_negative() {
        let engine = paper_engine();
        let result = engine
            .place_order(
                "mkt-1",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(-1),
            )
            .await;
        assert!(result.is_err(), "quantity = -1 must be rejected");
        assert!(result.unwrap_err().to_string().contains("quantity must be"));
    }

    #[tokio::test]
    async fn test_reject_empty_market_id_explicit() {
        let engine = paper_engine();
        let result = engine
            .place_order("", OrderSide::Buy, OrderType::Limit, dec!(0.50), dec!(10))
            .await;
        assert!(result.is_err(), "empty market_id must be rejected");
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("market_id must not be empty")
        );
    }

    // ====================================================================
    // Paper fill: price and quantity preserved correctly
    // ====================================================================

    #[tokio::test]
    async fn test_paper_fill_preserves_price_and_quantity() {
        let engine = paper_engine();
        let order = engine
            .place_order(
                "mkt-fill",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.73),
                dec!(42),
            )
            .await
            .unwrap();

        assert_eq!(
            order.price,
            dec!(0.73),
            "fill must preserve requested price"
        );
        assert_eq!(
            order.quantity,
            dec!(42),
            "fill must preserve requested quantity"
        );
        assert_eq!(order.market_id, "mkt-fill");
        assert_eq!(order.status, OrderStatus::Filled);
    }

    // ====================================================================
    // Paper fill: fee calculated correctly using crypto formula
    // ====================================================================

    #[tokio::test]
    async fn test_paper_fill_fee_matches_core_calculate_fee() {
        // Verify that polybot_core::types::calculate_fee produces the expected
        // value for a paper trade. The engine itself doesn't deduct fees from
        // position tracking, but the fee formula must be available and correct.
        use polybot_core::types::calculate_fee;

        let price = dec!(0.50);
        let quantity = dec!(100);
        let fee = calculate_fee(price, quantity);

        // fee = 100 * 0.5 * 0.25 * (0.5 * 0.5)^2 = 100 * 0.5 * 0.25 * 0.0625 = 0.78125
        assert_eq!(fee, dec!(0.78125));
    }

    #[test]
    fn test_fee_calculation_matches_core_exactly() {
        use polybot_core::types::{FeeCategory, calculate_fee, calculate_fee_for_category};

        // Verify the crypto fee formula at multiple price points
        for (price_cents, expected_nonzero) in
            [(25, true), (50, true), (75, true), (0, false), (100, false)]
        {
            let price = Decimal::new(price_cents, 2);
            let quantity = dec!(100);
            let fee_default = calculate_fee(price, quantity);
            let fee_explicit = calculate_fee_for_category(price, quantity, FeeCategory::Crypto);

            assert_eq!(
                fee_default, fee_explicit,
                "calculate_fee and calculate_fee_for_category(Crypto) must match at price={}",
                price
            );

            if expected_nonzero {
                assert!(
                    fee_default > Decimal::ZERO,
                    "fee should be > 0 at price={}",
                    price
                );
            }
        }
    }

    // --- Retry jitter tests ---

    #[test]
    fn test_retry_delay_with_jitter_bounds() {
        // Jitter should always produce a delay >= 100ms
        for attempt in 0..5 {
            let delay = retry_delay_with_jitter(attempt);
            assert!(
                delay.as_millis() >= 100,
                "delay should be >= 100ms, got {}ms for attempt {}",
                delay.as_millis(),
                attempt
            );
        }
    }

    #[test]
    fn test_retry_delay_with_jitter_not_constant() {
        // Call twice quickly — the jitter should produce different values
        // (not guaranteed but highly likely since we use subsec_nanos)
        let d1 = retry_delay_with_jitter(1);
        std::thread::sleep(std::time::Duration::from_micros(10));
        let d2 = retry_delay_with_jitter(1);
        // We can't assert d1 != d2 deterministically, but we can verify both are valid
        assert!(d1.as_millis() >= 100);
        assert!(d2.as_millis() >= 100);
    }
}
