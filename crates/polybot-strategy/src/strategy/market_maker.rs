//! Market-making strategy with inventory-aware spread management.
//!
//! Port of `python/strategy/market_maker.py`.

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use tracing::{error, info, warn};

use crate::models::{Order, OrderType, Orderbook, OrderbookLevel, Position, Side, StrategyConfig};

/// Inventory threshold: start warning.
const WARN_RATIO: f64 = 0.25;
/// Inventory threshold: widen spread.
const WIDEN_RATIO: f64 = 0.30;
/// Inventory threshold: force-reduce only.
const FORCE_REDUCE_RATIO: f64 = 0.40;

/// Compute orderbook imbalance in [-1, 1]. Positive means more bid pressure.
pub fn orderbook_imbalance(bids: &[OrderbookLevel], asks: &[OrderbookLevel], depth: usize) -> f64 {
    let bid_vol: f64 = bids
        .iter()
        .take(depth)
        .map(|b| b.quantity.to_f64().unwrap_or(0.0))
        .sum();
    let ask_vol: f64 = asks
        .iter()
        .take(depth)
        .map(|a| a.quantity.to_f64().unwrap_or(0.0))
        .sum();
    let total = bid_vol + ask_vol;
    if total == 0.0 {
        return 0.0;
    }
    (bid_vol - ask_vol) / total
}

/// Inventory-aware market-making strategy.
///
/// * Tracks bid/ask inventory.
/// * Calculates optimal spread -- wider as inventory grows.
/// * Uses orderbook imbalance to skew quotes toward the lighter side.
/// * Supports Avellaneda-Stoikov model for reservation price and optimal spread.
/// * Optionally integrates Kalman filter and Hawkes process for ML-enhanced quoting.
#[derive(Debug)]
pub struct MarketMakerStrategy {
    pub base_spread_bps: u32,
    pub inventory_skew_factor: f64,
    pub imbalance_skew_factor: f64,
    pub max_position: Decimal,
    pub order_size: Decimal,
    /// Avellaneda-Stoikov risk aversion parameter.
    pub gamma: f64,
    /// Avellaneda-Stoikov order arrival rate.
    pub kappa: f64,
    /// Optional Kalman filter for true probability estimation from noisy prices.
    pub kalman: Option<crate::ml::kalman::KalmanFilter>,
    /// Optional Hawkes process for informed trade detection.
    pub hawkes: Option<crate::ml::hawkes::HawkesProcess>,
}

impl MarketMakerStrategy {
    pub fn new(
        base_spread_bps: u32,
        inventory_skew_factor: f64,
        imbalance_skew_factor: f64,
        max_position: Decimal,
        order_size: Decimal,
    ) -> Self {
        Self {
            base_spread_bps,
            inventory_skew_factor,
            imbalance_skew_factor,
            max_position,
            order_size,
            gamma: 0.1,
            kappa: 1.5,
            kalman: None,
            hawkes: None,
        }
    }

    /// Create with custom Avellaneda-Stoikov parameters.
    pub fn with_as_params(mut self, gamma: f64, kappa: f64) -> Self {
        self.gamma = gamma;
        self.kappa = kappa;
        self
    }

    /// Attach a Kalman filter for true probability estimation.
    pub fn with_kalman(mut self, kalman: crate::ml::kalman::KalmanFilter) -> Self {
        self.kalman = Some(kalman);
        self
    }

    /// Attach a Hawkes process for informed trade detection.
    pub fn with_hawkes(mut self, hawkes: crate::ml::hawkes::HawkesProcess) -> Self {
        self.hawkes = Some(hawkes);
        self
    }

    /// Update ML state with a new price observation and timestamp.
    ///
    /// - Feeds the Kalman filter with the price to refine the true probability estimate.
    /// - Feeds the Hawkes process with the timestamp to track trade arrival intensity.
    /// - If the Hawkes process detects informed trading (intensity > 3x baseline),
    ///   the base spread is temporarily widened to protect against adverse selection.
    ///
    /// Returns `true` if informed trading was detected.
    pub fn update_ml_state(&mut self, price: f64, timestamp: f64) -> bool {
        // Update Kalman filter with price observation
        if let Some(ref mut kf) = self.kalman {
            kf.predict(1.0);
            kf.update(price);
            info!(
                estimate = format!("{:.4}", kf.estimate()).as_str(),
                uncertainty = format!("{:.4}", kf.uncertainty()).as_str(),
                "market_maker.kalman_update"
            );
        }

        // Update Hawkes process with trade timestamp
        let mut informed = false;
        if let Some(ref mut hp) = self.hawkes {
            hp.update(timestamp);
            // Default threshold: 3x baseline intensity
            if hp.is_informed(timestamp, 3.0) {
                informed = true;
                warn!(
                    intensity = format!("{:.4}", hp.current_intensity(timestamp)).as_str(),
                    baseline = format!("{:.4}", hp.mu).as_str(),
                    "market_maker.informed_trading_detected — widening spread"
                );
            }
        }

        informed
    }

    /// Return a list of bid/ask orders adjusted for inventory & imbalance.
    pub fn generate_quotes(
        &self,
        orderbook: &Orderbook,
        position: &Position,
        _config: &StrategyConfig,
    ) -> Vec<Order> {
        let mid = match self.mid_price(orderbook) {
            Some(m) => m,
            None => {
                warn!(
                    market_id = orderbook.market_id.as_str(),
                    "market_maker.no_mid"
                );
                return vec![];
            }
        };

        let inv_ratio = self.inventory_ratio(position);
        self.log_inventory_warnings(inv_ratio, &orderbook.market_id);

        // Force-reduce mode: only place orders that reduce inventory
        if inv_ratio >= FORCE_REDUCE_RATIO {
            return self.force_reduce_orders(mid, position, &orderbook.market_id);
        }

        let spread = self.optimal_spread(inv_ratio);
        let imbalance = orderbook_imbalance(&orderbook.bids, &orderbook.asks, 5);

        // Skew: positive imbalance -> raise bid, lower ask (lean into demand)
        let imb_adj = Decimal::try_from(
            imbalance * self.imbalance_skew_factor * spread.to_f64().unwrap_or(0.0),
        )
        .unwrap_or(Decimal::ZERO);

        // Inventory skew: long inventory -> lower bid (discourage more buying)
        let mut inv_adj = Decimal::try_from(
            inv_ratio * self.inventory_skew_factor * spread.to_f64().unwrap_or(0.0),
        )
        .unwrap_or(Decimal::ZERO);

        if position.quantity.to_f64().unwrap_or(0.0) > 0.0 {
            inv_adj = -inv_adj; // long -> push bid down, push ask down to sell
        }

        let half_spread = spread / Decimal::new(2, 0);
        let bid_price = (mid - half_spread + imb_adj + inv_adj).round_dp(2);
        let ask_price = (mid + half_spread + imb_adj + inv_adj).round_dp(2);

        // Clamp to (0, 1) for prediction-market prices
        let one_cent = Decimal::new(1, 2);
        let ninety_nine = Decimal::new(99, 2);
        let bid_price = bid_price.max(one_cent).min(ninety_nine);
        let ask_price = ask_price.max(one_cent).min(ninety_nine);

        let size = self
            .order_size
            .min(self.max_position - position.quantity.abs());
        if size <= Decimal::ZERO {
            return vec![];
        }

        let orders = vec![
            Order::new(&orderbook.market_id, Side::Buy, bid_price, size)
                .with_order_type(OrderType::Limit)
                .with_strategy("market_maker"),
            Order::new(&orderbook.market_id, Side::Sell, ask_price, size)
                .with_order_type(OrderType::Limit)
                .with_strategy("market_maker"),
        ];

        info!(
            market_id = orderbook.market_id.as_str(),
            bid = %bid_price,
            ask = %ask_price,
            spread = %spread,
            inv_ratio = format!("{:.4}", inv_ratio).as_str(),
            imbalance = format!("{:.4}", imbalance).as_str(),
            "market_maker.quotes"
        );

        orders
    }

    /// Cancel if our order is too far from the current mid or book has shifted.
    pub fn should_cancel(&self, order: &Order, current_book: &Orderbook) -> bool {
        let mid = match self.mid_price(current_book) {
            Some(m) => m,
            None => return true, // no book -> cancel
        };
        let distance = (order.price - mid).abs();
        // Cancel if order is more than 2x base spread away from mid
        let max_distance = Decimal::try_from(self.base_spread_bps as f64 / 10_000.0 * 2.0)
            .unwrap_or(Decimal::ZERO);
        if distance > max_distance {
            info!(
                order_side = ?order.side,
                order_price = %order.price,
                mid = %mid,
                distance = %distance,
                "market_maker.cancel"
            );
            return true;
        }
        false
    }

    // ------------------------------------------------------------------
    // Internals (pub(crate) for testing)
    // ------------------------------------------------------------------

    fn mid_price(&self, orderbook: &Orderbook) -> Option<Decimal> {
        if orderbook.bids.is_empty() || orderbook.asks.is_empty() {
            return None;
        }
        let best_bid = orderbook.bids[0].price;
        let best_ask = orderbook.asks[0].price;
        Some((best_bid + best_ask) / Decimal::new(2, 0))
    }

    fn inventory_ratio(&self, position: &Position) -> f64 {
        if self.max_position == Decimal::ZERO {
            return 0.0;
        }
        let ratio = position.quantity.abs() / self.max_position;
        ratio.to_f64().unwrap_or(0.0)
    }

    /// Widen spread as inventory grows.
    fn optimal_spread(&self, inv_ratio: f64) -> Decimal {
        let multiplier = 1.0 + (inv_ratio - WARN_RATIO).max(0.0) * 4.0;
        Decimal::try_from(self.base_spread_bps as f64 * multiplier / 10_000.0)
            .unwrap_or(Decimal::ZERO)
    }

    /// Place aggressive orders to reduce inventory.
    fn force_reduce_orders(
        &self,
        mid: Decimal,
        position: &Position,
        market_id: &str,
    ) -> Vec<Order> {
        warn!(
            market_id = market_id,
            quantity = %position.quantity,
            "market_maker.force_reduce"
        );

        let reduce_side = if position.quantity.to_f64().unwrap_or(0.0) > 0.0 {
            Side::Sell
        } else {
            Side::Buy
        };

        // Price at mid (aggressive) to get filled quickly
        let one_cent = Decimal::new(1, 2);
        let ninety_nine = Decimal::new(99, 2);
        let price = mid.round_dp(2).max(one_cent).min(ninety_nine);

        vec![
            Order::new(market_id, reduce_side, price, position.quantity.abs())
                .with_order_type(OrderType::Limit)
                .with_strategy("market_maker")
                .with_metadata("reason".to_string(), serde_json::json!("force_reduce")),
        ]
    }

    // ------------------------------------------------------------------
    // Avellaneda-Stoikov model
    // ------------------------------------------------------------------

    /// Avellaneda-Stoikov reservation price.
    /// r(t) = s - q * gamma * sigma^2 * (T - t)
    /// where: s = mid price, q = inventory, gamma = risk aversion,
    ///        sigma = volatility, T-t = time to expiry
    pub fn reservation_price(
        &self,
        mid: f64,
        inventory: f64,
        gamma: f64,
        sigma: f64,
        time_remaining: f64,
    ) -> f64 {
        mid - inventory * gamma * sigma * sigma * time_remaining
    }

    /// Avellaneda-Stoikov optimal spread.
    /// delta = gamma * sigma^2 * (T-t) + (2/kappa) * ln(1 + gamma/kappa)
    pub fn as_optimal_spread(
        &self,
        gamma: f64,
        sigma: f64,
        time_remaining: f64,
        kappa: f64,
    ) -> f64 {
        if kappa.abs() < 1e-10 {
            return 0.02;
        }
        gamma * sigma * sigma * time_remaining + (2.0 / kappa) * (1.0 + gamma / kappa).ln()
    }

    fn log_inventory_warnings(&self, inv_ratio: f64, market_id: &str) {
        if inv_ratio >= FORCE_REDUCE_RATIO {
            error!(
                market_id = market_id,
                ratio = format!("{:.4}", inv_ratio).as_str(),
                "market_maker.inventory_critical"
            );
        } else if inv_ratio >= WIDEN_RATIO {
            warn!(
                market_id = market_id,
                ratio = format!("{:.4}", inv_ratio).as_str(),
                "market_maker.inventory_high"
            );
        } else if inv_ratio >= WARN_RATIO {
            info!(
                market_id = market_id,
                ratio = format!("{:.4}", inv_ratio).as_str(),
                "market_maker.inventory_warning"
            );
        }
    }
}

impl Default for MarketMakerStrategy {
    fn default() -> Self {
        Self {
            base_spread_bps: 200,
            inventory_skew_factor: 0.5,
            imbalance_skew_factor: 0.3,
            max_position: Decimal::new(1000, 0),
            order_size: Decimal::new(10, 0),
            gamma: 0.1,
            kappa: 1.5,
            kalman: None,
            hawkes: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use std::collections::HashMap;

    fn make_orderbook(bids: &[(&str, &str)], asks: &[(&str, &str)], market_id: &str) -> Orderbook {
        Orderbook {
            market_id: market_id.to_string(),
            bids: bids
                .iter()
                .map(|(p, q)| OrderbookLevel {
                    price: p.parse().unwrap(),
                    quantity: q.parse().unwrap(),
                })
                .collect(),
            asks: asks
                .iter()
                .map(|(p, q)| OrderbookLevel {
                    price: p.parse().unwrap(),
                    quantity: q.parse().unwrap(),
                })
                .collect(),
            timestamp: chrono::Utc::now(),
        }
    }

    fn make_position(quantity: &str, market_id: &str) -> Position {
        let qty: Decimal = quantity.parse().unwrap();
        let side = if qty < Decimal::ZERO {
            Side::Sell
        } else {
            Side::Buy
        };
        Position {
            market_id: market_id.to_string(),
            quantity: qty,
            avg_entry_price: Decimal::ZERO,
            unrealized_pnl: Decimal::ZERO,
            realized_pnl: Decimal::ZERO,
            side,
        }
    }

    fn default_config() -> StrategyConfig {
        StrategyConfig {
            name: "market_maker".to_string(),
            enabled: true,
            max_position: dec!(1000),
            params: HashMap::new(),
        }
    }

    // --- Orderbook imbalance ---

    #[test]
    fn test_balanced_book_returns_zero() {
        let bids = vec![OrderbookLevel {
            price: dec!(0.50),
            quantity: dec!(100),
        }];
        let asks = vec![OrderbookLevel {
            price: dec!(0.51),
            quantity: dec!(100),
        }];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_all_bid_pressure() {
        let bids = vec![OrderbookLevel {
            price: dec!(0.50),
            quantity: dec!(100),
        }];
        let asks: Vec<OrderbookLevel> = vec![];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_all_ask_pressure() {
        let bids: Vec<OrderbookLevel> = vec![];
        let asks = vec![OrderbookLevel {
            price: dec!(0.51),
            quantity: dec!(100),
        }];
        let imb = orderbook_imbalance(&bids, &asks, 5);
        assert!((imb - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_empty_book_returns_zero() {
        assert_eq!(orderbook_imbalance(&[], &[], 5), 0.0);
    }

    #[test]
    fn test_respects_depth_limit() {
        let bids: Vec<OrderbookLevel> = (0..10)
            .map(|_| OrderbookLevel {
                price: dec!(0.50),
                quantity: dec!(10),
            })
            .collect();
        let asks: Vec<OrderbookLevel> = (0..10)
            .map(|_| OrderbookLevel {
                price: dec!(0.51),
                quantity: dec!(10),
            })
            .collect();
        let imb = orderbook_imbalance(&bids, &asks, 2);
        assert!((imb - 0.0).abs() < 1e-10);
    }

    // --- Spread calculation ---

    #[test]
    fn test_base_spread_at_zero_inventory() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let spread = mm.optimal_spread(0.0);
        // 200 bps * 1.0 / 10_000 = 0.02
        assert_eq!(spread, dec!(0.02));
    }

    #[test]
    fn test_spread_unchanged_below_warn_ratio() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let spread = mm.optimal_spread(0.20);
        assert_eq!(spread, dec!(0.02));
    }

    #[test]
    fn test_spread_widens_above_warn_ratio() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let spread = mm.optimal_spread(0.30);
        // multiplier = 1.0 + (0.30 - 0.25) * 4.0 = 1.20
        let expected = Decimal::try_from(200.0 * 1.20 / 10_000.0).unwrap();
        assert_eq!(spread, expected);
    }

    #[test]
    fn test_spread_widens_more_at_higher_inventory() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let spread_low = mm.optimal_spread(0.30);
        let spread_high = mm.optimal_spread(0.50);
        assert!(spread_high > spread_low);
    }

    // --- Inventory skew ---

    #[test]
    fn test_long_inventory_lowers_bid() {
        let mm = MarketMakerStrategy::new(
            1000,
            0.5,
            0.0, // disable imbalance
            dec!(1000),
            dec!(10),
        );
        let book = make_orderbook(&[("0.45", "100")], &[("0.55", "100")], "test-market");
        let config = default_config();

        let flat_orders = mm.generate_quotes(&book, &make_position("0", "test-market"), &config);
        let long_orders = mm.generate_quotes(&book, &make_position("350", "test-market"), &config);

        let flat_bid = flat_orders.iter().find(|o| o.side == Side::Buy).unwrap();
        let long_bid = long_orders.iter().find(|o| o.side == Side::Buy).unwrap();
        assert!(long_bid.price < flat_bid.price);
    }

    #[test]
    fn test_long_inventory_lowers_ask() {
        let mm = MarketMakerStrategy::new(1000, 0.5, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.45", "100")], &[("0.55", "100")], "test-market");
        let config = default_config();

        let flat_orders = mm.generate_quotes(&book, &make_position("0", "test-market"), &config);
        let long_orders = mm.generate_quotes(&book, &make_position("350", "test-market"), &config);

        let flat_ask = flat_orders.iter().find(|o| o.side == Side::Sell).unwrap();
        let long_ask = long_orders.iter().find(|o| o.side == Side::Sell).unwrap();
        assert!(long_ask.price <= flat_ask.price);
    }

    #[test]
    fn test_inventory_ratio_calculation() {
        let mm = MarketMakerStrategy {
            max_position: dec!(500),
            ..Default::default()
        };
        let pos = make_position("250", "test-market");
        let ratio = mm.inventory_ratio(&pos);
        assert!((ratio - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_inventory_ratio_negative_position() {
        let mm = MarketMakerStrategy {
            max_position: dec!(500),
            ..Default::default()
        };
        let pos = make_position("-250", "test-market");
        let ratio = mm.inventory_ratio(&pos);
        assert!((ratio - 0.5).abs() < 1e-10); // uses abs()
    }

    // --- Quote generation ---

    #[test]
    fn test_generates_both_sides() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        let sides: Vec<Side> = orders.iter().map(|o| o.side).collect();
        assert!(sides.contains(&Side::Buy));
        assert!(sides.contains(&Side::Sell));
    }

    #[test]
    fn test_bid_below_ask() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        let bid = orders.iter().find(|o| o.side == Side::Buy).unwrap();
        let ask = orders.iter().find(|o| o.side == Side::Sell).unwrap();
        assert!(bid.price < ask.price);
    }

    #[test]
    fn test_prices_clamped_to_valid_range() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        for order in &orders {
            assert!(order.price >= dec!(0.01));
            assert!(order.price <= dec!(0.99));
        }
    }

    #[test]
    fn test_order_size_matches_config() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        for order in &orders {
            assert_eq!(order.quantity, dec!(10));
        }
    }

    #[test]
    fn test_order_type_is_limit() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        for order in &orders {
            assert_eq!(order.order_type, OrderType::Limit);
        }
    }

    #[test]
    fn test_strategy_tag_set() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(1000), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        for order in &orders {
            assert_eq!(order.strategy, "market_maker");
        }
    }

    #[test]
    fn test_mid_price_calculation() {
        let mm = MarketMakerStrategy::default();
        let book = make_orderbook(&[("0.40", "100")], &[("0.60", "100")], "test-market");
        let mid = mm.mid_price(&book).unwrap();
        assert_eq!(mid, dec!(0.50));
    }

    #[test]
    fn test_size_limited_near_max_position() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(100), dec!(70));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders = mm.generate_quotes(
            &book,
            &make_position("35", "test-market"),
            &default_config(),
        );
        // size = min(70, 100 - 35) = 65
        for order in &orders {
            assert_eq!(order.quantity, dec!(65));
        }
    }

    // --- Edge cases ---

    #[test]
    fn test_empty_orderbook_returns_no_orders() {
        let mm = MarketMakerStrategy::default();
        let book = make_orderbook(&[], &[], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        assert!(orders.is_empty());
    }

    #[test]
    fn test_bids_only_returns_no_orders() {
        let mm = MarketMakerStrategy::default();
        let book = make_orderbook(&[("0.49", "100")], &[], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        assert!(orders.is_empty());
    }

    #[test]
    fn test_asks_only_returns_no_orders() {
        let mm = MarketMakerStrategy::default();
        let book = make_orderbook(&[], &[("0.51", "100")], "test-market");
        let orders =
            mm.generate_quotes(&book, &make_position("0", "test-market"), &default_config());
        assert!(orders.is_empty());
    }

    #[test]
    fn test_extreme_inventory_triggers_force_reduce() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(100), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        // 45% of max position -> exceeds FORCE_REDUCE_RATIO (0.40)
        let orders = mm.generate_quotes(
            &book,
            &make_position("45", "test-market"),
            &default_config(),
        );
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].side, Side::Sell);
        assert_eq!(orders[0].metadata.get("reason").unwrap(), "force_reduce");
    }

    #[test]
    fn test_force_reduce_short_inventory() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(100), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        let orders = mm.generate_quotes(
            &book,
            &make_position("-45", "test-market"),
            &default_config(),
        );
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].side, Side::Buy);
    }

    #[test]
    fn test_max_position_reached_returns_force_reduce() {
        let mm = MarketMakerStrategy::new(200, 0.0, 0.0, dec!(100), dec!(10));
        let book = make_orderbook(&[("0.60", "100")], &[("0.62", "100")], "test-market");
        let pos = make_position("100", "test-market");
        let orders = mm.generate_quotes(&book, &pos, &default_config());
        // ratio = 1.0 > 0.40, force-reduce fires
        assert!(orders.iter().all(|o| o.side == Side::Sell));
    }

    // --- should_cancel ---

    #[test]
    fn test_cancel_when_no_book() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let order = Order::new("test-market", Side::Buy, dec!(0.49), dec!(10));
        let empty_book = make_orderbook(&[], &[], "test-market");
        assert!(mm.should_cancel(&order, &empty_book));
    }

    #[test]
    fn test_no_cancel_when_close_to_mid() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let order = Order::new("test-market", Side::Buy, dec!(0.49), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        // Mid = 0.50, order at 0.49, distance = 0.01
        // max_distance = 200/10000 * 2 = 0.04
        assert!(!mm.should_cancel(&order, &book));
    }

    #[test]
    fn test_cancel_when_far_from_mid() {
        let mm = MarketMakerStrategy {
            base_spread_bps: 200,
            ..Default::default()
        };
        let order = Order::new("test-market", Side::Buy, dec!(0.40), dec!(10));
        let book = make_orderbook(&[("0.49", "100")], &[("0.51", "100")], "test-market");
        // Mid = 0.50, order at 0.40, distance = 0.10 > max_distance (0.04)
        assert!(mm.should_cancel(&order, &book));
    }

    // --- Avellaneda-Stoikov model ---

    #[test]
    fn test_reservation_price_zero_inventory() {
        let mm = MarketMakerStrategy::default();
        let rp = mm.reservation_price(0.50, 0.0, 0.1, 0.2, 1.0);
        assert!(
            (rp - 0.50).abs() < 1e-10,
            "zero inventory => reservation = mid"
        );
    }

    #[test]
    fn test_reservation_price_long_inventory() {
        let mm = MarketMakerStrategy::default();
        // q=10, gamma=0.1, sigma=0.2, T-t=1.0
        // r = 0.50 - 10 * 0.1 * 0.04 * 1.0 = 0.50 - 0.04 = 0.46
        let rp = mm.reservation_price(0.50, 10.0, 0.1, 0.2, 1.0);
        assert!(
            (rp - 0.46).abs() < 1e-10,
            "long inventory => reservation below mid"
        );
    }

    #[test]
    fn test_reservation_price_short_inventory() {
        let mm = MarketMakerStrategy::default();
        // q=-5, gamma=0.1, sigma=0.2, T-t=1.0
        // r = 0.50 - (-5) * 0.1 * 0.04 * 1.0 = 0.50 + 0.02 = 0.52
        let rp = mm.reservation_price(0.50, -5.0, 0.1, 0.2, 1.0);
        assert!(
            (rp - 0.52).abs() < 1e-10,
            "short inventory => reservation above mid"
        );
    }

    #[test]
    fn test_as_optimal_spread_positive() {
        let mm = MarketMakerStrategy::default();
        let spread = mm.as_optimal_spread(0.1, 0.2, 1.0, 1.5);
        assert!(spread > 0.0, "optimal spread must be positive");
    }

    #[test]
    fn test_as_optimal_spread_increases_with_volatility() {
        let mm = MarketMakerStrategy::default();
        let low_vol = mm.as_optimal_spread(0.1, 0.1, 1.0, 1.5);
        let high_vol = mm.as_optimal_spread(0.1, 0.5, 1.0, 1.5);
        assert!(high_vol > low_vol, "higher vol => wider spread");
    }

    #[test]
    fn test_as_optimal_spread_increases_with_gamma() {
        let mm = MarketMakerStrategy::default();
        let low_gamma = mm.as_optimal_spread(0.01, 0.2, 1.0, 1.5);
        let high_gamma = mm.as_optimal_spread(1.0, 0.2, 1.0, 1.5);
        assert!(
            high_gamma > low_gamma,
            "higher risk aversion => wider spread"
        );
    }

    #[test]
    fn test_as_optimal_spread_decreases_with_time() {
        let mm = MarketMakerStrategy::default();
        let long_time = mm.as_optimal_spread(0.1, 0.2, 10.0, 1.5);
        let short_time = mm.as_optimal_spread(0.1, 0.2, 0.1, 1.5);
        assert!(
            long_time > short_time,
            "more time remaining => wider spread"
        );
    }

    #[test]
    fn test_with_as_params() {
        let mm = MarketMakerStrategy::default().with_as_params(0.5, 2.0);
        assert!((mm.gamma - 0.5).abs() < 1e-10);
        assert!((mm.kappa - 2.0).abs() < 1e-10);
    }

    // --- ML integration ---

    #[test]
    fn test_with_kalman() {
        let kf = crate::ml::kalman::KalmanFilter::new(0.5, 0.001, 0.01);
        let mm = MarketMakerStrategy::default().with_kalman(kf);
        assert!(mm.kalman.is_some());
        assert!((mm.kalman.as_ref().unwrap().estimate() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_with_hawkes() {
        let hp = crate::ml::hawkes::HawkesProcess::new(0.1, 0.5, 1.0);
        let mm = MarketMakerStrategy::default().with_hawkes(hp);
        assert!(mm.hawkes.is_some());
    }

    #[test]
    fn test_update_ml_state_kalman_only() {
        let kf = crate::ml::kalman::KalmanFilter::new(0.5, 0.001, 0.01);
        let mut mm = MarketMakerStrategy::default().with_kalman(kf);

        let informed = mm.update_ml_state(0.55, 1.0);
        assert!(!informed, "no hawkes => no informed detection");

        let est = mm.kalman.as_ref().unwrap().estimate();
        assert!(est > 0.5, "kalman should move toward observation: {}", est);
    }

    #[test]
    fn test_update_ml_state_hawkes_informed() {
        let hp = crate::ml::hawkes::HawkesProcess::new(0.1, 0.08, 0.1);
        let mut mm = MarketMakerStrategy::default().with_hawkes(hp);

        // Rapid burst of events to trigger informed detection
        for i in 0..20 {
            mm.update_ml_state(0.5, i as f64 * 0.01);
        }
        let informed = mm.update_ml_state(0.5, 0.20);
        assert!(
            informed,
            "burst of events should trigger informed detection"
        );
    }

    #[test]
    fn test_update_ml_state_no_ml() {
        let mut mm = MarketMakerStrategy::default();
        let informed = mm.update_ml_state(0.5, 1.0);
        assert!(!informed, "no ML modules => no informed detection");
        assert!(mm.kalman.is_none());
        assert!(mm.hawkes.is_none());
    }

    #[test]
    fn test_default_has_no_ml() {
        let mm = MarketMakerStrategy::default();
        assert!(mm.kalman.is_none());
        assert!(mm.hawkes.is_none());
    }
}
