//! Inventory manager for market-making strategies.
//!
//! Port of `python/risk/inventory.py`.

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use tracing::{debug, error, info, warn};

use crate::models::Side;

const WARN_RATIO: f64 = 0.25;
const WIDEN_RATIO: f64 = 0.30;
const FORCE_REDUCE_RATIO: f64 = 0.40;

/// Tracks one-sided inventory for market making and emits warnings
/// when thresholds are breached.
#[derive(Debug)]
pub struct InventoryManager {
    pub max_inventory: Decimal,
    long: Decimal,
    short: Decimal,
}

impl InventoryManager {
    pub fn new(max_inventory: Decimal) -> Self {
        Self {
            max_inventory,
            long: Decimal::ZERO,
            short: Decimal::ZERO,
        }
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Record a fill on the given side.
    ///
    /// BUY increases long inventory; SELL increases short inventory.
    pub fn update(&mut self, side: Side, quantity: Decimal) {
        match side {
            Side::Buy => self.long += quantity,
            Side::Sell => self.short += quantity,
        }

        let net = self.net_position();
        let ratio = self.get_ratio();

        debug!(
            side = ?side,
            quantity = %quantity,
            long = %self.long,
            short = %self.short,
            net = %net,
            ratio = format!("{:.4}", ratio).as_str(),
            "inventory.update"
        );

        if ratio >= FORCE_REDUCE_RATIO {
            error!(
                ratio = format!("{:.4}", ratio).as_str(),
                "inventory.force_reduce"
            );
        } else if ratio >= WIDEN_RATIO {
            warn!(ratio = format!("{:.4}", ratio).as_str(), "inventory.widen");
        } else if ratio >= WARN_RATIO {
            info!(ratio = format!("{:.4}", ratio).as_str(), "inventory.warn");
        }
    }

    /// Return the absolute net position as a fraction of max inventory.
    pub fn get_ratio(&self) -> f64 {
        if self.max_inventory == Decimal::ZERO {
            return 0.0;
        }
        let ratio = self.net_position().abs() / self.max_inventory;
        ratio.to_f64().unwrap_or(0.0)
    }

    /// Return `true` if the market maker should widen its spread.
    pub fn should_widen(&self) -> bool {
        self.get_ratio() >= WIDEN_RATIO
    }

    /// Return `true` if inventory is critical and must be reduced.
    pub fn should_force_reduce(&self) -> bool {
        self.get_ratio() >= FORCE_REDUCE_RATIO
    }

    /// Net position (long - short).
    pub fn net_position(&self) -> Decimal {
        self.long - self.short
    }

    /// Long inventory.
    pub fn long_position(&self) -> Decimal {
        self.long
    }

    /// Short inventory.
    pub fn short_position(&self) -> Decimal {
        self.short
    }

    /// Reset all inventory to zero.
    pub fn reset(&mut self) {
        self.long = Decimal::ZERO;
        self.short = Decimal::ZERO;
        info!("inventory.reset");
    }
}

impl Default for InventoryManager {
    fn default() -> Self {
        Self::new(Decimal::new(1000, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    // --- Construction ---

    #[test]
    fn test_default() {
        let im = InventoryManager::default();
        assert_eq!(im.max_inventory, dec!(1000));
        assert_eq!(im.net_position(), dec!(0));
    }

    #[test]
    fn test_custom_max() {
        let im = InventoryManager::new(dec!(500));
        assert_eq!(im.max_inventory, dec!(500));
    }

    // --- Update ---

    #[test]
    fn test_buy_increases_long() {
        let mut im = InventoryManager::default();
        im.update(Side::Buy, dec!(100));
        assert_eq!(im.long_position(), dec!(100));
        assert_eq!(im.short_position(), dec!(0));
        assert_eq!(im.net_position(), dec!(100));
    }

    #[test]
    fn test_sell_increases_short() {
        let mut im = InventoryManager::default();
        im.update(Side::Sell, dec!(50));
        assert_eq!(im.long_position(), dec!(0));
        assert_eq!(im.short_position(), dec!(50));
        assert_eq!(im.net_position(), dec!(-50));
    }

    #[test]
    fn test_multiple_updates() {
        let mut im = InventoryManager::default();
        im.update(Side::Buy, dec!(100));
        im.update(Side::Sell, dec!(30));
        assert_eq!(im.long_position(), dec!(100));
        assert_eq!(im.short_position(), dec!(30));
        assert_eq!(im.net_position(), dec!(70));
    }

    #[test]
    fn test_balanced_inventory() {
        let mut im = InventoryManager::default();
        im.update(Side::Buy, dec!(100));
        im.update(Side::Sell, dec!(100));
        assert_eq!(im.net_position(), dec!(0));
        assert!((im.get_ratio() - 0.0).abs() < 1e-10);
    }

    // --- Ratio ---

    #[test]
    fn test_get_ratio_long() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(250));
        assert!((im.get_ratio() - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_get_ratio_short() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Sell, dec!(300));
        assert!((im.get_ratio() - 0.30).abs() < 1e-10);
    }

    #[test]
    fn test_get_ratio_zero_max() {
        let im = InventoryManager::new(dec!(0));
        assert_eq!(im.get_ratio(), 0.0);
    }

    // --- Threshold checks ---

    #[test]
    fn test_should_widen_false_below_threshold() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(200)); // ratio = 0.20
        assert!(!im.should_widen());
    }

    #[test]
    fn test_should_widen_true_at_threshold() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(300)); // ratio = 0.30
        assert!(im.should_widen());
    }

    #[test]
    fn test_should_force_reduce_false_below_threshold() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(300)); // ratio = 0.30
        assert!(!im.should_force_reduce());
    }

    #[test]
    fn test_should_force_reduce_true_at_threshold() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(400)); // ratio = 0.40
        assert!(im.should_force_reduce());
    }

    #[test]
    fn test_should_force_reduce_with_short() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Sell, dec!(500)); // ratio = 0.50
        assert!(im.should_force_reduce());
    }

    // --- Reset ---

    #[test]
    fn test_reset() {
        let mut im = InventoryManager::default();
        im.update(Side::Buy, dec!(100));
        im.update(Side::Sell, dec!(50));
        im.reset();
        assert_eq!(im.long_position(), dec!(0));
        assert_eq!(im.short_position(), dec!(0));
        assert_eq!(im.net_position(), dec!(0));
    }

    // --- Edge cases ---

    #[test]
    fn test_large_inventory() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Buy, dec!(5000));
        assert!((im.get_ratio() - 5.0).abs() < 1e-10);
        assert!(im.should_force_reduce());
    }

    #[test]
    fn test_ratio_uses_absolute_value() {
        let mut im = InventoryManager::new(dec!(1000));
        im.update(Side::Sell, dec!(250));
        // net = -250, ratio = 250/1000 = 0.25
        assert!((im.get_ratio() - 0.25).abs() < 1e-10);
    }
}
