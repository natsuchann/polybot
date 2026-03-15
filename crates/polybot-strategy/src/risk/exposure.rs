//! Exposure management -- per-strategy and total exposure tracking.
//!
//! Port of `python/risk/exposure.py`.

use std::collections::HashMap;

use rust_decimal::Decimal;
use tracing::{debug, info, warn};

/// Tracks dollar exposure per strategy and enforces limits.
///
/// * Per-strategy limit: prevents any single strategy from taking on
///   too much risk.
/// * Total limit: hard cap on the aggregate exposure across all strategies.
#[derive(Debug)]
pub struct ExposureManager {
    per_strategy_limit: Decimal,
    total_limit: Decimal,
    exposure: HashMap<String, Decimal>,
}

impl ExposureManager {
    /// Create a new exposure manager with given per-strategy and total limits.
    pub fn new(per_strategy_limit: Decimal, total_limit: Decimal) -> Self {
        Self {
            per_strategy_limit,
            total_limit,
            exposure: HashMap::new(),
        }
    }

    /// Check whether adding `amount` to `strategy` would breach limits.
    pub fn can_trade(&self, strategy: &str, amount: Decimal) -> bool {
        let current = self.get_strategy_exposure(strategy);
        let new_strategy_exp = current + amount;
        let new_total = self.get_total() + amount;

        if new_strategy_exp > self.per_strategy_limit {
            warn!(
                strategy = strategy,
                current = %current,
                requested = %amount,
                limit = %self.per_strategy_limit,
                "exposure.strategy_limit"
            );
            return false;
        }

        if new_total > self.total_limit {
            warn!(
                current_total = %self.get_total(),
                requested = %amount,
                limit = %self.total_limit,
                "exposure.total_limit"
            );
            return false;
        }

        true
    }

    /// Adjust the exposure for `strategy` by `amount`.
    ///
    /// Use a negative `amount` when closing / reducing a position.
    pub fn update(&mut self, strategy: &str, amount: Decimal) {
        let entry = self
            .exposure
            .entry(strategy.to_string())
            .or_insert(Decimal::ZERO);
        *entry += amount;

        // Clamp to zero -- exposure shouldn't go negative
        if *entry < Decimal::ZERO {
            *entry = Decimal::ZERO;
        }

        let new_exposure = *entry;
        // Drop the mutable borrow before calling get_total
        let total = self.get_total();

        debug!(
            strategy = strategy,
            delta = %amount,
            new_exposure = %new_exposure,
            total = %total,
            "exposure.update"
        );
    }

    /// Return the aggregate exposure across all strategies.
    pub fn get_total(&self) -> Decimal {
        self.exposure.values().copied().sum()
    }

    /// Return the exposure for a single strategy (zero if not tracked).
    pub fn get_strategy_exposure(&self, strategy: &str) -> Decimal {
        self.exposure
            .get(strategy)
            .copied()
            .unwrap_or(Decimal::ZERO)
    }

    /// Return a snapshot of all strategy exposures.
    pub fn get_all(&self) -> HashMap<String, Decimal> {
        self.exposure.clone()
    }

    /// Reset exposure for a single strategy or all strategies.
    pub fn reset(&mut self, strategy: Option<&str>) {
        match strategy {
            Some(s) => {
                self.exposure.insert(s.to_string(), Decimal::ZERO);
            }
            None => {
                self.exposure.clear();
            }
        }
        info!(strategy = strategy.unwrap_or("all"), "exposure.reset");
    }
}

impl Default for ExposureManager {
    fn default() -> Self {
        Self::new(Decimal::new(5000, 0), Decimal::new(20000, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn test_manager() -> ExposureManager {
        ExposureManager::new(dec!(1000), dec!(2000))
    }

    #[test]
    fn test_can_trade_within_limits() {
        let em = test_manager();
        assert!(em.can_trade("strategy_a", dec!(50)));
    }

    #[test]
    fn test_cannot_exceed_total() {
        let mut em = test_manager();
        em.update("strategy_a", dec!(1900));
        assert!(!em.can_trade("strategy_b", dec!(200)));
    }

    #[test]
    fn test_tracks_per_strategy() {
        let mut em = test_manager();
        em.update("strategy_a", dec!(100));
        em.update("strategy_b", dec!(200));
        assert_eq!(em.get_total(), dec!(300));
    }

    #[test]
    fn test_cannot_exceed_strategy_limit() {
        let mut em = test_manager();
        em.update("strategy_a", dec!(900));
        assert!(!em.can_trade("strategy_a", dec!(200)));
    }

    #[test]
    fn test_get_strategy_exposure() {
        let mut em = test_manager();
        em.update("strategy_a", dec!(100));
        assert_eq!(em.get_strategy_exposure("strategy_a"), dec!(100));
        assert_eq!(em.get_strategy_exposure("nonexistent"), dec!(0));
    }

    #[test]
    fn test_get_all() {
        let mut em = test_manager();
        em.update("a", dec!(100));
        em.update("b", dec!(200));
        let all = em.get_all();
        assert_eq!(all.len(), 2);
        assert_eq!(all["a"], dec!(100));
        assert_eq!(all["b"], dec!(200));
    }

    #[test]
    fn test_reset_single_strategy() {
        let mut em = test_manager();
        em.update("a", dec!(100));
        em.update("b", dec!(200));
        em.reset(Some("a"));
        assert_eq!(em.get_strategy_exposure("a"), dec!(0));
        assert_eq!(em.get_strategy_exposure("b"), dec!(200));
    }

    #[test]
    fn test_reset_all() {
        let mut em = test_manager();
        em.update("a", dec!(100));
        em.update("b", dec!(200));
        em.reset(None);
        assert_eq!(em.get_total(), dec!(0));
        assert!(em.get_all().is_empty());
    }

    #[test]
    fn test_exposure_clamps_to_zero() {
        let mut em = test_manager();
        em.update("a", dec!(100));
        em.update("a", dec!(-200)); // would go to -100
        assert_eq!(em.get_strategy_exposure("a"), dec!(0));
    }

    #[test]
    fn test_can_trade_at_exact_limit() {
        let em = test_manager(); // per_strategy=1000, total=2000
        // At exactly the limit, adding 1000 should be within limit (<=)
        assert!(em.can_trade("a", dec!(1000)));
    }

    #[test]
    fn test_cannot_trade_just_over_limit() {
        let em = test_manager(); // per_strategy=1000
        assert!(!em.can_trade("a", dec!(1001)));
    }

    #[test]
    fn test_default() {
        let em = ExposureManager::default();
        assert_eq!(em.per_strategy_limit, dec!(5000));
        assert_eq!(em.total_limit, dec!(20000));
    }

    #[test]
    fn test_incremental_updates() {
        let mut em = test_manager();
        em.update("a", dec!(100));
        em.update("a", dec!(200));
        em.update("a", dec!(300));
        assert_eq!(em.get_strategy_exposure("a"), dec!(600));
    }
}
