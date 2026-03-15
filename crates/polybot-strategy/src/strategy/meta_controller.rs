//! Meta-controller -- allocates capital across strategies using half-Kelly sizing.
//!
//! Port of `python/strategy/meta_controller.py`.

use std::collections::HashMap;

use tracing::info;

const DEFAULT_WINDOW: usize = 100;

/// Allocates capital across strategies based on their trailing performance.
///
/// Uses half-Kelly criterion on a rolling window of each strategy's P&L
/// to decide what fraction of capital each strategy should receive.
/// Optionally integrates a Thompson Sampling multi-armed bandit for
/// online strategy selection that adapts faster than pure Kelly.
#[derive(Debug)]
pub struct MetaController {
    pub window: usize,
    pub max_allocation: f64,
    history: HashMap<String, Vec<f64>>,
    /// Optional MAB for online strategy selection (Thompson Sampling).
    pub mab: Option<crate::ml::mab::ThompsonSampler>,
}

impl MetaController {
    pub fn new(window: usize, max_allocation: f64) -> Self {
        Self {
            window,
            max_allocation,
            history: HashMap::new(),
            mab: None,
        }
    }

    /// Create a MetaController with a Thompson Sampling MAB attached.
    pub fn with_mab(mut self, mab: crate::ml::mab::ThompsonSampler) -> Self {
        self.mab = Some(mab);
        self
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Record a P&L observation for a strategy.
    pub fn update_performance(&mut self, strategy: &str, pnl: f64) {
        let entry = self.history.entry(strategy.to_string()).or_default();
        entry.push(pnl);
        if entry.len() > self.window {
            let start = entry.len() - self.window;
            *entry = entry[start..].to_vec();
        }
    }

    /// Return target allocation fractions that sum to <= 1.0.
    ///
    /// If a MAB (Thompson Sampler) is attached, it is used to weight strategy
    /// selection based on online performance, blending with Kelly sizing.
    ///
    /// If `strategy_metrics` is provided it should map strategy names to
    /// (win_rate, avg_win, avg_loss) for direct Kelly computation.
    /// Otherwise the trailing P&L window is used.
    pub fn allocate(
        &self,
        strategy_metrics: Option<&HashMap<String, StrategyMetrics>>,
    ) -> HashMap<String, f64> {
        // If MAB is available and has arms, use it for allocation
        if let Some(ref mab) = self.mab
            && !mab.arms.is_empty()
        {
            return self.allocate_with_mab(mab);
        }

        let mut raw_kelly: HashMap<String, f64> = HashMap::new();

        for (name, history) in &self.history {
            if history.len() < 5 {
                raw_kelly.insert(name.clone(), 0.0);
                continue;
            }

            let wins: Vec<f64> = history.iter().copied().filter(|&p| p > 0.0).collect();
            let losses: Vec<f64> = history.iter().copied().filter(|&p| p <= 0.0).collect();
            let win_rate = if history.is_empty() {
                0.0
            } else {
                wins.len() as f64 / history.len() as f64
            };
            let avg_win = if wins.is_empty() {
                0.0
            } else {
                wins.iter().sum::<f64>() / wins.len() as f64
            };
            let avg_loss = if losses.is_empty() {
                1.0
            } else {
                (losses.iter().sum::<f64>() / losses.len() as f64).abs()
            };

            raw_kelly.insert(name.clone(), Self::half_kelly(win_rate, avg_win, avg_loss));
        }

        // Override with explicit metrics if provided
        if let Some(metrics) = strategy_metrics {
            for (name, m) in metrics {
                raw_kelly.insert(
                    name.clone(),
                    Self::half_kelly(m.win_rate, m.avg_win, m.avg_loss),
                );
            }
        }

        // Normalise so the total allocation does not exceed 1.0
        let total: f64 = raw_kelly.values().copied().map(|k| k.max(0.0)).sum();
        let mut allocations: HashMap<String, f64> = HashMap::new();
        for (name, k) in &raw_kelly {
            let mut frac = k.max(0.0);
            if total > 1.0 {
                frac /= total;
            }
            frac = frac.min(self.max_allocation);
            allocations.insert(name.clone(), (frac * 1_000_000.0).round() / 1_000_000.0);
        }

        info!(
            total = format!("{:.4}", allocations.values().sum::<f64>()).as_str(),
            "meta_controller.allocate"
        );

        allocations
    }

    /// Allocate using MAB expected values as weights.
    ///
    /// Each arm's expected value (from the Beta posterior) is used as the
    /// allocation weight, normalized so that total allocation <= 1.0.
    fn allocate_with_mab(&self, mab: &crate::ml::mab::ThompsonSampler) -> HashMap<String, f64> {
        let mut raw: HashMap<String, f64> = HashMap::new();
        for (name, arm) in &mab.arms {
            raw.insert(name.clone(), arm.expected_value().max(0.0));
        }

        let total: f64 = raw.values().sum();
        let mut allocations: HashMap<String, f64> = HashMap::new();

        for (name, v) in &raw {
            let mut frac = if total > 0.0 { v / total } else { 0.0 };
            frac = frac.min(self.max_allocation);
            allocations.insert(name.clone(), (frac * 1_000_000.0).round() / 1_000_000.0);
        }

        info!(
            total = format!("{:.4}", allocations.values().sum::<f64>()).as_str(),
            method = "mab",
            "meta_controller.allocate"
        );

        allocations
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    /// Compute half-Kelly fraction.
    ///
    /// f* = 0.5 * kelly_full
    /// kelly_full = (p * b - q) / b
    /// where b = avg_win / avg_loss, p = win_rate, q = 1 - p.
    pub fn half_kelly(win_rate: f64, avg_win: f64, avg_loss: f64) -> f64 {
        if avg_win <= 0.0 || avg_loss <= 0.0 || win_rate <= 0.0 {
            return 0.0;
        }
        let q = 1.0 - win_rate;
        let b = avg_win / avg_loss;
        let kelly = (win_rate * b - q) / b;
        (kelly / 2.0).max(0.0)
    }

    /// Return the history length for a strategy.
    #[cfg(test)]
    fn history_len(&self, strategy: &str) -> usize {
        self.history.get(strategy).map_or(0, |h| h.len())
    }
}

/// Explicit strategy metrics for direct Kelly computation.
#[derive(Debug, Clone)]
pub struct StrategyMetrics {
    pub win_rate: f64,
    pub avg_win: f64,
    pub avg_loss: f64,
}

impl Default for MetaController {
    fn default() -> Self {
        Self {
            window: DEFAULT_WINDOW,
            max_allocation: 0.40,
            history: HashMap::new(),
            mab: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Half-Kelly computation ---

    #[test]
    fn test_half_kelly_basic() {
        // win_rate=0.6, avg_win=2.0, avg_loss=1.0
        // b = 2.0, kelly = (0.6*2 - 0.4)/2 = 0.4, half = 0.2
        let frac = MetaController::half_kelly(0.6, 2.0, 1.0);
        assert!((frac - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_half_kelly_zero_win_rate() {
        assert_eq!(MetaController::half_kelly(0.0, 2.0, 1.0), 0.0);
    }

    #[test]
    fn test_half_kelly_zero_avg_win() {
        assert_eq!(MetaController::half_kelly(0.6, 0.0, 1.0), 0.0);
    }

    #[test]
    fn test_half_kelly_zero_avg_loss() {
        assert_eq!(MetaController::half_kelly(0.6, 2.0, 0.0), 0.0);
    }

    #[test]
    fn test_half_kelly_negative_edge_returns_zero() {
        // win_rate=0.2, avg_win=1.0, avg_loss=1.0
        // b=1, kelly = (0.2*1 - 0.8)/1 = -0.6, half = -0.3, clamped to 0
        let frac = MetaController::half_kelly(0.2, 1.0, 1.0);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_half_kelly_even_edge() {
        // win_rate=0.5, avg_win=1.0, avg_loss=1.0
        // b=1, kelly = (0.5 - 0.5)/1 = 0, half = 0
        let frac = MetaController::half_kelly(0.5, 1.0, 1.0);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_half_kelly_strong_edge() {
        // win_rate=0.8, avg_win=3.0, avg_loss=1.0
        // b=3, kelly = (0.8*3 - 0.2)/3 = 2.2/3, half = 1.1/3 ~ 0.3667
        let frac = MetaController::half_kelly(0.8, 3.0, 1.0);
        assert!((frac - 1.1 / 3.0).abs() < 1e-10);
    }

    // --- Update performance ---

    #[test]
    fn test_update_performance_records() {
        let mut mc = MetaController::default();
        mc.update_performance("strat_a", 10.0);
        mc.update_performance("strat_a", -5.0);
        assert_eq!(mc.history_len("strat_a"), 2);
    }

    #[test]
    fn test_update_performance_trims_window() {
        let mut mc = MetaController::new(5, 0.40);
        for i in 0..10 {
            mc.update_performance("strat_a", i as f64);
        }
        assert_eq!(mc.history_len("strat_a"), 5);
    }

    // --- Allocation ---

    #[test]
    fn test_allocate_too_few_trades_returns_zero() {
        let mut mc = MetaController::default();
        mc.update_performance("strat_a", 10.0);
        mc.update_performance("strat_a", 10.0);
        // Only 2 trades < 5 minimum
        let allocs = mc.allocate(None);
        assert_eq!(allocs["strat_a"], 0.0);
    }

    #[test]
    fn test_allocate_with_enough_wins() {
        let mut mc = MetaController::default();
        for _ in 0..10 {
            mc.update_performance("strat_a", 5.0);
        }
        let allocs = mc.allocate(None);
        assert!(allocs["strat_a"] > 0.0);
    }

    #[test]
    fn test_allocate_capped_at_max() {
        let mut mc = MetaController::new(100, 0.25);
        for _ in 0..20 {
            mc.update_performance("strat_a", 10.0);
        }
        let allocs = mc.allocate(None);
        assert!(allocs["strat_a"] <= 0.25);
    }

    #[test]
    fn test_allocate_multiple_strategies() {
        let mut mc = MetaController::default();
        for _ in 0..10 {
            mc.update_performance("a", 5.0);
            mc.update_performance("b", 3.0);
        }
        let allocs = mc.allocate(None);
        assert!(allocs.contains_key("a"));
        assert!(allocs.contains_key("b"));
        assert!(allocs["a"] > 0.0);
        assert!(allocs["b"] > 0.0);
    }

    #[test]
    fn test_allocate_normalizes_when_total_exceeds_one() {
        let mut mc = MetaController::new(100, 1.0);
        // Create a strategy with very strong edge
        for _ in 0..50 {
            mc.update_performance("a", 100.0);
        }
        for _ in 0..50 {
            mc.update_performance("b", 100.0);
        }
        let allocs = mc.allocate(None);
        let total: f64 = allocs.values().sum();
        assert!(total <= 1.0 + 1e-6);
    }

    #[test]
    fn test_allocate_with_explicit_metrics() {
        let mc = MetaController::default();
        let mut metrics = HashMap::new();
        metrics.insert(
            "manual".to_string(),
            StrategyMetrics {
                win_rate: 0.6,
                avg_win: 2.0,
                avg_loss: 1.0,
            },
        );
        let allocs = mc.allocate(Some(&metrics));
        assert!(allocs["manual"] > 0.0);
    }

    #[test]
    fn test_allocate_explicit_overrides_history() {
        let mut mc = MetaController::default();
        // History-based: all losses
        for _ in 0..10 {
            mc.update_performance("strat_a", -5.0);
        }
        // Override with winning metrics
        let mut metrics = HashMap::new();
        metrics.insert(
            "strat_a".to_string(),
            StrategyMetrics {
                win_rate: 0.8,
                avg_win: 3.0,
                avg_loss: 1.0,
            },
        );
        let allocs = mc.allocate(Some(&metrics));
        assert!(allocs["strat_a"] > 0.0);
    }

    #[test]
    fn test_allocate_all_losers_returns_zeros() {
        let mut mc = MetaController::default();
        for _ in 0..10 {
            mc.update_performance("a", -5.0);
        }
        let allocs = mc.allocate(None);
        assert_eq!(allocs["a"], 0.0);
    }

    #[test]
    fn test_default_values() {
        let mc = MetaController::default();
        assert_eq!(mc.window, 100);
        assert!((mc.max_allocation - 0.40).abs() < 1e-10);
    }

    #[test]
    fn test_empty_allocate() {
        let mc = MetaController::default();
        let allocs = mc.allocate(None);
        assert!(allocs.is_empty());
    }

    // --- MAB integration ---

    #[test]
    fn test_with_mab_builder() {
        let mab = crate::ml::mab::ThompsonSampler::new(0.999, 42);
        let mc = MetaController::default().with_mab(mab);
        assert!(mc.mab.is_some());
    }

    #[test]
    fn test_allocate_uses_mab_when_available() {
        let mut mab = crate::ml::mab::ThompsonSampler::new(1.0, 42);
        mab.add_arm("good");
        mab.add_arm("bad");

        // Make "good" clearly better
        for _ in 0..20 {
            mab.update("good", 1.0);
            mab.update("bad", 0.0);
        }

        let mc = MetaController::default().with_mab(mab);
        let allocs = mc.allocate(None);

        assert!(allocs.contains_key("good"));
        assert!(allocs.contains_key("bad"));
        assert!(
            allocs["good"] > allocs["bad"],
            "good should get higher allocation: good={}, bad={}",
            allocs["good"],
            allocs["bad"]
        );
    }

    #[test]
    fn test_allocate_falls_back_to_kelly_without_mab() {
        let mut mc = MetaController::default();
        assert!(mc.mab.is_none());

        for _ in 0..10 {
            mc.update_performance("strat_a", 5.0);
        }
        let allocs = mc.allocate(None);
        assert!(allocs["strat_a"] > 0.0);
    }

    #[test]
    fn test_allocate_mab_empty_arms_falls_back() {
        let mab = crate::ml::mab::ThompsonSampler::new(0.999, 42);
        // MAB has no arms, so allocate should fall back to Kelly
        let mut mc = MetaController::default().with_mab(mab);
        for _ in 0..10 {
            mc.update_performance("strat_a", 5.0);
        }
        let allocs = mc.allocate(None);
        assert!(allocs["strat_a"] > 0.0);
    }

    #[test]
    fn test_default_has_no_mab() {
        let mc = MetaController::default();
        assert!(mc.mab.is_none());
    }
}
