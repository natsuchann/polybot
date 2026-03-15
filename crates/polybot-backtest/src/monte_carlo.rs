//! Monte Carlo simulation via bootstrap resampling.
//!
//! Provides confidence intervals around strategy performance by
//! resampling historical returns with replacement.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Summary of a Monte Carlo simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCResult {
    /// Mean final equity across all simulations.
    pub mean_equity: f64,
    /// Median final equity across all simulations.
    pub median_equity: f64,
    /// Standard deviation of final equities.
    pub std_equity: f64,
    /// 5th percentile of final equity (lower CI bound).
    pub ci_lower_5: f64,
    /// 95th percentile of final equity (upper CI bound).
    pub ci_upper_95: f64,
    /// Probability of ending above initial equity.
    pub prob_profit: f64,
    /// Worst drawdown observed across all simulated paths.
    pub worst_drawdown: f64,
    /// Best final equity across all simulations.
    pub best_equity: f64,
    /// Worst final equity across all simulations.
    pub worst_equity: f64,
}

impl Default for MCResult {
    fn default() -> Self {
        Self {
            mean_equity: 0.0,
            median_equity: 0.0,
            std_equity: 0.0,
            ci_lower_5: 0.0,
            ci_upper_95: 0.0,
            prob_profit: 0.0,
            worst_drawdown: 0.0,
            best_equity: 0.0,
            worst_equity: 0.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Simulator
// ---------------------------------------------------------------------------

/// Monte Carlo simulator using bootstrap resampling.
///
/// Resamples historical returns with replacement `n_simulations` times,
/// building equity paths and computing confidence intervals.
#[derive(Debug, Clone)]
pub struct MonteCarloSimulator {
    /// Number of simulated paths.
    pub n_simulations: usize,
    /// Random seed (deterministic runs).
    seed: u64,
}

impl MonteCarloSimulator {
    /// Create a new simulator.
    pub fn new(n_simulations: usize, seed: u64) -> Self {
        Self {
            n_simulations,
            seed,
        }
    }

    /// Run bootstrap resampling and return aggregated results.
    ///
    /// For each simulation, returns are sampled **with replacement** from
    /// `returns`, applied sequentially to `initial_equity`, and the final
    /// equity is recorded.
    pub fn run(&self, returns: &[f64], initial_equity: f64) -> MCResult {
        if returns.is_empty() {
            return MCResult::default();
        }

        let mut rng = StdRng::seed_from_u64(self.seed);
        let n_periods = returns.len();

        let mut final_equities: Vec<f64> = Vec::with_capacity(self.n_simulations);
        let mut global_worst_dd = 0.0_f64;

        for _ in 0..self.n_simulations {
            // Build a sampled sequence
            let mut sampled: Vec<f64> = Vec::with_capacity(n_periods);
            for _ in 0..n_periods {
                let &r = returns.choose(&mut rng).unwrap();
                sampled.push(r);
            }

            // Simulate equity path
            let mut equity = initial_equity;
            let mut peak = equity;
            let mut path_dd = 0.0_f64;

            for &r in &sampled {
                equity *= 1.0 + r;
                if equity > peak {
                    peak = equity;
                }
                let dd = if peak > 0.0 {
                    (peak - equity) / peak
                } else {
                    0.0
                };
                if dd > path_dd {
                    path_dd = dd;
                }
            }

            final_equities.push(equity);
            if path_dd > global_worst_dd {
                global_worst_dd = path_dd;
            }
        }

        // Sort for percentile calculations
        final_equities.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let n = final_equities.len();
        let mean_eq = final_equities.iter().sum::<f64>() / n as f64;
        let median_eq = if n.is_multiple_of(2) {
            (final_equities[n / 2 - 1] + final_equities[n / 2]) / 2.0
        } else {
            final_equities[n / 2]
        };

        let variance = final_equities
            .iter()
            .map(|x| (x - mean_eq).powi(2))
            .sum::<f64>()
            / n as f64;
        let std_eq = variance.sqrt();

        // Percentiles
        let ci_lower = percentile_sorted(&final_equities, 0.05);
        let ci_upper = percentile_sorted(&final_equities, 0.95);

        let prob_profit = final_equities
            .iter()
            .filter(|&&e| e > initial_equity)
            .count() as f64
            / n as f64;

        let best = *final_equities.last().unwrap_or(&0.0);
        let worst = *final_equities.first().unwrap_or(&0.0);

        let result = MCResult {
            mean_equity: mean_eq,
            median_equity: median_eq,
            std_equity: std_eq,
            ci_lower_5: ci_lower,
            ci_upper_95: ci_upper,
            prob_profit,
            worst_drawdown: global_worst_dd,
            best_equity: best,
            worst_equity: worst,
        };

        info!(
            n_simulations = self.n_simulations,
            mean_equity = format!("{:.2}", result.mean_equity),
            prob_profit = format!("{:.4}", result.prob_profit),
            "monte_carlo.complete"
        );

        result
    }

    /// Walk-forward Monte Carlo validation.
    ///
    /// Splits `returns` into `n_splits + 1` consecutive folds. For each
    /// fold the training set grows by one fold and Monte Carlo simulation
    /// is run on the next fold (test set).
    pub fn walk_forward(
        &self,
        returns: &[f64],
        n_splits: usize,
        initial_equity: f64,
    ) -> Vec<MCResult> {
        let fold_size = returns.len() / (n_splits + 1);
        if fold_size < 2 {
            return Vec::new();
        }

        let mut results = Vec::new();

        for i in 1..=n_splits {
            let test_start = i * fold_size;
            let test_end = test_start + fold_size;
            if test_end > returns.len() {
                break;
            }
            let test_returns = &returns[test_start..test_end];
            let mc = self.run(test_returns, initial_equity);
            results.push(mc);
        }

        info!(splits = results.len(), "monte_carlo.walk_forward_complete");

        results
    }

    /// Run simulation and also return the equity paths for analysis.
    ///
    /// Each inner `Vec<f64>` is a full equity path (length = returns.len() + 1).
    pub fn run_with_paths(
        &self,
        returns: &[f64],
        initial_equity: f64,
    ) -> (MCResult, Vec<Vec<f64>>) {
        if returns.is_empty() {
            return (MCResult::default(), Vec::new());
        }

        let mut rng = StdRng::seed_from_u64(self.seed);
        let n_periods = returns.len();

        let mut final_equities: Vec<f64> = Vec::with_capacity(self.n_simulations);
        let mut paths: Vec<Vec<f64>> = Vec::with_capacity(self.n_simulations);
        let mut global_worst_dd = 0.0_f64;

        for _ in 0..self.n_simulations {
            let mut sampled: Vec<f64> = Vec::with_capacity(n_periods);
            for _ in 0..n_periods {
                let &r = returns.choose(&mut rng).unwrap();
                sampled.push(r);
            }

            let mut path = Vec::with_capacity(n_periods + 1);
            let mut equity = initial_equity;
            path.push(equity);
            let mut peak = equity;
            let mut path_dd = 0.0_f64;

            for &r in &sampled {
                equity *= 1.0 + r;
                path.push(equity);
                if equity > peak {
                    peak = equity;
                }
                let dd = if peak > 0.0 {
                    (peak - equity) / peak
                } else {
                    0.0
                };
                if dd > path_dd {
                    path_dd = dd;
                }
            }

            final_equities.push(equity);
            paths.push(path);
            if path_dd > global_worst_dd {
                global_worst_dd = path_dd;
            }
        }

        final_equities.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = final_equities.len();
        let mean_eq = final_equities.iter().sum::<f64>() / n as f64;
        let median_eq = if n.is_multiple_of(2) {
            (final_equities[n / 2 - 1] + final_equities[n / 2]) / 2.0
        } else {
            final_equities[n / 2]
        };
        let variance = final_equities
            .iter()
            .map(|x| (x - mean_eq).powi(2))
            .sum::<f64>()
            / n as f64;
        let std_eq = variance.sqrt();
        let ci_lower = percentile_sorted(&final_equities, 0.05);
        let ci_upper = percentile_sorted(&final_equities, 0.95);
        let prob_profit = final_equities
            .iter()
            .filter(|&&e| e > initial_equity)
            .count() as f64
            / n as f64;
        let best = *final_equities.last().unwrap_or(&0.0);
        let worst = *final_equities.first().unwrap_or(&0.0);

        let result = MCResult {
            mean_equity: mean_eq,
            median_equity: median_eq,
            std_equity: std_eq,
            ci_lower_5: ci_lower,
            ci_upper_95: ci_upper,
            prob_profit,
            worst_drawdown: global_worst_dd,
            best_equity: best,
            worst_equity: worst,
        };

        (result, paths)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Linear-interpolation percentile on a sorted slice.
fn percentile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = quantile * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    if lo == hi || hi >= sorted.len() {
        sorted[lo]
    } else {
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_returns() -> Vec<f64> {
        vec![
            0.01, -0.005, 0.008, -0.003, 0.012, 0.002, -0.007, 0.015, -0.001, 0.006, 0.003, -0.004,
            0.009, 0.001, -0.002, 0.007, -0.006, 0.011, 0.004, -0.008,
        ]
    }

    #[test]
    fn test_mc_empty_returns() {
        let sim = MonteCarloSimulator::new(100, 42);
        let result = sim.run(&[], 10_000.0);
        assert_eq!(result.mean_equity, 0.0);
    }

    #[test]
    fn test_mc_deterministic() {
        let returns = sample_returns();
        let sim = MonteCarloSimulator::new(100, 42);
        let r1 = sim.run(&returns, 10_000.0);
        let r2 = sim.run(&returns, 10_000.0);
        assert!(
            (r1.mean_equity - r2.mean_equity).abs() < 1e-10,
            "Same seed should give same result"
        );
    }

    #[test]
    fn test_mc_result_shape() {
        let returns = sample_returns();
        let sim = MonteCarloSimulator::new(500, 42);
        let result = sim.run(&returns, 10_000.0);

        assert!(result.mean_equity > 0.0);
        assert!(result.median_equity > 0.0);
        assert!(result.std_equity >= 0.0);
        assert!(result.ci_lower_5 <= result.ci_upper_95);
        assert!(result.prob_profit >= 0.0 && result.prob_profit <= 1.0);
        assert!(result.worst_drawdown >= 0.0 && result.worst_drawdown <= 1.0);
        assert!(result.worst_equity <= result.best_equity);
    }

    #[test]
    fn test_mc_positive_returns_high_prob_profit() {
        let returns = vec![0.01, 0.02, 0.015, 0.008, 0.012, 0.005, 0.003, 0.009];
        let sim = MonteCarloSimulator::new(500, 42);
        let result = sim.run(&returns, 10_000.0);
        assert!(
            result.prob_profit > 0.8,
            "Consistently positive returns should have high prob_profit: {}",
            result.prob_profit
        );
    }

    #[test]
    fn test_mc_negative_returns_low_prob_profit() {
        let returns = vec![-0.01, -0.02, -0.015, -0.008, -0.012, -0.005];
        let sim = MonteCarloSimulator::new(500, 42);
        let result = sim.run(&returns, 10_000.0);
        assert!(
            result.prob_profit < 0.2,
            "Consistently negative returns should have low prob_profit: {}",
            result.prob_profit
        );
    }

    #[test]
    fn test_mc_walk_forward() {
        let returns: Vec<f64> = (0..100).map(|i| 0.001 * ((i % 7) as f64 - 3.0)).collect();
        let sim = MonteCarloSimulator::new(50, 42);
        let results = sim.walk_forward(&returns, 5, 10_000.0);
        assert!(!results.is_empty());
        assert!(results.len() <= 5);
    }

    #[test]
    fn test_mc_walk_forward_too_few_returns() {
        let sim = MonteCarloSimulator::new(100, 42);
        let results = sim.walk_forward(&[0.01], 5, 10_000.0);
        assert!(results.is_empty());
    }

    #[test]
    fn test_mc_with_paths() {
        let returns = sample_returns();
        let sim = MonteCarloSimulator::new(10, 42);
        let (result, paths) = sim.run_with_paths(&returns, 10_000.0);
        assert_eq!(paths.len(), 10);
        for path in &paths {
            assert_eq!(path.len(), returns.len() + 1);
            assert!((path[0] - 10_000.0).abs() < 1e-10);
        }
        assert!(result.mean_equity > 0.0);
    }

    #[test]
    fn test_mc_single_return() {
        let sim = MonteCarloSimulator::new(100, 42);
        let result = sim.run(&[0.05], 10_000.0);
        // Every simulation samples the same single return
        assert!((result.mean_equity - 10_500.0).abs() < 1e-6);
    }

    #[test]
    fn test_percentile_sorted() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile_sorted(&data, 0.0) - 1.0).abs() < 1e-10);
        assert!((percentile_sorted(&data, 1.0) - 5.0).abs() < 1e-10);
        assert!((percentile_sorted(&data, 0.5) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_percentile_empty() {
        assert_eq!(percentile_sorted(&[], 0.5), 0.0);
    }

    #[test]
    fn test_percentile_single() {
        assert!((percentile_sorted(&[42.0], 0.5) - 42.0).abs() < 1e-10);
    }

    #[test]
    fn test_mc_ci_contains_median() {
        let returns = sample_returns();
        let sim = MonteCarloSimulator::new(1000, 42);
        let result = sim.run(&returns, 10_000.0);
        assert!(
            result.ci_lower_5 <= result.median_equity && result.median_equity <= result.ci_upper_95,
            "Median should be within CI: [{}, {}, {}]",
            result.ci_lower_5,
            result.median_equity,
            result.ci_upper_95
        );
    }
}
