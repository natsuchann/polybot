//! Walk-forward optimisation with rolling windows.
//!
//! Port of the Python `optimization/walk_forward.py` module.  Splits data
//! into train/test windows, optimises on train, evaluates on test, and
//! detects look-ahead bias.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::metrics::sharpe_ratio;

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Result from a single walk-forward fold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardFoldResult {
    /// Fold index (0-based).
    pub fold: usize,
    /// Size of the training set.
    pub train_size: usize,
    /// Size of the test set.
    pub test_size: usize,
    /// In-sample Sharpe ratio (best from training).
    pub in_sample_sharpe: f64,
    /// Out-of-sample Sharpe ratio.
    pub out_of_sample_sharpe: f64,
    /// Best parameters found during training.
    pub best_params: HashMap<String, serde_json::Value>,
}

/// Summary statistics for a walk-forward run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardSummary {
    /// Average in-sample Sharpe across folds.
    pub avg_is_sharpe: f64,
    /// Average out-of-sample Sharpe across folds.
    pub avg_oos_sharpe: f64,
    /// Degradation: (IS - OOS) / |IS|.
    pub oos_degradation: f64,
    /// Fraction of folds where OOS Sharpe is positive.
    pub consistency: f64,
}

/// Look-ahead bias detection result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookaheadBiasResult {
    /// Whether bias is suspected.
    pub suspected: bool,
    /// Average OOS/IS ratio across folds.
    pub avg_oos_is_ratio: f64,
    /// Number of folds where OOS > IS by more than threshold.
    pub n_suspicious_folds: usize,
    /// Human-readable explanation.
    pub message: String,
}

// Maximum acceptable OOS/IS ratio before flagging look-ahead bias.
const LOOKAHEAD_THRESHOLD: f64 = 1.3;

// ---------------------------------------------------------------------------
// Walk-forward optimiser
// ---------------------------------------------------------------------------

/// Walk-forward optimiser with rolling windows.
///
/// Splits data into overlapping (train, test) windows that advance by
/// `step_size`.  For each window the strategy is evaluated on the
/// training set, then validated on the test set.
#[derive(Debug, Clone)]
pub struct WalkForwardOptimizer {
    /// Annualisation factor for Sharpe calculation.
    pub periods: usize,
}

impl WalkForwardOptimizer {
    pub fn new(periods: usize) -> Self {
        Self { periods }
    }

    /// Run walk-forward optimisation over return data.
    ///
    /// # Arguments
    /// * `returns` — full return series, chronologically ordered
    /// * `train_window` — number of observations in each training window
    /// * `test_window` — number of observations in each test window
    /// * `step_size` — how far to advance the window each iteration
    ///   (defaults to `test_window`)
    /// * `evaluate_fn` — function that takes a return slice (train) and
    ///   returns `(sharpe, best_params)` for the best configuration
    pub fn run<F>(
        &self,
        returns: &[f64],
        train_window: usize,
        test_window: usize,
        step_size: Option<usize>,
        mut evaluate_fn: F,
    ) -> Vec<WalkForwardFoldResult>
    where
        F: FnMut(&[f64]) -> (f64, HashMap<String, serde_json::Value>),
    {
        let step = step_size.unwrap_or(test_window);
        let mut results = Vec::new();
        let mut idx = 0;

        while idx + train_window + test_window <= returns.len() {
            let train_slice = &returns[idx..idx + train_window];
            let test_slice = &returns[idx + train_window..idx + train_window + test_window];

            // Optimise on training data
            let (is_sharpe, best_params) = evaluate_fn(train_slice);

            // Evaluate on test data (just compute Sharpe)
            let oos_sharpe = sharpe_ratio(test_slice, 0.0, self.periods);

            let fold_result = WalkForwardFoldResult {
                fold: results.len(),
                train_size: train_slice.len(),
                test_size: test_slice.len(),
                in_sample_sharpe: is_sharpe,
                out_of_sample_sharpe: oos_sharpe,
                best_params,
            };

            info!(
                fold = fold_result.fold,
                is_sharpe = format!("{:.4}", is_sharpe),
                oos_sharpe = format!("{:.4}", oos_sharpe),
                "walk_forward.fold"
            );

            results.push(fold_result);
            idx += step;
        }

        info!(folds = results.len(), "walk_forward.complete");
        results
    }

    /// Simplified walk-forward: uses Sharpe ratio as the sole metric for
    /// both training and test evaluation (no parameter optimisation).
    pub fn run_simple(
        &self,
        returns: &[f64],
        train_window: usize,
        test_window: usize,
        step_size: Option<usize>,
    ) -> Vec<WalkForwardFoldResult> {
        let periods = self.periods;
        self.run(
            returns,
            train_window,
            test_window,
            step_size,
            |train_data| {
                let s = sharpe_ratio(train_data, 0.0, periods);
                (s, HashMap::new())
            },
        )
    }

    /// Detect potential look-ahead bias in walk-forward results.
    ///
    /// Look-ahead bias is suspected when out-of-sample performance
    /// consistently matches or exceeds in-sample performance, which
    /// suggests future data is leaking into training.
    pub fn detect_lookahead_bias(
        results: &[WalkForwardFoldResult],
        threshold: Option<f64>,
    ) -> LookaheadBiasResult {
        let threshold = threshold.unwrap_or(LOOKAHEAD_THRESHOLD);

        if results.is_empty() {
            return LookaheadBiasResult {
                suspected: false,
                avg_oos_is_ratio: 0.0,
                n_suspicious_folds: 0,
                message: "No results to analyze.".to_string(),
            };
        }

        let mut ratios: Vec<f64> = Vec::new();
        let mut n_suspicious = 0;

        for r in results {
            let ratio = if r.in_sample_sharpe != 0.0 {
                r.out_of_sample_sharpe / r.in_sample_sharpe
            } else if r.out_of_sample_sharpe > 0.0 {
                f64::INFINITY
            } else {
                1.0
            };

            ratios.push(ratio);
            if ratio > threshold {
                n_suspicious += 1;
            }
        }

        let avg_ratio = if ratios.is_empty() {
            0.0
        } else {
            // For the mean, treat infinities as a large number
            let finite_ratios: Vec<f64> = ratios
                .iter()
                .map(|&r| if r.is_infinite() { 10.0 } else { r })
                .collect();
            finite_ratios.iter().sum::<f64>() / finite_ratios.len() as f64
        };

        let suspected = n_suspicious > results.len() / 2;

        let message = if suspected {
            let msg = format!(
                "LOOK-AHEAD BIAS SUSPECTED: {}/{} folds have OOS/IS ratio > {:.1} \
                 (avg ratio: {:.2}). Out-of-sample performance should generally degrade vs in-sample.",
                n_suspicious,
                results.len(),
                threshold,
                avg_ratio
            );
            warn!(message = %msg, "walk_forward.lookahead_bias");
            msg
        } else {
            format!(
                "No look-ahead bias detected: {}/{} folds flagged (avg OOS/IS ratio: {:.2}).",
                n_suspicious,
                results.len(),
                avg_ratio
            )
        };

        LookaheadBiasResult {
            suspected,
            avg_oos_is_ratio: (avg_ratio * 10000.0).round() / 10000.0,
            n_suspicious_folds: n_suspicious,
            message,
        }
    }

    /// Compute summary statistics from walk-forward results.
    pub fn summary(results: &[WalkForwardFoldResult]) -> WalkForwardSummary {
        if results.is_empty() {
            return WalkForwardSummary {
                avg_is_sharpe: 0.0,
                avg_oos_sharpe: 0.0,
                oos_degradation: 0.0,
                consistency: 0.0,
            };
        }

        let n = results.len() as f64;
        let avg_is: f64 = results.iter().map(|r| r.in_sample_sharpe).sum::<f64>() / n;
        let avg_oos: f64 = results.iter().map(|r| r.out_of_sample_sharpe).sum::<f64>() / n;
        let degradation = if avg_is != 0.0 {
            (avg_is - avg_oos) / avg_is.abs()
        } else {
            0.0
        };
        let consistency = results
            .iter()
            .filter(|r| r.out_of_sample_sharpe > 0.0)
            .count() as f64
            / n;

        WalkForwardSummary {
            avg_is_sharpe: (avg_is * 10000.0).round() / 10000.0,
            avg_oos_sharpe: (avg_oos * 10000.0).round() / 10000.0,
            oos_degradation: (degradation * 10000.0).round() / 10000.0,
            consistency: (consistency * 10000.0).round() / 10000.0,
        }
    }
}

impl Default for WalkForwardOptimizer {
    fn default() -> Self {
        Self { periods: 252 }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn trending_returns(n: usize) -> Vec<f64> {
        (0..n).map(|i| 0.001 * ((i % 7) as f64 - 2.5)).collect()
    }

    // --- run_simple ---

    #[test]
    fn test_walk_forward_basic() {
        let returns = trending_returns(200);
        let opt = WalkForwardOptimizer::default();
        let results = opt.run_simple(&returns, 100, 50, None);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].train_size, 100);
        assert_eq!(results[0].test_size, 50);
    }

    #[test]
    fn test_walk_forward_custom_step() {
        let returns = trending_returns(300);
        let opt = WalkForwardOptimizer::default();
        let results = opt.run_simple(&returns, 100, 50, Some(25));
        assert!(results.len() > 2);
    }

    #[test]
    fn test_walk_forward_insufficient_data() {
        let returns = trending_returns(10);
        let opt = WalkForwardOptimizer::default();
        let results = opt.run_simple(&returns, 100, 50, None);
        assert!(results.is_empty());
    }

    #[test]
    fn test_walk_forward_fold_indices() {
        let returns = trending_returns(250);
        let opt = WalkForwardOptimizer::default();
        let results = opt.run_simple(&returns, 100, 50, None);
        for (i, r) in results.iter().enumerate() {
            assert_eq!(r.fold, i);
        }
    }

    // --- detect_lookahead_bias ---

    #[test]
    fn test_lookahead_no_results() {
        let result = WalkForwardOptimizer::detect_lookahead_bias(&[], None);
        assert!(!result.suspected);
        assert_eq!(result.n_suspicious_folds, 0);
    }

    #[test]
    fn test_lookahead_no_bias() {
        // OOS should be worse than IS (normal case)
        let results = vec![
            WalkForwardFoldResult {
                fold: 0,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 2.0,
                out_of_sample_sharpe: 1.0,
                best_params: HashMap::new(),
            },
            WalkForwardFoldResult {
                fold: 1,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 1.5,
                out_of_sample_sharpe: 0.8,
                best_params: HashMap::new(),
            },
        ];
        let bias = WalkForwardOptimizer::detect_lookahead_bias(&results, None);
        assert!(!bias.suspected);
    }

    #[test]
    fn test_lookahead_bias_detected() {
        // OOS consistently better than IS = suspicious
        let results = vec![
            WalkForwardFoldResult {
                fold: 0,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 1.0,
                out_of_sample_sharpe: 2.0,
                best_params: HashMap::new(),
            },
            WalkForwardFoldResult {
                fold: 1,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 0.8,
                out_of_sample_sharpe: 1.5,
                best_params: HashMap::new(),
            },
            WalkForwardFoldResult {
                fold: 2,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 1.2,
                out_of_sample_sharpe: 2.1,
                best_params: HashMap::new(),
            },
        ];
        let bias = WalkForwardOptimizer::detect_lookahead_bias(&results, None);
        assert!(bias.suspected);
        assert!(bias.n_suspicious_folds >= 2);
    }

    #[test]
    fn test_lookahead_custom_threshold() {
        let results = vec![WalkForwardFoldResult {
            fold: 0,
            train_size: 100,
            test_size: 50,
            in_sample_sharpe: 1.0,
            out_of_sample_sharpe: 1.05,
            best_params: HashMap::new(),
        }];
        // With threshold 1.0, ratio of 1.05 is suspicious
        let bias = WalkForwardOptimizer::detect_lookahead_bias(&results, Some(1.0));
        assert!(bias.suspected);
    }

    // --- summary ---

    #[test]
    fn test_summary_empty() {
        let summary = WalkForwardOptimizer::summary(&[]);
        assert_eq!(summary.avg_is_sharpe, 0.0);
        assert_eq!(summary.consistency, 0.0);
    }

    #[test]
    fn test_summary_basic() {
        let results = vec![
            WalkForwardFoldResult {
                fold: 0,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 2.0,
                out_of_sample_sharpe: 1.0,
                best_params: HashMap::new(),
            },
            WalkForwardFoldResult {
                fold: 1,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 1.0,
                out_of_sample_sharpe: -0.5,
                best_params: HashMap::new(),
            },
        ];
        let summary = WalkForwardOptimizer::summary(&results);
        assert!((summary.avg_is_sharpe - 1.5).abs() < 0.001);
        assert!((summary.avg_oos_sharpe - 0.25).abs() < 0.001);
        assert!((summary.consistency - 0.5).abs() < 0.001);
        assert!(summary.oos_degradation > 0.0);
    }

    #[test]
    fn test_summary_all_positive_oos() {
        let results = vec![
            WalkForwardFoldResult {
                fold: 0,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 2.0,
                out_of_sample_sharpe: 1.5,
                best_params: HashMap::new(),
            },
            WalkForwardFoldResult {
                fold: 1,
                train_size: 100,
                test_size: 50,
                in_sample_sharpe: 1.8,
                out_of_sample_sharpe: 1.2,
                best_params: HashMap::new(),
            },
        ];
        let summary = WalkForwardOptimizer::summary(&results);
        assert!((summary.consistency - 1.0).abs() < 0.001);
    }

    // --- run with custom evaluate_fn ---

    #[test]
    fn test_walk_forward_custom_evaluate() {
        let returns = trending_returns(200);
        let opt = WalkForwardOptimizer::default();
        let results = opt.run(&returns, 100, 50, None, |train_data| {
            let s = sharpe_ratio(train_data, 0.0, 252);
            let mut params = HashMap::new();
            params.insert("spread".to_string(), serde_json::json!(100));
            (s, params)
        });
        assert!(!results.is_empty());
        assert!(results[0].best_params.contains_key("spread"));
    }
}
