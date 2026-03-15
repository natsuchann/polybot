//! Performance metrics for backtesting and strategy evaluation.
//!
//! Provides both basic ratios (Sharpe, Sortino, drawdown, win rate,
//! profit factor, Calmar) and advanced metrics (Deflated Sharpe Ratio,
//! Combinatorial Purged Cross-Validation Sharpe).
//!
//! All numeric computation uses `f64`.

use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

// ---------------------------------------------------------------------------
// Basic ratios
// ---------------------------------------------------------------------------

/// Annualised Sharpe ratio.
///
/// `Sharpe = mean(excess) / std(excess) * sqrt(periods)`
pub fn sharpe_ratio(returns: &[f64], risk_free_rate: f64, periods: usize) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let rf_per_period = risk_free_rate / periods as f64;
    let excess: Vec<f64> = returns.iter().map(|r| r - rf_per_period).collect();
    let mu = mean(&excess);
    let sigma = std_dev(&excess);
    if sigma == 0.0 {
        return 0.0;
    }
    mu / sigma * (periods as f64).sqrt()
}

/// Annualised Sortino ratio (downside deviation only).
pub fn sortino_ratio(returns: &[f64], risk_free_rate: f64, periods: usize) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let rf_per_period = risk_free_rate / periods as f64;
    let excess: Vec<f64> = returns.iter().map(|r| r - rf_per_period).collect();
    let mu = mean(&excess);
    let downside: Vec<f64> = excess.iter().copied().filter(|&x| x < 0.0).collect();
    if downside.is_empty() {
        return if mu > 0.0 { f64::INFINITY } else { 0.0 };
    }
    let dd = std_dev(&downside);
    if dd == 0.0 {
        return 0.0;
    }
    mu / dd * (periods as f64).sqrt()
}

/// Maximum drawdown as a positive fraction (0..1).
pub fn max_drawdown(equity_curve: &[f64]) -> f64 {
    if equity_curve.len() < 2 {
        return 0.0;
    }
    let mut peak = equity_curve[0];
    let mut worst = 0.0_f64;
    for &val in equity_curve {
        if val > peak {
            peak = val;
        }
        let dd = if peak != 0.0 {
            (peak - val) / peak
        } else {
            0.0
        };
        if dd > worst {
            worst = dd;
        }
    }
    worst
}

/// Win rate: fraction of returns that are positive.
pub fn win_rate(returns: &[f64]) -> f64 {
    if returns.is_empty() {
        return 0.0;
    }
    let wins = returns.iter().filter(|&&r| r > 0.0).count();
    wins as f64 / returns.len() as f64
}

/// Profit factor: gross profit / gross loss.
pub fn profit_factor(returns: &[f64]) -> f64 {
    let gross_profit: f64 = returns.iter().filter(|&&r| r > 0.0).sum();
    let gross_loss: f64 = returns.iter().filter(|&&r| r < 0.0).map(|r| r.abs()).sum();
    if gross_loss == 0.0 {
        return if gross_profit > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
    }
    gross_profit / gross_loss
}

/// Calmar ratio: annualised return / max drawdown.
pub fn calmar_ratio(returns: &[f64], equity_curve: &[f64], periods: usize) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let annual_ret = mean(returns) * periods as f64;
    let dd = max_drawdown(equity_curve);
    if dd == 0.0 {
        return if annual_ret > 0.0 { f64::INFINITY } else { 0.0 };
    }
    annual_ret / dd
}

// ---------------------------------------------------------------------------
// Advanced metrics
// ---------------------------------------------------------------------------

/// Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).
///
/// Adjusts the observed Sharpe for the number of trials (strategies
/// tested), non-normal returns, and sample length.
///
/// Returns the probability that the observed Sharpe is genuine (0..1).
///
/// # Arguments
/// * `observed_sharpe` — the measured Sharpe ratio
/// * `n_trials` — number of strategies / configurations tested
/// * `skewness` — skewness of the return distribution (0 for normal)
/// * `kurtosis` — kurtosis of the return distribution (3 for normal)
/// * `n_obs` — number of return observations
pub fn deflated_sharpe_ratio(
    observed_sharpe: f64,
    n_trials: usize,
    skewness: f64,
    kurtosis: f64,
    n_obs: usize,
) -> f64 {
    if n_trials == 0 || n_obs == 0 {
        return 0.0;
    }

    let normal = Normal::new(0.0, 1.0).unwrap();
    let euler_mascheroni: f64 = 0.5772156649;
    let e = std::f64::consts::E;

    // Expected maximum Sharpe under the null (multiple testing)
    let inv_cdf_1 = normal.inverse_cdf(1.0 - 1.0 / n_trials as f64);
    let inv_cdf_2 = normal.inverse_cdf(1.0 - 1.0 / (n_trials as f64 * e));
    let expected_max_sharpe = (1.0 - euler_mascheroni) * inv_cdf_1 + euler_mascheroni * inv_cdf_2;

    // Standard error corrected for skew/kurtosis
    let se_inner = (1.0 - skewness * observed_sharpe
        + (kurtosis - 1.0) / 4.0 * observed_sharpe.powi(2))
        / n_obs as f64;
    if se_inner <= 0.0 {
        return 0.0;
    }
    let se = se_inner.sqrt();
    if se == 0.0 {
        return 0.0;
    }

    let test_stat = (observed_sharpe - expected_max_sharpe) / se;
    normal.cdf(test_stat)
}

/// Combinatorial Purged Cross-Validation Sharpe estimate.
///
/// Splits the return series into `n_splits` contiguous blocks, uses
/// every combination of `n_test_splits` blocks as test sets (the rest as
/// training), and reports the **median** Sharpe across all folds.
pub fn cpcv_sharpe(returns: &[f64], n_splits: usize, n_test_splits: usize) -> f64 {
    if returns.len() < n_splits || n_test_splits == 0 || n_test_splits >= n_splits {
        return 0.0;
    }

    let block_size = returns.len() / n_splits;
    if block_size < 2 {
        return 0.0;
    }

    let blocks: Vec<&[f64]> = (0..n_splits)
        .map(|i| &returns[i * block_size..(i + 1) * block_size])
        .collect();

    let mut sharpes: Vec<f64> = Vec::new();

    // Generate all combinations of n_test_splits from 0..n_splits
    let combos = combinations(n_splits, n_test_splits);

    for combo in &combos {
        let test_returns: Vec<f64> = combo
            .iter()
            .flat_map(|&i| blocks[i].iter().copied())
            .collect();
        if test_returns.len() < 2 {
            continue;
        }
        let s = sharpe_ratio(&test_returns, 0.0, 252);
        sharpes.push(s);
    }

    if sharpes.is_empty() {
        return 0.0;
    }

    sharpes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    median_sorted(&sharpes)
}

// ---------------------------------------------------------------------------
// BacktestMetrics aggregate struct
// ---------------------------------------------------------------------------

/// Aggregate metrics for a backtest run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestMetrics {
    pub sharpe: f64,
    pub sortino: f64,
    pub max_drawdown: f64,
    pub win_rate: f64,
    pub profit_factor: f64,
    pub calmar: f64,
    pub deflated_sharpe: f64,
    pub cpcv_sharpe: f64,
    pub total_return: f64,
    pub n_trades: usize,
}

impl BacktestMetrics {
    /// Compute all metrics from returns and equity curve.
    ///
    /// # Arguments
    /// * `returns` — per-period returns
    /// * `equity_curve` — cumulative equity values
    /// * `n_trials` — number of strategy variants tested (for DSR)
    /// * `periods` — annualisation factor (252 for daily, etc.)
    pub fn compute(returns: &[f64], equity_curve: &[f64], n_trials: usize, periods: usize) -> Self {
        let sharpe_val = sharpe_ratio(returns, 0.0, periods);
        let sortino_val = sortino_ratio(returns, 0.0, periods);
        let dd = max_drawdown(equity_curve);
        let wr = win_rate(returns);
        let pf = profit_factor(returns);
        let calmar_val = calmar_ratio(returns, equity_curve, periods);

        // Skewness and kurtosis for DSR
        let skew = skewness(returns);
        let kurt = kurtosis(returns);
        let dsr = if n_trials > 0 {
            deflated_sharpe_ratio(sharpe_val, n_trials, skew, kurt, returns.len())
        } else {
            0.0
        };

        let cpcv = if returns.len() >= 12 {
            cpcv_sharpe(returns, 6, 2)
        } else {
            0.0
        };

        let total_return = if !equity_curve.is_empty() && equity_curve[0] != 0.0 {
            (equity_curve.last().copied().unwrap_or(equity_curve[0]) - equity_curve[0])
                / equity_curve[0]
        } else {
            0.0
        };

        Self {
            sharpe: sharpe_val,
            sortino: sortino_val,
            max_drawdown: dd,
            win_rate: wr,
            profit_factor: pf,
            calmar: calmar_val,
            deflated_sharpe: dsr,
            cpcv_sharpe: cpcv,
            total_return,
            n_trades: returns.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Arithmetic mean.
fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

/// Sample standard deviation (ddof=1).
fn std_dev(data: &[f64]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }
    let m = mean(data);
    let var: f64 = data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (data.len() - 1) as f64;
    var.sqrt()
}

/// Sample skewness.
fn skewness(data: &[f64]) -> f64 {
    if data.len() < 3 {
        return 0.0;
    }
    let n = data.len() as f64;
    let m = mean(data);
    let s = std_dev(data);
    if s == 0.0 {
        return 0.0;
    }
    let m3: f64 = data.iter().map(|x| ((x - m) / s).powi(3)).sum::<f64>() / n;
    m3
}

/// Sample excess kurtosis + 3 (i.e. normal = 3.0).
fn kurtosis(data: &[f64]) -> f64 {
    if data.len() < 4 {
        return 3.0;
    }
    let n = data.len() as f64;
    let m = mean(data);
    let s = std_dev(data);
    if s == 0.0 {
        return 3.0;
    }
    let m4: f64 = data.iter().map(|x| ((x - m) / s).powi(4)).sum::<f64>() / n;
    m4
}

/// Median of a sorted slice.
fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

/// Generate all combinations of `k` items from `0..n`.
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    let mut combo = Vec::with_capacity(k);
    combinations_helper(n, k, 0, &mut combo, &mut result);
    result
}

fn combinations_helper(
    n: usize,
    k: usize,
    start: usize,
    current: &mut Vec<usize>,
    result: &mut Vec<Vec<usize>>,
) {
    if current.len() == k {
        result.push(current.clone());
        return;
    }
    for i in start..n {
        current.push(i);
        combinations_helper(n, k, i + 1, current, result);
        current.pop();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- mean / std_dev helpers ---

    #[test]
    fn test_mean_empty() {
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn test_mean_basic() {
        assert!((mean(&[1.0, 2.0, 3.0]) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_std_dev_basic() {
        let s = std_dev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert!((s - 2.1380899352993952).abs() < 1e-10);
    }

    // --- sharpe_ratio ---

    #[test]
    fn test_sharpe_empty() {
        assert_eq!(sharpe_ratio(&[], 0.0, 252), 0.0);
    }

    #[test]
    fn test_sharpe_single() {
        assert_eq!(sharpe_ratio(&[0.01], 0.0, 252), 0.0);
    }

    #[test]
    fn test_sharpe_constant_returns() {
        // All same -> std = 0 -> sharpe = 0
        assert_eq!(sharpe_ratio(&[0.01, 0.01, 0.01], 0.0, 252), 0.0);
    }

    #[test]
    fn test_sharpe_positive() {
        let returns: Vec<f64> = (0..100)
            .map(|i| 0.001 + 0.0001 * (i as f64 % 5.0))
            .collect();
        let s = sharpe_ratio(&returns, 0.0, 252);
        assert!(
            s > 0.0,
            "Sharpe should be positive for consistently positive returns"
        );
    }

    #[test]
    fn test_sharpe_with_risk_free() {
        let returns = vec![0.01, 0.02, -0.005, 0.015, 0.008];
        let s0 = sharpe_ratio(&returns, 0.0, 252);
        let s1 = sharpe_ratio(&returns, 0.05, 252);
        assert!(s1 < s0, "Higher risk-free rate should lower Sharpe");
    }

    // --- sortino_ratio ---

    #[test]
    fn test_sortino_empty() {
        assert_eq!(sortino_ratio(&[], 0.0, 252), 0.0);
    }

    #[test]
    fn test_sortino_no_downside() {
        let returns = vec![0.01, 0.02, 0.03];
        let s = sortino_ratio(&returns, 0.0, 252);
        assert!(s.is_infinite(), "No downside should give infinite Sortino");
    }

    #[test]
    fn test_sortino_mixed() {
        let returns = vec![0.01, -0.005, 0.02, -0.01, 0.015];
        let s = sortino_ratio(&returns, 0.0, 252);
        assert!(s > 0.0);
    }

    // --- max_drawdown ---

    #[test]
    fn test_drawdown_empty() {
        assert_eq!(max_drawdown(&[]), 0.0);
    }

    #[test]
    fn test_drawdown_single() {
        assert_eq!(max_drawdown(&[100.0]), 0.0);
    }

    #[test]
    fn test_drawdown_monotonic_up() {
        assert_eq!(max_drawdown(&[100.0, 110.0, 120.0]), 0.0);
    }

    #[test]
    fn test_drawdown_known() {
        // Peak = 100, drops to 80 = 20% drawdown
        let equity = vec![100.0, 110.0, 80.0, 90.0, 95.0];
        let dd = max_drawdown(&equity);
        // Max drawdown from peak 110 to trough 80 = (110-80)/110
        assert!((dd - 30.0 / 110.0).abs() < 1e-10);
    }

    #[test]
    fn test_drawdown_full_loss() {
        let equity = vec![100.0, 50.0, 0.0];
        assert!((max_drawdown(&equity) - 1.0).abs() < 1e-10);
    }

    // --- win_rate ---

    #[test]
    fn test_win_rate_empty() {
        assert_eq!(win_rate(&[]), 0.0);
    }

    #[test]
    fn test_win_rate_all_positive() {
        assert_eq!(win_rate(&[0.01, 0.02, 0.03]), 1.0);
    }

    #[test]
    fn test_win_rate_mixed() {
        assert!((win_rate(&[0.01, -0.01, 0.02, -0.005]) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_win_rate_all_negative() {
        assert_eq!(win_rate(&[-0.01, -0.02]), 0.0);
    }

    #[test]
    fn test_win_rate_with_zeros() {
        // zeros are not wins
        assert!((win_rate(&[0.01, 0.0, -0.01]) - 1.0 / 3.0).abs() < 1e-10);
    }

    // --- profit_factor ---

    #[test]
    fn test_profit_factor_no_loss() {
        assert!(profit_factor(&[0.01, 0.02]).is_infinite());
    }

    #[test]
    fn test_profit_factor_no_profit() {
        assert_eq!(profit_factor(&[-0.01, -0.02]), 0.0);
    }

    #[test]
    fn test_profit_factor_mixed() {
        let pf = profit_factor(&[0.10, -0.05]);
        assert!((pf - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_profit_factor_empty() {
        assert_eq!(profit_factor(&[]), 0.0);
    }

    // --- calmar_ratio ---

    #[test]
    fn test_calmar_empty() {
        assert_eq!(calmar_ratio(&[], &[], 252), 0.0);
    }

    #[test]
    fn test_calmar_no_drawdown() {
        let returns = vec![0.01, 0.02, 0.03];
        let equity = vec![100.0, 101.0, 103.0, 106.0];
        let c = calmar_ratio(&returns, &equity, 252);
        assert!(c.is_infinite());
    }

    #[test]
    fn test_calmar_known() {
        let returns = vec![0.01, -0.02, 0.015];
        let equity = vec![100.0, 101.0, 98.98, 100.464];
        let c = calmar_ratio(&returns, &equity, 252);
        assert!(c > 0.0);
    }

    // --- deflated_sharpe_ratio ---

    #[test]
    fn test_dsr_zero_trials() {
        assert_eq!(deflated_sharpe_ratio(1.5, 0, 0.0, 3.0, 100), 0.0);
    }

    #[test]
    fn test_dsr_zero_obs() {
        assert_eq!(deflated_sharpe_ratio(1.5, 10, 0.0, 3.0, 0), 0.0);
    }

    #[test]
    fn test_dsr_single_trial_high_sharpe() {
        let dsr = deflated_sharpe_ratio(3.0, 1, 0.0, 3.0, 252);
        assert!(dsr > 0.5, "High Sharpe with 1 trial should be significant");
    }

    #[test]
    fn test_dsr_many_trials_penalises() {
        let dsr1 = deflated_sharpe_ratio(2.0, 1, 0.0, 3.0, 252);
        let dsr100 = deflated_sharpe_ratio(2.0, 100, 0.0, 3.0, 252);
        assert!(
            dsr100 < dsr1,
            "More trials should lower DSR: dsr1={dsr1}, dsr100={dsr100}"
        );
    }

    #[test]
    fn test_dsr_returns_probability() {
        let dsr = deflated_sharpe_ratio(1.5, 10, 0.0, 3.0, 252);
        assert!(dsr >= 0.0 && dsr <= 1.0, "DSR should be a probability");
    }

    // --- cpcv_sharpe ---

    #[test]
    fn test_cpcv_insufficient_data() {
        assert_eq!(cpcv_sharpe(&[0.01, 0.02], 6, 2), 0.0);
    }

    #[test]
    fn test_cpcv_valid() {
        let returns: Vec<f64> = (0..120).map(|i| 0.001 * ((i % 7) as f64 - 3.0)).collect();
        let c = cpcv_sharpe(&returns, 6, 2);
        // Should be finite
        assert!(c.is_finite());
    }

    #[test]
    fn test_cpcv_n_test_ge_n_splits() {
        assert_eq!(cpcv_sharpe(&[0.01; 100], 6, 6), 0.0);
    }

    // --- BacktestMetrics ---

    #[test]
    fn test_metrics_compute_basic() {
        let returns: Vec<f64> = (0..100).map(|i| 0.001 * ((i % 5) as f64 - 1.5)).collect();
        let mut equity = vec![10_000.0];
        for &r in &returns {
            let last = *equity.last().unwrap();
            equity.push(last * (1.0 + r));
        }
        let m = BacktestMetrics::compute(&returns, &equity, 5, 252);
        assert!(m.sharpe.is_finite());
        assert!(m.sortino.is_finite());
        assert!(m.max_drawdown >= 0.0);
        assert!(m.win_rate >= 0.0 && m.win_rate <= 1.0);
        assert!(m.n_trades == 100);
    }

    #[test]
    fn test_metrics_empty() {
        let m = BacktestMetrics::compute(&[], &[], 1, 252);
        assert_eq!(m.sharpe, 0.0);
        assert_eq!(m.n_trades, 0);
    }

    // --- skewness / kurtosis ---

    #[test]
    fn test_skewness_symmetric() {
        let data = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let s = skewness(&data);
        assert!(
            s.abs() < 0.01,
            "Symmetric data should have near-zero skewness"
        );
    }

    #[test]
    fn test_kurtosis_normal_like() {
        // For a uniform-ish small sample kurtosis should be around 1.7-3ish
        let data = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let k = kurtosis(&data);
        assert!(k > 0.0 && k < 10.0);
    }

    // --- combinations ---

    #[test]
    fn test_combinations_basic() {
        let combos = combinations(4, 2);
        assert_eq!(combos.len(), 6); // C(4,2) = 6
    }

    #[test]
    fn test_combinations_all() {
        let combos = combinations(3, 3);
        assert_eq!(combos.len(), 1);
        assert_eq!(combos[0], vec![0, 1, 2]);
    }
}
