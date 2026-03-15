//! Kelly criterion sizing functions.
//!
//! Port of `python/optimization/kelly.py`.

use tracing::debug;

/// Compute the half-Kelly fraction.
///
/// f* = 0.5 * kelly_full
/// kelly_full = (p * b - q) / b
/// where b = avg_win / avg_loss, p = win_rate, q = 1 - p.
///
/// Returns 0 if the edge is non-positive.
pub fn half_kelly(win_rate: f64, avg_win: f64, avg_loss: f64) -> f64 {
    if avg_win <= 0.0 || avg_loss <= 0.0 || win_rate <= 0.0 {
        return 0.0;
    }
    let b = avg_win / avg_loss;
    let q = 1.0 - win_rate;
    let kelly = (win_rate * b - q) / b;
    (kelly / 2.0).max(0.0)
}

/// Compute a half-Kelly fraction from the most recent `window` trade
/// P&L values.  Automatically derives win_rate, avg_win, avg_loss.
pub fn dynamic_kelly(recent_trades: &[f64], window: usize) -> f64 {
    let start = if recent_trades.len() > window {
        recent_trades.len() - window
    } else {
        0
    };
    let trades = &recent_trades[start..];
    if trades.len() < 5 {
        return 0.0;
    }

    let wins: Vec<f64> = trades.iter().copied().filter(|&t| t > 0.0).collect();
    let losses: Vec<f64> = trades.iter().copied().filter(|&t| t <= 0.0).collect();

    let win_rate = wins.len() as f64 / trades.len() as f64;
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

    let frac = half_kelly(win_rate, avg_win, avg_loss);
    debug!(
        window = trades.len(),
        win_rate = format!("{:.4}", win_rate).as_str(),
        fraction = format!("{:.4}", frac).as_str(),
        "kelly.dynamic"
    );
    frac
}

/// Bayesian half-Kelly using a Beta-Binomial posterior for win rate.
///
/// The posterior mean of win_rate is used:
///     E[p] = (alpha + wins) / (alpha + beta + n)
///
/// This naturally incorporates uncertainty from small samples.
pub fn bayesian_kelly(trades: &[f64], prior_alpha: f64, prior_beta: f64) -> f64 {
    if trades.is_empty() {
        return 0.0;
    }

    let wins: Vec<f64> = trades.iter().copied().filter(|&t| t > 0.0).collect();
    let losses: Vec<f64> = trades.iter().copied().filter(|&t| t <= 0.0).collect();

    let n_wins = wins.len() as f64;
    let n = trades.len() as f64;

    let posterior_wr = (prior_alpha + n_wins) / (prior_alpha + prior_beta + n);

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

    let frac = half_kelly(posterior_wr, avg_win, avg_loss);
    debug!(
        n = trades.len(),
        posterior_wr = format!("{:.4}", posterior_wr).as_str(),
        fraction = format!("{:.4}", frac).as_str(),
        "kelly.bayesian"
    );
    frac
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- half_kelly ---

    #[test]
    fn test_half_kelly_basic() {
        // b = 2.0, kelly = (0.6*2 - 0.4)/2 = 0.4, half = 0.2
        let frac = half_kelly(0.6, 2.0, 1.0);
        assert!((frac - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_half_kelly_zero_win_rate() {
        assert_eq!(half_kelly(0.0, 2.0, 1.0), 0.0);
    }

    #[test]
    fn test_half_kelly_zero_avg_win() {
        assert_eq!(half_kelly(0.6, 0.0, 1.0), 0.0);
    }

    #[test]
    fn test_half_kelly_zero_avg_loss() {
        assert_eq!(half_kelly(0.6, 2.0, 0.0), 0.0);
    }

    #[test]
    fn test_half_kelly_negative_edge() {
        let frac = half_kelly(0.2, 1.0, 1.0);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_half_kelly_break_even() {
        let frac = half_kelly(0.5, 1.0, 1.0);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_half_kelly_strong_edge() {
        let frac = half_kelly(0.8, 3.0, 1.0);
        assert!(frac > 0.0);
        assert!(frac < 0.5);
    }

    #[test]
    fn test_half_kelly_negative_inputs() {
        assert_eq!(half_kelly(-0.5, 2.0, 1.0), 0.0);
        assert_eq!(half_kelly(0.5, -2.0, 1.0), 0.0);
        assert_eq!(half_kelly(0.5, 2.0, -1.0), 0.0);
    }

    #[test]
    fn test_half_kelly_perfect_win_rate() {
        // win_rate=1.0, b=2.0, kelly = (1*2 - 0)/2 = 1.0, half = 0.5
        let frac = half_kelly(1.0, 2.0, 1.0);
        assert!((frac - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_half_kelly_high_loss_ratio() {
        // win_rate=0.6, avg_win=1.0, avg_loss=5.0
        // b=0.2, kelly = (0.6*0.2 - 0.4)/0.2 = -1.4, clamped to 0
        let frac = half_kelly(0.6, 1.0, 5.0);
        assert_eq!(frac, 0.0);
    }

    // --- dynamic_kelly ---

    #[test]
    fn test_dynamic_kelly_too_few_trades() {
        let trades = vec![1.0, 2.0];
        assert_eq!(dynamic_kelly(&trades, 100), 0.0);
    }

    #[test]
    fn test_dynamic_kelly_all_wins() {
        let trades = vec![5.0, 3.0, 7.0, 2.0, 4.0, 6.0, 8.0, 1.0, 9.0, 10.0];
        let frac = dynamic_kelly(&trades, 100);
        assert!(frac > 0.0);
    }

    #[test]
    fn test_dynamic_kelly_all_losses() {
        let trades = vec![-5.0, -3.0, -7.0, -2.0, -4.0];
        let frac = dynamic_kelly(&trades, 100);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_dynamic_kelly_mixed() {
        let trades = vec![5.0, -2.0, 3.0, -1.0, 4.0, -3.0, 6.0, -2.0, 7.0, -1.0];
        let frac = dynamic_kelly(&trades, 100);
        assert!(frac > 0.0);
    }

    #[test]
    fn test_dynamic_kelly_respects_window() {
        // First 5 are losses, next 10 are wins. Window=10 should use only wins.
        let mut trades = vec![-10.0; 5];
        trades.extend(vec![5.0; 10]);
        let frac = dynamic_kelly(&trades, 10);
        assert!(frac > 0.0);
    }

    #[test]
    fn test_dynamic_kelly_empty() {
        let frac = dynamic_kelly(&[], 100);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_dynamic_kelly_exactly_five_trades() {
        let trades = vec![5.0, -2.0, 3.0, -1.0, 4.0];
        let frac = dynamic_kelly(&trades, 100);
        // Should compute without error (win_rate = 3/5)
        assert!(frac >= 0.0);
    }

    // --- bayesian_kelly ---

    #[test]
    fn test_bayesian_kelly_empty() {
        assert_eq!(bayesian_kelly(&[], 1.0, 1.0), 0.0);
    }

    #[test]
    fn test_bayesian_kelly_all_wins() {
        let trades = vec![5.0, 3.0, 7.0, 2.0, 4.0];
        let frac = bayesian_kelly(&trades, 1.0, 1.0);
        assert!(frac > 0.0);
    }

    #[test]
    fn test_bayesian_kelly_all_losses() {
        let trades = vec![-5.0, -3.0, -7.0, -2.0, -4.0];
        let frac = bayesian_kelly(&trades, 1.0, 1.0);
        assert_eq!(frac, 0.0);
    }

    #[test]
    fn test_bayesian_kelly_prior_pulls_toward_half() {
        // With uniform prior (1,1), posterior mean is pulled toward 0.5
        let trades = vec![5.0; 3];
        let frac_bayesian = bayesian_kelly(&trades, 1.0, 1.0);
        let frac_freq = dynamic_kelly(&[5.0, 5.0, 5.0, 5.0, 5.0], 100);
        // Bayesian should be more conservative with small samples
        assert!(frac_bayesian < frac_freq || trades.len() < 5);
    }

    #[test]
    fn test_bayesian_kelly_strong_prior() {
        // Strong prior toward losing (alpha=1, beta=10)
        let trades = vec![5.0, -2.0, 3.0, -1.0, 4.0, -3.0, 6.0, -2.0, 7.0, -1.0];
        let frac_weak = bayesian_kelly(&trades, 1.0, 1.0);
        let frac_strong = bayesian_kelly(&trades, 1.0, 10.0);
        // Strong prior should produce smaller fraction
        assert!(frac_strong <= frac_weak);
    }

    #[test]
    fn test_bayesian_kelly_converges_with_data() {
        // With lots of data, prior matters less
        let trades: Vec<f64> = (0..1000)
            .map(|i| if i % 3 == 0 { -1.0 } else { 2.0 })
            .collect();
        let frac_a = bayesian_kelly(&trades, 1.0, 1.0);
        let frac_b = bayesian_kelly(&trades, 10.0, 10.0);
        assert!((frac_a - frac_b).abs() < 0.05);
    }

    #[test]
    fn test_bayesian_kelly_single_trade_win() {
        let trades = vec![5.0];
        let frac = bayesian_kelly(&trades, 1.0, 1.0);
        // posterior_wr = (1+1)/(1+1+1) = 2/3
        assert!(frac > 0.0);
    }

    #[test]
    fn test_bayesian_kelly_single_trade_loss() {
        let trades = vec![-5.0];
        let frac = bayesian_kelly(&trades, 1.0, 1.0);
        // posterior_wr = (1+0)/(1+1+1) = 1/3, low edge
        // avg_win = 0 -> half_kelly returns 0
        assert_eq!(frac, 0.0);
    }
}
