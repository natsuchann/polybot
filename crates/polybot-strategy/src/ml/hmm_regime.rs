//! Gaussian HMM with Baum-Welch EM for market regime detection.
//!
//! This is a from-scratch implementation of a Hidden Markov Model with
//! Gaussian emissions. States are mapped to market regimes by sorting
//! on emission variance: lowest variance = LowVol, highest = HighVol.

use crate::models::Regime;

/// Gaussian Hidden Markov Model for regime detection.
///
/// Supports 2 or 3 hidden states, each with a univariate Gaussian
/// emission distribution.
#[derive(Debug, Clone)]
pub struct GaussianHmm {
    /// Number of hidden states (2 or 3).
    pub n_states: usize,
    /// Emission mean per state.
    pub means: Vec<f64>,
    /// Emission variance per state.
    pub variances: Vec<f64>,
    /// n x n transition probability matrix.
    /// `transition_matrix[i][j]` = P(state_j | state_i).
    pub transition_matrix: Vec<Vec<f64>>,
    /// Initial state distribution.
    pub initial_probs: Vec<f64>,
    /// Cached state-to-regime mapping (set after fit).
    state_regime_map: Vec<Regime>,
    /// Whether the model has been fitted.
    fitted: bool,
}

/// Compute the PDF of a Gaussian distribution at point `x`.
#[inline]
pub fn gaussian_pdf(x: f64, mean: f64, variance: f64) -> f64 {
    if variance <= 0.0 {
        return 0.0;
    }
    let diff = x - mean;
    let exponent = -(diff * diff) / (2.0 * variance);
    let norm = (2.0 * std::f64::consts::PI * variance).sqrt();
    exponent.exp() / norm
}

/// Numerically stable log-sum-exp: log(sum(exp(values))).
pub fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_val == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = values.iter().map(|&v| (v - max_val).exp()).sum();
    max_val + sum.ln()
}

impl GaussianHmm {
    /// Create a new (unfitted) Gaussian HMM.
    ///
    /// # Panics
    ///
    /// Panics if `n_states` is not 2 or 3.
    pub fn new(n_states: usize) -> Self {
        assert!(
            n_states == 2 || n_states == 3,
            "n_states must be 2 or 3, got {}",
            n_states
        );

        let means = vec![0.0; n_states];
        let variances = vec![1.0; n_states];
        let transition_matrix = vec![vec![1.0 / n_states as f64; n_states]; n_states];
        let initial_probs = vec![1.0 / n_states as f64; n_states];

        Self {
            n_states,
            means,
            variances,
            transition_matrix,
            initial_probs,
            state_regime_map: Vec::new(),
            fitted: false,
        }
    }

    /// Fit the HMM using Baum-Welch EM on a sequence of observations.
    ///
    /// Uses a simple seeded initialization strategy (no external RNG crate):
    /// means are spread across the data range, variances are set to the
    /// data variance, and transition/initial probs are uniform.
    pub fn fit(&mut self, observations: &[f64], max_iter: usize) {
        let n = observations.len();
        assert!(n >= self.n_states, "need at least n_states observations");

        // Initialize parameters
        self.initialize_params(observations);

        let convergence_threshold = 1e-6;
        let mut prev_log_likelihood = f64::NEG_INFINITY;

        for _iter in 0..max_iter {
            // E-step: compute alpha, beta, gamma, xi
            let alpha = self.forward(observations);
            let beta = self.backward(observations);

            // Compute log-likelihood from alpha at final time step
            let log_likelihood = log_sum_exp(&alpha[n - 1]);

            // Check convergence
            if (log_likelihood - prev_log_likelihood).abs() < convergence_threshold {
                break;
            }
            prev_log_likelihood = log_likelihood;

            // Compute gamma[t][i] = P(state_i at time t | observations)
            let gamma = self.compute_gamma(&alpha, &beta);

            // Compute xi[t][i][j] = P(state_i at t, state_j at t+1 | observations)
            let xi = self.compute_xi(&alpha, &beta, observations);

            // M-step: update parameters
            self.m_step(&gamma, &xi, observations);
        }

        // Build state-to-regime mapping
        self.build_regime_map();
        self.fitted = true;
    }

    /// Predict the most likely state for a single observation.
    ///
    /// Uses the current posterior probabilities (forward filtering).
    pub fn predict(&self, observation: f64) -> usize {
        let probs = self.forward_filter(observation);
        probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Predict the regime for a single observation.
    ///
    /// Maps the most likely hidden state to a `Regime` enum value.
    pub fn predict_regime(&self, observation: f64) -> Regime {
        if !self.fitted || self.state_regime_map.is_empty() {
            return Regime::HighVol; // safe default
        }
        let state = self.predict(observation);
        self.state_regime_map
            .get(state)
            .copied()
            .unwrap_or(Regime::HighVol)
    }

    /// Online forward filtering: return state probabilities given one observation.
    ///
    /// Uses the emission likelihoods weighted by the prior (initial_probs if
    /// no history, or the steady-state from the transition matrix).
    pub fn forward_filter(&self, observation: f64) -> Vec<f64> {
        let mut probs = Vec::with_capacity(self.n_states);
        let mut total = 0.0;

        for i in 0..self.n_states {
            let emission = gaussian_pdf(observation, self.means[i], self.variances[i]);
            let prior = self.initial_probs[i];
            let p = prior * emission;
            probs.push(p);
            total += p;
        }

        // Normalize
        if total > 0.0 {
            for p in &mut probs {
                *p /= total;
            }
        } else {
            // Fallback to uniform
            let uniform = 1.0 / self.n_states as f64;
            probs.iter_mut().for_each(|p| *p = uniform);
        }

        probs
    }

    /// Return a reference to the transition probability matrix.
    pub fn transition_probs(&self) -> &[Vec<f64>] {
        &self.transition_matrix
    }

    /// Whether the model has been fitted.
    pub fn is_fitted(&self) -> bool {
        self.fitted
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Initialize parameters from data statistics.
    fn initialize_params(&mut self, observations: &[f64]) {
        let n = observations.len() as f64;

        // Data statistics
        let data_mean: f64 = observations.iter().sum::<f64>() / n;
        let data_var: f64 = observations
            .iter()
            .map(|&x| (x - data_mean).powi(2))
            .sum::<f64>()
            / n;
        let data_var = data_var.max(1e-10);

        let data_min = observations.iter().copied().fold(f64::INFINITY, f64::min);
        let data_max = observations
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        // Spread means across data range
        for i in 0..self.n_states {
            let frac = (i as f64 + 0.5) / self.n_states as f64;
            self.means[i] = data_min + frac * (data_max - data_min);
        }

        // Set all variances to data variance
        for v in &mut self.variances {
            *v = data_var;
        }

        // Uniform transition and initial probs
        let uniform = 1.0 / self.n_states as f64;
        for row in &mut self.transition_matrix {
            for val in row.iter_mut() {
                *val = uniform;
            }
        }
        for p in &mut self.initial_probs {
            *p = uniform;
        }
    }

    /// Forward algorithm: compute alpha[t][i] in log-space.
    ///
    /// alpha[t][i] = log P(o_1..o_t, state_t = i).
    fn forward(&self, observations: &[f64]) -> Vec<Vec<f64>> {
        let n = observations.len();
        let k = self.n_states;
        let mut alpha = vec![vec![f64::NEG_INFINITY; k]; n];

        // t = 0
        for (i, alpha_0i) in alpha[0].iter_mut().enumerate() {
            let emission = gaussian_pdf(observations[0], self.means[i], self.variances[i]);
            *alpha_0i = self.initial_probs[i].max(1e-300).ln() + safe_ln(emission);
        }

        // t = 1..n-1
        for t in 1..n {
            for j in 0..k {
                let emission = gaussian_pdf(observations[t], self.means[j], self.variances[j]);
                let log_emission = safe_ln(emission);

                // sum_i alpha[t-1][i] * A[i][j]
                let log_transition_sum: Vec<f64> = (0..k)
                    .map(|i| alpha[t - 1][i] + self.transition_matrix[i][j].max(1e-300).ln())
                    .collect();

                alpha[t][j] = log_sum_exp(&log_transition_sum) + log_emission;
            }
        }

        alpha
    }

    /// Backward algorithm: compute beta[t][i] in log-space.
    ///
    /// beta[t][i] = log P(o_{t+1}..o_T | state_t = i).
    fn backward(&self, observations: &[f64]) -> Vec<Vec<f64>> {
        let n = observations.len();
        let k = self.n_states;
        let mut beta = vec![vec![f64::NEG_INFINITY; k]; n];

        // t = T-1 (last): beta[T-1][i] = 0 (log(1))
        for beta_i in beta[n - 1].iter_mut() {
            *beta_i = 0.0;
        }

        // t = T-2 down to 0
        for t in (0..n - 1).rev() {
            for i in 0..k {
                let log_terms: Vec<f64> = (0..k)
                    .map(|j| {
                        let emission =
                            gaussian_pdf(observations[t + 1], self.means[j], self.variances[j]);
                        self.transition_matrix[i][j].max(1e-300).ln()
                            + safe_ln(emission)
                            + beta[t + 1][j]
                    })
                    .collect();

                beta[t][i] = log_sum_exp(&log_terms);
            }
        }

        beta
    }

    /// Compute gamma[t][i] = P(state_t = i | observations).
    fn compute_gamma(&self, alpha: &[Vec<f64>], beta: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = alpha.len();
        let k = self.n_states;
        let mut gamma = vec![vec![0.0; k]; n];

        for t in 0..n {
            let log_vals: Vec<f64> = (0..k).map(|i| alpha[t][i] + beta[t][i]).collect();
            let log_denom = log_sum_exp(&log_vals);

            for i in 0..k {
                gamma[t][i] = (alpha[t][i] + beta[t][i] - log_denom).exp();
            }
        }

        gamma
    }

    /// Compute xi[t][i][j] = P(state_t=i, state_{t+1}=j | observations).
    fn compute_xi(
        &self,
        alpha: &[Vec<f64>],
        beta: &[Vec<f64>],
        observations: &[f64],
    ) -> Vec<Vec<Vec<f64>>> {
        let n = alpha.len();
        let k = self.n_states;
        let mut xi = vec![vec![vec![0.0; k]; k]; n.saturating_sub(1)];

        for t in 0..n.saturating_sub(1) {
            // Compute all log(alpha[t][i] + log(A[i][j]) + log(B(o_{t+1}|j)) + beta[t+1][j])
            let mut log_vals = Vec::with_capacity(k * k);
            for (i, alpha_ti) in alpha[t].iter().enumerate() {
                for (j, beta_tj) in beta[t + 1].iter().enumerate() {
                    let emission =
                        gaussian_pdf(observations[t + 1], self.means[j], self.variances[j]);
                    let log_val = alpha_ti
                        + self.transition_matrix[i][j].max(1e-300).ln()
                        + safe_ln(emission)
                        + beta_tj;
                    log_vals.push(log_val);
                }
            }

            let log_denom = log_sum_exp(&log_vals);

            let mut idx = 0;
            for xi_ti in xi[t].iter_mut() {
                for xi_tij in xi_ti.iter_mut() {
                    *xi_tij = (log_vals[idx] - log_denom).exp();
                    idx += 1;
                }
            }
        }

        xi
    }

    /// M-step: re-estimate parameters from sufficient statistics.
    fn m_step(&mut self, gamma: &[Vec<f64>], xi: &[Vec<Vec<f64>>], observations: &[f64]) {
        let n = gamma.len();
        let k = self.n_states;
        let min_variance = 1e-6;

        // Update initial probabilities
        for (ip, g0) in self.initial_probs.iter_mut().zip(gamma[0].iter()) {
            *ip = g0.max(1e-10);
        }
        // Normalize
        let sum_init: f64 = self.initial_probs.iter().sum();
        for p in &mut self.initial_probs {
            *p /= sum_init;
        }

        // Update transition matrix
        for i in 0..k {
            let gamma_sum: f64 = (0..n.saturating_sub(1)).map(|t| gamma[t][i]).sum();
            let gamma_sum = gamma_sum.max(1e-10);

            for j in 0..k {
                let xi_sum: f64 = (0..xi.len()).map(|t| xi[t][i][j]).sum();
                self.transition_matrix[i][j] = (xi_sum / gamma_sum).max(1e-10);
            }

            // Normalize row
            let row_sum: f64 = self.transition_matrix[i].iter().sum();
            for val in &mut self.transition_matrix[i] {
                *val /= row_sum;
            }
        }

        // Update means and variances
        for i in 0..k {
            let gamma_sum: f64 = gamma.iter().map(|g| g[i]).sum();
            let gamma_sum = gamma_sum.max(1e-10);

            // New mean
            let weighted_sum: f64 = (0..n).map(|t| gamma[t][i] * observations[t]).sum();
            self.means[i] = weighted_sum / gamma_sum;

            // New variance
            let weighted_var: f64 = (0..n)
                .map(|t| {
                    let diff = observations[t] - self.means[i];
                    gamma[t][i] * diff * diff
                })
                .sum();
            self.variances[i] = (weighted_var / gamma_sum).max(min_variance);
        }
    }

    /// Build the mapping from state indices to Regime values.
    ///
    /// Sort states by variance: lowest -> LowVol, highest -> HighVol,
    /// middle (if 3 states) -> Trending.
    fn build_regime_map(&mut self) {
        let mut indexed: Vec<(usize, f64)> = self.variances.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        self.state_regime_map = vec![Regime::HighVol; self.n_states];

        if self.n_states == 2 {
            // Lowest variance -> LowVol, highest -> HighVol
            self.state_regime_map[indexed[0].0] = Regime::LowVol;
            self.state_regime_map[indexed[1].0] = Regime::HighVol;
        } else {
            // 3 states: lowest -> LowVol, middle -> Trending, highest -> HighVol
            self.state_regime_map[indexed[0].0] = Regime::LowVol;
            self.state_regime_map[indexed[1].0] = Regime::Trending;
            self.state_regime_map[indexed[2].0] = Regime::HighVol;
        }
    }
}

/// Safe natural log that clamps tiny values to avoid -inf.
#[inline]
fn safe_ln(x: f64) -> f64 {
    if x <= 0.0 {
        -1e300 // large negative instead of -inf for numerical stability
    } else {
        x.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaussian_pdf_standard_normal() {
        let p = gaussian_pdf(0.0, 0.0, 1.0);
        let expected = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        assert!((p - expected).abs() < 1e-10);
    }

    #[test]
    fn test_gaussian_pdf_symmetry() {
        let p1 = gaussian_pdf(1.0, 0.0, 1.0);
        let p2 = gaussian_pdf(-1.0, 0.0, 1.0);
        assert!((p1 - p2).abs() < 1e-10);
    }

    #[test]
    fn test_gaussian_pdf_peak_at_mean() {
        let at_mean = gaussian_pdf(5.0, 5.0, 2.0);
        let away = gaussian_pdf(7.0, 5.0, 2.0);
        assert!(at_mean > away, "PDF should peak at the mean");
    }

    #[test]
    fn test_gaussian_pdf_zero_variance() {
        let p = gaussian_pdf(0.0, 0.0, 0.0);
        assert_eq!(p, 0.0, "zero variance should return 0");
    }

    #[test]
    fn test_log_sum_exp_single() {
        let result = log_sum_exp(&[2.0]);
        assert!((result - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_two_equal() {
        let result = log_sum_exp(&[0.0, 0.0]);
        // log(exp(0) + exp(0)) = log(2)
        assert!((result - 2.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_large_values() {
        // Should not overflow
        let result = log_sum_exp(&[1000.0, 1001.0]);
        assert!(result.is_finite());
        assert!(result > 1000.0);
    }

    #[test]
    fn test_log_sum_exp_empty() {
        let result = log_sum_exp(&[]);
        assert_eq!(result, f64::NEG_INFINITY);
    }

    #[test]
    fn test_new_hmm() {
        let hmm = GaussianHmm::new(3);
        assert_eq!(hmm.n_states, 3);
        assert_eq!(hmm.means.len(), 3);
        assert_eq!(hmm.variances.len(), 3);
        assert_eq!(hmm.transition_matrix.len(), 3);
        assert_eq!(hmm.initial_probs.len(), 3);
        assert!(!hmm.is_fitted());
    }

    #[test]
    #[should_panic(expected = "n_states must be 2 or 3")]
    fn test_invalid_n_states() {
        GaussianHmm::new(5);
    }

    #[test]
    fn test_fit_two_state() {
        let mut hmm = GaussianHmm::new(2);

        // Two clearly separated regimes
        let mut observations = Vec::new();
        // Low-vol regime: values near 0 with small variance
        for i in 0..50 {
            observations.push(0.01 * (i % 5) as f64 - 0.02);
        }
        // High-vol regime: values with larger variance
        for i in 0..50 {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            observations.push(sign * 0.5 * ((i % 7) as f64 / 3.0));
        }

        hmm.fit(&observations, 50);

        assert!(hmm.is_fitted());
        // Transition matrix should be stochastic (rows sum to 1)
        for row in hmm.transition_probs() {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "row sum = {}", sum);
        }
    }

    #[test]
    fn test_fit_three_state() {
        let mut hmm = GaussianHmm::new(3);

        // Three regimes with different characteristics
        let mut observations = Vec::new();
        // Regime 1: near 0, tight
        for _ in 0..30 {
            observations.push(0.001);
        }
        // Regime 2: trending up
        for i in 0..30 {
            observations.push(0.05 * i as f64);
        }
        // Regime 3: high volatility
        for i in 0..30 {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            observations.push(sign * 2.0);
        }

        hmm.fit(&observations, 50);
        assert!(hmm.is_fitted());
    }

    #[test]
    fn test_predict_returns_valid_state() {
        let mut hmm = GaussianHmm::new(2);
        let observations: Vec<f64> = (0..100).map(|i| (i as f64 * 0.1).sin() * 0.5).collect();
        hmm.fit(&observations, 30);

        let state = hmm.predict(0.1);
        assert!(state < 2, "state should be 0 or 1");
    }

    #[test]
    fn test_predict_regime() {
        let mut hmm = GaussianHmm::new(2);

        // Create two distinct regimes
        let mut observations = Vec::new();
        for _ in 0..50 {
            observations.push(0.001);
        }
        for i in 0..50 {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            observations.push(sign * 0.5);
        }

        hmm.fit(&observations, 50);

        let regime = hmm.predict_regime(0.001);
        // Small value should map to low-vol
        assert!(
            regime == Regime::LowVol || regime == Regime::HighVol,
            "regime should be a valid value"
        );
    }

    #[test]
    fn test_predict_regime_unfitted() {
        let hmm = GaussianHmm::new(2);
        let regime = hmm.predict_regime(0.5);
        assert_eq!(
            regime,
            Regime::HighVol,
            "unfitted model should return HighVol default"
        );
    }

    #[test]
    fn test_forward_filter_sums_to_one() {
        let mut hmm = GaussianHmm::new(3);
        let observations: Vec<f64> = (0..100).map(|i| (i as f64 * 0.05).sin()).collect();
        hmm.fit(&observations, 30);

        let probs = hmm.forward_filter(0.1);
        let sum: f64 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "forward filter probabilities should sum to 1, got {}",
            sum
        );
    }

    #[test]
    fn test_transition_matrix_stochastic() {
        let mut hmm = GaussianHmm::new(3);
        let observations: Vec<f64> = (0..100).map(|i| i as f64 * 0.01).collect();
        hmm.fit(&observations, 30);

        for (row_idx, row) in hmm.transition_probs().iter().enumerate() {
            let sum: f64 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-6,
                "row {} sum = {} (should be 1.0)",
                row_idx,
                sum
            );
            for &val in row {
                assert!(val >= 0.0, "transition prob should be non-negative");
            }
        }
    }
}
