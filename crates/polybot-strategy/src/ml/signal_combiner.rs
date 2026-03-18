//! Bayesian stacking for optimal signal combination.
//!
//! Combines probability estimates from multiple signal sources using
//! Bayesian model averaging with online weight updates.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A single signal source with its probability estimate and confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalSource {
    pub name: String,
    pub weight: f64,
    pub probability: f64,
    pub confidence: f64,
}

impl SignalSource {
    pub fn new(name: impl Into<String>, weight: f64, probability: f64, confidence: f64) -> Self {
        Self {
            name: name.into(),
            weight,
            probability,
            confidence,
        }
    }
}

/// Combined signal produced by the Bayesian stacker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombinedSignal {
    /// Combined probability estimate in [0, 1].
    pub probability: f64,
    /// Combined confidence in [0, 1].
    pub confidence: f64,
    /// Names of the sources that contributed.
    pub contributing_sources: Vec<String>,
}

// ---------------------------------------------------------------------------
// Bayesian Stacker
// ---------------------------------------------------------------------------

/// Bayesian model averaging for combining multiple signal sources.
///
/// Maintains posterior weights for each source and updates them via
/// Bayesian updating when outcome data becomes available.
#[derive(Debug, Clone)]
pub struct BayesianStacker {
    /// Posterior weights per source (name -> weight).
    pub weights: HashMap<String, f64>,
    /// Learning rate for weight updates.
    pub learning_rate: f64,
    /// Strength of the prior (higher = slower adaptation).
    pub prior_strength: f64,
    /// When true, `update_weights` skips weight updates (freezes current weights).
    pub frozen: bool,
}

impl BayesianStacker {
    /// Create a new Bayesian stacker with default parameters.
    pub fn new() -> Self {
        Self {
            weights: HashMap::new(),
            learning_rate: 0.01,
            prior_strength: 1.0,
            frozen: false,
        }
    }

    /// Create a stacker with custom parameters.
    pub fn with_params(learning_rate: f64, prior_strength: f64) -> Self {
        Self {
            weights: HashMap::new(),
            learning_rate,
            prior_strength,
            frozen: false,
        }
    }

    /// Freeze weights so that `update_weights` becomes a no-op.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Unfreeze weights so that `update_weights` resumes online learning.
    pub fn unfreeze(&mut self) {
        self.frozen = false;
    }

    /// Combine multiple signal sources into a single probability estimate.
    ///
    /// Uses posterior weights (if available) or falls back to the source's
    /// own weight field. Confidence is aggregated as a weighted average of
    /// individual confidences.
    pub fn combine(&self, signals: &[SignalSource]) -> CombinedSignal {
        if signals.is_empty() {
            return CombinedSignal {
                probability: 0.5,
                confidence: 0.0,
                contributing_sources: vec![],
            };
        }

        let mut total_weight = 0.0;
        let mut weighted_prob = 0.0;
        let mut weighted_conf = 0.0;
        let mut sources = Vec::new();

        for signal in signals {
            let w = self
                .weights
                .get(&signal.name)
                .copied()
                .unwrap_or(signal.weight);
            weighted_prob += w * signal.probability;
            weighted_conf += w * signal.confidence;
            total_weight += w;
            sources.push(signal.name.clone());
        }

        let probability = if total_weight > 0.0 {
            (weighted_prob / total_weight).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let confidence = if total_weight > 0.0 {
            (weighted_conf / total_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        CombinedSignal {
            probability,
            confidence,
            contributing_sources: sources,
        }
    }

    /// Update posterior weights based on observed outcome.
    ///
    /// Uses Bayesian updating in log-space to avoid underflow:
    /// ```text
    /// log_weight_i += learning_rate * log P(outcome | signal_i)
    /// ```
    /// Weights are then normalized to sum to 1.
    ///
    /// `outcome` should be 0.0 (event didn't happen) or 1.0 (event happened).
    pub fn update_weights(&mut self, signals: &[SignalSource], outcome: f64) {
        if signals.is_empty() {
            return;
        }

        if self.frozen {
            return;
        }

        // Initialize any missing weights with the prior
        for signal in signals {
            self.weights
                .entry(signal.name.clone())
                .or_insert(self.prior_strength);
        }

        // Compute log-likelihood for each signal source
        let mut log_weights: HashMap<String, f64> = HashMap::new();
        for (name, &w) in &self.weights {
            log_weights.insert(name.clone(), w.max(1e-300).ln());
        }

        let outcome_clamped = outcome.clamp(0.0, 1.0);
        for signal in signals {
            // P(outcome | signal_i): continuous Bernoulli log-likelihood
            // log L = outcome * ln(p) + (1 - outcome) * ln(1 - p)
            // This preserves reward granularity instead of binary thresholding.
            let p = signal.probability.clamp(1e-10, 1.0 - 1e-10);
            let log_likelihood =
                outcome_clamped * p.ln() + (1.0 - outcome_clamped) * (1.0 - p).ln();

            if let Some(lw) = log_weights.get_mut(&signal.name) {
                *lw += self.learning_rate * log_likelihood;
            }
        }

        // Convert back from log space and normalize
        // Subtract max for numerical stability
        let max_lw = log_weights
            .values()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut total = 0.0;
        for (name, lw) in &log_weights {
            let w = (lw - max_lw).exp();
            self.weights.insert(name.clone(), w);
            total += w;
        }

        // Clamp to minimum weight floor and normalize in a single pass
        let min_weight = 1e-10;
        if total > 0.0 {
            for w in self.weights.values_mut() {
                *w /= total;
                if *w < min_weight {
                    *w = min_weight;
                }
            }
            // Renormalize after clamping
            let total2: f64 = self.weights.values().sum();
            if total2 > 0.0 {
                for w in self.weights.values_mut() {
                    *w /= total2;
                }
            }
        }

        info!(
            n_sources = signals.len(),
            outcome = outcome,
            "signal_combiner.weights_updated"
        );
    }
}

impl Default for BayesianStacker {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_signals() -> Vec<SignalSource> {
        vec![
            SignalSource::new("groq", 0.35, 0.7, 0.8),
            SignalSource::new("ollama", 0.15, 0.6, 0.5),
            SignalSource::new("finbert", 0.15, 0.8, 0.9),
        ]
    }

    #[test]
    fn test_combine_basic() {
        let stacker = BayesianStacker::new();
        let signals = make_signals();
        let result = stacker.combine(&signals);

        assert!(result.probability > 0.0 && result.probability < 1.0);
        assert!(result.confidence > 0.0 && result.confidence <= 1.0);
        assert_eq!(result.contributing_sources.len(), 3);
    }

    #[test]
    fn test_combine_empty() {
        let stacker = BayesianStacker::new();
        let result = stacker.combine(&[]);

        assert!((result.probability - 0.5).abs() < 1e-10);
        assert!((result.confidence - 0.0).abs() < 1e-10);
        assert!(result.contributing_sources.is_empty());
    }

    #[test]
    fn test_combine_single_source() {
        let stacker = BayesianStacker::new();
        let signals = vec![SignalSource::new("groq", 1.0, 0.75, 0.9)];
        let result = stacker.combine(&signals);

        assert!((result.probability - 0.75).abs() < 1e-10);
        assert!((result.confidence - 0.9).abs() < 1e-10);
    }

    #[test]
    fn test_combine_uses_posterior_weights() {
        let mut stacker = BayesianStacker::new();
        stacker.weights.insert("groq".to_string(), 0.9);
        stacker.weights.insert("ollama".to_string(), 0.1);

        let signals = vec![
            SignalSource::new("groq", 0.5, 0.8, 0.9),
            SignalSource::new("ollama", 0.5, 0.2, 0.5),
        ];
        let result = stacker.combine(&signals);

        // Groq has 90% weight, so combined should be close to 0.8
        assert!(result.probability > 0.7, "got {}", result.probability);
    }

    #[test]
    fn test_update_weights_positive_outcome() {
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals = vec![
            SignalSource::new("accurate", 0.5, 0.9, 0.8),
            SignalSource::new("inaccurate", 0.5, 0.1, 0.8),
        ];

        // Outcome = 1.0 (event happened)
        stacker.update_weights(&signals, 1.0);

        let accurate_w = stacker.weights["accurate"];
        let inaccurate_w = stacker.weights["inaccurate"];
        assert!(
            accurate_w > inaccurate_w,
            "accurate source should get higher weight: {} vs {}",
            accurate_w,
            inaccurate_w
        );
    }

    #[test]
    fn test_update_weights_negative_outcome() {
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals = vec![
            SignalSource::new("correct", 0.5, 0.1, 0.8),
            SignalSource::new("wrong", 0.5, 0.9, 0.8),
        ];

        // Outcome = 0.0 (event did not happen)
        stacker.update_weights(&signals, 0.0);

        let correct_w = stacker.weights["correct"];
        let wrong_w = stacker.weights["wrong"];
        assert!(
            correct_w > wrong_w,
            "correct source should get higher weight: {} vs {}",
            correct_w,
            wrong_w
        );
    }

    #[test]
    fn test_update_weights_sum_to_one() {
        let mut stacker = BayesianStacker::with_params(0.5, 1.0);
        let signals = make_signals();

        stacker.update_weights(&signals, 1.0);
        stacker.update_weights(&signals, 0.0);

        let total: f64 = stacker.weights.values().sum();
        assert!(
            (total - 1.0).abs() < 1e-6,
            "weights should sum to 1.0, got {}",
            total
        );
    }

    #[test]
    fn test_update_weights_empty() {
        let mut stacker = BayesianStacker::new();
        stacker.update_weights(&[], 1.0);
        assert!(stacker.weights.is_empty());
    }

    #[test]
    fn test_default_params() {
        let stacker = BayesianStacker::new();
        assert!((stacker.learning_rate - 0.01).abs() < 1e-10);
        assert!((stacker.prior_strength - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_update_weights_continuous_outcome() {
        // Verify that continuous outcomes (not just 0/1) properly influence weights.
        // A source predicting 0.7 should gain weight when outcome is 0.8 (close),
        // and a source predicting 0.2 should lose weight.
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals = vec![
            SignalSource::new("close", 0.5, 0.7, 0.8),
            SignalSource::new("far", 0.5, 0.2, 0.8),
        ];

        // Continuous outcome = 0.8
        stacker.update_weights(&signals, 0.8);

        let close_w = stacker.weights["close"];
        let far_w = stacker.weights["far"];
        assert!(
            close_w > far_w,
            "source predicting 0.7 should get higher weight when outcome=0.8: close={} vs far={}",
            close_w,
            far_w
        );
    }

    #[test]
    fn test_update_weights_intermediate_outcome() {
        // Outcome exactly at 0.5 should still produce valid weight updates
        // (previously this was the threshold boundary)
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals = vec![
            SignalSource::new("high", 0.5, 0.9, 0.8),
            SignalSource::new("mid", 0.5, 0.5, 0.8),
        ];

        stacker.update_weights(&signals, 0.5);

        let high_w = stacker.weights["high"];
        let mid_w = stacker.weights["mid"];
        // Source predicting 0.5 should get higher weight when outcome=0.5
        assert!(
            mid_w > high_w,
            "source predicting 0.5 should get higher weight when outcome=0.5: mid={} vs high={}",
            mid_w,
            high_w
        );
    }

    #[test]
    fn test_combine_probability_clamped() {
        let stacker = BayesianStacker::new();
        // Edge case: probability near boundaries
        let signals = vec![
            SignalSource::new("a", 0.5, 0.0, 0.5),
            SignalSource::new("b", 0.5, 1.0, 0.5),
        ];
        let result = stacker.combine(&signals);
        assert!(
            result.probability >= 0.0 && result.probability <= 1.0,
            "probability should be clamped"
        );
    }

    // --- Numerical stability tests ---

    #[test]
    fn test_numerical_stability_boundary_probabilities() {
        // Weight updates with probability = 0.0, 0.5, 1.0
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);

        let signals_zero = vec![SignalSource::new("src", 1.0, 0.0, 0.8)];
        stacker.update_weights(&signals_zero, 1.0);
        let w = stacker.weights["src"];
        assert!(
            w.is_finite(),
            "weight should be finite after prob=0.0 update: {}",
            w
        );

        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals_half = vec![SignalSource::new("src", 1.0, 0.5, 0.8)];
        stacker.update_weights(&signals_half, 1.0);
        let w = stacker.weights["src"];
        assert!(
            w.is_finite(),
            "weight should be finite after prob=0.5 update: {}",
            w
        );

        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals_one = vec![SignalSource::new("src", 1.0, 1.0, 0.8)];
        stacker.update_weights(&signals_one, 0.0);
        let w = stacker.weights["src"];
        assert!(
            w.is_finite(),
            "weight should be finite after prob=1.0 update: {}",
            w
        );
    }

    #[test]
    fn test_numerical_stability_1000_consecutive_updates() {
        let mut stacker = BayesianStacker::with_params(0.1, 1.0);
        let signals = vec![
            SignalSource::new("a", 0.5, 0.7, 0.8),
            SignalSource::new("b", 0.5, 0.3, 0.6),
        ];

        for i in 0..1000 {
            let outcome = if i % 3 == 0 { 0.0 } else { 1.0 };
            stacker.update_weights(&signals, outcome);

            for (name, &w) in &stacker.weights {
                assert!(
                    w.is_finite() && !w.is_nan(),
                    "weight for {} is NaN/Inf after {} updates: {}",
                    name,
                    i + 1,
                    w
                );
            }
        }
    }

    // --- Weight convergence tests ---

    #[test]
    fn test_weight_convergence_correct_source_increases() {
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);
        let signals = vec![
            SignalSource::new("good", 0.5, 0.9, 0.8),
            SignalSource::new("bad", 0.5, 0.1, 0.8),
        ];

        // Outcome is always 1.0, so "good" (predicting 0.9) should gain weight
        for _ in 0..50 {
            stacker.update_weights(&signals, 1.0);
        }

        let good_w = stacker.weights["good"];
        let bad_w = stacker.weights["bad"];
        assert!(
            good_w > bad_w * 5.0,
            "after many correct predictions, good source should dominate: good={}, bad={}",
            good_w,
            bad_w
        );
    }

    // --- Weight normalization tests ---

    #[test]
    fn test_weight_normalization_always_sums_to_one() {
        let mut stacker = BayesianStacker::with_params(0.5, 1.0);
        let signals = vec![
            SignalSource::new("a", 0.33, 0.8, 0.7),
            SignalSource::new("b", 0.33, 0.3, 0.5),
            SignalSource::new("c", 0.34, 0.6, 0.9),
        ];

        for outcome in &[0.0, 0.2, 0.5, 0.8, 1.0] {
            stacker.update_weights(&signals, *outcome);
            let total: f64 = stacker.weights.values().sum();
            assert!(
                (total - 1.0).abs() < 1e-6,
                "weights should sum to 1.0 after outcome={}, got {}",
                outcome,
                total
            );
        }
    }

    // --- Combine edge cases ---

    #[test]
    fn test_combine_empty_returns_half() {
        let stacker = BayesianStacker::new();
        let result = stacker.combine(&[]);
        assert!(
            (result.probability - 0.5).abs() < 1e-10,
            "empty signals should return 0.5, got {}",
            result.probability
        );
    }

    #[test]
    fn test_combine_single_signal_returns_that_probability() {
        let stacker = BayesianStacker::new();
        let signals = vec![SignalSource::new("only", 1.0, 0.73, 0.85)];
        let result = stacker.combine(&signals);
        assert!(
            (result.probability - 0.73).abs() < 1e-10,
            "single signal should return its probability, got {}",
            result.probability
        );
    }

    #[test]
    fn test_combine_all_signals_agree_high() {
        let stacker = BayesianStacker::new();
        let signals = vec![
            SignalSource::new("a", 0.25, 0.9, 0.8),
            SignalSource::new("b", 0.25, 0.9, 0.8),
            SignalSource::new("c", 0.25, 0.9, 0.8),
            SignalSource::new("d", 0.25, 0.9, 0.8),
        ];
        let result = stacker.combine(&signals);
        assert!(
            result.probability > 0.85,
            "all signals at 0.9 should produce combined > 0.85, got {}",
            result.probability
        );
    }

    #[test]
    fn test_combine_all_signals_disagree() {
        let stacker = BayesianStacker::new();
        let signals = vec![
            SignalSource::new("a", 0.25, 0.1, 0.8),
            SignalSource::new("b", 0.25, 0.9, 0.8),
            SignalSource::new("c", 0.25, 0.1, 0.8),
            SignalSource::new("d", 0.25, 0.9, 0.8),
        ];
        let result = stacker.combine(&signals);
        assert!(
            (result.probability - 0.5).abs() < 0.05,
            "disagreeing signals should produce ~0.5, got {}",
            result.probability
        );
    }

    // --- Adversarial source test ---

    #[test]
    fn test_adversarial_source_weight_decreases() {
        let mut stacker = BayesianStacker::with_params(1.0, 1.0);

        // "wrong" always predicts the opposite of the outcome
        for _ in 0..100 {
            let signals = vec![
                SignalSource::new("right", 0.5, 0.9, 0.8),
                SignalSource::new("wrong", 0.5, 0.1, 0.8),
            ];
            stacker.update_weights(&signals, 1.0);
        }

        let right_w = stacker.weights["right"];
        let wrong_w = stacker.weights["wrong"];
        assert!(
            wrong_w < 0.01,
            "adversarial source weight should decrease toward minimum: right={}, wrong={}",
            right_w,
            wrong_w
        );
    }
}
