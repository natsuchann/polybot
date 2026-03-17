//! Multi-armed bandit for online strategy selection.
//!
//! Implements Discounted Thompson Sampling using Beta distributions
//! for selecting among trading strategies based on historical performance.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Strategy arm
// ---------------------------------------------------------------------------

/// A single arm in the multi-armed bandit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyArm {
    /// Name of the strategy.
    pub name: String,
    /// Beta distribution success parameter.
    pub alpha: f64,
    /// Beta distribution failure parameter.
    pub beta_param: f64,
    /// Temporal discount factor applied each round.
    pub discount: f64,
    /// Number of times this arm has been pulled.
    pub pulls: u64,
    /// Cumulative reward.
    pub total_reward: f64,
}

impl StrategyArm {
    /// Create a new arm with uniform prior (alpha=1, beta=1).
    pub fn new(name: impl Into<String>, discount: f64) -> Self {
        Self {
            name: name.into(),
            alpha: 1.0,
            beta_param: 1.0,
            discount,
            pulls: 0,
            total_reward: 0.0,
        }
    }

    /// Expected value: alpha / (alpha + beta).
    pub fn expected_value(&self) -> f64 {
        let total = self.alpha + self.beta_param;
        if total <= 0.0 {
            0.5
        } else {
            self.alpha / total
        }
    }
}

// ---------------------------------------------------------------------------
// Thompson Sampler
// ---------------------------------------------------------------------------

/// Discounted Thompson Sampling for strategy selection.
///
/// Uses a seeded pseudo-random number generator for reproducibility.
/// Each arm maintains a Beta(alpha, beta) distribution that is updated
/// after each observation and discounted each round to prioritise
/// recent performance.
#[derive(Debug, Clone)]
pub struct ThompsonSampler {
    pub arms: HashMap<String, StrategyArm>,
    pub discount_factor: f64,
    /// Simple seeded PRNG state (xorshift64).
    rng_state: u64,
}

impl ThompsonSampler {
    /// Create a new Thompson sampler with the given discount factor and seed.
    pub fn new(discount_factor: f64, seed: u64) -> Self {
        Self {
            arms: HashMap::new(),
            discount_factor,
            rng_state: if seed == 0 { 1 } else { seed },
        }
    }

    /// Add a new arm (strategy) with uniform prior.
    pub fn add_arm(&mut self, name: &str) {
        self.arms.insert(
            name.to_string(),
            StrategyArm::new(name, self.discount_factor),
        );
    }

    /// Select an arm using Thompson Sampling.
    ///
    /// For each arm, samples from Beta(alpha, beta) using the internal PRNG,
    /// then selects the arm with the highest sample.
    ///
    /// Returns `None` if there are no arms.
    pub fn select(&mut self) -> Option<String> {
        if self.arms.is_empty() {
            return None;
        }

        // Collect arm parameters first to avoid borrow conflict with rng.
        // Sort by name for deterministic iteration order (HashMap is unordered).
        let mut arm_params: Vec<(String, f64, f64)> = self
            .arms
            .iter()
            .map(|(name, arm)| (name.clone(), arm.alpha, arm.beta_param))
            .collect();
        arm_params.sort_by(|a, b| a.0.cmp(&b.0));

        let mut best_name = String::new();
        let mut best_sample = f64::NEG_INFINITY;

        for (name, alpha, beta) in &arm_params {
            let sample = self.sample_beta(*alpha, *beta);
            if sample > best_sample {
                best_sample = sample;
                best_name = name.clone();
            }
        }

        Some(best_name)
    }

    /// Update an arm after observing a reward.
    ///
    /// Applies temporal discounting to existing parameters, then
    /// updates: `alpha += reward`, `beta += (1 - reward)`.
    ///
    /// `reward` should be in [0, 1].
    pub fn update(&mut self, arm_name: &str, reward: f64) {
        if let Some(arm) = self.arms.get_mut(arm_name) {
            // Apply discount
            arm.alpha *= arm.discount;
            arm.beta_param *= arm.discount;

            // Ensure parameters don't decay below a minimum
            arm.alpha = arm.alpha.max(0.05);
            arm.beta_param = arm.beta_param.max(0.05);

            // Update with observation
            let reward_clamped = reward.clamp(0.0, 1.0);
            arm.alpha += reward_clamped;
            arm.beta_param += 1.0 - reward_clamped;

            arm.pulls += 1;
            arm.total_reward += reward_clamped;

            info!(
                arm = %arm_name,
                reward = reward_clamped,
                alpha = arm.alpha,
                beta = arm.beta_param,
                "mab.update"
            );
        }
    }

    /// Return the name of the arm with the highest expected value.
    ///
    /// Returns `None` if there are no arms.
    pub fn best_arm(&self) -> Option<String> {
        self.arms
            .iter()
            .max_by(|(_, a), (_, b)| {
                a.expected_value()
                    .partial_cmp(&b.expected_value())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(name, _)| name.clone())
    }

    /// Return statistics for all arms: (name, expected_value, pulls).
    pub fn arm_stats(&self) -> Vec<(String, f64, u64)> {
        let mut stats: Vec<_> = self
            .arms
            .iter()
            .map(|(name, arm)| (name.clone(), arm.expected_value(), arm.pulls))
            .collect();
        stats.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        stats
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Sample from a Beta(alpha, beta) distribution using the Kumaraswamy
    /// approximation: sample two Uniform(0,1) values and transform.
    ///
    /// For the simple case used in Thompson Sampling, we use the
    /// Gamma-based construction: X ~ Gamma(alpha), Y ~ Gamma(beta),
    /// then X/(X+Y) ~ Beta(alpha, beta).
    fn sample_beta(&mut self, alpha: f64, beta: f64) -> f64 {
        let x = self.sample_gamma(alpha);
        let y = self.sample_gamma(beta);
        if x + y <= 0.0 {
            return 0.5;
        }
        x / (x + y)
    }

    /// Sample from Gamma(shape, 1) using Marsaglia and Tsang's method.
    fn sample_gamma(&mut self, shape: f64) -> f64 {
        if shape <= 0.0 {
            return 0.0;
        }

        if shape < 1.0 {
            // For shape < 1, use the relation:
            // Gamma(shape) = Gamma(shape+1) * U^(1/shape)
            let g = self.sample_gamma(shape + 1.0);
            let u = self.next_uniform();
            return g * u.powf(1.0 / shape);
        }

        // Marsaglia & Tsang
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();

        loop {
            let x = self.next_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = self.next_uniform();

            // Squeeze test
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Generate a uniform random number in (0, 1) using xorshift64.
    fn next_uniform(&mut self) -> f64 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        // Map to (0, 1)
        (self.rng_state as f64) / (u64::MAX as f64)
    }

    /// Generate a standard normal random number using the Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform().max(1e-300);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_arm() {
        let arm = StrategyArm::new("test", 0.999);
        assert_eq!(arm.name, "test");
        assert!((arm.alpha - 1.0).abs() < 1e-10);
        assert!((arm.beta_param - 1.0).abs() < 1e-10);
        assert_eq!(arm.pulls, 0);
    }

    #[test]
    fn test_expected_value_uniform_prior() {
        let arm = StrategyArm::new("test", 0.999);
        assert!((arm.expected_value() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_add_arm() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("strategy_a");
        sampler.add_arm("strategy_b");
        assert_eq!(sampler.arms.len(), 2);
    }

    #[test]
    fn test_select_returns_valid_arm() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");
        sampler.add_arm("b");
        sampler.add_arm("c");

        let selected = sampler.select();
        assert!(selected.is_some());
        let name = selected.unwrap();
        assert!(
            name == "a" || name == "b" || name == "c",
            "selected arm should be one of the added arms"
        );
    }

    #[test]
    fn test_select_empty() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        assert!(sampler.select().is_none());
    }

    #[test]
    fn test_update_increases_alpha() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        let alpha_before = sampler.arms["a"].alpha;
        sampler.update("a", 1.0);
        let alpha_after = sampler.arms["a"].alpha;

        assert!(alpha_after > alpha_before);
        assert_eq!(sampler.arms["a"].pulls, 1);
    }

    #[test]
    fn test_update_increases_beta() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        let beta_before = sampler.arms["a"].beta_param;
        sampler.update("a", 0.0);
        let beta_after = sampler.arms["a"].beta_param;

        assert!(beta_after > beta_before);
    }

    #[test]
    fn test_update_nonexistent_arm() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        // Should not panic
        sampler.update("nonexistent", 1.0);
    }

    #[test]
    fn test_best_arm_after_updates() {
        let mut sampler = ThompsonSampler::new(1.0, 42); // no discount for test clarity

        sampler.add_arm("winner");
        sampler.add_arm("loser");

        // Winner gets all successes
        for _ in 0..20 {
            sampler.update("winner", 1.0);
            sampler.update("loser", 0.0);
        }

        let best = sampler.best_arm().unwrap();
        assert_eq!(best, "winner");
    }

    #[test]
    fn test_best_arm_empty() {
        let sampler = ThompsonSampler::new(0.999, 42);
        assert!(sampler.best_arm().is_none());
    }

    #[test]
    fn test_arm_stats() {
        let mut sampler = ThompsonSampler::new(1.0, 42);
        sampler.add_arm("a");
        sampler.add_arm("b");
        sampler.update("a", 1.0);
        sampler.update("a", 1.0);
        sampler.update("b", 0.0);

        let stats = sampler.arm_stats();
        assert_eq!(stats.len(), 2);
        // "a" should have higher expected value
        assert_eq!(stats[0].0, "a");
        assert!(stats[0].1 > stats[1].1);
    }

    #[test]
    fn test_discount_reduces_params() {
        let mut sampler = ThompsonSampler::new(0.5, 42); // heavy discount
        sampler.add_arm("a");

        // Update several times
        for _ in 0..5 {
            sampler.update("a", 1.0);
        }

        let arm = &sampler.arms["a"];
        // With heavy discounting, alpha should not grow indefinitely
        assert!(
            arm.alpha < 10.0,
            "alpha should be bounded with discount: {}",
            arm.alpha
        );
    }

    #[test]
    fn test_select_deterministic_with_seed() {
        let mut s1 = ThompsonSampler::new(0.999, 42);
        s1.add_arm("a");
        s1.add_arm("b");
        let r1 = s1.select();

        let mut s2 = ThompsonSampler::new(0.999, 42);
        s2.add_arm("a");
        s2.add_arm("b");
        let r2 = s2.select();

        assert_eq!(r1, r2, "same seed should produce same selection");
    }

    #[test]
    fn test_convergence_to_best() {
        let mut sampler = ThompsonSampler::new(0.999, 123);
        sampler.add_arm("good");
        sampler.add_arm("bad");

        // Simulate: "good" has 80% success, "bad" has 20%
        for i in 0..100 {
            let reward_good = if i % 5 != 0 { 1.0 } else { 0.0 }; // ~80%
            let reward_bad = if i % 5 == 0 { 1.0 } else { 0.0 }; // ~20%
            sampler.update("good", reward_good);
            sampler.update("bad", reward_bad);
        }

        assert_eq!(sampler.best_arm().unwrap(), "good");
    }

    #[test]
    fn test_sample_produces_finite_values() {
        // Verify that Beta sampling never produces NaN or Inf,
        // even with extreme parameter values.
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        // Drive alpha very high
        for _ in 0..500 {
            sampler.update("a", 1.0);
        }

        // Drive beta very high
        sampler.add_arm("b");
        for _ in 0..500 {
            sampler.update("b", 0.0);
        }

        // Select many times and verify no NaN
        for _ in 0..100 {
            let selected = sampler.select().unwrap();
            assert!(
                selected == "a" || selected == "b",
                "select returned invalid arm"
            );
        }

        // Verify expected values are finite
        for (_, arm) in &sampler.arms {
            let ev = arm.expected_value();
            assert!(ev.is_finite(), "expected value should be finite: {}", ev);
            assert!(
                ev >= 0.0 && ev <= 1.0,
                "expected value out of range: {}",
                ev
            );
        }
    }

    #[test]
    fn test_heavy_discount_no_starvation() {
        // With heavy discount (0.5), verify that an arm that stops receiving
        // rewards doesn't starve the sampler (alpha/beta stay above floor).
        let mut sampler = ThompsonSampler::new(0.5, 42);
        sampler.add_arm("a");
        sampler.add_arm("b");

        // Give "a" some initial wins
        for _ in 0..5 {
            sampler.update("a", 1.0);
        }

        // Now only update "b" for many rounds — "a" decays
        for _ in 0..50 {
            sampler.update("b", 0.8);
        }

        let arm_a = &sampler.arms["a"];
        assert!(
            arm_a.alpha >= 0.05 && arm_a.beta_param >= 0.05,
            "alpha/beta should stay above floor: alpha={}, beta={}",
            arm_a.alpha,
            arm_a.beta_param
        );
    }

    #[test]
    fn test_reward_clamping() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        // Negative reward should be clamped to 0
        sampler.update("a", -0.5);
        assert!(sampler.arms["a"].total_reward >= 0.0);

        // Reward > 1 should be clamped to 1
        sampler.update("a", 1.5);
        assert!(sampler.arms["a"].total_reward <= 2.0);
    }

    // --- Explore vs exploit ---

    #[test]
    fn test_explore_uniform_with_no_data() {
        // With no prior data (uniform Beta(1,1)), selections should be roughly uniform
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut sampler = ThompsonSampler::new(0.999, 12345);
        sampler.add_arm("a");
        sampler.add_arm("b");
        sampler.add_arm("c");

        for _ in 0..300 {
            let selected = sampler.select().unwrap();
            *counts.entry(selected).or_insert(0) += 1;
        }

        // Each arm should be selected at least 30 times out of 300 (>10%)
        for (arm, count) in &counts {
            assert!(
                *count > 30,
                "arm {} selected only {} times out of 300 — not exploring enough",
                arm,
                count
            );
        }
    }

    // --- Exploit after many wins ---

    #[test]
    fn test_exploit_after_many_wins() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("winner");
        sampler.add_arm("loser");

        // Give "winner" 50 wins, "loser" 50 losses
        for _ in 0..50 {
            sampler.update("winner", 1.0);
            sampler.update("loser", 0.0);
        }

        let mut winner_count = 0;
        for _ in 0..100 {
            if sampler.select().unwrap() == "winner" {
                winner_count += 1;
            }
        }

        assert!(
            winner_count > 80,
            "winner should be selected most of the time, got {}/100",
            winner_count
        );
    }

    // --- Discount factor ---

    #[test]
    fn test_discount_recent_wins_dominate() {
        let mut sampler = ThompsonSampler::new(0.5, 42); // heavy discount
        sampler.add_arm("old_winner");
        sampler.add_arm("new_winner");

        // "old_winner" gets early wins
        for _ in 0..20 {
            sampler.update("old_winner", 1.0);
            sampler.update("new_winner", 0.0);
        }

        // Now "new_winner" gets recent wins
        for _ in 0..20 {
            sampler.update("old_winner", 0.0);
            sampler.update("new_winner", 1.0);
        }

        let best = sampler.best_arm().unwrap();
        assert_eq!(
            best, "new_winner",
            "with heavy discount, arm with recent wins should dominate"
        );
    }

    // --- Alpha/beta floor ---

    #[test]
    fn test_alpha_beta_floor_after_many_losses() {
        let mut sampler = ThompsonSampler::new(0.5, 42); // heavy discount
        sampler.add_arm("a");

        for _ in 0..100 {
            sampler.update("a", 0.0);
        }

        let arm = &sampler.arms["a"];
        assert!(
            arm.alpha >= 0.05,
            "alpha should not drop below 0.05, got {}",
            arm.alpha
        );
        assert!(
            arm.beta_param >= 0.05,
            "beta should not drop below 0.05, got {}",
            arm.beta_param
        );
    }

    // --- New arm added mid-experiment ---

    #[test]
    fn test_add_arm_mid_experiment() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        for _ in 0..20 {
            sampler.update("a", 1.0);
        }

        // Add new arm mid-experiment
        sampler.add_arm("b");
        assert_eq!(sampler.arms.len(), 2);

        // Should still be able to select and update
        let selected = sampler.select().unwrap();
        assert!(selected == "a" || selected == "b");

        sampler.update("b", 1.0);
        assert_eq!(sampler.arms["b"].pulls, 1);
    }

    // --- Single arm ---

    #[test]
    fn test_single_arm_always_selected() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("only");

        for _ in 0..50 {
            let selected = sampler.select().unwrap();
            assert_eq!(selected, "only");
        }
    }

    // --- All arms equal ---

    #[test]
    fn test_all_arms_equal_roughly_uniform() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");
        sampler.add_arm("b");
        sampler.add_arm("c");

        // Give all arms identical rewards
        for _ in 0..30 {
            sampler.update("a", 0.5);
            sampler.update("b", 0.5);
            sampler.update("c", 0.5);
        }

        let mut counts: HashMap<String, usize> = HashMap::new();
        for _ in 0..300 {
            let selected = sampler.select().unwrap();
            *counts.entry(selected).or_insert(0) += 1;
        }

        // Each arm should be selected at least 40 times (>13%)
        for (arm, count) in &counts {
            assert!(
                *count > 40,
                "arm {} selected only {} times — should be roughly uniform",
                arm,
                count
            );
        }
    }

    // --- Reward boundary cases ---

    #[test]
    fn test_reward_boundary_zero() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        sampler.update("a", 0.0);

        let arm = &sampler.arms["a"];
        // reward=0.0: alpha gets +0.0 (after discount), beta gets +1.0
        assert!(
            arm.beta_param > arm.alpha,
            "beta should be larger after 0.0 reward"
        );
        assert_eq!(arm.pulls, 1);
        assert!((arm.total_reward - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_reward_boundary_one() {
        let mut sampler = ThompsonSampler::new(0.999, 42);
        sampler.add_arm("a");

        sampler.update("a", 1.0);

        let arm = &sampler.arms["a"];
        // reward=1.0: alpha gets +1.0, beta gets +0.0 (after discount)
        assert!(
            arm.alpha > arm.beta_param,
            "alpha should be larger after 1.0 reward"
        );
        assert_eq!(arm.pulls, 1);
        assert!((arm.total_reward - 1.0).abs() < 1e-10);
    }
}
