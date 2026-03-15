//! SAC reinforcement-learning agent placeholder.
//!
//! Port of `python/strategy/sac_agent.py`. Since SAC requires PyTorch (tch-rs),
//! this module provides the interface and a fallback implementation that uses
//! uniform allocation when tch is not available.

use serde::{Deserialize, Serialize};
use tracing::warn;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the SAC agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SACConfig {
    pub n_strategies: usize,
    pub state_dim: usize,
    pub learning_rate: f64,
    pub gamma: f64,
    pub batch_size: usize,
    pub buffer_size: usize,
    pub total_timesteps: usize,
    pub drawdown_penalty: f64,
}

impl Default for SACConfig {
    fn default() -> Self {
        Self {
            n_strategies: 5,
            state_dim: 8,
            learning_rate: 3e-4,
            gamma: 0.99,
            batch_size: 256,
            buffer_size: 100_000,
            total_timesteps: 50_000,
            drawdown_penalty: 2.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// Output of the SAC agent — strategy allocations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Action {
    /// Indices of the selected strategies.
    pub strategy_indices: Vec<usize>,
    /// Allocation weights (sum to 1.0).
    pub allocations: Vec<f64>,
}

impl Action {
    /// Create a uniform allocation across `n` strategies.
    pub fn uniform(n: usize) -> Self {
        if n == 0 {
            return Self {
                strategy_indices: vec![],
                allocations: vec![],
            };
        }
        let alloc = 1.0 / n as f64;
        Self {
            strategy_indices: (0..n).collect(),
            allocations: vec![alloc; n],
        }
    }
}

// ---------------------------------------------------------------------------
// Fallback SAC Agent
// ---------------------------------------------------------------------------

/// Fallback SAC agent that uses uniform allocation.
///
/// Used when the `tch` crate is not available. Predict returns equal
/// allocation across all strategies; train is a no-op.
#[derive(Debug, Clone)]
pub struct FallbackSACAgent {
    pub config: SACConfig,
}

impl FallbackSACAgent {
    /// Create a new fallback agent.
    pub fn new(config: SACConfig) -> Self {
        Self { config }
    }

    /// Create with default configuration.
    pub fn with_defaults() -> Self {
        Self {
            config: SACConfig::default(),
        }
    }

    /// Predict strategy allocations from the current state.
    ///
    /// Returns uniform allocation since no model is available.
    pub fn predict(&self, _state: &[f64]) -> Action {
        warn!("sac.fallback_predict — using uniform allocation");
        Action::uniform(self.config.n_strategies)
    }

    /// Train on historical data.
    ///
    /// No-op in the fallback implementation.
    pub fn train(&mut self, _data: &[Vec<f64>]) -> Result<(), String> {
        warn!("sac.fallback_train — tch not available, training skipped");
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = SACConfig::default();
        assert_eq!(config.n_strategies, 5);
        assert_eq!(config.state_dim, 8);
        assert!((config.learning_rate - 3e-4).abs() < 1e-10);
        assert!((config.gamma - 0.99).abs() < 1e-10);
    }

    #[test]
    fn test_action_uniform() {
        let action = Action::uniform(4);
        assert_eq!(action.strategy_indices.len(), 4);
        assert_eq!(action.allocations.len(), 4);
        let total: f64 = action.allocations.iter().sum();
        assert!((total - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_action_uniform_zero() {
        let action = Action::uniform(0);
        assert!(action.strategy_indices.is_empty());
        assert!(action.allocations.is_empty());
    }

    #[test]
    fn test_fallback_predict() {
        let agent = FallbackSACAgent::with_defaults();
        let state = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let action = agent.predict(&state);

        assert_eq!(action.strategy_indices.len(), 5);
        assert_eq!(action.allocations.len(), 5);

        let total: f64 = action.allocations.iter().sum();
        assert!((total - 1.0).abs() < 1e-10);

        // All allocations should be equal
        for alloc in &action.allocations {
            assert!((alloc - 0.2).abs() < 1e-10);
        }
    }

    #[test]
    fn test_fallback_train() {
        let mut agent = FallbackSACAgent::with_defaults();
        let data = vec![vec![0.1; 8], vec![0.2; 8]];
        let result = agent.train(&data);
        assert!(result.is_ok());
    }
}
