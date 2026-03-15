//! Grid search and random search optimisers.
//!
//! Replaces the Python Optuna dependency with pure-Rust implementations.
//! Supports float ranges, integer ranges, and categorical parameters.

use std::collections::HashMap;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Parameter space
// ---------------------------------------------------------------------------

/// A single dimension in the parameter space.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParamSpace {
    /// Continuous float range [low, high].
    Float { name: String, low: f64, high: f64 },
    /// Discrete integer range [low, high] (inclusive).
    Int { name: String, low: i64, high: i64 },
    /// Categorical: one of the listed values.
    Categorical {
        name: String,
        choices: Vec<serde_json::Value>,
    },
}

impl ParamSpace {
    /// Convenience constructor for a float range.
    pub fn float(name: impl Into<String>, low: f64, high: f64) -> Self {
        Self::Float {
            name: name.into(),
            low,
            high,
        }
    }

    /// Convenience constructor for an integer range.
    pub fn int(name: impl Into<String>, low: i64, high: i64) -> Self {
        Self::Int {
            name: name.into(),
            low,
            high,
        }
    }

    /// Convenience constructor for categorical choices.
    pub fn categorical(name: impl Into<String>, choices: Vec<serde_json::Value>) -> Self {
        Self::Categorical {
            name: name.into(),
            choices,
        }
    }

    /// Name of the parameter.
    pub fn name(&self) -> &str {
        match self {
            Self::Float { name, .. } => name,
            Self::Int { name, .. } => name,
            Self::Categorical { name, .. } => name,
        }
    }
}

/// The best parameters found by an optimiser.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestParams {
    /// Parameter values.
    pub params: HashMap<String, serde_json::Value>,
    /// Objective score achieved.
    pub score: f64,
    /// Number of trials evaluated.
    pub n_trials: usize,
}

/// Direction of optimisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Maximize,
    Minimize,
}

// ---------------------------------------------------------------------------
// Grid search
// ---------------------------------------------------------------------------

/// Exhaustive grid search optimiser.
///
/// Evaluates every combination of parameter values in the grid.
/// For float parameters, `n_steps` evenly-spaced values are sampled.
/// For integer parameters, all values in the range are enumerated
/// (capped to avoid combinatorial explosion).
#[derive(Debug, Clone)]
pub struct GridSearchOptimizer {
    /// Number of steps per float dimension.
    pub n_steps: usize,
    /// Maximum integer range to enumerate before switching to n_steps.
    pub max_int_range: i64,
    /// Optimisation direction.
    pub direction: Direction,
}

impl GridSearchOptimizer {
    pub fn new(n_steps: usize, direction: Direction) -> Self {
        Self {
            n_steps,
            max_int_range: 100,
            direction,
        }
    }

    /// Run grid search.
    ///
    /// `objective_fn` receives a parameter map and returns the objective score.
    pub fn optimize<F>(&self, space: &[ParamSpace], mut objective_fn: F) -> BestParams
    where
        F: FnMut(&HashMap<String, serde_json::Value>) -> f64,
    {
        let grids: Vec<Vec<(String, serde_json::Value)>> =
            space.iter().map(|p| self.enumerate_param(p)).collect();

        let mut best_score = match self.direction {
            Direction::Maximize => f64::NEG_INFINITY,
            Direction::Minimize => f64::INFINITY,
        };
        let mut best_params: HashMap<String, serde_json::Value> = HashMap::new();
        let mut n_trials = 0;

        // Cartesian product of all grids
        let mut indices: Vec<usize> = vec![0; grids.len()];
        loop {
            // Build param map for current combination
            let mut params = HashMap::new();
            for (dim, idx) in indices.iter().enumerate() {
                let (name, value) = &grids[dim][*idx];
                params.insert(name.clone(), value.clone());
            }

            let score = objective_fn(&params);
            n_trials += 1;

            let is_better = match self.direction {
                Direction::Maximize => score > best_score,
                Direction::Minimize => score < best_score,
            };
            if is_better {
                best_score = score;
                best_params = params;
            }

            // Advance to next combination
            if !advance_indices(&mut indices, &grids) {
                break;
            }
        }

        info!(
            best_score = format!("{:.6}", best_score),
            n_trials, "grid_search.complete"
        );

        BestParams {
            params: best_params,
            score: best_score,
            n_trials,
        }
    }

    fn enumerate_param(&self, param: &ParamSpace) -> Vec<(String, serde_json::Value)> {
        match param {
            ParamSpace::Float { name, low, high } => {
                let steps = self.n_steps.max(2);
                (0..steps)
                    .map(|i| {
                        let frac = i as f64 / (steps - 1) as f64;
                        let val = low + frac * (high - low);
                        (name.clone(), serde_json::json!(val))
                    })
                    .collect()
            }
            ParamSpace::Int { name, low, high } => {
                let range = high - low + 1;
                if range <= self.max_int_range {
                    (*low..=*high)
                        .map(|v| (name.clone(), serde_json::json!(v)))
                        .collect()
                } else {
                    // Sample n_steps evenly spaced values
                    let steps = self.n_steps.max(2);
                    (0..steps)
                        .map(|i| {
                            let frac = i as f64 / (steps - 1) as f64;
                            let val = *low + (frac * (high - low) as f64).round() as i64;
                            (name.clone(), serde_json::json!(val))
                        })
                        .collect()
                }
            }
            ParamSpace::Categorical { name, choices } => {
                choices.iter().map(|c| (name.clone(), c.clone())).collect()
            }
        }
    }
}

/// Advance multi-dimensional indices (like an odometer).
/// Returns false when all combinations have been exhausted.
fn advance_indices(indices: &mut [usize], grids: &[Vec<(String, serde_json::Value)>]) -> bool {
    if indices.is_empty() {
        return false;
    }
    for dim in (0..indices.len()).rev() {
        indices[dim] += 1;
        if indices[dim] < grids[dim].len() {
            return true;
        }
        indices[dim] = 0;
    }
    false
}

// ---------------------------------------------------------------------------
// Random search
// ---------------------------------------------------------------------------

/// Random sampling optimiser.
///
/// Samples `n_trials` random configurations from the parameter space
/// and returns the best one found.
#[derive(Debug, Clone)]
pub struct RandomSearchOptimizer {
    /// Random seed.
    pub seed: u64,
    /// Optimisation direction.
    pub direction: Direction,
}

impl RandomSearchOptimizer {
    pub fn new(seed: u64, direction: Direction) -> Self {
        Self { seed, direction }
    }

    /// Run random search.
    pub fn optimize<F>(
        &self,
        space: &[ParamSpace],
        n_trials: usize,
        mut objective_fn: F,
    ) -> BestParams
    where
        F: FnMut(&HashMap<String, serde_json::Value>) -> f64,
    {
        let mut rng = StdRng::seed_from_u64(self.seed);

        let mut best_score = match self.direction {
            Direction::Maximize => f64::NEG_INFINITY,
            Direction::Minimize => f64::INFINITY,
        };
        let mut best_params: HashMap<String, serde_json::Value> = HashMap::new();

        for _ in 0..n_trials {
            let params = sample_params(space, &mut rng);
            let score = objective_fn(&params);

            let is_better = match self.direction {
                Direction::Maximize => score > best_score,
                Direction::Minimize => score < best_score,
            };
            if is_better {
                best_score = score;
                best_params = params;
            }
        }

        info!(
            best_score = format!("{:.6}", best_score),
            n_trials, "random_search.complete"
        );

        BestParams {
            params: best_params,
            score: best_score,
            n_trials,
        }
    }
}

/// Sample a random configuration from the parameter space.
fn sample_params(space: &[ParamSpace], rng: &mut StdRng) -> HashMap<String, serde_json::Value> {
    let mut params = HashMap::new();
    for p in space {
        match p {
            ParamSpace::Float { name, low, high } => {
                let val: f64 = rng.gen_range(*low..=*high);
                params.insert(name.clone(), serde_json::json!(val));
            }
            ParamSpace::Int { name, low, high } => {
                let val: i64 = rng.gen_range(*low..=*high);
                params.insert(name.clone(), serde_json::json!(val));
            }
            ParamSpace::Categorical { name, choices } => {
                if !choices.is_empty() {
                    let idx = rng.gen_range(0..choices.len());
                    params.insert(name.clone(), choices[idx].clone());
                }
            }
        }
    }
    params
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_space() -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("x", 0.0, 10.0),
            ParamSpace::int("n", 1, 5),
        ]
    }

    // --- ParamSpace ---

    #[test]
    fn test_param_space_float() {
        let p = ParamSpace::float("lr", 0.001, 0.1);
        assert_eq!(p.name(), "lr");
    }

    #[test]
    fn test_param_space_int() {
        let p = ParamSpace::int("depth", 1, 10);
        assert_eq!(p.name(), "depth");
    }

    #[test]
    fn test_param_space_categorical() {
        let p =
            ParamSpace::categorical("mode", vec![serde_json::json!("a"), serde_json::json!("b")]);
        assert_eq!(p.name(), "mode");
    }

    // --- GridSearchOptimizer ---

    #[test]
    fn test_grid_search_maximize() {
        let space = vec![ParamSpace::float("x", 0.0, 10.0)];
        let opt = GridSearchOptimizer::new(11, Direction::Maximize);
        let best = opt.optimize(&space, |params| {
            let x = params["x"].as_f64().unwrap();
            -(x - 5.0).powi(2) // max at x=5
        });
        let x = best.params["x"].as_f64().unwrap();
        assert!((x - 5.0).abs() < 1.1, "Should find x near 5, got {x}");
    }

    #[test]
    fn test_grid_search_minimize() {
        let space = vec![ParamSpace::float("x", 0.0, 10.0)];
        let opt = GridSearchOptimizer::new(11, Direction::Minimize);
        let best = opt.optimize(&space, |params| {
            let x = params["x"].as_f64().unwrap();
            (x - 3.0).powi(2) // min at x=3
        });
        let x = best.params["x"].as_f64().unwrap();
        assert!((x - 3.0).abs() < 1.1, "Should find x near 3, got {x}");
    }

    #[test]
    fn test_grid_search_int_param() {
        let space = vec![ParamSpace::int("n", 1, 5)];
        let opt = GridSearchOptimizer::new(5, Direction::Maximize);
        let best = opt.optimize(&space, |params| {
            let n = params["n"].as_i64().unwrap();
            -(n - 3).pow(2) as f64
        });
        let n = best.params["n"].as_i64().unwrap();
        assert_eq!(n, 3);
    }

    #[test]
    fn test_grid_search_categorical() {
        let space = vec![ParamSpace::categorical(
            "mode",
            vec![serde_json::json!("fast"), serde_json::json!("slow")],
        )];
        let opt = GridSearchOptimizer::new(5, Direction::Maximize);
        let best = opt.optimize(&space, |params| {
            if params["mode"].as_str().unwrap() == "fast" {
                10.0
            } else {
                5.0
            }
        });
        assert_eq!(best.params["mode"].as_str().unwrap(), "fast");
    }

    #[test]
    fn test_grid_search_multi_dim() {
        let space = simple_space();
        let opt = GridSearchOptimizer::new(5, Direction::Maximize);
        let best = opt.optimize(&space, |params| {
            let x = params["x"].as_f64().unwrap();
            let n = params["n"].as_i64().unwrap();
            -(x - 5.0).powi(2) + n as f64
        });
        assert!(best.n_trials > 0);
        assert!(best.params.contains_key("x"));
        assert!(best.params.contains_key("n"));
    }

    #[test]
    fn test_grid_search_n_trials() {
        let space = vec![ParamSpace::int("n", 1, 10)];
        let opt = GridSearchOptimizer::new(5, Direction::Maximize);
        let best = opt.optimize(&space, |_| 1.0);
        assert_eq!(best.n_trials, 10); // 10 integer values
    }

    // --- RandomSearchOptimizer ---

    #[test]
    fn test_random_search_maximize() {
        let space = vec![ParamSpace::float("x", 0.0, 10.0)];
        let opt = RandomSearchOptimizer::new(42, Direction::Maximize);
        let best = opt.optimize(&space, 1000, |params| {
            let x = params["x"].as_f64().unwrap();
            -(x - 7.0).powi(2)
        });
        let x = best.params["x"].as_f64().unwrap();
        assert!(
            (x - 7.0).abs() < 1.0,
            "Random search should find x near 7, got {x}"
        );
    }

    #[test]
    fn test_random_search_deterministic() {
        let space = vec![ParamSpace::float("x", 0.0, 10.0)];
        let opt = RandomSearchOptimizer::new(42, Direction::Maximize);
        let b1 = opt.optimize(&space, 100, |params| params["x"].as_f64().unwrap());
        let b2 = opt.optimize(&space, 100, |params| params["x"].as_f64().unwrap());
        assert!(
            (b1.score - b2.score).abs() < 1e-10,
            "Same seed should give same result"
        );
    }

    #[test]
    fn test_random_search_n_trials() {
        let space = simple_space();
        let opt = RandomSearchOptimizer::new(42, Direction::Maximize);
        let best = opt.optimize(&space, 50, |_| 1.0);
        assert_eq!(best.n_trials, 50);
    }

    #[test]
    fn test_random_search_categorical() {
        let space = vec![ParamSpace::categorical(
            "algo",
            vec![
                serde_json::json!("a"),
                serde_json::json!("b"),
                serde_json::json!("c"),
            ],
        )];
        let opt = RandomSearchOptimizer::new(42, Direction::Maximize);
        let best = opt.optimize(&space, 100, |params| {
            match params["algo"].as_str().unwrap() {
                "c" => 10.0,
                "b" => 5.0,
                _ => 1.0,
            }
        });
        assert_eq!(best.params["algo"].as_str().unwrap(), "c");
    }

    #[test]
    fn test_random_search_minimize() {
        let space = vec![ParamSpace::float("x", -5.0, 5.0)];
        let opt = RandomSearchOptimizer::new(42, Direction::Minimize);
        let best = opt.optimize(&space, 500, |params| {
            let x = params["x"].as_f64().unwrap();
            (x - 1.0).powi(2)
        });
        let x = best.params["x"].as_f64().unwrap();
        assert!((x - 1.0).abs() < 1.0, "Should find x near 1, got {x}");
        assert!(best.score < 1.0);
    }

    // --- advance_indices ---

    #[test]
    fn test_advance_indices_basic() {
        let grids: Vec<Vec<(String, serde_json::Value)>> = vec![
            vec![
                ("a".to_string(), serde_json::json!(1)),
                ("a".to_string(), serde_json::json!(2)),
            ],
            vec![
                ("b".to_string(), serde_json::json!(10)),
                ("b".to_string(), serde_json::json!(20)),
            ],
        ];
        let mut idx = vec![0, 0];
        // [0,0] -> [0,1] -> [1,0] -> [1,1] -> false
        assert!(advance_indices(&mut idx, &grids));
        assert_eq!(idx, vec![0, 1]);
        assert!(advance_indices(&mut idx, &grids));
        assert_eq!(idx, vec![1, 0]);
        assert!(advance_indices(&mut idx, &grids));
        assert_eq!(idx, vec![1, 1]);
        assert!(!advance_indices(&mut idx, &grids));
    }

    #[test]
    fn test_advance_indices_empty() {
        assert!(!advance_indices(&mut [], &[]));
    }

    // --- BestParams ---

    #[test]
    fn test_best_params_serde() {
        let bp = BestParams {
            params: {
                let mut m = HashMap::new();
                m.insert("x".to_string(), serde_json::json!(3.14));
                m
            },
            score: 42.0,
            n_trials: 100,
        };
        let json = serde_json::to_string(&bp).unwrap();
        let back: BestParams = serde_json::from_str(&json).unwrap();
        assert_eq!(back.score, 42.0);
        assert_eq!(back.n_trials, 100);
    }
}
