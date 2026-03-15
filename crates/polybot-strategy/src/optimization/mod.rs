//! Optimization utilities.
//!
//! Port of `python/optimization/kelly.py`.

pub mod kelly;

// Re-exports
pub use kelly::{bayesian_kelly, dynamic_kelly, half_kelly};
