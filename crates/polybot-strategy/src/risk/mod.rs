//! Risk management components.
//!
//! Ports of `python/risk/circuit_breaker.py`, `python/risk/exposure.py`,
//! `python/risk/reconciliation.py`, and `python/risk/inventory.py`.

pub mod circuit_breaker;
pub mod exposure;
pub mod inventory;
pub mod reconciliation;

// Re-exports for convenience
pub use circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
pub use exposure::ExposureManager;
pub use inventory::InventoryManager;
pub use reconciliation::{Discrepancy, PositionReconciler, ReconciliationResult};
