//! Backtesting, optimisation, and drift monitoring for polybot strategies.
//!
//! This crate is the Rust port of the Python `backtest/` and `optimization/`
//! packages.  It provides:
//!
//! - **fees** — Polymarket fee model (taker fee + maker rebate)
//! - **metrics** — Sharpe, Sortino, drawdown, deflated Sharpe, CPCV, etc.
//! - **monte_carlo** — Bootstrap resampling for confidence intervals
//! - **engine** — Signal-based backtesting with P&L and equity tracking
//! - **walk_forward** — Rolling-window walk-forward optimisation
//! - **optimizer** — Grid search and random search (no Optuna dependency)
//! - **drift_monitor** — PSI and ADWIN drift detection
//! - **config_writer** — Write optimised params to TOML config files

pub mod config_writer;
pub mod drift_monitor;
pub mod engine;
pub mod fees;
pub mod market_replay;
pub mod metrics;
pub mod monte_carlo;
pub mod optimizer;
pub mod signal_generator;
pub mod tick_simulator;
pub mod walk_forward;

/// Crate-level error type.
#[derive(Debug, thiserror::Error)]
pub enum BacktestError {
    #[error("insufficient data: need at least {needed}, got {got}")]
    InsufficientData { needed: usize, got: usize },

    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("engine error: {0}")]
    Engine(String),

    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, BacktestError>;
