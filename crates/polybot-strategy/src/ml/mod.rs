//! ML modules for the polybot strategy crate.
//!
//! Wave 4 (ML-Light): from-scratch implementations — regime detection (HMM),
//! online learning (SGD logistic), concept drift detection (ADWIN), Kalman
//! filtering, and Hawkes processes.
//!
//! Wave 5 (ML-Heavy): LLM ensemble, sentiment analysis, price forecasting,
//! Bayesian signal combination, multi-armed bandit, and SAC RL agent.

pub mod adwin;
pub mod hawkes;
pub mod hmm_regime;
pub mod kalman;
pub mod llm_ensemble;
pub mod mab;
pub mod online_learner;
pub mod price_forecast;
pub mod sac_agent;
pub mod sentiment;
pub mod sgd_logistic;
pub mod signal_combiner;
