//! Trading strategies.
//!
//! Ports of `python/strategy/sub_dollar.py`, `python/strategy/correlation.py`,
//! `python/strategy/market_maker.py`, `python/strategy/late_window.py`,
//! `python/strategy/meta_controller.py`, `python/strategy/cross_platform.py`,
//! and `python/strategy/ai_arb.py`.

pub mod ai_arb;
pub mod correlation;
pub mod cross_platform;
pub mod late_window;
pub mod longshot_bias;
pub mod market_maker;
pub mod meta_controller;
pub mod negrisk_arb;
pub mod oracle_window;
pub mod smart_money;
pub mod sub_dollar;

// Re-exports
pub use ai_arb::AIArbStrategy;
pub use correlation::CorrelationStrategy;
pub use cross_platform::{CrossPlatformStrategy, KalshiClient};
pub use late_window::LateWindowStrategy;
pub use longshot_bias::LongshotBiasStrategy;
pub use market_maker::{MarketMakerStrategy, orderbook_imbalance};
pub use meta_controller::MetaController;
pub use negrisk_arb::NegRiskArbStrategy;
pub use oracle_window::OracleWindowStrategy;
pub use smart_money::SmartMoneyStrategy;
pub use sub_dollar::SubDollarStrategy;
