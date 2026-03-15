//! Smart market selection system for Polybot.
//!
//! Ports of `python/market_selection/`.

pub mod auto_discovery;
pub mod filter;
pub mod scanner;
pub mod scorer;
pub mod universe;

// Re-exports
pub use auto_discovery::{Implication, ImplicationDiscovery, MarketGroup};
pub use filter::{FilterCriteria, MarketFilter};
pub use scanner::OpportunityScanner;
pub use scorer::{MarketScore, MarketScorer};
pub use universe::{MarketEntry, MarketUniverse};
