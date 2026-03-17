//! Trading strategies.

pub mod correlation;
pub mod longshot_bias;
pub mod negrisk_arb;
pub mod sub_dollar;

#[cfg(test)]
mod comprehensive_tests;

pub use correlation::CorrelationStrategy;
pub use longshot_bias::LongshotBiasStrategy;
pub use negrisk_arb::NegRiskArbStrategy;
pub use sub_dollar::SubDollarStrategy;
