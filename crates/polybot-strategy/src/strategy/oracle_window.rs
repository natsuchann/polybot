//! UMA oracle resolution window trading strategy.
//!
//! Trades during the 2-hour UMA oracle resolution window when market direction
//! is known. Once a resolution proposal is submitted and not disputed, the
//! market outcome is effectively determined but prices may not yet reflect it.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::{ConfidenceLevel, Market, Signal, SignalDirection};

// ---------------------------------------------------------------------------
// Config & types
// ---------------------------------------------------------------------------

/// Configuration for the oracle window strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleWindowConfig {
    /// Duration of the resolution window in hours.
    pub window_hours: f64,
    /// Minimum edge between current price and expected resolution value.
    pub min_edge: f64,
    /// Minutes before window close to exit positions.
    pub emergency_exit_minutes: f64,
}

impl Default for OracleWindowConfig {
    fn default() -> Self {
        Self {
            window_hours: 2.0,
            min_edge: 0.02,
            emergency_exit_minutes: 15.0,
        }
    }
}

/// State of the UMA oracle resolution process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ResolutionState {
    /// No resolution process has started.
    NotStarted,
    /// A resolution proposal has been submitted.
    ProposalSubmitted(DateTime<Utc>),
    /// In the dispute window (resolution may be challenged).
    DisputeWindow(DateTime<Utc>),
    /// Resolution is finalized with the given outcome (true=YES, false=NO).
    Finalized(bool),
}

/// A detected oracle window trading opportunity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleWindowOpportunity {
    pub market_id: String,
    pub resolution_state: ResolutionState,
    /// The proposed outcome (true=YES wins, false=NO wins).
    pub proposed_outcome: bool,
    pub current_price: f64,
    pub edge: f64,
    /// Minutes remaining in the resolution window.
    pub time_remaining: f64,
}

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------

/// UMA oracle resolution window strategy.
///
/// Targets 20-200 bps by trading during the ~2-hour window between proposal
/// submission and resolution finalization.
#[derive(Debug)]
pub struct OracleWindowStrategy {
    pub config: OracleWindowConfig,
}

impl OracleWindowStrategy {
    pub fn new(config: OracleWindowConfig) -> Self {
        Self { config }
    }

    /// Infer the resolution state from market metadata.
    ///
    /// Looks for `resolution_state`, `proposal_timestamp`, and
    /// `dispute_end` keys in the market metadata.
    pub fn check_resolution_state(&self, market: &Market) -> ResolutionState {
        // Check for finalized state.
        if let Some(val) = market.metadata.get("resolution_finalized")
            && let Some(outcome) = val.as_bool()
        {
            return ResolutionState::Finalized(outcome);
        }

        // Check for dispute window.
        if let Some(val) = market.metadata.get("dispute_end")
            && let Some(ts_str) = val.as_str()
            && let Ok(ts) = ts_str.parse::<DateTime<Utc>>()
            && ts > Utc::now()
        {
            return ResolutionState::DisputeWindow(ts);
        }

        // Check for proposal submitted.
        if let Some(val) = market.metadata.get("proposal_timestamp")
            && let Some(ts_str) = val.as_str()
            && let Ok(ts) = ts_str.parse::<DateTime<Utc>>()
        {
            return ResolutionState::ProposalSubmitted(ts);
        }

        ResolutionState::NotStarted
    }

    /// Detect an opportunity during a resolution window.
    ///
    /// An opportunity exists when a proposal has been submitted but prices
    /// haven't converged to the expected outcome.
    pub fn detect_opportunity(
        &self,
        market: &Market,
        state: &ResolutionState,
    ) -> Option<OracleWindowOpportunity> {
        let (proposed_outcome, time_remaining) = match state {
            ResolutionState::ProposalSubmitted(ts) => {
                let window_end = *ts + chrono::Duration::hours(self.config.window_hours as i64);
                let remaining = (window_end - Utc::now()).num_minutes() as f64;
                if remaining <= 0.0 {
                    return None;
                }

                // Read proposed outcome from metadata.
                let outcome = market
                    .metadata
                    .get("proposed_outcome")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);

                (outcome, remaining)
            }
            ResolutionState::DisputeWindow(end_ts) => {
                let remaining = (*end_ts - Utc::now()).num_minutes() as f64;
                if remaining <= 0.0 {
                    return None;
                }

                let outcome = market
                    .metadata
                    .get("proposed_outcome")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);

                (outcome, remaining)
            }
            _ => return None,
        };

        // Check if we're too close to window end.
        if time_remaining < self.config.emergency_exit_minutes {
            return None;
        }

        // Calculate edge: difference between current price and expected outcome.
        let expected = if proposed_outcome { 1.0 } else { 0.0 };
        let edge = (expected - market.yes_price).abs();

        if edge < self.config.min_edge {
            return None;
        }

        info!(
            market_id = market.market_id.as_str(),
            proposed_outcome = proposed_outcome,
            current_price = market.yes_price,
            edge = edge,
            time_remaining = time_remaining,
            "oracle_window.opportunity"
        );

        Some(OracleWindowOpportunity {
            market_id: market.market_id.clone(),
            resolution_state: state.clone(),
            proposed_outcome,
            current_price: market.yes_price,
            edge,
            time_remaining,
        })
    }

    /// Generate a signal based on oracle window analysis.
    ///
    /// Buys YES when proposal indicates YES resolution and price is low,
    /// buys NO (shorts YES) when proposal indicates NO resolution and price is high.
    pub fn generate_signal(&self, market: &Market) -> Option<Signal> {
        let state = self.check_resolution_state(market);
        let opp = self.detect_opportunity(market, &state)?;

        let direction = if opp.proposed_outcome {
            SignalDirection::Long // buy YES
        } else {
            SignalDirection::Short // buy NO
        };

        let time_factor = self.time_risk_factor(opp.time_remaining);
        let strength = (opp.edge * 5.0 * time_factor).min(1.0);

        let confidence = if opp.edge >= 0.10 {
            ConfidenceLevel::VeryHigh
        } else if opp.edge >= 0.05 {
            ConfidenceLevel::High
        } else {
            ConfidenceLevel::Medium
        };

        let price = Decimal::try_from(market.yes_price).unwrap_or(Decimal::ZERO);
        let base_quantity = Decimal::new(50, 0);
        let time_adj = Decimal::try_from(time_factor).unwrap_or(Decimal::ONE);
        let quantity = (base_quantity * time_adj).round_dp(0);

        let mut metadata = HashMap::new();
        metadata.insert("edge".to_string(), serde_json::json!(opp.edge));
        metadata.insert(
            "time_remaining_min".to_string(),
            serde_json::json!(opp.time_remaining),
        );
        metadata.insert(
            "proposed_outcome".to_string(),
            serde_json::json!(opp.proposed_outcome),
        );

        Some(Signal {
            direction,
            strength,
            price,
            quantity,
            market_id: opp.market_id,
            strategy: "oracle_window".to_string(),
            confidence,
            metadata,
            timestamp: Utc::now(),
        })
    }

    /// Scale position size by time remaining in the window.
    ///
    /// Returns a factor in [0.0, 1.0] that decreases as the window close
    /// approaches. This reduces exposure to dispute risk near the deadline.
    pub fn time_risk_factor(&self, minutes_remaining: f64) -> f64 {
        let window_minutes = self.config.window_hours * 60.0;
        let exit_minutes = self.config.emergency_exit_minutes;

        if minutes_remaining <= exit_minutes {
            return 0.0;
        }

        let usable = window_minutes - exit_minutes;
        if usable <= 0.0 {
            return 0.0;
        }

        let fraction = (minutes_remaining - exit_minutes) / usable;
        fraction.clamp(0.0, 1.0)
    }
}

impl Default for OracleWindowStrategy {
    fn default() -> Self {
        Self::new(OracleWindowConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market_with_meta(
        market_id: &str,
        yes_price: f64,
        metadata: HashMap<String, serde_json::Value>,
    ) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: format!("Will {} happen?", market_id),
            yes_price,
            no_price: 1.0 - yes_price,
            volume: 10000.0,
            liquidity: 5000.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata,
        }
    }

    fn make_plain_market(market_id: &str, yes_price: f64) -> Market {
        make_market_with_meta(market_id, yes_price, HashMap::new())
    }

    // --- Resolution state detection ---

    #[test]
    fn test_not_started_when_no_metadata() {
        let strat = OracleWindowStrategy::default();
        let market = make_plain_market("m1", 0.50);
        let state = strat.check_resolution_state(&market);
        assert_eq!(state, ResolutionState::NotStarted);
    }

    #[test]
    fn test_finalized_from_metadata() {
        let strat = OracleWindowStrategy::default();
        let mut meta = HashMap::new();
        meta.insert("resolution_finalized".to_string(), serde_json::json!(true));
        let market = make_market_with_meta("m2", 0.95, meta);
        let state = strat.check_resolution_state(&market);
        assert_eq!(state, ResolutionState::Finalized(true));
    }

    #[test]
    fn test_proposal_submitted_from_metadata() {
        let strat = OracleWindowStrategy::default();
        let ts = Utc::now().to_rfc3339();
        let mut meta = HashMap::new();
        meta.insert("proposal_timestamp".to_string(), serde_json::json!(ts));
        let market = make_market_with_meta("m3", 0.50, meta);
        let state = strat.check_resolution_state(&market);
        matches!(state, ResolutionState::ProposalSubmitted(_));
    }

    // --- Time risk factor ---

    #[test]
    fn test_time_factor_full_window() {
        let strat = OracleWindowStrategy::default();
        // Full 120 min window, 120 min remaining.
        let factor = strat.time_risk_factor(120.0);
        assert!((factor - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_time_factor_near_exit() {
        let strat = OracleWindowStrategy::default();
        // Only emergency_exit_minutes remaining (15).
        let factor = strat.time_risk_factor(15.0);
        assert_eq!(factor, 0.0);
    }

    #[test]
    fn test_time_factor_half_window() {
        let strat = OracleWindowStrategy::default();
        // 67.5 min remaining = halfway through usable window.
        let factor = strat.time_risk_factor(67.5);
        assert!(factor > 0.4);
        assert!(factor < 0.6);
    }

    #[test]
    fn test_time_factor_zero_remaining() {
        let strat = OracleWindowStrategy::default();
        let factor = strat.time_risk_factor(0.0);
        assert_eq!(factor, 0.0);
    }

    // --- Opportunity detection ---

    #[test]
    fn test_no_opportunity_when_not_started() {
        let strat = OracleWindowStrategy::default();
        let market = make_plain_market("m4", 0.50);
        let state = ResolutionState::NotStarted;
        let opp = strat.detect_opportunity(&market, &state);
        assert!(opp.is_none());
    }

    #[test]
    fn test_no_opportunity_when_finalized() {
        let strat = OracleWindowStrategy::default();
        let market = make_plain_market("m5", 0.50);
        let state = ResolutionState::Finalized(true);
        let opp = strat.detect_opportunity(&market, &state);
        assert!(opp.is_none());
    }

    #[test]
    fn test_opportunity_during_proposal() {
        let strat = OracleWindowStrategy::default();
        let proposal_time = Utc::now();
        let mut meta = HashMap::new();
        meta.insert("proposed_outcome".to_string(), serde_json::json!(true));
        let market = make_market_with_meta("m6", 0.70, meta);
        let state = ResolutionState::ProposalSubmitted(proposal_time);
        let opp = strat.detect_opportunity(&market, &state);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        assert!(opp.proposed_outcome);
        assert!((opp.edge - 0.30).abs() < 0.01);
    }

    #[test]
    fn test_no_opportunity_when_edge_too_small() {
        let strat = OracleWindowStrategy::default();
        let proposal_time = Utc::now();
        let mut meta = HashMap::new();
        meta.insert("proposed_outcome".to_string(), serde_json::json!(true));
        // Price already near 1.0, edge < min_edge.
        let market = make_market_with_meta("m7", 0.99, meta);
        let state = ResolutionState::ProposalSubmitted(proposal_time);
        let opp = strat.detect_opportunity(&market, &state);
        assert!(opp.is_none());
    }

    // --- Signal generation ---

    #[test]
    fn test_generate_signal_no_metadata() {
        let strat = OracleWindowStrategy::default();
        let market = make_plain_market("m8", 0.50);
        let signal = strat.generate_signal(&market);
        // No resolution metadata -> NotStarted -> no signal.
        assert!(signal.is_none());
    }
}
