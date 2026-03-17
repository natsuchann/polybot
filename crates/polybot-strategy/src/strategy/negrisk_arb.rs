//! NegRisk rebalancing arbitrage strategy.
//!
//! Exploits the NegRisk adapter contract on Polymarket. When multi-outcome
//! markets use NegRisk, buying NO on one outcome is equivalent to buying YES
//! on all other outcomes. Arbitrage exists when the sum of all YES prices
//! deviates from $1.00, or when individual NO<->YES conversions are mispriced.

use std::collections::HashMap;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::{ConfidenceLevel, Signal, SignalDirection};

// ---------------------------------------------------------------------------
// Config & types
// ---------------------------------------------------------------------------

/// Configuration for the NegRisk arbitrage strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegRiskArbConfig {
    /// Minimum edge required to act (default 0.005 = 50 bps).
    pub min_edge: Decimal,
    /// Maximum position size per opportunity.
    pub max_position: Decimal,
    /// Maximum number of outcomes to consider in a single market.
    pub max_outcomes: usize,
}

impl Default for NegRiskArbConfig {
    fn default() -> Self {
        Self {
            min_edge: Decimal::new(5, 3), // 0.005
            max_position: Decimal::new(500, 0),
            max_outcomes: 20,
        }
    }
}

/// A single outcome within a NegRisk multi-outcome market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegRiskOutcome {
    pub token_id: String,
    pub yes_price: Decimal,
    pub no_price: Decimal,
    pub description: String,
}

/// A NegRisk-enabled multi-outcome market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegRiskMarket {
    pub condition_id: String,
    pub outcomes: Vec<NegRiskOutcome>,
}

/// Type of arbitrage detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArbType {
    /// Sum of all YES prices < 1.0 -- buy YES on every outcome.
    SumBelow,
    /// Sum of all YES prices > 1.0 -- buy NO on cheapest outcome.
    SumAbove,
    /// Individual NO price < (1 - YES price) for a single outcome.
    PairwiseConversion,
}

/// A detected NegRisk arbitrage opportunity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegRiskOpportunity {
    pub market_id: String,
    pub arb_type: ArbType,
    pub edge: Decimal,
    pub actions: Vec<String>,
}

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------

/// NegRisk rebalancing arbitrage strategy.
///
/// Targets 100-500 bps by exploiting the NegRisk adapter contract where
/// multi-outcome market prices deviate from their theoretical sum of $1.00.
#[derive(Debug)]
pub struct NegRiskArbStrategy {
    pub config: NegRiskArbConfig,
}

impl NegRiskArbStrategy {
    pub fn new(config: NegRiskArbConfig) -> Self {
        Self { config }
    }

    /// Check whether the sum of all YES prices deviates from 1.0.
    ///
    /// Returns `Some(opportunity)` if the absolute deviation exceeds `min_edge`.
    pub fn detect_sum_arb(&self, market: &NegRiskMarket) -> Option<NegRiskOpportunity> {
        if market.outcomes.is_empty() || market.outcomes.len() > self.config.max_outcomes {
            return None;
        }

        let sum: Decimal = market.outcomes.iter().map(|o| o.yes_price).sum();
        let one = Decimal::ONE;

        if sum < one {
            let edge = (one - sum).round_dp(6);
            if edge >= self.config.min_edge {
                let actions: Vec<String> = market
                    .outcomes
                    .iter()
                    .map(|o| format!("BUY YES {} @ {}", o.description, o.yes_price))
                    .collect();

                info!(
                    market = market.condition_id.as_str(),
                    edge = %edge,
                    sum = %sum,
                    "negrisk_arb.sum_below"
                );

                return Some(NegRiskOpportunity {
                    market_id: market.condition_id.clone(),
                    arb_type: ArbType::SumBelow,
                    edge,
                    actions,
                });
            }
        } else if sum > one {
            let edge = (sum - one).round_dp(6);
            if edge >= self.config.min_edge {
                // Find cheapest NO to buy.
                let cheapest = market
                    .outcomes
                    .iter()
                    .min_by(|a, b| a.no_price.cmp(&b.no_price));

                let actions = match cheapest {
                    Some(o) => vec![format!("BUY NO {} @ {}", o.description, o.no_price)],
                    None => vec![],
                };

                info!(
                    market = market.condition_id.as_str(),
                    edge = %edge,
                    sum = %sum,
                    "negrisk_arb.sum_above"
                );

                return Some(NegRiskOpportunity {
                    market_id: market.condition_id.clone(),
                    arb_type: ArbType::SumAbove,
                    edge,
                    actions,
                });
            }
        }

        None
    }

    /// Check each outcome for NO->YES conversion profit.
    ///
    /// Profit exists when `no_price < (1 - yes_price)` for an individual outcome,
    /// meaning buying NO is cheaper than the theoretical complement of YES.
    pub fn detect_pairwise_arb(&self, market: &NegRiskMarket) -> Option<Vec<NegRiskOpportunity>> {
        let mut opps = Vec::new();
        let one = Decimal::ONE;

        for outcome in &market.outcomes {
            let complement = one - outcome.yes_price;
            if outcome.no_price < complement {
                let edge = (complement - outcome.no_price).round_dp(6);
                if edge >= self.config.min_edge {
                    info!(
                        market = market.condition_id.as_str(),
                        outcome = outcome.description.as_str(),
                        edge = %edge,
                        "negrisk_arb.pairwise_conversion"
                    );

                    opps.push(NegRiskOpportunity {
                        market_id: market.condition_id.clone(),
                        arb_type: ArbType::PairwiseConversion,
                        edge,
                        actions: vec![format!(
                            "BUY NO {} @ {} (complement YES = {})",
                            outcome.description, outcome.no_price, complement
                        )],
                    });
                }
            }
        }

        if opps.is_empty() { None } else { Some(opps) }
    }

    /// Generate executable signals from a NegRisk market.
    pub fn generate_signals(&self, market: &NegRiskMarket) -> Vec<Signal> {
        let mut signals = Vec::new();

        // Check sum arb.
        if let Some(opp) = self.detect_sum_arb(market) {
            let signal = self.opportunity_to_signal(&opp, market);
            signals.push(signal);
        }

        // Check pairwise arbs.
        if let Some(pairwise_opps) = self.detect_pairwise_arb(market) {
            for opp in &pairwise_opps {
                signals.push(self.opportunity_to_signal(opp, market));
            }
        }

        signals
    }

    /// Convert an opportunity to a Signal.
    fn opportunity_to_signal(&self, opp: &NegRiskOpportunity, market: &NegRiskMarket) -> Signal {
        let strength = self.edge_to_strength(opp.edge);
        let confidence = if opp.edge >= Decimal::new(3, 2) {
            ConfidenceLevel::VeryHigh
        } else if opp.edge >= Decimal::new(1, 2) {
            ConfidenceLevel::High
        } else {
            ConfidenceLevel::Medium
        };

        let direction = match opp.arb_type {
            ArbType::SumBelow => SignalDirection::Long,
            ArbType::SumAbove => SignalDirection::Short,
            ArbType::PairwiseConversion => SignalDirection::Long,
        };

        let quantity = self.config.max_position.min(
            Decimal::new(100, 0), // default size
        );

        // Use the actual market price instead of the edge.
        let price = match opp.arb_type {
            ArbType::SumBelow => {
                // Buying YES on all outcomes; use average YES price.
                let count = market.outcomes.len().max(1) as u32;
                let sum: Decimal = market.outcomes.iter().map(|o| o.yes_price).sum();
                (sum / Decimal::new(count.into(), 0)).round_dp(6)
            }
            ArbType::SumAbove => {
                // Buying NO on cheapest outcome.
                market
                    .outcomes
                    .iter()
                    .map(|o| o.no_price)
                    .min()
                    .unwrap_or(Decimal::ZERO)
            }
            ArbType::PairwiseConversion => {
                // Buying NO on the mispriced outcome; find it by matching the action description.
                market
                    .outcomes
                    .iter()
                    .filter(|o| {
                        opp.actions
                            .first()
                            .map(|a| a.contains(&o.description))
                            .unwrap_or(false)
                    })
                    .map(|o| o.no_price)
                    .next()
                    .unwrap_or(Decimal::ZERO)
            }
        };

        let mut metadata = HashMap::new();
        metadata.insert(
            "arb_type".to_string(),
            serde_json::to_value(opp.arb_type).unwrap_or_default(),
        );
        metadata.insert("edge".to_string(), serde_json::json!(opp.edge.to_string()));

        Signal {
            direction,
            strength,
            price,
            quantity,
            market_id: opp.market_id.clone(),
            strategy: "negrisk_arb".to_string(),
            confidence,
            metadata,
            timestamp: chrono::Utc::now(),
        }
    }

    /// Map edge to a strength in [0.0, 1.0].
    fn edge_to_strength(&self, edge: Decimal) -> f64 {
        let e = edge.to_string().parse::<f64>().unwrap_or(0.0);
        (e * 20.0).min(1.0) // 5% edge = 1.0 strength
    }

    /// Estimate profit after Polymarket fees.
    ///
    /// Fee formula per leg: `fee = qty * price * 0.25 * (price * (1 - price))^2`
    pub fn estimated_profit(
        opportunity: &NegRiskOpportunity,
        size: Decimal,
        market: &NegRiskMarket,
    ) -> Decimal {
        let raw_profit = opportunity.edge * size;
        let quarter = Decimal::new(25, 2);
        let one = Decimal::ONE;

        // Sum fees across all legs using actual prices
        let total_fee: Decimal = match opportunity.arb_type {
            ArbType::SumBelow => {
                // Buying YES on every outcome
                market
                    .outcomes
                    .iter()
                    .map(|o| {
                        let p = o.yes_price;
                        let p_comp = p * (one - p);
                        size * p * quarter * p_comp * p_comp
                    })
                    .sum()
            }
            ArbType::SumAbove => {
                // Buying NO on cheapest outcome
                let cheapest_no = market
                    .outcomes
                    .iter()
                    .map(|o| o.no_price)
                    .min()
                    .unwrap_or(Decimal::new(50, 2));
                let p_comp = cheapest_no * (one - cheapest_no);
                size * cheapest_no * quarter * p_comp * p_comp
            }
            ArbType::PairwiseConversion => {
                // Single NO purchase on the mispriced outcome
                let price = market
                    .outcomes
                    .iter()
                    .filter(|o| {
                        opportunity
                            .actions
                            .first()
                            .map(|a| a.contains(&o.description))
                            .unwrap_or(false)
                    })
                    .map(|o| o.no_price)
                    .next()
                    .unwrap_or(Decimal::new(50, 2));
                let p_comp = price * (one - price);
                size * price * quarter * p_comp * p_comp
            }
        };

        (raw_profit - total_fee).round_dp(6)
    }
}

impl Default for NegRiskArbStrategy {
    fn default() -> Self {
        Self::new(NegRiskArbConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn make_outcome(token_id: &str, desc: &str, yes: Decimal, no: Decimal) -> NegRiskOutcome {
        NegRiskOutcome {
            token_id: token_id.to_string(),
            yes_price: yes,
            no_price: no,
            description: desc.to_string(),
        }
    }

    fn make_market(condition_id: &str, outcomes: Vec<NegRiskOutcome>) -> NegRiskMarket {
        NegRiskMarket {
            condition_id: condition_id.to_string(),
            outcomes,
        }
    }

    // --- Sum arb detection ---

    #[test]
    fn test_sum_below_detected() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-1",
            vec![
                make_outcome("t1", "A wins", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B wins", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C wins", dec!(0.30), dec!(0.70)),
            ],
        );
        // sum = 0.90, edge = 0.10
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
        assert_eq!(opp.actions.len(), 3);
    }

    #[test]
    fn test_sum_above_detected() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-2",
            vec![
                make_outcome("t1", "A", dec!(0.40), dec!(0.50)),
                make_outcome("t2", "B", dec!(0.40), dec!(0.50)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.60)),
            ],
        );
        // sum = 1.10, edge = 0.10
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn test_sum_exactly_one_no_arb() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-3",
            vec![
                make_outcome("t1", "A", dec!(0.50), dec!(0.50)),
                make_outcome("t2", "B", dec!(0.50), dec!(0.50)),
            ],
        );
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_none());
    }

    #[test]
    fn test_sum_below_min_edge() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-4",
            vec![
                make_outcome("t1", "A", dec!(0.498), dec!(0.502)),
                make_outcome("t2", "B", dec!(0.500), dec!(0.500)),
            ],
        );
        // sum = 0.998, edge = 0.002 < 0.005 min_edge
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_none());
    }

    #[test]
    fn test_empty_outcomes_no_arb() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market("mkt-5", vec![]);
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_none());
    }

    #[test]
    fn test_too_many_outcomes_skipped() {
        let config = NegRiskArbConfig {
            max_outcomes: 2,
            ..Default::default()
        };
        let strat = NegRiskArbStrategy::new(config);
        let market = make_market(
            "mkt-6",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let opp = strat.detect_sum_arb(&market);
        assert!(opp.is_none());
    }

    // --- Pairwise arb detection ---

    #[test]
    fn test_pairwise_conversion_detected() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-7",
            vec![
                // NO=0.50 < (1 - 0.40) = 0.60, edge = 0.10
                make_outcome("t1", "Underpriced NO", dec!(0.40), dec!(0.50)),
                // NO=0.55 == (1 - 0.45), no edge
                make_outcome("t2", "Fair", dec!(0.45), dec!(0.55)),
            ],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_some());
        let opps = opps.unwrap();
        assert_eq!(opps.len(), 1);
        assert_eq!(opps[0].arb_type, ArbType::PairwiseConversion);
        assert_eq!(opps[0].edge, dec!(0.100000));
    }

    #[test]
    fn test_pairwise_no_conversion_when_fair() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-8",
            vec![
                make_outcome("t1", "A", dec!(0.60), dec!(0.40)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
            ],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_none());
    }

    #[test]
    fn test_pairwise_below_min_edge() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-9",
            vec![
                // NO=0.597 < (1 - 0.40) = 0.60, edge = 0.003 < 0.005
                make_outcome("t1", "A", dec!(0.40), dec!(0.597)),
            ],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_none());
    }

    #[test]
    fn test_multiple_pairwise_opps() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-10",
            vec![
                make_outcome("t1", "A", dec!(0.40), dec!(0.50)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.60)),
                make_outcome("t3", "C", dec!(0.20), dec!(0.70)),
            ],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_some());
        let opps = opps.unwrap();
        assert_eq!(opps.len(), 3);
    }

    // --- Signal generation ---

    #[test]
    fn test_generate_signals_sum_arb() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-11",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let signals = strat.generate_signals(&market);
        assert!(!signals.is_empty());
        assert!(signals.iter().all(|s| s.strategy == "negrisk_arb"));
    }

    #[test]
    fn test_generate_signals_empty_market() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market("mkt-12", vec![]);
        let signals = strat.generate_signals(&market);
        assert!(signals.is_empty());
    }

    // --- Fee / profit estimation ---

    #[test]
    fn test_estimated_profit_positive() {
        let market = make_market(
            "mkt-13",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let opp = NegRiskOpportunity {
            market_id: "mkt-13".to_string(),
            arb_type: ArbType::SumBelow,
            edge: dec!(0.05),
            actions: vec![],
        };
        let profit = NegRiskArbStrategy::estimated_profit(&opp, dec!(100), &market);
        // raw = 5.0, fee reduces it
        assert!(profit > Decimal::ZERO);
        assert!(profit < dec!(5.0));
    }

    #[test]
    fn test_estimated_profit_small_edge_may_be_negative() {
        let market = make_market(
            "mkt-14",
            vec![
                make_outcome("t1", "A", dec!(0.50), dec!(0.50)),
                make_outcome("t2", "B", dec!(0.50), dec!(0.50)),
            ],
        );
        let opp = NegRiskOpportunity {
            market_id: "mkt-14".to_string(),
            arb_type: ArbType::SumBelow,
            edge: dec!(0.001),
            actions: vec![],
        };
        let profit = NegRiskArbStrategy::estimated_profit(&opp, dec!(10), &market);
        // raw = 0.01, fee likely eats it
        let _ = profit; // just verify it runs
    }

    #[test]
    fn test_sum_above_selects_cheapest_no() {
        let strat = NegRiskArbStrategy::default();
        let market = make_market(
            "mkt-15",
            vec![
                make_outcome("t1", "Expensive NO", dec!(0.55), dec!(0.90)),
                make_outcome("t2", "Cheap NO", dec!(0.55), dec!(0.20)),
            ],
        );
        // sum = 1.10
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert!(opp.actions[0].contains("Cheap NO"));
    }
}
