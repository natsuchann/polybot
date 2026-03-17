//! Correlation / implication-graph arbitrage strategy.
//!
//! Port of `python/strategy/correlation.py`.

use std::collections::HashMap;

use rust_decimal::Decimal;
use tracing::info;

use crate::models::{ArbOpportunity, Market, Order, OrderType, Side};

/// Crypto fee per contract: fee = price * 0.25 * (price * (1 - price))^2
fn crypto_fee(price: Decimal) -> Decimal {
    let one = Decimal::ONE;
    if price <= Decimal::ZERO || price >= one {
        return Decimal::ZERO;
    }
    let quarter = Decimal::new(25, 2);
    let p_comp = price * (one - price);
    price * quarter * p_comp * p_comp
}

/// A directed logical implication between two markets.
///
/// `implies` means: if source resolves YES then target must also resolve YES.
/// For example, "Team A wins division" implies "Team A makes playoffs".
#[derive(Debug, Clone)]
struct Edge {
    source: String,
    target: String,
    description: String,
}

/// Detects logically impossible pricing across related prediction markets.
///
/// Markets are nodes in a directed graph; logical implications are edges.
/// If market A implies market B, then price(A) must be <= price(B).
/// Violations represent arbitrage opportunities.
#[derive(Debug, Default)]
pub struct CorrelationStrategy {
    edges: Vec<Edge>,
    adj: HashMap<String, Vec<String>>,
}

impl CorrelationStrategy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare that `source` resolving YES implies `target` resolves YES.
    pub fn add_implication(
        &mut self,
        source_id: impl Into<String>,
        target_id: impl Into<String>,
        description: impl Into<String>,
    ) {
        let source = source_id.into();
        let target = target_id.into();
        let desc = description.into();

        self.edges.push(Edge {
            source: source.clone(),
            target: target.clone(),
            description: desc,
        });
        self.adj.entry(source).or_default().push(target);
    }

    /// Scan all implication edges for pricing violations.
    ///
    /// A violation exists when the price of the source (the stronger
    /// claim) exceeds the price of the target (the weaker claim).
    pub fn find_arbitrage(&self, markets: &[Market]) -> Vec<ArbOpportunity> {
        let market_map: HashMap<&str, &Market> =
            markets.iter().map(|m| (m.market_id.as_str(), m)).collect();

        let mut opportunities = Vec::new();

        for edge in &self.edges {
            let src = match market_map.get(edge.source.as_str()) {
                Some(m) => *m,
                None => continue,
            };
            let tgt = match market_map.get(edge.target.as_str()) {
                Some(m) => *m,
                None => continue,
            };

            if !src.yes_price.is_finite() || !tgt.yes_price.is_finite() {
                continue;
            }

            if src.yes_price <= tgt.yes_price {
                continue; // no violation
            }

            // Violation: source price > target price
            // Strategy: sell source YES, buy target YES
            let tgt_price_dec = Decimal::try_from((tgt.yes_price * 10_000.0).round() / 10_000.0)
                .unwrap_or(Decimal::ZERO);
            let src_price_dec = Decimal::try_from((src.yes_price * 10_000.0).round() / 10_000.0)
                .unwrap_or(Decimal::ZERO);

            // Subtract estimated fees on both legs from the raw edge
            let raw_edge = src_price_dec - tgt_price_dec;
            let fee_sell = crypto_fee(src_price_dec);
            let fee_buy = crypto_fee(tgt_price_dec);
            let edge_profit = (raw_edge - fee_sell - fee_buy).round_dp(6);

            if edge_profit <= Decimal::ZERO {
                continue; // fees eat the edge
            }

            let sell_leg = Order::new(&src.market_id, Side::Sell, src_price_dec, Decimal::ONE)
                .with_order_type(OrderType::Limit)
                .with_strategy("correlation");

            let buy_leg = Order::new(&tgt.market_id, Side::Buy, tgt_price_dec, Decimal::ONE)
                .with_order_type(OrderType::Limit)
                .with_strategy("correlation");

            let opp = ArbOpportunity {
                market_ids: vec![src.market_id.clone(), tgt.market_id.clone()],
                expected_profit: edge_profit,
                legs: vec![sell_leg, buy_leg],
                description: format!(
                    "Implication violation: '{}' (${:.2}) > '{}' (${:.2}). {}",
                    src.question, src.yes_price, tgt.question, tgt.yes_price, edge.description
                ),
                confidence: 1.0,
            };
            opportunities.push(opp);

            info!(
                source = src.market_id.as_str(),
                target = tgt.market_id.as_str(),
                profit = %edge_profit,
                "correlation.arb_found"
            );
        }

        // Also check transitive paths (depth-2) for extra opportunities
        opportunities.extend(self.transitive_check(&market_map));

        opportunities
    }

    /// Check depth-2 transitive implications: A->B->C means A->C.
    fn transitive_check(&self, market_map: &HashMap<&str, &Market>) -> Vec<ArbOpportunity> {
        let mut extra = Vec::new();

        for edge in &self.edges {
            let next_targets = match self.adj.get(&edge.target) {
                Some(t) => t,
                None => continue,
            };

            for next_target in next_targets {
                let src = match market_map.get(edge.source.as_str()) {
                    Some(m) => *m,
                    None => continue,
                };
                let tgt = match market_map.get(next_target.as_str()) {
                    Some(m) => *m,
                    None => continue,
                };

                // Skip self-loops
                if edge.source == *next_target {
                    continue;
                }

                if !src.yes_price.is_finite() || !tgt.yes_price.is_finite() {
                    continue;
                }

                if src.yes_price > tgt.yes_price {
                    let src_price_dec =
                        Decimal::try_from((src.yes_price * 10_000.0).round() / 10_000.0)
                            .unwrap_or(Decimal::ZERO);
                    let tgt_price_dec =
                        Decimal::try_from((tgt.yes_price * 10_000.0).round() / 10_000.0)
                            .unwrap_or(Decimal::ZERO);

                    // Subtract estimated fees on both legs
                    let raw_edge = src_price_dec - tgt_price_dec;
                    let fee_sell = crypto_fee(src_price_dec);
                    let fee_buy = crypto_fee(tgt_price_dec);
                    let profit = (raw_edge - fee_sell - fee_buy).round_dp(6);

                    if profit <= Decimal::ZERO {
                        continue; // fees eat the edge
                    }

                    let opp = ArbOpportunity {
                        market_ids: vec![
                            src.market_id.clone(),
                            edge.target.clone(),
                            tgt.market_id.clone(),
                        ],
                        expected_profit: profit,
                        legs: vec![
                            Order::new(&src.market_id, Side::Sell, src_price_dec, Decimal::ONE)
                                .with_order_type(OrderType::Limit)
                                .with_strategy("correlation"),
                            Order::new(&tgt.market_id, Side::Buy, tgt_price_dec, Decimal::ONE)
                                .with_order_type(OrderType::Limit)
                                .with_strategy("correlation"),
                        ],
                        description: format!(
                            "Transitive violation via {}: '{}' > '{}'",
                            edge.target, src.question, tgt.question
                        ),
                        confidence: 1.0,
                    };
                    extra.push(opp);

                    info!(
                        source = src.market_id.as_str(),
                        via = edge.target.as_str(),
                        target = tgt.market_id.as_str(),
                        profit = %profit,
                        "correlation.transitive_arb"
                    );
                }
            }
        }

        extra
    }

    // Expose internal state for testing (mirrors Python test access to _edges, _adj)
    #[cfg(test)]
    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[cfg(test)]
    fn adj_targets(&self, source: &str) -> &[String] {
        self.adj.get(source).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str, question: &str, yes_price: f64) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: question.to_string(),
            yes_price,
            no_price: 1.0 - yes_price,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    // --- Graph construction ---

    #[test]
    fn test_add_single_edge() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "A implies B");
        assert_eq!(cs.edge_count(), 1);
        assert_eq!(cs.adj_targets("A"), &["B"]);
    }

    #[test]
    fn test_add_multiple_edges() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "C", "");
        cs.add_implication("A", "D", "");
        assert_eq!(cs.edge_count(), 3);
        assert_eq!(cs.adj_targets("A"), &["B", "D"]);
        assert_eq!(cs.adj_targets("B"), &["C"]);
    }

    #[test]
    fn test_empty_graph() {
        let cs = CorrelationStrategy::new();
        assert_eq!(cs.edge_count(), 0);
        assert_eq!(cs.adj.len(), 0);
    }

    // --- Direct arbitrage ---

    #[test]
    fn test_violation_detected() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("win-division", "make-playoffs", "");

        let markets = vec![
            make_market("win-division", "Team wins division?", 0.60),
            make_market("make-playoffs", "Team makes playoffs?", 0.40),
        ];
        let opps = cs.find_arbitrage(&markets);

        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);
        // Profit should be positive and less than raw edge (0.20) due to fees
        assert!(direct[0].expected_profit > Decimal::ZERO);
        assert!(direct[0].expected_profit < Decimal::new(20, 2));
    }

    #[test]
    fn test_arb_legs_have_correct_sides() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        let markets = vec![make_market("A", "A?", 0.70), make_market("B", "B?", 0.50)];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);

        let sell_leg = direct[0]
            .legs
            .iter()
            .find(|l| l.side == Side::Sell)
            .unwrap();
        let buy_leg = direct[0].legs.iter().find(|l| l.side == Side::Buy).unwrap();
        assert_eq!(sell_leg.market_id, "A");
        assert_eq!(buy_leg.market_id, "B");
    }

    #[test]
    fn test_arb_legs_strategy_tag() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        let markets = vec![make_market("A", "A?", 0.70), make_market("B", "B?", 0.50)];
        let opps = cs.find_arbitrage(&markets);
        for opp in &opps {
            for leg in &opp.legs {
                assert_eq!(leg.strategy, "correlation");
            }
        }
    }

    // --- No arb when prices are fair ---

    #[test]
    fn test_no_violation_when_source_below_target() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("win-division", "make-playoffs", "");

        let markets = vec![
            make_market("win-division", "Team wins division?", 0.30),
            make_market("make-playoffs", "Team makes playoffs?", 0.60),
        ];
        let opps = cs.find_arbitrage(&markets);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_no_violation_when_prices_equal() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        let markets = vec![make_market("A", "A?", 0.50), make_market("B", "B?", 0.50)];
        let opps = cs.find_arbitrage(&markets);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_no_violation_with_empty_markets() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let opps = cs.find_arbitrage(&[]);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_missing_market_in_edge_skipped() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![make_market("A", "A?", 0.70)]; // B missing
        let opps = cs.find_arbitrage(&markets);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_no_edges_means_no_arbs() {
        let cs = CorrelationStrategy::new();
        let markets = vec![make_market("A", "A?", 0.90), make_market("B", "B?", 0.10)];
        let opps = cs.find_arbitrage(&markets);
        assert_eq!(opps.len(), 0);
    }

    // --- Transitive ---

    #[test]
    fn test_transitive_violation_detected() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "C", "");

        let markets = vec![
            make_market("A", "Wins championship?", 0.70),
            make_market("B", "Wins division?", 0.65),
            make_market("C", "Makes playoffs?", 0.50),
        ];
        let opps = cs.find_arbitrage(&markets);

        let transitive: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 3).collect();
        assert_eq!(transitive.len(), 1);
        assert!(transitive[0].market_ids.contains(&"A".to_string()));
        assert!(transitive[0].market_ids.contains(&"C".to_string()));
    }

    #[test]
    fn test_no_transitive_when_prices_fair() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "C", "");

        let markets = vec![
            make_market("A", "A?", 0.30),
            make_market("B", "B?", 0.50),
            make_market("C", "C?", 0.70),
        ];
        let opps = cs.find_arbitrage(&markets);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_self_loop_transitive_skipped() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "A", "");

        let markets = vec![make_market("A", "A?", 0.60), make_market("B", "B?", 0.40)];
        let opps = cs.find_arbitrage(&markets);

        let transitive: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 3).collect();
        assert_eq!(transitive.len(), 0);
    }

    #[test]
    fn test_transitive_profit_calculation() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "C", "");

        let markets = vec![
            make_market("A", "A?", 0.80),
            make_market("B", "B?", 0.75),
            make_market("C", "C?", 0.50),
        ];
        let opps = cs.find_arbitrage(&markets);
        let transitive: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 3).collect();
        assert_eq!(transitive.len(), 1);
        // Profit should be positive and less than raw edge (0.30) due to fees
        assert!(transitive[0].expected_profit > Decimal::ZERO);
        assert!(transitive[0].expected_profit < Decimal::new(30, 2));
    }

    // --- Complex graphs ---

    #[test]
    fn test_multiple_independent_violations() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("C", "D", "");

        let markets = vec![
            make_market("A", "A?", 0.70),
            make_market("B", "B?", 0.40),
            make_market("C", "C?", 0.80),
            make_market("D", "D?", 0.30),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 2);
    }

    #[test]
    fn test_mixed_violations_and_fair() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", ""); // violation
        cs.add_implication("C", "D", ""); // fair

        let markets = vec![
            make_market("A", "A?", 0.70),
            make_market("B", "B?", 0.50),
            make_market("C", "C?", 0.30),
            make_market("D", "D?", 0.60),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].market_ids, vec!["A", "B"]);
    }

    // --- Edge cases: NaN/Inf prices ---

    #[test]
    fn test_nan_price_no_panic() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_market("A", "A?", f64::NAN),
            make_market("B", "B?", 0.50),
        ];
        let opps = cs.find_arbitrage(&markets);
        assert!(opps.is_empty());
    }

    #[test]
    fn test_inf_price_no_panic() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_market("A", "A?", f64::INFINITY),
            make_market("B", "B?", f64::NEG_INFINITY),
        ];
        let opps = cs.find_arbitrage(&markets);
        assert!(opps.is_empty());
    }

    #[test]
    fn test_single_market_no_edges_no_panic() {
        let cs = CorrelationStrategy::new();
        let markets = vec![make_market("A", "A?", 0.50)];
        let opps = cs.find_arbitrage(&markets);
        assert!(opps.is_empty());
    }
}
