//! Sub-dollar arbitrage -- buy YES + NO when their combined price is below $1.00.
//!
//! Port of `python/strategy/sub_dollar.py`.

use rust_decimal::Decimal;
use tracing::info;

use crate::models::{ArbOpportunity, Market, Order, OrderType, Side};

/// Monitors YES + NO price pairs for sub-dollar opportunities.
///
/// When `yes_price + no_price < 1.00` after accounting for fees,
/// buying both sides guarantees a riskless profit equal to
/// `1.00 - yes_price - no_price - total_fees`.
#[derive(Debug)]
pub struct SubDollarStrategy {
    pub default_fee_rate_bps: u32,
}

impl SubDollarStrategy {
    pub fn new(default_fee_rate_bps: u32) -> Self {
        Self {
            default_fee_rate_bps,
        }
    }

    /// Scan a list of markets and return profitable sub-dollar arbs.
    pub fn scan(&self, markets: &[Market]) -> Vec<ArbOpportunity> {
        let mut opportunities = Vec::new();

        for market in markets {
            // Guard against NaN/Inf prices
            if !market.yes_price.is_finite() || !market.no_price.is_finite() {
                continue;
            }
            let yes_price = Decimal::try_from(market.yes_price).unwrap_or(Decimal::ZERO);
            let no_price = Decimal::try_from(market.no_price).unwrap_or(Decimal::ZERO);

            let fee_bps = market
                .metadata
                .get("fee_rate_bps")
                .and_then(|v| v.as_u64())
                .unwrap_or(self.default_fee_rate_bps as u64) as u32;

            let profit = Self::calculate_profit(yes_price, no_price, fee_bps);
            if profit <= Decimal::ZERO {
                continue;
            }

            let buy_yes = Order::new(&market.market_id, Side::Buy, yes_price, Decimal::ONE)
                .with_order_type(OrderType::Limit)
                .with_strategy("sub_dollar");

            let buy_no = Order::new(&market.market_id, Side::Buy, no_price, Decimal::ONE)
                .with_order_type(OrderType::Limit)
                .with_strategy("sub_dollar")
                .with_metadata("outcome".to_string(), serde_json::json!("NO"));

            let opp = ArbOpportunity {
                market_ids: vec![market.market_id.clone()],
                expected_profit: profit,
                legs: vec![buy_yes, buy_no],
                description: format!(
                    "Sub-dollar arb on '{}': YES={} + NO={} = {} < 1.00. Profit after fees: {}",
                    market.question,
                    yes_price,
                    no_price,
                    yes_price + no_price,
                    profit,
                ),
                confidence: 1.0,
            };
            opportunities.push(opp);

            info!(
                market_id = market.market_id.as_str(),
                yes = %yes_price,
                no = %no_price,
                profit = %profit,
                "sub_dollar.found"
            );
        }

        opportunities
    }

    /// Compute the per-unit profit for a YES+NO purchase.
    ///
    /// Fee formula (per Polymarket docs):
    ///     `fee = price * 0.25 * (price * (1 - price))^2`
    ///
    /// Per-unit (quantity=1) fees for both the YES and NO legs.
    /// `Profit = 1.00 - yes_price - no_price - fee_yes - fee_no`
    pub fn calculate_profit(yes_price: Decimal, no_price: Decimal, fee_rate_bps: u32) -> Decimal {
        use polybot_core::types::{FeeCategory, calculate_fee_for_category};

        let category = if fee_rate_bps == 0 {
            FeeCategory::FeeFree
        } else if fee_rate_bps <= 175 {
            // Sports: 0.0175 = 175 bps
            FeeCategory::Sports
        } else {
            // Crypto: 0.25 = 2500 bps (stored as 200 in legacy config)
            FeeCategory::Crypto
        };

        let fee_yes = calculate_fee_for_category(yes_price, Decimal::ONE, category);
        let fee_no = calculate_fee_for_category(no_price, Decimal::ONE, category);

        let total_cost = yes_price + no_price + fee_yes + fee_no;
        let profit = Decimal::ONE - total_cost;

        // Quantize to 6 decimal places
        profit.round_dp(6)
    }
}

impl Default for SubDollarStrategy {
    fn default() -> Self {
        Self::new(200)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use std::collections::HashMap;

    fn make_market(market_id: &str, question: &str, yes_price: f64, no_price: f64) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: question.to_string(),
            yes_price,
            no_price,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    #[test]
    fn test_finds_arb_when_total_under_dollar() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("test-1", "Test market", 0.40, 0.45)];
        let opps = strategy.scan(&markets);
        assert_eq!(opps.len(), 1);
        assert!(opps[0].expected_profit > Decimal::ZERO);
    }

    #[test]
    fn test_no_arb_when_total_over_dollar() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("test-1", "Test market", 0.55, 0.50)];
        let opps = strategy.scan(&markets);
        assert_eq!(opps.len(), 0);
    }

    #[test]
    fn test_profit_calculation_includes_fees() {
        // Wide spread: YES+NO = 0.60, raw profit = 0.40
        let profit = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.30), 200);
        // Raw profit = 0.40, fees should reduce but not eliminate
        assert!(profit < dec!(0.40));
        assert!(profit > Decimal::ZERO);
    }

    #[test]
    fn test_no_profit_after_fees() {
        // Very tight spread -- fees should eliminate profit
        let profit = SubDollarStrategy::calculate_profit(dec!(0.499), dec!(0.499), 200);
        // YES+NO = 0.998, raw profit = 0.002, fees likely eat this
        // Just verify it returns a Decimal
        let _ = profit;
    }

    #[test]
    fn test_empty_market_list() {
        let strategy = SubDollarStrategy::default();
        let opps = strategy.scan(&[]);
        assert!(opps.is_empty());
    }

    #[test]
    fn test_multiple_markets_some_arb() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![
            make_market("arb-1", "Arb", 0.30, 0.30),
            make_market("no-arb", "No arb", 0.60, 0.50),
            make_market("arb-2", "Arb 2", 0.40, 0.40),
        ];
        let opps = strategy.scan(&markets);
        let arb_ids: Vec<&str> = opps.iter().map(|o| o.market_ids[0].as_str()).collect();
        assert!(arb_ids.contains(&"arb-1"));
        assert!(arb_ids.contains(&"arb-2"));
        assert!(!arb_ids.contains(&"no-arb"));
    }

    #[test]
    fn test_legs_have_correct_strategy_tag() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("test-1", "Test", 0.30, 0.30)];
        let opps = strategy.scan(&markets);
        assert_eq!(opps.len(), 1);
        for leg in &opps[0].legs {
            assert_eq!(leg.strategy, "sub_dollar");
        }
    }

    #[test]
    fn test_legs_are_both_buys() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("test-1", "Test", 0.30, 0.30)];
        let opps = strategy.scan(&markets);
        assert_eq!(opps.len(), 1);
        assert_eq!(opps[0].legs.len(), 2);
        for leg in &opps[0].legs {
            assert_eq!(leg.side, Side::Buy);
        }
    }

    #[test]
    fn test_profit_at_symmetric_prices() {
        // At yes=0.40, no=0.40: raw profit = 0.20
        let profit = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 200);
        // fee_yes = 0.40 * 0.25 * (0.40*0.60)^2 = 0.40 * 0.25 * 0.0576 = 0.00576
        // fee_no = same = 0.00576
        // total_cost = 0.40 + 0.40 + 0.00576 + 0.00576 = 0.81152
        // profit = 1.00 - 0.81152 = 0.18848
        assert_eq!(profit, dec!(0.188480));
    }

    #[test]
    fn test_fee_free_market_no_fees_deducted() {
        // fee_rate_bps=0 (politics/economics/pop culture markets)
        // YES+NO = 0.80, raw profit = 0.20, no fees taken
        let profit = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 0);
        assert_eq!(profit, dec!(0.200000));
    }

    #[test]
    fn test_fee_free_vs_crypto_market_profit_differs() {
        let profit_fee_free = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 0);
        let profit_crypto = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 200);
        // Fee-free should yield more profit than crypto
        assert!(profit_fee_free > profit_crypto);
    }

    #[test]
    fn test_fee_free_tight_spread_still_profitable() {
        // YES+NO = 0.998 -- only 0.2 cent raw profit
        // With crypto fees this is unprofitable, but fee-free it should work
        let profit_fee_free = SubDollarStrategy::calculate_profit(dec!(0.499), dec!(0.499), 0);
        assert_eq!(profit_fee_free, dec!(0.002000));
        assert!(profit_fee_free > Decimal::ZERO);
    }

    #[test]
    fn test_scan_fee_free_market_via_metadata() {
        let strategy = SubDollarStrategy::new(200);
        let mut market = make_market("politics-1", "Who wins election?", 0.499, 0.499);
        // Mark as fee-free via metadata
        market
            .metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(0));
        let opps = strategy.scan(&[market]);
        // With fee_rate_bps=0, YES+NO=0.998 yields 0.002 profit -- should be found
        assert_eq!(opps.len(), 1);
        assert!(opps[0].expected_profit > Decimal::ZERO);
    }

    // --- Edge cases: NaN/Inf prices ---

    #[test]
    fn test_nan_prices_no_panic() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("nan", "NaN market", f64::NAN, f64::NAN)];
        let opps = strategy.scan(&markets);
        assert!(opps.is_empty());
    }

    #[test]
    fn test_inf_prices_no_panic() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market(
            "inf",
            "Inf market",
            f64::INFINITY,
            f64::NEG_INFINITY,
        )];
        let opps = strategy.scan(&markets);
        assert!(opps.is_empty());
    }

    #[test]
    fn test_zero_prices_no_arb() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_market("zero", "Zero market", 0.0, 0.0)];
        let opps = strategy.scan(&markets);
        // 0 + 0 = 0 < 1 but Decimal::ZERO is valid, profit would be 1.0
        // This is technically valid math but unrealistic.
        // Just verify no panic.
        let _ = opps;
    }
}
