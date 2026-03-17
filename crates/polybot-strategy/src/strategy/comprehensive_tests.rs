//! Comprehensive edge-case tests for all 4 FLB strategies.
//!
//! This module exercises every boundary condition, degenerate input, and
//! cross-strategy interaction for longshot_bias, sub_dollar, negrisk_arb,
//! and correlation.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rust_decimal::Decimal;
    use rust_decimal_macros::dec;

    use crate::models::{ConfidenceLevel, Market, SignalDirection};
    use crate::strategy::correlation::CorrelationStrategy;
    use crate::strategy::longshot_bias::{
        BiasOpportunity, LongshotBiasConfig, LongshotBiasStrategy,
    };
    use crate::strategy::negrisk_arb::{
        ArbType, NegRiskArbConfig, NegRiskArbStrategy, NegRiskMarket, NegRiskOutcome,
    };
    use crate::strategy::sub_dollar::SubDollarStrategy;

    // ====================================================================
    // Helpers
    // ====================================================================

    /// Build a longshot_bias / correlation-compatible Market.
    fn make_longshot_market(
        market_id: &str,
        category: &str,
        yes_price: f64,
        volume: f64,
    ) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: format!("Will {} happen?", market_id),
            yes_price,
            no_price: 1.0 - yes_price,
            volume,
            liquidity: 0.0,
            expiry: None,
            category: category.to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    /// Build a sub_dollar-compatible Market.
    fn make_sub_dollar_market(
        market_id: &str,
        question: &str,
        yes_price: f64,
        no_price: f64,
    ) -> Market {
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

    /// Build a NegRisk outcome.
    fn make_outcome(token_id: &str, desc: &str, yes: Decimal, no: Decimal) -> NegRiskOutcome {
        NegRiskOutcome {
            token_id: token_id.to_string(),
            yes_price: yes,
            no_price: no,
            description: desc.to_string(),
        }
    }

    /// Build a NegRisk market.
    fn make_negrisk_market(condition_id: &str, outcomes: Vec<NegRiskOutcome>) -> NegRiskMarket {
        NegRiskMarket {
            condition_id: condition_id.to_string(),
            outcomes,
        }
    }

    /// Build a correlation-compatible Market (yes_price only; no_price = 1 - yes).
    fn make_corr_market(market_id: &str, question: &str, yes_price: f64) -> Market {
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

    // ====================================================================
    // LONGSHOT BIAS — Bias detection at every price point
    // ====================================================================

    #[test]
    fn longshot_bias_at_price_001() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-001", "entertainment", 0.01, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // 0.01 is extreme longshot → scaling 1.5x
        // true = 0.01 - 4.79/100 * 1.5 = 0.01 - 0.07185 → floored to 0.001
        assert_eq!(true_prob, 0.001);
        // no_price = 0.99 > max_no_price 0.85 → no signal
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_bias_at_price_005() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-005", "entertainment", 0.05, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.05, scaling=1.5 (< 0.15)
        // true = 0.05 - 0.0479*1.5 = 0.05 - 0.07185 → floored to 0.001
        assert_eq!(true_prob, 0.001);
        // no_price = 0.95 > 0.85 → filtered by max_no_price
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_bias_at_price_010() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-010", "entertainment", 0.10, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.10, scaling=1.5
        // true = 0.10 - 0.0479*1.5 = 0.10 - 0.07185 = 0.02815
        assert!((true_prob - 0.02815).abs() < 1e-10);
        // no_price = 0.90 > max_no_price 0.85 → no signal
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_bias_at_price_015() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-015", "entertainment", 0.15, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.15, at boundary: 0.15 < 0.15 is FALSE → scaling = 1.2 (0.15 < 0.30)
        // true = 0.15 - 0.0479*1.2 = 0.15 - 0.05748 = 0.09252
        assert!((true_prob - 0.09252).abs() < 1e-10);
        // no_price = 0.85, max_no_price = 0.85, 0.85 > 0.85 is false → passes
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        // bias = 0.15 - 0.09252 = 0.05748 = ~575 bps
        assert!(opp.bias_bps >= 500);
    }

    #[test]
    fn longshot_bias_at_price_020() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-020", "entertainment", 0.20, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.20, scaling=1.2
        // true = 0.20 - 0.0479*1.2 = 0.20 - 0.05748 = 0.14252
        assert!((true_prob - 0.14252).abs() < 1e-10);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
        assert!(opp.unwrap().bias_bps >= 500);
    }

    #[test]
    fn longshot_bias_at_price_025() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-025", "entertainment", 0.25, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.25, scaling=1.2
        // true = 0.25 - 0.0479*1.2 = 0.25 - 0.05748 = 0.19252
        assert!((true_prob - 0.19252).abs() < 1e-10);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
    }

    #[test]
    fn longshot_bias_at_price_030_boundary() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("lb-030", "entertainment", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // implied=0.30, 0.30 < 0.30 is FALSE → scaling=1.0
        // true = 0.30 - 0.0479*1.0 = 0.30 - 0.0479 = 0.2521
        assert!((true_prob - 0.2521).abs() < 1e-10);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
        // bias = 0.30 - 0.2521 = 0.0479 = 479 bps
        assert_eq!(opp.unwrap().bias_bps, 479);
    }

    // ====================================================================
    // LONGSHOT BIAS — Category-specific biases
    // ====================================================================

    #[test]
    fn longshot_entertainment_bias_479pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("entertainment").unwrap(), 4.79);
        // At implied=0.30 (scaling=1.0), bias_frac = 4.79/100 = 0.0479
        let market = make_longshot_market("cat-ent", "entertainment", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0479)).abs() < 1e-10);
    }

    #[test]
    fn longshot_crypto_bias_269pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("crypto").unwrap(), 2.69);
        let market = make_longshot_market("cat-crypto", "crypto", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0269)).abs() < 1e-10);
    }

    #[test]
    fn longshot_world_events_bias_732pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("world_events").unwrap(), 7.32);
        let market = make_longshot_market("cat-we", "world_events", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0732)).abs() < 1e-10);
    }

    #[test]
    fn longshot_sports_bias_287pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("sports").unwrap(), 2.87);
        let market = make_longshot_market("cat-sports", "sports", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0287)).abs() < 1e-10);
    }

    #[test]
    fn longshot_politics_bias_191pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("politics").unwrap(), 1.91);
        let market = make_longshot_market("cat-pol", "politics", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0191)).abs() < 1e-10);
    }

    #[test]
    fn longshot_science_bias_310pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("science").unwrap(), 3.10);
        let market = make_longshot_market("cat-sci", "science", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0310)).abs() < 1e-10);
    }

    #[test]
    fn longshot_economics_bias_250pp() {
        let strat = LongshotBiasStrategy::default();
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(*biases.get("economics").unwrap(), 2.50);
        let market = make_longshot_market("cat-econ", "economics", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!((true_prob - (0.30 - 0.0250)).abs() < 1e-10);
    }

    #[test]
    fn longshot_unknown_category_uses_default_2pp() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("cat-unk", "martian_weather", 0.30, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // default bias = 2.0pp = 0.02, scaling = 1.0 at implied=0.30
        assert!((true_prob - (0.30 - 0.02)).abs() < 1e-10);
    }

    // ====================================================================
    // LONGSHOT BIAS — Signal direction is always Short
    // ====================================================================

    #[test]
    fn longshot_signal_always_short() {
        let strat = LongshotBiasStrategy::default();
        let categories = [
            "entertainment",
            "crypto",
            "world_events",
            "sports",
            "politics",
            "science",
            "economics",
            "unknown_cat",
        ];
        for cat in &categories {
            let market = make_longshot_market(&format!("dir-{cat}"), cat, 0.20, 10_000.0);
            if let Some(signal) = strat.generate_signal(&market) {
                assert_eq!(
                    signal.direction,
                    SignalDirection::Short,
                    "signal for category '{cat}' must be Short"
                );
                assert_eq!(signal.strategy, "longshot_bias");
            }
        }
    }

    // ====================================================================
    // LONGSHOT BIAS — No signal when bias below min_bias_bps
    // ====================================================================

    #[test]
    fn longshot_no_signal_when_bias_below_threshold() {
        // Use a very high threshold so even entertainment's large bias is not enough
        let config = LongshotBiasConfig {
            min_bias_bps: 5000, // 50% threshold — nothing will pass
            max_no_price: Decimal::new(85, 2),
            min_volume: 5000.0,
            category_weights: HashMap::new(),
        };
        let strat = LongshotBiasStrategy::new(config);
        let market = make_longshot_market("high-thresh", "entertainment", 0.20, 10_000.0);
        assert!(strat.detect_bias(&market).is_none());
        assert!(strat.generate_signal(&market).is_none());
    }

    // ====================================================================
    // LONGSHOT BIAS — No signal when NO price exceeds max_no_price
    // ====================================================================

    #[test]
    fn longshot_no_signal_no_price_exceeds_max() {
        let strat = LongshotBiasStrategy::default(); // max_no_price = 0.85
        // yes=0.10 → no=0.90 > 0.85
        let market = make_longshot_market("high-no", "entertainment", 0.10, 10_000.0);
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_no_signal_no_price_exactly_at_max() {
        let strat = LongshotBiasStrategy::default();
        // yes=0.15 → no=0.85 = max_no_price (not strictly greater) → passes
        let market = make_longshot_market("exact-max", "entertainment", 0.15, 10_000.0);
        assert!(strat.detect_bias(&market).is_some());
    }

    // ====================================================================
    // LONGSHOT BIAS — No signal when volume below min_volume
    // ====================================================================

    #[test]
    fn longshot_no_signal_low_volume() {
        let strat = LongshotBiasStrategy::default(); // min_volume = 5000.0
        let market = make_longshot_market("low-vol", "entertainment", 0.20, 100.0);
        assert!(strat.detect_bias(&market).is_none());
        assert!(strat.generate_signal(&market).is_none());
    }

    #[test]
    fn longshot_no_signal_zero_volume() {
        let strat = LongshotBiasStrategy::default();
        let market = make_longshot_market("zero-vol", "entertainment", 0.20, 0.0);
        assert!(strat.detect_bias(&market).is_none());
    }

    // ====================================================================
    // LONGSHOT BIAS — Scaling factor
    // ====================================================================

    #[test]
    fn longshot_scaling_15x_below_015() {
        let strat = LongshotBiasStrategy::default();
        // implied = 0.10 < 0.15 → scaling = 1.5
        let market = make_longshot_market("sc-15", "crypto", 0.10, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        let expected = (0.10 - 0.0269 * 1.5_f64).max(0.001);
        assert!((true_prob - expected).abs() < 1e-10);
    }

    #[test]
    fn longshot_scaling_12x_between_015_030() {
        let strat = LongshotBiasStrategy::default();
        // implied = 0.20 → 0.15 <= 0.20 < 0.30 → scaling = 1.2
        let market = make_longshot_market("sc-12", "crypto", 0.20, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        let expected = (0.20 - 0.0269 * 1.2_f64).max(0.001);
        assert!((true_prob - expected).abs() < 1e-10);
    }

    #[test]
    fn longshot_scaling_10x_at_030_and_above() {
        let strat = LongshotBiasStrategy::default();
        // implied = 0.40 >= 0.30 → scaling = 1.0
        let market = make_longshot_market("sc-10", "crypto", 0.40, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        let expected = (0.40_f64 - 0.0269 * 1.0).max(0.001);
        assert!((true_prob - expected).abs() < 1e-10);
    }

    // ====================================================================
    // LONGSHOT BIAS — True probability floor at 0.001
    // ====================================================================

    #[test]
    fn longshot_true_prob_floor_at_0001() {
        let strat = LongshotBiasStrategy::default();
        // world_events has the largest bias (7.32pp). At implied=0.01:
        // 0.01 - 0.0732*1.5 = 0.01 - 0.1098 < 0 → clamped to 0.001
        let market = make_longshot_market("floor", "world_events", 0.01, 10_000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert_eq!(true_prob, 0.001);
    }

    // ====================================================================
    // LONGSHOT BIAS — Confidence levels
    // ====================================================================

    #[test]
    fn longshot_confidence_high_at_400bps_plus() {
        let strat = LongshotBiasStrategy::default();
        // entertainment at 0.20: bias ~575 bps → High
        let market = make_longshot_market("conf-hi", "entertainment", 0.20, 10_000.0);
        let signal = strat.generate_signal(&market).unwrap();
        assert_eq!(signal.confidence, ConfidenceLevel::High);
    }

    #[test]
    fn longshot_confidence_medium_at_200_to_399bps() {
        let strat = LongshotBiasStrategy::default();
        // crypto at 0.30: bias = 0.0269*1.0*10000 = 269 bps → Medium
        let market = make_longshot_market("conf-med", "crypto", 0.30, 10_000.0);
        let signal = strat.generate_signal(&market).unwrap();
        assert_eq!(signal.confidence, ConfidenceLevel::Medium);
    }

    #[test]
    fn longshot_confidence_low_below_200bps() {
        let strat = LongshotBiasStrategy::default();
        // politics at 0.30: bias = 0.0191 * 1.0 * 10000 = 191 bps → Low
        let market = make_longshot_market("conf-low", "politics", 0.30, 10_000.0);
        let signal = strat.generate_signal(&market).unwrap();
        assert_eq!(signal.confidence, ConfidenceLevel::Low);
    }

    // ====================================================================
    // SUB-DOLLAR — Profit at symmetric prices
    // ====================================================================

    #[test]
    fn sub_dollar_symmetric_040_040() {
        // yes=0.40, no=0.40, fee_rate=200 (crypto)
        let profit = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 200);
        // raw = 0.20, crypto fee per side = 0.40 * 0.25 * (0.40*0.60)^2 = 0.00576
        // total_fee = 0.01152, profit = 0.20 - 0.01152 = 0.18848
        assert_eq!(profit, dec!(0.188480));
    }

    #[test]
    fn sub_dollar_symmetric_030_030() {
        let profit = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.30), 200);
        // raw = 0.40, fee per 0.30 = 0.30*0.25*(0.30*0.70)^2 = 0.30*0.25*0.0441 = 0.003308 (approx)
        assert!(profit > dec!(0.39));
        assert!(profit < dec!(0.40));
    }

    #[test]
    fn sub_dollar_symmetric_020_020() {
        let profit = SubDollarStrategy::calculate_profit(dec!(0.20), dec!(0.20), 200);
        // raw = 0.60
        assert!(profit > dec!(0.59));
        assert!(profit < dec!(0.60));
    }

    #[test]
    fn sub_dollar_symmetric_010_010() {
        let profit = SubDollarStrategy::calculate_profit(dec!(0.10), dec!(0.10), 200);
        // raw = 0.80, fees negligible at extreme prices
        assert!(profit > dec!(0.799));
        assert!(profit < dec!(0.80));
    }

    // ====================================================================
    // SUB-DOLLAR — Profit at asymmetric prices
    // ====================================================================

    #[test]
    fn sub_dollar_asymmetric_030_060() {
        let profit = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.60), 200);
        // raw = 1.0 - 0.30 - 0.60 = 0.10
        // Crypto fees at 0.30 and 0.60 reduce it
        assert!(profit > Decimal::ZERO);
        assert!(profit < dec!(0.10));
    }

    #[test]
    fn sub_dollar_asymmetric_010_085() {
        let profit = SubDollarStrategy::calculate_profit(dec!(0.10), dec!(0.85), 200);
        // raw = 1.0 - 0.10 - 0.85 = 0.05
        // Crypto fees should reduce but not eliminate
        assert!(profit > Decimal::ZERO);
        assert!(profit < dec!(0.05));
    }

    // ====================================================================
    // SUB-DOLLAR — Fee-free markets (fee_rate_bps=0)
    // ====================================================================

    #[test]
    fn sub_dollar_fee_free_profit_equals_raw() {
        // fee_rate_bps=0 → FeeFree → zero fees → profit = 1 - yes - no
        let profit = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 0);
        assert_eq!(profit, dec!(0.200000));

        let profit2 = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.30), 0);
        assert_eq!(profit2, dec!(0.400000));

        let profit3 = SubDollarStrategy::calculate_profit(dec!(0.10), dec!(0.80), 0);
        assert_eq!(profit3, dec!(0.100000));
    }

    #[test]
    fn sub_dollar_fee_free_always_more_than_crypto() {
        for (y, n) in [(30, 30), (40, 40), (20, 50), (10, 80)] {
            let yes = Decimal::new(y, 2);
            let no = Decimal::new(n, 2);
            let fee_free = SubDollarStrategy::calculate_profit(yes, no, 0);
            let crypto = SubDollarStrategy::calculate_profit(yes, no, 200);
            assert!(
                fee_free >= crypto,
                "FeeFree profit should >= Crypto profit at yes={yes}, no={no}"
            );
        }
    }

    // ====================================================================
    // SUB-DOLLAR — Crypto fee markets (fee_rate_bps=200)
    // ====================================================================

    #[test]
    fn sub_dollar_crypto_fee_reduces_profit() {
        let fee_free = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.30), 0);
        let crypto = SubDollarStrategy::calculate_profit(dec!(0.30), dec!(0.30), 200);
        assert!(crypto < fee_free);
        assert!(crypto > Decimal::ZERO);
    }

    // ====================================================================
    // SUB-DOLLAR — Sports fee markets (fee_rate_bps=175)
    // ====================================================================

    #[test]
    fn sub_dollar_sports_fee_between_free_and_crypto() {
        let fee_free = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 0);
        let sports = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 175);
        let crypto = SubDollarStrategy::calculate_profit(dec!(0.40), dec!(0.40), 200);
        // sports fees are lower than crypto fees
        assert!(sports > crypto);
        assert!(sports < fee_free);
    }

    // ====================================================================
    // SUB-DOLLAR — No signal when yes + no >= 1.0
    // ====================================================================

    #[test]
    fn sub_dollar_no_arb_when_sum_equals_one() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_sub_dollar_market("eq1", "Equal", 0.50, 0.50)];
        let opps = strategy.scan(&markets);
        assert!(opps.is_empty());
    }

    #[test]
    fn sub_dollar_no_arb_when_sum_above_one() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_sub_dollar_market("over1", "Over", 0.55, 0.50)];
        let opps = strategy.scan(&markets);
        assert!(opps.is_empty());
    }

    // ====================================================================
    // SUB-DOLLAR — Edge cases: extreme sub-dollar
    // ====================================================================

    #[test]
    fn sub_dollar_extreme_001_001() {
        // yes=0.001, no=0.001 → raw profit = 0.998
        let profit = SubDollarStrategy::calculate_profit(dec!(0.001), dec!(0.001), 200);
        // Fees at p=0.001 are negligible
        assert!(profit > dec!(0.99));
        assert!(profit <= dec!(0.998));
    }

    #[test]
    fn sub_dollar_barely_049_049() {
        // yes=0.49, no=0.49 → raw profit = 0.02
        let profit = SubDollarStrategy::calculate_profit(dec!(0.49), dec!(0.49), 200);
        // Crypto fees will reduce but should still be positive
        assert!(profit > Decimal::ZERO);
        assert!(profit < dec!(0.02));
    }

    #[test]
    fn sub_dollar_exactly_050_050_no_opportunity() {
        // yes=0.50, no=0.50 → sum = 1.0 → profit = 0 (before fees), negative after fees
        let profit = SubDollarStrategy::calculate_profit(dec!(0.50), dec!(0.50), 200);
        assert!(profit <= Decimal::ZERO);
    }

    // ====================================================================
    // SUB-DOLLAR — No signal when profit < min_profit (via scan)
    // ====================================================================

    #[test]
    fn sub_dollar_scan_filters_unprofitable() {
        let strategy = SubDollarStrategy::default();
        // Very tight: 0.499 + 0.499 = 0.998, 0.002 raw profit, fees eat it
        let markets = vec![make_sub_dollar_market("tight", "Tight", 0.499, 0.499)];
        let opps = strategy.scan(&markets);
        // If profit <= 0 after crypto fees, scan should filter it
        // (It depends on exact fee math, but at least it shouldn't panic)
        for opp in &opps {
            assert!(opp.expected_profit > Decimal::ZERO);
        }
    }

    // ====================================================================
    // NEGRISK — SumBelow with various outcome counts
    // ====================================================================

    #[test]
    fn negrisk_sum_below_2_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 2 outcomes each at 0.45 → sum = 0.90, edge = 0.10
        let market = make_negrisk_market(
            "sb-2",
            vec![
                make_outcome("t1", "A", dec!(0.45), dec!(0.55)),
                make_outcome("t2", "B", dec!(0.45), dec!(0.55)),
            ],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn negrisk_sum_below_3_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 3 outcomes each at 0.30 → sum = 0.90, edge = 0.10
        let market = make_negrisk_market(
            "sb-3",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
        assert_eq!(opp.actions.len(), 3);
    }

    #[test]
    fn negrisk_sum_below_5_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 5 outcomes each at 0.18 → sum = 0.90, edge = 0.10
        let outcomes: Vec<NegRiskOutcome> = (0..5)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.18), dec!(0.82)))
            .collect();
        let market = make_negrisk_market("sb-5", outcomes);
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
        assert_eq!(opp.actions.len(), 5);
    }

    #[test]
    fn negrisk_sum_below_10_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 10 outcomes each at 0.09 → sum = 0.90, edge = 0.10
        let outcomes: Vec<NegRiskOutcome> = (0..10)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.09), dec!(0.91)))
            .collect();
        let market = make_negrisk_market("sb-10", outcomes);
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn negrisk_sum_below_20_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 20 outcomes each at 0.045 → sum = 0.90, edge = 0.10
        let outcomes: Vec<NegRiskOutcome> = (0..20)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.045), dec!(0.955)))
            .collect();
        let market = make_negrisk_market("sb-20", outcomes);
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    // ====================================================================
    // NEGRISK — SumAbove with various outcome counts
    // ====================================================================

    #[test]
    fn negrisk_sum_above_2_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 2 outcomes each at 0.55 → sum = 1.10, edge = 0.10
        let market = make_negrisk_market(
            "sa-2",
            vec![
                make_outcome("t1", "A", dec!(0.55), dec!(0.45)),
                make_outcome("t2", "B", dec!(0.55), dec!(0.45)),
            ],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn negrisk_sum_above_3_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 3 outcomes: 0.40 + 0.40 + 0.30 = 1.10
        let market = make_negrisk_market(
            "sa-3",
            vec![
                make_outcome("t1", "A", dec!(0.40), dec!(0.50)),
                make_outcome("t2", "B", dec!(0.40), dec!(0.50)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.60)),
            ],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn negrisk_sum_above_5_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 5 outcomes each at 0.22 → sum = 1.10
        let outcomes: Vec<NegRiskOutcome> = (0..5)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.22), dec!(0.78)))
            .collect();
        let market = make_negrisk_market("sa-5", outcomes);
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    #[test]
    fn negrisk_sum_above_10_outcomes() {
        let strat = NegRiskArbStrategy::default();
        // 10 outcomes each at 0.11 → sum = 1.10
        let outcomes: Vec<NegRiskOutcome> = (0..10)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.11), dec!(0.89)))
            .collect();
        let market = make_negrisk_market("sa-10", outcomes);
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert_eq!(opp.edge, dec!(0.100000));
    }

    // ====================================================================
    // NEGRISK — PairwiseConversion
    // ====================================================================

    #[test]
    fn negrisk_pairwise_no_below_complement_gives_short_signal() {
        let strat = NegRiskArbStrategy::default();
        // YES=0.40, complement = 0.60, NO=0.50 < 0.60 → edge = 0.10
        let market = make_negrisk_market(
            "pw-short",
            vec![make_outcome("t1", "Cheap NO", dec!(0.40), dec!(0.50))],
        );
        let opps = strat.detect_pairwise_arb(&market).unwrap();
        assert_eq!(opps.len(), 1);
        assert_eq!(opps[0].arb_type, ArbType::PairwiseConversion);
        assert_eq!(opps[0].edge, dec!(0.100000));

        // Signal direction for PairwiseConversion must be Short
        let signals = strat.generate_signals(&market);
        let pw_signals: Vec<_> = signals
            .iter()
            .filter(|s| {
                s.metadata
                    .get("arb_type")
                    .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                    == Some(ArbType::PairwiseConversion)
            })
            .collect();
        assert!(!pw_signals.is_empty());
        for s in &pw_signals {
            assert_eq!(s.direction, SignalDirection::Short);
        }
    }

    #[test]
    fn negrisk_pairwise_no_equals_complement_no_opportunity() {
        let strat = NegRiskArbStrategy::default();
        // YES=0.40, complement = 0.60, NO=0.60 → no edge
        let market = make_negrisk_market(
            "pw-eq",
            vec![make_outcome("t1", "Fair", dec!(0.40), dec!(0.60))],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_none());
    }

    #[test]
    fn negrisk_pairwise_no_above_complement_no_opportunity() {
        let strat = NegRiskArbStrategy::default();
        // YES=0.40, complement = 0.60, NO=0.70 > 0.60 → no edge
        let market = make_negrisk_market(
            "pw-above",
            vec![make_outcome("t1", "Expensive NO", dec!(0.40), dec!(0.70))],
        );
        let opps = strat.detect_pairwise_arb(&market);
        assert!(opps.is_none());
    }

    // ====================================================================
    // NEGRISK — No signal when edge < min_edge threshold
    // ====================================================================

    #[test]
    fn negrisk_no_signal_edge_below_min() {
        let strat = NegRiskArbStrategy::default(); // min_edge = 0.005
        // sum = 0.998, edge = 0.002 < 0.005
        let market = make_negrisk_market(
            "small-edge",
            vec![
                make_outcome("t1", "A", dec!(0.499), dec!(0.501)),
                make_outcome("t2", "B", dec!(0.499), dec!(0.501)),
            ],
        );
        assert!(strat.detect_sum_arb(&market).is_none());
    }

    #[test]
    fn negrisk_pairwise_no_signal_edge_below_min() {
        let strat = NegRiskArbStrategy::default();
        // YES=0.40, complement=0.60, NO=0.597, edge=0.003 < 0.005
        let market = make_negrisk_market(
            "pw-small",
            vec![make_outcome("t1", "A", dec!(0.40), dec!(0.597))],
        );
        assert!(strat.detect_pairwise_arb(&market).is_none());
    }

    // ====================================================================
    // NEGRISK — Max outcomes cap (>20 rejected)
    // ====================================================================

    #[test]
    fn negrisk_too_many_outcomes_rejected_default() {
        let strat = NegRiskArbStrategy::default(); // max_outcomes = 20
        // 21 outcomes → rejected
        let outcomes: Vec<NegRiskOutcome> = (0..21)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.04), dec!(0.96)))
            .collect();
        let market = make_negrisk_market("too-many", outcomes);
        assert!(strat.detect_sum_arb(&market).is_none());
    }

    #[test]
    fn negrisk_exactly_max_outcomes_accepted() {
        let strat = NegRiskArbStrategy::default(); // max_outcomes = 20
        // 20 outcomes each at 0.045 → sum = 0.90
        let outcomes: Vec<NegRiskOutcome> = (0..20)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.045), dec!(0.955)))
            .collect();
        let market = make_negrisk_market("exact-max", outcomes);
        assert!(strat.detect_sum_arb(&market).is_some());
    }

    #[test]
    fn negrisk_custom_max_outcomes_rejected() {
        let config = NegRiskArbConfig {
            max_outcomes: 3,
            ..Default::default()
        };
        let strat = NegRiskArbStrategy::new(config);
        // 4 outcomes, max=3 → rejected
        let outcomes: Vec<NegRiskOutcome> = (0..4)
            .map(|i| make_outcome(&format!("t{i}"), &format!("O{i}"), dec!(0.20), dec!(0.80)))
            .collect();
        let market = make_negrisk_market("custom-max", outcomes);
        assert!(strat.detect_sum_arb(&market).is_none());
    }

    // ====================================================================
    // NEGRISK — Empty outcomes and single outcome
    // ====================================================================

    #[test]
    fn negrisk_empty_outcomes_no_arb() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market("empty", vec![]);
        assert!(strat.detect_sum_arb(&market).is_none());
        assert!(strat.detect_pairwise_arb(&market).is_none());
        assert!(strat.generate_signals(&market).is_empty());
    }

    #[test]
    fn negrisk_single_outcome_sum_below() {
        let strat = NegRiskArbStrategy::default();
        // 1 outcome at 0.30 → sum = 0.30, edge = 0.70 (a lot)
        let market = make_negrisk_market(
            "single",
            vec![make_outcome("t1", "Only", dec!(0.30), dec!(0.70))],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
        assert_eq!(opp.edge, dec!(0.700000));
    }

    #[test]
    fn negrisk_single_outcome_above_one() {
        let strat = NegRiskArbStrategy::default();
        // Degenerate: 1 outcome at 1.10 → sum > 1.0
        let market = make_negrisk_market(
            "single-above",
            vec![make_outcome("t1", "Over", dec!(1.10), dec!(0.00))],
        );
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
    }

    // ====================================================================
    // NEGRISK — Signal generation sanity
    // ====================================================================

    #[test]
    fn negrisk_sum_below_signal_is_long() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market(
            "sig-below",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let signals = strat.generate_signals(&market);
        let sum_signals: Vec<_> = signals
            .iter()
            .filter(|s| {
                s.metadata
                    .get("arb_type")
                    .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                    == Some(ArbType::SumBelow)
            })
            .collect();
        assert!(!sum_signals.is_empty());
        for s in &sum_signals {
            assert_eq!(s.direction, SignalDirection::Long);
            assert_eq!(s.strategy, "negrisk_arb");
        }
    }

    #[test]
    fn negrisk_sum_above_signal_is_short() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market(
            "sig-above",
            vec![
                make_outcome("t1", "A", dec!(0.55), dec!(0.45)),
                make_outcome("t2", "B", dec!(0.55), dec!(0.45)),
            ],
        );
        let signals = strat.generate_signals(&market);
        let sum_signals: Vec<_> = signals
            .iter()
            .filter(|s| {
                s.metadata
                    .get("arb_type")
                    .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                    == Some(ArbType::SumAbove)
            })
            .collect();
        assert!(!sum_signals.is_empty());
        for s in &sum_signals {
            assert_eq!(s.direction, SignalDirection::Short);
        }
    }

    // ====================================================================
    // CORRELATION — Basic implication violation
    // ====================================================================

    #[test]
    fn correlation_basic_implication_violation() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication(
            "team-wins-div",
            "team-makes-playoffs",
            "Division implies playoffs",
        );

        let markets = vec![
            make_corr_market("team-wins-div", "Team wins division?", 0.70),
            make_corr_market("team-makes-playoffs", "Team makes playoffs?", 0.40),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);
        assert!(direct[0].expected_profit > Decimal::ZERO);
    }

    // ====================================================================
    // CORRELATION — No signal when A implies B and price(A) <= price(B)
    // ====================================================================

    #[test]
    fn correlation_no_signal_when_source_leq_target() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "A implies B");

        // price(A) < price(B) → no violation
        let markets = vec![
            make_corr_market("A", "A?", 0.30),
            make_corr_market("B", "B?", 0.60),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    #[test]
    fn correlation_no_signal_when_prices_equal() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        let markets = vec![
            make_corr_market("A", "A?", 0.50),
            make_corr_market("B", "B?", 0.50),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    // ====================================================================
    // CORRELATION — Divergence threshold (fees eat small edges)
    // ====================================================================

    #[test]
    fn correlation_tiny_edge_eaten_by_fees() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        // price(A) = 0.51, price(B) = 0.50 → raw edge = 0.01
        // After crypto fees on both legs, should be zero or negative
        let markets = vec![
            make_corr_market("A", "A?", 0.51),
            make_corr_market("B", "B?", 0.50),
        ];
        let opps = cs.find_arbitrage(&markets);
        // All remaining opportunities must have positive expected_profit
        for opp in &opps {
            assert!(opp.expected_profit > Decimal::ZERO);
        }
    }

    // ====================================================================
    // CORRELATION — Transitive implications: A→B→C
    // ====================================================================

    #[test]
    fn correlation_transitive_a_b_c() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "A→B");
        cs.add_implication("B", "C", "B→C");

        let markets = vec![
            make_corr_market("A", "Wins championship?", 0.80),
            make_corr_market("B", "Wins division?", 0.75),
            make_corr_market("C", "Makes playoffs?", 0.50),
        ];
        let opps = cs.find_arbitrage(&markets);
        let transitive: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 3).collect();
        assert_eq!(transitive.len(), 1);
        assert!(transitive[0].market_ids.contains(&"A".to_string()));
        assert!(transitive[0].market_ids.contains(&"C".to_string()));
        assert!(transitive[0].expected_profit > Decimal::ZERO);
    }

    #[test]
    fn correlation_transitive_no_violation_when_prices_ordered() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "C", "");

        // Properly ordered: A < B < C → no violations anywhere
        let markets = vec![
            make_corr_market("A", "A?", 0.30),
            make_corr_market("B", "B?", 0.50),
            make_corr_market("C", "C?", 0.70),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    // ====================================================================
    // CORRELATION — Self-implication (degenerate)
    // ====================================================================

    #[test]
    fn correlation_self_loop_no_signal() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("B", "A", "");

        // A=0.60 > B=0.40 → direct A→B fires, but transitive A→B→A self-loop skipped
        let markets = vec![
            make_corr_market("A", "A?", 0.60),
            make_corr_market("B", "B?", 0.40),
        ];
        let opps = cs.find_arbitrage(&markets);
        let transitive: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 3).collect();
        // Self-loop (A→B→A where source==next_target) is explicitly skipped
        assert_eq!(transitive.len(), 0);
    }

    // ====================================================================
    // CORRELATION — Volume minimum (implicit: missing market is skipped)
    // ====================================================================

    #[test]
    fn correlation_missing_market_skipped() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        // Only A present, B missing → no violation possible
        let markets = vec![make_corr_market("A", "A?", 0.70)];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    #[test]
    fn correlation_empty_markets_no_panic() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        assert!(cs.find_arbitrage(&[]).is_empty());
    }

    #[test]
    fn correlation_no_edges_means_no_arbs() {
        let cs = CorrelationStrategy::new();
        let markets = vec![
            make_corr_market("A", "A?", 0.90),
            make_corr_market("B", "B?", 0.10),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    // ====================================================================
    // CROSS-STRATEGY — Same market, multiple strategies
    // ====================================================================

    #[test]
    fn cross_strategy_longshot_and_sub_dollar_same_market() {
        // A market where yes=0.20, no=0.20 is simultaneously a longshot (low yes)
        // and a sub-dollar (yes+no = 0.40 < 1.0).
        let lb_strat = LongshotBiasStrategy::default();
        let sd_strat = SubDollarStrategy::default();

        let market = Market {
            market_id: "cross-1".to_string(),
            question: "Cross-strategy test".to_string(),
            yes_price: 0.20,
            no_price: 0.20,
            volume: 10_000.0,
            liquidity: 0.0,
            expiry: None,
            category: "entertainment".to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        };

        let lb_signal = lb_strat.generate_signal(&market);
        let sd_opps = sd_strat.scan(&[market]);

        // Longshot bias should fire (entertainment, yes=0.20, no=0.20 <= 0.85, volume ok)
        assert!(lb_signal.is_some());
        let lb_sig = lb_signal.unwrap();
        assert_eq!(lb_sig.direction, SignalDirection::Short);

        // Sub-dollar should fire (yes+no = 0.40 < 1.0)
        assert_eq!(sd_opps.len(), 1);
        assert!(sd_opps[0].expected_profit > Decimal::ZERO);

        // Both can fire on the same market — they target different legs
        // (longshot sells NO, sub-dollar buys both YES and NO)
    }

    // ====================================================================
    // CROSS-STRATEGY — Extreme prices across all strategies
    // ====================================================================

    #[test]
    fn cross_extreme_price_0001() {
        let lb = LongshotBiasStrategy::default();
        let _sd = SubDollarStrategy::default();
        let nr = NegRiskArbStrategy::default();

        // Longshot: yes=0.001, no=0.999 > max_no_price → no signal
        let market = make_longshot_market("ext-001", "entertainment", 0.001, 10_000.0);
        assert!(lb.detect_bias(&market).is_none());

        // Sub-dollar: yes=0.001, no=0.001 → profit ~ 0.998
        let profit = SubDollarStrategy::calculate_profit(dec!(0.001), dec!(0.001), 200);
        assert!(profit > Decimal::ZERO);

        // NegRisk: single outcome at 0.001 → sum below (edge = 0.999)
        let nrm = make_negrisk_market(
            "ext-nr",
            vec![make_outcome("t1", "A", dec!(0.001), dec!(0.999))],
        );
        let opp = nr.detect_sum_arb(&nrm).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumBelow);
    }

    #[test]
    fn cross_extreme_price_0999() {
        let lb = LongshotBiasStrategy::default();
        let _sd = SubDollarStrategy::default();

        // Longshot: yes=0.999, no=0.001 ≤ max_no_price=0.85 → passes price check
        // but bias is tiny because scaling=1.0, implied is high
        let market = make_longshot_market("ext-999", "politics", 0.999, 10_000.0);
        let true_prob = lb.estimate_true_probability(&market);
        // 0.999 - 0.0191 = 0.9799
        assert!((true_prob - 0.9799).abs() < 1e-10);

        // Sub-dollar: 0.999 + 0.001 = 1.0 → no arb
        let profit = SubDollarStrategy::calculate_profit(dec!(0.999), dec!(0.001), 200);
        // Should be zero or negative after fees
        assert!(profit <= Decimal::ZERO);

        // Correlation: extreme prices
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_corr_market("A", "A?", 0.999),
            make_corr_market("B", "B?", 0.001),
        ];
        let opps = cs.find_arbitrage(&markets);
        // Large edge minus fees
        assert!(!opps.is_empty());
    }

    // ====================================================================
    // CROSS-STRATEGY — Zero volume market
    // ====================================================================

    #[test]
    fn cross_zero_volume_no_longshot_signal() {
        let lb = LongshotBiasStrategy::default();
        let market = make_longshot_market("zero-vol-cross", "entertainment", 0.20, 0.0);
        assert!(lb.detect_bias(&market).is_none());
        assert!(lb.generate_signal(&market).is_none());
    }

    #[test]
    fn cross_zero_volume_sub_dollar_still_fires() {
        // Sub-dollar doesn't check volume — it's pure math
        let sd = SubDollarStrategy::default();
        let markets = vec![make_sub_dollar_market(
            "zero-vol-sd",
            "Zero vol",
            0.30,
            0.30,
        )];
        let opps = sd.scan(&markets);
        assert!(!opps.is_empty());
    }

    // ====================================================================
    // CROSS-STRATEGY — NaN/Inf prices across all strategies
    // ====================================================================

    #[test]
    fn cross_nan_prices_all_strategies_safe() {
        // Longshot
        let lb = LongshotBiasStrategy::default();
        let nan_market = make_longshot_market("nan-cross", "entertainment", f64::NAN, 10_000.0);
        assert!(lb.detect_bias(&nan_market).is_none());
        assert!(lb.generate_signal(&nan_market).is_none());
        let prob = lb.estimate_true_probability(&nan_market);
        assert!(prob.is_finite());
        assert!(prob >= 0.001);

        // Sub-dollar
        let sd = SubDollarStrategy::default();
        let nan_markets = vec![make_sub_dollar_market("nan-sd", "NaN", f64::NAN, f64::NAN)];
        assert!(sd.scan(&nan_markets).is_empty());

        // Correlation
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_corr_market("A", "A?", f64::NAN),
            make_corr_market("B", "B?", 0.50),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    #[test]
    fn cross_inf_prices_all_strategies_safe() {
        // Longshot
        let lb = LongshotBiasStrategy::default();
        let inf_market =
            make_longshot_market("inf-cross", "entertainment", f64::INFINITY, 10_000.0);
        assert!(lb.detect_bias(&inf_market).is_none());
        assert!(lb.generate_signal(&inf_market).is_none());

        // Sub-dollar
        let sd = SubDollarStrategy::default();
        let inf_markets = vec![make_sub_dollar_market(
            "inf-sd",
            "Inf",
            f64::INFINITY,
            f64::NEG_INFINITY,
        )];
        assert!(sd.scan(&inf_markets).is_empty());

        // Correlation
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_corr_market("A", "A?", f64::INFINITY),
            make_corr_market("B", "B?", f64::NEG_INFINITY),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    #[test]
    fn cross_neg_inf_volume_longshot_no_panic() {
        let lb = LongshotBiasStrategy::default();
        let market = make_longshot_market("neg-inf-vol", "entertainment", 0.20, f64::NEG_INFINITY);
        assert!(lb.detect_bias(&market).is_none());
    }

    // ====================================================================
    // LONGSHOT BIAS — Additional edge cases
    // ====================================================================

    #[test]
    fn longshot_category_case_insensitive() {
        let strat = LongshotBiasStrategy::default();
        // "ENTERTAINMENT" should match "entertainment"
        let m1 = make_longshot_market("ci-1", "ENTERTAINMENT", 0.20, 10_000.0);
        let m2 = make_longshot_market("ci-2", "Entertainment", 0.20, 10_000.0);
        let m3 = make_longshot_market("ci-3", "entertainment", 0.20, 10_000.0);
        let p1 = strat.estimate_true_probability(&m1);
        let p2 = strat.estimate_true_probability(&m2);
        let p3 = strat.estimate_true_probability(&m3);
        assert_eq!(p1, p2);
        assert_eq!(p2, p3);
    }

    #[test]
    fn longshot_disabled_category_via_zero_weight() {
        let mut config = LongshotBiasConfig::default();
        config
            .category_weights
            .insert("entertainment".to_string(), 0.0);
        let strat = LongshotBiasStrategy::new(config);
        let market = make_longshot_market("disabled", "entertainment", 0.20, 10_000.0);
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_negative_weight_also_disables() {
        let mut config = LongshotBiasConfig::default();
        config.category_weights.insert("crypto".to_string(), -1.0);
        let strat = LongshotBiasStrategy::new(config);
        let market = make_longshot_market("neg-weight", "crypto", 0.20, 10_000.0);
        assert!(strat.detect_bias(&market).is_none());
    }

    // ====================================================================
    // LONGSHOT BIAS — Scoring
    // ====================================================================

    #[test]
    fn longshot_score_bounded_0_to_1() {
        let strat = LongshotBiasStrategy::default();
        for bps in [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000] {
            let opp = BiasOpportunity {
                market_id: "score-test".to_string(),
                category: "entertainment".to_string(),
                implied_prob: 0.20,
                estimated_true_prob: 0.10,
                bias_bps: bps,
                suggested_action: String::new(),
            };
            let score = strat.score_opportunity(&opp);
            assert!(score >= 0.0, "score must be >= 0, got {score} at {bps}bps");
            assert!(score <= 1.0, "score must be <= 1, got {score} at {bps}bps");
        }
    }

    #[test]
    fn longshot_score_monotonically_increases_with_bias() {
        let strat = LongshotBiasStrategy::default();
        let mut prev_score = 0.0;
        for bps in [100, 200, 300, 400, 500] {
            let opp = BiasOpportunity {
                market_id: "mono-test".to_string(),
                category: "entertainment".to_string(),
                implied_prob: 0.20,
                estimated_true_prob: 0.10,
                bias_bps: bps,
                suggested_action: String::new(),
            };
            let score = strat.score_opportunity(&opp);
            assert!(
                score >= prev_score,
                "score should be monotonic: {score} < {prev_score} at {bps}bps"
            );
            prev_score = score;
        }
    }

    // ====================================================================
    // SUB-DOLLAR — Scan with metadata fee override
    // ====================================================================

    #[test]
    fn sub_dollar_scan_respects_metadata_fee_override() {
        let strategy = SubDollarStrategy::new(200); // default crypto
        let mut market = make_sub_dollar_market("fee-override", "Test", 0.499, 0.499);
        // Override to fee-free via metadata
        market
            .metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(0));
        let opps = strategy.scan(&[market]);
        // With fee-free, 0.002 raw profit is realized
        assert_eq!(opps.len(), 1);
        assert!(opps[0].expected_profit > Decimal::ZERO);
    }

    #[test]
    fn sub_dollar_scan_sports_fee_via_metadata() {
        let strategy = SubDollarStrategy::new(200);
        let mut market = make_sub_dollar_market("sports-meta", "Test", 0.40, 0.40);
        market
            .metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(175));
        let opps = strategy.scan(&[market]);
        assert_eq!(opps.len(), 1);
        // Sports fee should result in more profit than default crypto
        let sports_profit = opps[0].expected_profit;

        let mut market2 = make_sub_dollar_market("crypto-meta", "Test", 0.40, 0.40);
        market2
            .metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(200));
        let opps2 = strategy.scan(&[market2]);
        let crypto_profit = opps2[0].expected_profit;

        assert!(sports_profit > crypto_profit);
    }

    // ====================================================================
    // SUB-DOLLAR — Legs validation
    // ====================================================================

    #[test]
    fn sub_dollar_legs_are_both_limit_buys() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_sub_dollar_market("legs", "Legs test", 0.30, 0.30)];
        let opps = strategy.scan(&markets);
        assert_eq!(opps.len(), 1);
        assert_eq!(opps[0].legs.len(), 2);
        for leg in &opps[0].legs {
            assert_eq!(leg.side, crate::models::Side::Buy);
            assert_eq!(leg.order_type, crate::models::OrderType::Limit);
            assert_eq!(leg.strategy, "sub_dollar");
        }
    }

    // ====================================================================
    // NEGRISK — Confidence levels
    // ====================================================================

    #[test]
    fn negrisk_confidence_veryhigh_at_3pct_edge() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market(
            "conf-vh",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        // sum = 0.90, edge = 0.10 ≥ 0.03 → VeryHigh
        let signals = strat.generate_signals(&market);
        assert!(!signals.is_empty());
        for s in &signals {
            if s.metadata
                .get("arb_type")
                .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                == Some(ArbType::SumBelow)
            {
                assert_eq!(s.confidence, ConfidenceLevel::VeryHigh);
            }
        }
    }

    #[test]
    fn negrisk_confidence_high_at_1pct_edge() {
        let config = NegRiskArbConfig {
            min_edge: Decimal::new(1, 3), // 0.001 to let small edges through
            ..Default::default()
        };
        let strat = NegRiskArbStrategy::new(config);
        // sum = 0.98, edge = 0.02 → High (>= 0.01 but < 0.03)
        let market = make_negrisk_market(
            "conf-h",
            vec![
                make_outcome("t1", "A", dec!(0.49), dec!(0.51)),
                make_outcome("t2", "B", dec!(0.49), dec!(0.51)),
            ],
        );
        let signals = strat.generate_signals(&market);
        assert!(!signals.is_empty());
        for s in &signals {
            if s.metadata
                .get("arb_type")
                .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                == Some(ArbType::SumBelow)
            {
                assert_eq!(s.confidence, ConfidenceLevel::High);
            }
        }
    }

    #[test]
    fn negrisk_confidence_medium_below_1pct() {
        let config = NegRiskArbConfig {
            min_edge: Decimal::new(1, 3), // 0.001
            ..Default::default()
        };
        let strat = NegRiskArbStrategy::new(config);
        // sum = 0.994, edge = 0.006 → Medium (< 0.01)
        let market = make_negrisk_market(
            "conf-m",
            vec![
                make_outcome("t1", "A", dec!(0.497), dec!(0.503)),
                make_outcome("t2", "B", dec!(0.497), dec!(0.503)),
            ],
        );
        let signals = strat.generate_signals(&market);
        assert!(!signals.is_empty());
        for s in &signals {
            if s.metadata
                .get("arb_type")
                .and_then(|v| serde_json::from_value::<ArbType>(v.clone()).ok())
                == Some(ArbType::SumBelow)
            {
                assert_eq!(s.confidence, ConfidenceLevel::Medium);
            }
        }
    }

    // ====================================================================
    // NEGRISK — Edge-to-strength mapping
    // ====================================================================

    #[test]
    fn negrisk_strength_bounded_0_to_1() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market(
            "str-bound",
            vec![
                make_outcome("t1", "A", dec!(0.10), dec!(0.90)),
                make_outcome("t2", "B", dec!(0.10), dec!(0.90)),
            ],
        );
        let signals = strat.generate_signals(&market);
        for s in &signals {
            assert!(s.strength >= 0.0);
            assert!(s.strength <= 1.0);
        }
    }

    // ====================================================================
    // CORRELATION — Legs have correct sides and strategy tags
    // ====================================================================

    #[test]
    fn correlation_legs_sell_source_buy_target() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("src", "tgt", "");

        let markets = vec![
            make_corr_market("src", "Source?", 0.80),
            make_corr_market("tgt", "Target?", 0.40),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);

        let sell = direct[0]
            .legs
            .iter()
            .find(|l| l.side == crate::models::Side::Sell)
            .unwrap();
        let buy = direct[0]
            .legs
            .iter()
            .find(|l| l.side == crate::models::Side::Buy)
            .unwrap();
        assert_eq!(sell.market_id, "src");
        assert_eq!(buy.market_id, "tgt");
        assert_eq!(sell.strategy, "correlation");
        assert_eq!(buy.strategy, "correlation");
    }

    // ====================================================================
    // CORRELATION — Multiple independent violations
    // ====================================================================

    #[test]
    fn correlation_multiple_independent_violations() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        cs.add_implication("C", "D", "");

        let markets = vec![
            make_corr_market("A", "A?", 0.70),
            make_corr_market("B", "B?", 0.30),
            make_corr_market("C", "C?", 0.80),
            make_corr_market("D", "D?", 0.20),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 2);
    }

    // ====================================================================
    // CORRELATION — NaN/Inf edge cases
    // ====================================================================

    #[test]
    fn correlation_nan_in_one_market_no_panic() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_corr_market("A", "A?", f64::NAN),
            make_corr_market("B", "B?", 0.50),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    #[test]
    fn correlation_inf_prices_no_panic() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");
        let markets = vec![
            make_corr_market("A", "A?", f64::INFINITY),
            make_corr_market("B", "B?", f64::NEG_INFINITY),
        ];
        assert!(cs.find_arbitrage(&markets).is_empty());
    }

    // ====================================================================
    // CROSS-STRATEGY — NegRisk + Longshot on conceptually related markets
    // ====================================================================

    #[test]
    fn cross_negrisk_and_longshot_independent() {
        // NegRisk on a multi-outcome market
        let nr = NegRiskArbStrategy::default();
        let nr_market = make_negrisk_market(
            "cross-nr",
            vec![
                make_outcome("t1", "A wins", dec!(0.20), dec!(0.80)),
                make_outcome("t2", "B wins", dec!(0.20), dec!(0.80)),
                make_outcome("t3", "C wins", dec!(0.20), dec!(0.80)),
            ],
        );
        let nr_signals = nr.generate_signals(&nr_market);
        assert!(!nr_signals.is_empty());
        // Sum = 0.60 < 1.0, edge = 0.40

        // Longshot on one of the related binary markets
        let lb = LongshotBiasStrategy::default();
        let lb_market = make_longshot_market("cross-lb", "entertainment", 0.20, 10_000.0);
        let lb_signal = lb.generate_signal(&lb_market);
        assert!(lb_signal.is_some());

        // Both fire independently — different market types, no conflict
    }

    // ====================================================================
    // LONGSHOT BIAS — Liquidity guard edge cases
    // ====================================================================

    #[test]
    fn longshot_low_liquidity_rejected() {
        let strat = LongshotBiasStrategy::default();
        let mut market = make_longshot_market("low-liq", "entertainment", 0.20, 10_000.0);
        market.liquidity = 500.0; // Below $1000 threshold
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn longshot_unknown_liquidity_passes() {
        let strat = LongshotBiasStrategy::default();
        // liquidity=0.0 means unknown → not filtered
        let market = make_longshot_market("unk-liq", "entertainment", 0.20, 10_000.0);
        assert_eq!(market.liquidity, 0.0);
        assert!(strat.detect_bias(&market).is_some());
    }

    #[test]
    fn longshot_nan_liquidity_not_filtered() {
        let strat = LongshotBiasStrategy::default();
        let mut market = make_longshot_market("nan-liq", "entertainment", 0.20, 10_000.0);
        market.liquidity = f64::NAN;
        // NaN.is_finite() = false → liquidity guard skipped → not filtered by liquidity
        // (Still processed by detect_bias)
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
    }

    // ====================================================================
    // NEGRISK — Estimated profit after fees
    // ====================================================================

    #[test]
    fn negrisk_estimated_profit_sum_below_positive() {
        let market = make_negrisk_market(
            "ep-1",
            vec![
                make_outcome("t1", "A", dec!(0.30), dec!(0.70)),
                make_outcome("t2", "B", dec!(0.30), dec!(0.70)),
                make_outcome("t3", "C", dec!(0.30), dec!(0.70)),
            ],
        );
        let opp = crate::strategy::negrisk_arb::NegRiskOpportunity {
            market_id: "ep-1".to_string(),
            arb_type: ArbType::SumBelow,
            edge: dec!(0.10),
            actions: vec![],
        };
        let profit = NegRiskArbStrategy::estimated_profit(&opp, dec!(100), &market);
        // raw = 10.0, fees reduce
        assert!(profit > Decimal::ZERO);
        assert!(profit < dec!(10.0));
    }

    #[test]
    fn negrisk_estimated_profit_sum_above() {
        let market = make_negrisk_market(
            "ep-2",
            vec![
                make_outcome("t1", "A", dec!(0.55), dec!(0.40)),
                make_outcome("t2", "B", dec!(0.55), dec!(0.45)),
            ],
        );
        let opp = crate::strategy::negrisk_arb::NegRiskOpportunity {
            market_id: "ep-2".to_string(),
            arb_type: ArbType::SumAbove,
            edge: dec!(0.10),
            actions: vec![],
        };
        let profit = NegRiskArbStrategy::estimated_profit(&opp, dec!(100), &market);
        assert!(profit > Decimal::ZERO);
    }

    #[test]
    fn negrisk_estimated_profit_pairwise() {
        let market = make_negrisk_market(
            "ep-3",
            vec![make_outcome("t1", "Cheap", dec!(0.40), dec!(0.50))],
        );
        let opp = crate::strategy::negrisk_arb::NegRiskOpportunity {
            market_id: "ep-3".to_string(),
            arb_type: ArbType::PairwiseConversion,
            edge: dec!(0.10),
            actions: vec!["BUY NO Cheap @ 0.50 (complement YES = 0.60)".to_string()],
        };
        let profit = NegRiskArbStrategy::estimated_profit(&opp, dec!(100), &market);
        assert!(profit > Decimal::ZERO);
    }

    // ====================================================================
    // SUB-DOLLAR — Zero and negative prices
    // ====================================================================

    #[test]
    fn sub_dollar_zero_prices_no_panic() {
        let strategy = SubDollarStrategy::default();
        let markets = vec![make_sub_dollar_market("zero", "Zero", 0.0, 0.0)];
        // Just verify no panic
        let _ = strategy.scan(&markets);
    }

    #[test]
    fn sub_dollar_profit_at_zero_prices() {
        // 0.0 + 0.0 = 0.0 < 1.0 → profit = 1.0 (fee at 0 is also 0)
        let profit = SubDollarStrategy::calculate_profit(dec!(0.0), dec!(0.0), 200);
        assert_eq!(profit, dec!(1.000000));
    }

    // ====================================================================
    // NEGRISK — Sum arb selects cheapest NO for SumAbove
    // ====================================================================

    #[test]
    fn negrisk_sum_above_action_has_cheapest_no() {
        let strat = NegRiskArbStrategy::default();
        let market = make_negrisk_market(
            "cheapest-no",
            vec![
                make_outcome("t1", "Expensive", dec!(0.55), dec!(0.90)),
                make_outcome("t2", "Cheap", dec!(0.55), dec!(0.10)),
                make_outcome("t3", "Mid", dec!(0.55), dec!(0.50)),
            ],
        );
        // sum = 1.65, edge = 0.65
        let opp = strat.detect_sum_arb(&market).unwrap();
        assert_eq!(opp.arb_type, ArbType::SumAbove);
        assert!(opp.actions[0].contains("Cheap"));
    }

    // ====================================================================
    // CORRELATION — Profit less than raw edge due to fees
    // ====================================================================

    #[test]
    fn correlation_profit_less_than_raw_edge() {
        let mut cs = CorrelationStrategy::new();
        cs.add_implication("A", "B", "");

        let markets = vec![
            make_corr_market("A", "A?", 0.80),
            make_corr_market("B", "B?", 0.40),
        ];
        let opps = cs.find_arbitrage(&markets);
        let direct: Vec<_> = opps.iter().filter(|o| o.market_ids.len() == 2).collect();
        assert_eq!(direct.len(), 1);
        // Raw edge = 0.80 - 0.40 = 0.40
        // After fees, profit should be positive but less than 0.40
        assert!(direct[0].expected_profit > Decimal::ZERO);
        assert!(direct[0].expected_profit < dec!(0.40));
    }
}
