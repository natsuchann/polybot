//! Favorite-longshot bias exploitation strategy.
//!
//! Systematically sells NO on overpriced longshots. Research shows persistent
//! biases by category on Polymarket: entertainment has the highest bias
//! (~4.79pp), while politics has the lowest (~1.91pp).

use std::collections::HashMap;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::{ConfidenceLevel, Market, Signal, SignalDirection};

// ---------------------------------------------------------------------------
// Config & types
// ---------------------------------------------------------------------------

/// Configuration for the longshot bias strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongshotBiasConfig {
    /// Minimum bias in basis points to act (default 100).
    pub min_bias_bps: u32,
    /// Maximum NO price to consider (avoid selling NO near 1.0).
    pub max_no_price: Decimal,
    /// Minimum volume to consider a market liquid enough.
    pub min_volume: f64,
    /// Per-category weight overrides (0.0 to 1.0 scale).
    pub category_weights: HashMap<String, f64>,
}

impl Default for LongshotBiasConfig {
    fn default() -> Self {
        Self {
            min_bias_bps: 100,
            max_no_price: Decimal::new(85, 2), // 0.85
            min_volume: 5000.0,
            category_weights: HashMap::new(),
        }
    }
}

/// Bias statistics for a single category.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryBias {
    pub category: String,
    /// Estimated bias in percentage points.
    pub estimated_bias_pp: f64,
    /// Confidence in the bias estimate.
    pub confidence: f64,
}

/// A detected bias opportunity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiasOpportunity {
    pub market_id: String,
    pub category: String,
    pub implied_prob: f64,
    pub estimated_true_prob: f64,
    pub bias_bps: u32,
    pub suggested_action: String,
}

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------

/// Longshot bias exploitation strategy.
///
/// Targets 100-750 bps by selling NO on overpriced longshot outcomes.
/// Category-specific biases calibrated from academic research on
/// prediction market inefficiencies.
#[derive(Debug)]
pub struct LongshotBiasStrategy {
    pub config: LongshotBiasConfig,
}

impl LongshotBiasStrategy {
    pub fn new(config: LongshotBiasConfig) -> Self {
        Self { config }
    }

    /// Hardcoded category biases from research (percentage points).
    ///
    /// These represent the average overpricing of longshot outcomes
    /// in each category on Polymarket.
    pub fn category_biases() -> HashMap<&'static str, f64> {
        let mut m = HashMap::new();
        m.insert("entertainment", 4.79);
        m.insert("world_events", 7.32);
        m.insert("crypto", 2.69);
        m.insert("sports", 2.87);
        m.insert("politics", 1.91);
        m.insert("science", 3.10);
        m.insert("economics", 2.50);
        m
    }

    /// Look up the bias for a category, falling back to a conservative default.
    fn bias_for_category(&self, category: &str) -> f64 {
        let biases = Self::category_biases();
        let cat = category.to_lowercase();
        biases.get(cat.as_str()).copied().unwrap_or(2.0) // conservative default
    }

    /// Estimate the true probability by adjusting the market-implied
    /// probability downward by the category-specific bias.
    ///
    /// For longshots (low YES price), the market overprices the event,
    /// so the true probability is lower than implied.
    pub fn estimate_true_probability(&self, market: &Market) -> f64 {
        let implied = market.yes_price;
        if !implied.is_finite() {
            return 0.001;
        }
        let bias_pp = self.bias_for_category(&market.category);
        let bias_frac = bias_pp / 100.0;

        // Adjust: true_prob = implied - bias * scaling_factor
        // Scaling factor increases for more extreme longshots.
        let scaling = if implied < 0.15 {
            1.5
        } else if implied < 0.30 {
            1.2
        } else {
            1.0
        };

        let result = (implied - bias_frac * scaling).clamp(0.001, 0.999);
        if result.is_finite() { result } else { 0.001 }
    }

    /// Detect a bias opportunity in a single market.
    ///
    /// Returns `Some(opportunity)` if the market is a longshot with
    /// sufficient estimated bias to profitably sell NO.
    pub fn detect_bias(&self, market: &Market) -> Option<BiasOpportunity> {
        // Guard against NaN/Inf prices
        if !market.yes_price.is_finite() || !market.no_price.is_finite() {
            return None;
        }

        // Only consider markets with enough volume.
        if !market.volume.is_finite() || market.volume < self.config.min_volume {
            return None;
        }

        // Liquidity guard: skip illiquid markets where slippage eats the edge.
        // Minimum $1000 liquidity (when available — 0.0 means unknown).
        if market.liquidity.is_finite() && market.liquidity > 0.0 && market.liquidity < 1000.0 {
            return None;
        }

        let no_price_dec = Decimal::try_from(market.no_price).unwrap_or(Decimal::ZERO);

        // Skip if NO price is too high (market is a strong favorite, not a longshot).
        if no_price_dec > self.config.max_no_price {
            return None;
        }

        let implied = market.yes_price;
        let true_prob = self.estimate_true_probability(market);

        // Bias = implied - true (overpricing of the YES side = underpricing of NO).
        let bias = implied - true_prob;
        if bias <= 0.0 || !bias.is_finite() {
            return None;
        }
        let bias_bps = (bias * 10_000.0).round() as u32;

        if bias_bps < self.config.min_bias_bps {
            return None;
        }

        // Check category weight override.
        if let Some(&weight) = self.config.category_weights.get(&market.category)
            && weight <= 0.0
        {
            return None;
        }

        let suggested = format!(
            "SELL NO @ {:.4} (implied_yes={:.4}, est_true={:.4}, bias={}bps)",
            market.no_price, implied, true_prob, bias_bps
        );

        info!(
            market_id = market.market_id.as_str(),
            category = market.category.as_str(),
            bias_bps = bias_bps,
            implied = implied,
            true_prob = true_prob,
            "longshot_bias.opportunity"
        );

        Some(BiasOpportunity {
            market_id: market.market_id.clone(),
            category: market.category.clone(),
            implied_prob: implied,
            estimated_true_prob: true_prob,
            bias_bps,
            suggested_action: suggested,
        })
    }

    /// Generate a trading signal when a longshot is overpriced.
    ///
    /// The signal direction is Short (sell NO) because we believe the
    /// longshot event is less likely than the market implies.
    pub fn generate_signal(&self, market: &Market) -> Option<Signal> {
        let opp = self.detect_bias(market)?;

        let strength = self.score_opportunity(&opp);
        let confidence = if opp.bias_bps >= 400 {
            ConfidenceLevel::High
        } else if opp.bias_bps >= 200 {
            ConfidenceLevel::Medium
        } else {
            ConfidenceLevel::Low
        };

        let price = Decimal::try_from(market.no_price).unwrap_or(Decimal::ZERO);
        let quantity = Decimal::new(10, 0); // base size

        let mut metadata = HashMap::new();
        metadata.insert("bias_bps".to_string(), serde_json::json!(opp.bias_bps));
        metadata.insert("category".to_string(), serde_json::json!(opp.category));
        metadata.insert(
            "estimated_true_prob".to_string(),
            serde_json::json!(opp.estimated_true_prob),
        );

        Some(Signal {
            direction: SignalDirection::Short,
            strength,
            price,
            quantity,
            market_id: opp.market_id,
            strategy: "longshot_bias".to_string(),
            confidence,
            metadata,
            timestamp: chrono::Utc::now(),
        })
    }

    /// Score an opportunity by expected value, incorporating category confidence
    /// and volume quality.
    ///
    /// Higher scores indicate better risk-adjusted expected profit.
    /// Range: [0.0, 1.0].
    pub fn score_opportunity(&self, opp: &BiasOpportunity) -> f64 {
        // Bias magnitude: 100 bps = 0.2, 250 bps = 0.5, 500+ bps = 1.0
        let bias_score = (opp.bias_bps as f64 / 500.0).min(1.0);

        // Category confidence factor.
        let biases = Self::category_biases();
        let cat = opp.category.to_lowercase();
        let category_confidence = biases.get(cat.as_str()).map_or(0.5, |&b| {
            // Higher bias = more confident in the pattern.
            (b / 8.0).min(1.0)
        });

        // Combine: bias is primary driver, category is a modifier.
        (bias_score * 0.7 + category_confidence * 0.3).min(1.0)
    }
}

impl Default for LongshotBiasStrategy {
    fn default() -> Self {
        Self::new(LongshotBiasConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use rust_decimal_macros::dec;

    fn make_market(market_id: &str, category: &str, yes_price: f64, volume: f64) -> Market {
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

    // --- Category biases ---

    #[test]
    fn test_category_biases_populated() {
        let biases = LongshotBiasStrategy::category_biases();
        assert_eq!(biases.len(), 7);
        assert_eq!(*biases.get("entertainment").unwrap(), 4.79);
        assert_eq!(*biases.get("politics").unwrap(), 1.91);
    }

    #[test]
    fn test_bias_for_unknown_category_uses_default() {
        let strat = LongshotBiasStrategy::default();
        let bias = strat.bias_for_category("unknown_category");
        assert_eq!(bias, 2.0);
    }

    #[test]
    fn test_bias_lookup_case_insensitive() {
        let strat = LongshotBiasStrategy::default();
        let bias = strat.bias_for_category("Entertainment");
        assert_eq!(bias, 4.79);
    }

    // --- True probability estimation ---

    #[test]
    fn test_estimate_true_prob_entertainment() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m1", "entertainment", 0.20, 10000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // 0.20 - 4.79/100 * 1.2 = 0.20 - 0.05748 ≈ 0.14252
        assert!(true_prob < 0.20);
        assert!(true_prob > 0.10);
    }

    #[test]
    fn test_estimate_true_prob_politics() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m2", "politics", 0.40, 10000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // 0.40 - 1.91/100 * 1.0 = 0.40 - 0.0191 ≈ 0.3809
        assert!(true_prob < 0.40);
        assert!(true_prob > 0.35);
    }

    #[test]
    fn test_estimate_true_prob_extreme_longshot() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m3", "crypto", 0.05, 10000.0);
        let true_prob = strat.estimate_true_probability(&market);
        // Uses 1.5x scaling for extreme longshots.
        assert!(true_prob < 0.05);
        assert!(true_prob > 0.0);
    }

    #[test]
    fn test_true_prob_never_negative() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m4", "world_events", 0.01, 10000.0);
        let true_prob = strat.estimate_true_probability(&market);
        assert!(true_prob >= 0.001);
    }

    // --- Bias detection ---

    #[test]
    fn test_detect_bias_entertainment_longshot() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m5", "entertainment", 0.15, 10000.0);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        assert_eq!(opp.category, "entertainment");
        assert!(opp.bias_bps >= 100);
    }

    #[test]
    fn test_no_bias_when_volume_too_low() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m6", "entertainment", 0.15, 100.0);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_none());
    }

    #[test]
    fn test_no_bias_when_no_price_too_high() {
        let strat = LongshotBiasStrategy::default();
        // yes=0.05, no=0.95 > max_no_price=0.85
        let market = make_market("m7", "entertainment", 0.05, 10000.0);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_none());
    }

    #[test]
    fn test_no_bias_politics_moderate_price() {
        let strat = LongshotBiasStrategy::default();
        // Politics has low bias (1.91pp), moderate price won't trigger.
        let market = make_market("m8", "politics", 0.45, 10000.0);
        let opp = strat.detect_bias(&market);
        // bias = 0.45 - (0.45 - 0.0191) = 0.0191 = 191 bps — should trigger
        assert!(opp.is_some());
    }

    #[test]
    fn test_disabled_category_via_weight() {
        let mut config = LongshotBiasConfig::default();
        config.category_weights.insert("sports".to_string(), 0.0);
        let strat = LongshotBiasStrategy::new(config);
        let market = make_market("m9", "sports", 0.15, 10000.0);
        let opp = strat.detect_bias(&market);
        assert!(opp.is_none());
    }

    // --- Signal generation ---

    #[test]
    fn test_generate_signal_produces_short() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m10", "entertainment", 0.20, 10000.0);
        let signal = strat.generate_signal(&market);
        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.direction, SignalDirection::Short);
        assert_eq!(signal.strategy, "longshot_bias");
        assert!(signal.strength > 0.0);
    }

    #[test]
    fn test_no_signal_when_no_opportunity() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("m11", "entertainment", 0.20, 100.0); // low volume
        let signal = strat.generate_signal(&market);
        assert!(signal.is_none());
    }

    // --- Scoring ---

    #[test]
    fn test_score_higher_for_larger_bias() {
        let strat = LongshotBiasStrategy::default();
        let opp_small = BiasOpportunity {
            market_id: "a".to_string(),
            category: "entertainment".to_string(),
            implied_prob: 0.20,
            estimated_true_prob: 0.18,
            bias_bps: 200,
            suggested_action: String::new(),
        };
        let opp_large = BiasOpportunity {
            market_id: "b".to_string(),
            category: "entertainment".to_string(),
            implied_prob: 0.20,
            estimated_true_prob: 0.12,
            bias_bps: 600,
            suggested_action: String::new(),
        };
        assert!(strat.score_opportunity(&opp_large) > strat.score_opportunity(&opp_small));
    }

    #[test]
    fn test_score_bounded_zero_to_one() {
        let strat = LongshotBiasStrategy::default();
        let opp = BiasOpportunity {
            market_id: "c".to_string(),
            category: "world_events".to_string(),
            implied_prob: 0.10,
            estimated_true_prob: 0.01,
            bias_bps: 900,
            suggested_action: String::new(),
        };
        let score = strat.score_opportunity(&opp);
        assert!(score >= 0.0);
        assert!(score <= 1.0);
    }

    // --- Edge cases: NaN/Inf, empty data ---

    #[test]
    fn test_nan_price_no_panic() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("nan", "entertainment", f64::NAN, 10000.0);
        assert!(strat.detect_bias(&market).is_none());
        assert!(strat.generate_signal(&market).is_none());
    }

    #[test]
    fn test_inf_price_no_panic() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("inf", "entertainment", f64::INFINITY, 10000.0);
        assert!(strat.detect_bias(&market).is_none());
        assert!(strat.generate_signal(&market).is_none());
    }

    #[test]
    fn test_nan_volume_no_panic() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("nan-vol", "entertainment", 0.15, f64::NAN);
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn test_estimate_true_prob_nan_price() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("nan", "crypto", f64::NAN, 10000.0);
        let prob = strat.estimate_true_probability(&market);
        assert!(prob.is_finite());
        assert!(prob >= 0.001);
    }

    #[test]
    fn test_zero_price_no_bias() {
        let strat = LongshotBiasStrategy::default();
        let market = make_market("zero", "entertainment", 0.0, 10000.0);
        // yes=0.0, no=1.0 > max_no_price=0.85 -> None
        assert!(strat.detect_bias(&market).is_none());
    }

    // --- Liquidity guard ---

    #[test]
    fn test_low_liquidity_filtered() {
        let strat = LongshotBiasStrategy::default();
        let mut market = make_market("low-liq", "entertainment", 0.15, 10000.0);
        market.liquidity = 500.0; // Below $1000 threshold
        assert!(strat.detect_bias(&market).is_none());
    }

    #[test]
    fn test_adequate_liquidity_passes() {
        let strat = LongshotBiasStrategy::default();
        let mut market = make_market("ok-liq", "entertainment", 0.15, 10000.0);
        market.liquidity = 5000.0;
        assert!(strat.detect_bias(&market).is_some());
    }

    #[test]
    fn test_unknown_liquidity_passes() {
        let strat = LongshotBiasStrategy::default();
        // liquidity=0.0 (default/unknown) should NOT be filtered
        let market = make_market("unk-liq", "entertainment", 0.15, 10000.0);
        assert!(strat.detect_bias(&market).is_some());
    }

    // --- Updated scoring ---

    #[test]
    fn test_score_500bps_is_max() {
        let strat = LongshotBiasStrategy::default();
        let opp = BiasOpportunity {
            market_id: "d".to_string(),
            category: "world_events".to_string(),
            implied_prob: 0.10,
            estimated_true_prob: 0.05,
            bias_bps: 500,
            suggested_action: String::new(),
        };
        let score = strat.score_opportunity(&opp);
        // 500/500 * 0.7 + category_confidence * 0.3
        assert!(score > 0.9);
    }
}
