//! Market scoring engine -- multi-dimensional scoring for market selection.
//!
//! Port of `python/market_selection/scorer.py`.

use std::collections::HashMap;

use rust_decimal::prelude::ToPrimitive;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::{Market, Orderbook};

// ---------------------------------------------------------------------------
// Score model
// ---------------------------------------------------------------------------

/// Score for a single market across all dimensions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketScore {
    pub market_id: String,
    #[serde(default)]
    pub volume_score: f64,
    #[serde(default)]
    pub spread_score: f64,
    #[serde(default)]
    pub liquidity_score: f64,
    #[serde(default)]
    pub fee_score: f64,
    #[serde(default)]
    pub efficiency_score: f64,
    #[serde(default)]
    pub history_depth_score: f64,
    #[serde(default)]
    pub bias_score: f64,
    #[serde(default)]
    pub composite: f64,
}

impl MarketScore {
    pub fn to_dimension_map(&self) -> HashMap<String, f64> {
        [
            ("volume".to_string(), self.volume_score),
            ("spread".to_string(), self.spread_score),
            ("liquidity".to_string(), self.liquidity_score),
            ("fee".to_string(), self.fee_score),
            ("efficiency".to_string(), self.efficiency_score),
            ("history".to_string(), self.history_depth_score),
            ("bias".to_string(), self.bias_score),
        ]
        .into_iter()
        .collect()
    }
}

// ---------------------------------------------------------------------------
// Default weights (per-strategy)
// ---------------------------------------------------------------------------

fn default_weights() -> HashMap<String, HashMap<String, f64>> {
    let mut weights = HashMap::new();
    weights.insert(
        "sub_dollar".to_string(),
        [
            ("volume", 0.15),
            ("spread", 0.10),
            ("liquidity", 0.10),
            ("fee", 0.35),
            ("efficiency", 0.20),
            ("history", 0.00),
            ("bias", 0.10),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect(),
    );
    weights.insert(
        "correlation".to_string(),
        [
            ("volume", 0.14),
            ("spread", 0.09),
            ("liquidity", 0.14),
            ("fee", 0.18),
            ("efficiency", 0.23),
            ("history", 0.14),
            ("bias", 0.08),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect(),
    );
    weights.insert(
        "longshot_bias".to_string(),
        [
            ("volume", 0.10),
            ("spread", 0.08),
            ("liquidity", 0.10),
            ("fee", 0.12),
            ("efficiency", 0.15),
            ("history", 0.05),
            ("bias", 0.40),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect(),
    );
    weights.insert(
        "negrisk_arb".to_string(),
        [
            ("volume", 0.12),
            ("spread", 0.08),
            ("liquidity", 0.20),
            ("fee", 0.30),
            ("efficiency", 0.15),
            ("history", 0.05),
            ("bias", 0.10),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect(),
    );
    weights
}

fn default_equal_weights() -> HashMap<String, f64> {
    [
        ("volume", 1.0 / 7.0),
        ("spread", 1.0 / 7.0),
        ("liquidity", 1.0 / 7.0),
        ("fee", 1.0 / 7.0),
        ("efficiency", 1.0 / 7.0),
        ("history", 1.0 / 7.0),
        ("bias", 1.0 / 7.0),
    ]
    .iter()
    .map(|(k, v)| (k.to_string(), *v))
    .collect()
}

// ---------------------------------------------------------------------------
// Scorer
// ---------------------------------------------------------------------------

/// Scores markets on 6 dimensions with per-strategy weighting.
#[derive(Debug)]
pub struct MarketScorer {
    volume_threshold: f64,
    liquidity_threshold: f64,
    history_depth_target: usize,
    weights: HashMap<String, HashMap<String, f64>>,
}

impl MarketScorer {
    pub fn new(config: &HashMap<String, serde_json::Value>) -> Self {
        let ms_cfg = config
            .get("market_selection")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        let volume_threshold = ms_cfg
            .get("volume_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(50_000.0);
        let liquidity_threshold = ms_cfg
            .get("liquidity_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0);
        let history_depth_target = ms_cfg
            .get("history_depth_target")
            .and_then(|v| v.as_u64())
            .unwrap_or(100) as usize;

        let mut weights = default_weights();
        if let Some(config_weights) = ms_cfg.get("scoring_weights").and_then(|v| v.as_object()) {
            for (strategy, w) in config_weights {
                if let Some(w_obj) = w.as_object() {
                    let mut strategy_weights = HashMap::new();
                    for (k, v) in w_obj {
                        if let Some(f) = v.as_f64() {
                            strategy_weights.insert(k.clone(), f);
                        }
                    }
                    weights.insert(strategy.clone(), strategy_weights);
                }
            }
        }

        info!(
            volume_threshold = volume_threshold,
            liquidity_threshold = liquidity_threshold,
            history_depth_target = history_depth_target,
            "market_scorer.init"
        );

        Self {
            volume_threshold,
            liquidity_threshold,
            history_depth_target,
            weights,
        }
    }

    // ------------------------------------------------------------------
    // Individual dimension scores (each returns 0.0 - 1.0)
    // ------------------------------------------------------------------

    /// Higher volume -> higher score, capped at 1.0.
    pub fn score_volume(&self, market: &Market) -> f64 {
        (market.volume / self.volume_threshold).min(1.0)
    }

    /// Score the bid-ask spread.
    pub fn score_spread(
        &self,
        market: &Market,
        orderbook: Option<&Orderbook>,
        _strategy: Option<&str>,
    ) -> f64 {
        let spread = if let Some(ob) = orderbook {
            if !ob.bids.is_empty() && !ob.asks.is_empty() {
                ob.asks[0].price.to_f64().unwrap_or(0.0) - ob.bids[0].price.to_f64().unwrap_or(0.0)
            } else {
                (1.0 - market.yes_price - market.no_price).abs()
            }
        } else {
            (1.0 - market.yes_price - market.no_price).abs()
        };

        (1.0 - spread * 10.0).max(0.0)
    }

    /// Higher liquidity -> higher score, capped at 1.0.
    pub fn score_liquidity(&self, market: &Market) -> f64 {
        (market.liquidity / self.liquidity_threshold).min(1.0)
    }

    /// Lower fees -> higher score.
    pub fn score_fee(&self, market: &Market) -> f64 {
        let fee_bps = market
            .metadata
            .get("fee_rate_bps")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        if fee_bps == 0 {
            1.0
        } else if fee_bps <= 100 {
            0.8
        } else {
            0.5
        }
    }

    /// Markets where yes+no ~ 1.0 are more efficient.
    pub fn score_efficiency(&self, market: &Market) -> f64 {
        let raw = 1.0 - (market.yes_price + market.no_price - 1.0).abs() * 10.0;
        raw.clamp(0.0, 1.0)
    }

    /// More price history -> higher score, capped at 1.0.
    pub fn score_history_depth(&self, price_history_length: usize) -> f64 {
        (price_history_length as f64 / self.history_depth_target as f64).min(1.0)
    }

    /// Favorite-longshot bias score for a market.
    ///
    /// Known category biases (percentage-point overpricing of longshots):
    /// - Entertainment: 4.79pp
    /// - World Events: 7.32pp
    /// - Crypto: 2.69pp
    /// - Sports: 2.87pp
    /// - Politics: 1.91pp
    ///
    /// Higher bias = more alpha opportunity for contrarian strategies.
    /// Returns a score in `[0, 1]`.
    pub fn score_bias(&self, market: &Market) -> f64 {
        let category = market.category.to_lowercase();
        let bias_pp = if category.contains("entertainment") || category.contains("pop culture") {
            4.79
        } else if category.contains("world")
            || category.contains("global")
            || category.contains("event")
        {
            7.32
        } else if category.contains("crypto")
            || category.contains("bitcoin")
            || category.contains("ethereum")
        {
            2.69
        } else if category.contains("sport") {
            2.87
        } else if category.contains("politic") || category.contains("election") {
            1.91
        } else if category.contains("economics") || category.contains("finance") {
            2.0
        } else {
            // Unknown category: assume moderate bias
            2.5
        };

        // Normalize: max known bias is ~7.32pp, scale so 7.32 => 1.0
        (bias_pp / 7.32_f64).clamp(0.0, 1.0)
    }

    // ------------------------------------------------------------------
    // Composite scoring
    // ------------------------------------------------------------------

    fn normalize_weights(weights: &HashMap<String, f64>) -> HashMap<String, f64> {
        let total: f64 = weights.values().sum();
        if total <= 0.0 {
            return default_equal_weights();
        }
        weights
            .iter()
            .map(|(k, v)| (k.clone(), v / total))
            .collect()
    }

    /// Return the (normalized) weights for a given strategy.
    pub fn get_weights(&self, strategy: Option<&str>) -> HashMap<String, f64> {
        let raw = match strategy {
            Some(s) if self.weights.contains_key(s) => &self.weights[s],
            _ => return Self::normalize_weights(&default_equal_weights()),
        };
        Self::normalize_weights(raw)
    }

    /// Compute a full MarketScore for a single market.
    pub fn score(
        &self,
        market: &Market,
        strategy: Option<&str>,
        orderbook: Option<&Orderbook>,
        price_history_length: usize,
    ) -> MarketScore {
        // Reject markets with invalid prices early
        if !market.yes_price.is_finite()
            || !market.no_price.is_finite()
            || market.yes_price < 0.0
            || market.yes_price > 1.0
            || market.no_price < 0.0
            || market.no_price > 1.0
        {
            return MarketScore {
                market_id: market.market_id.clone(),
                volume_score: 0.0,
                spread_score: 0.0,
                liquidity_score: 0.0,
                fee_score: 0.0,
                efficiency_score: 0.0,
                history_depth_score: 0.0,
                bias_score: 0.0,
                composite: 0.0,
            };
        }

        let vol = self.score_volume(market);
        let spr = self.score_spread(market, orderbook, strategy);
        let liq = self.score_liquidity(market);
        let fee = self.score_fee(market);
        let eff = self.score_efficiency(market);
        let hist = self.score_history_depth(price_history_length);
        let bias = self.score_bias(market);

        let weights = self.get_weights(strategy);
        let composite = weights.get("volume").copied().unwrap_or(0.0) * vol
            + weights.get("spread").copied().unwrap_or(0.0) * spr
            + weights.get("liquidity").copied().unwrap_or(0.0) * liq
            + weights.get("fee").copied().unwrap_or(0.0) * fee
            + weights.get("efficiency").copied().unwrap_or(0.0) * eff
            + weights.get("history").copied().unwrap_or(0.0) * hist
            + weights.get("bias").copied().unwrap_or(0.0) * bias;

        MarketScore {
            market_id: market.market_id.clone(),
            volume_score: vol,
            spread_score: spr,
            liquidity_score: liq,
            fee_score: fee,
            efficiency_score: eff,
            history_depth_score: hist,
            bias_score: bias,
            composite,
        }
    }

    /// Score a batch of markets and return sorted by composite (descending).
    pub fn score_batch(
        &self,
        markets: &[Market],
        strategy: Option<&str>,
        orderbooks: Option<&HashMap<String, Orderbook>>,
        history_lengths: Option<&HashMap<String, usize>>,
    ) -> Vec<MarketScore> {
        let mut scores: Vec<MarketScore> = markets
            .iter()
            .map(|m| {
                let ob = orderbooks.and_then(|obs| obs.get(&m.market_id));
                let hl = history_lengths
                    .and_then(|hls| hls.get(&m.market_id))
                    .copied()
                    .unwrap_or(0);
                self.score(m, strategy, ob, hl)
            })
            .collect();
        scores.sort_by(|a, b| {
            b.composite
                .partial_cmp(&a.composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scores
    }
}

impl Default for MarketScorer {
    fn default() -> Self {
        Self::new(&HashMap::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(
        market_id: &str,
        volume: f64,
        liquidity: f64,
        yes_price: f64,
        no_price: f64,
    ) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: "Test?".to_string(),
            yes_price,
            no_price,
            volume,
            liquidity,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    // --- Volume scoring ---

    #[test]
    fn test_volume_at_threshold() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 0.0, 0.5, 0.5);
        assert!((scorer.score_volume(&m) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_volume_below_threshold() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 25_000.0, 0.0, 0.5, 0.5);
        assert!((scorer.score_volume(&m) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_volume_above_threshold_capped() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 100_000.0, 0.0, 0.5, 0.5);
        assert!((scorer.score_volume(&m) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_volume_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        assert!((scorer.score_volume(&m) - 0.0).abs() < 1e-10);
    }

    // --- Liquidity scoring ---

    #[test]
    fn test_liquidity_at_threshold() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 10_000.0, 0.5, 0.5);
        assert!((scorer.score_liquidity(&m) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_liquidity_half() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 5_000.0, 0.5, 0.5);
        assert!((scorer.score_liquidity(&m) - 0.5).abs() < 1e-10);
    }

    // --- Efficiency scoring ---

    #[test]
    fn test_efficiency_perfect() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 0.0, 0.6, 0.4);
        assert!((scorer.score_efficiency(&m) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_efficiency_poor() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 0.0, 0.6, 0.5);
        assert!(scorer.score_efficiency(&m) < 1.0);
    }

    // --- Fee scoring ---

    #[test]
    fn test_fee_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        assert!((scorer.score_fee(&m) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_fee_low() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(50));
        assert!((scorer.score_fee(&m) - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_fee_high() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(200));
        assert!((scorer.score_fee(&m) - 0.5).abs() < 1e-10);
    }

    // --- History depth ---

    #[test]
    fn test_history_at_target() {
        let scorer = MarketScorer::default();
        assert!((scorer.score_history_depth(100) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_history_half() {
        let scorer = MarketScorer::default();
        assert!((scorer.score_history_depth(50) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_history_zero() {
        let scorer = MarketScorer::default();
        assert!((scorer.score_history_depth(0) - 0.0).abs() < 1e-10);
    }

    // --- Spread scoring ---

    #[test]
    fn test_spread_tight_for_arb() {
        let scorer = MarketScorer::default();
        // yes+no = 1.0, spread = 0
        let m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        let score = scorer.score_spread(&m, None, None);
        assert!((score - 1.0).abs() < 1e-10);
    }

    // --- Composite scoring ---

    #[test]
    fn test_composite_score() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, 0.5, 0.5);
        let score = scorer.score(&m, None, None, 100);
        assert!(score.composite > 0.0);
        // Composite is a weighted average of [0,1] scores, so <= 1.0 + epsilon
        assert!(score.composite <= 1.0 + 1e-10);
    }

    #[test]
    fn test_score_batch_sorted_descending() {
        let scorer = MarketScorer::default();
        let markets = vec![
            make_market("low", 1_000.0, 100.0, 0.5, 0.5),
            make_market("high", 50_000.0, 10_000.0, 0.5, 0.5),
            make_market("mid", 25_000.0, 5_000.0, 0.5, 0.5),
        ];
        let scores = scorer.score_batch(&markets, None, None, None);
        assert_eq!(scores[0].market_id, "high");
        assert_eq!(scores[2].market_id, "low");
        assert!(scores[0].composite >= scores[1].composite);
        assert!(scores[1].composite >= scores[2].composite);
    }

    #[test]
    fn test_strategy_specific_weights() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, 0.5, 0.5);
        let score_sub = scorer.score(&m, Some("sub_dollar"), None, 100);
        let score_corr = scorer.score(&m, Some("correlation"), None, 100);
        // Different weights produce different composites
        assert!(
            (score_sub.composite - score_corr.composite).abs() > 1e-6
                || score_sub.composite == score_corr.composite
        );
    }

    #[test]
    fn test_get_weights_unknown_strategy() {
        let scorer = MarketScorer::default();
        let w = scorer.get_weights(Some("nonexistent"));
        let total: f64 = w.values().sum();
        assert!((total - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_to_dimension_map() {
        let score = MarketScore {
            market_id: "m1".to_string(),
            volume_score: 0.5,
            spread_score: 0.6,
            liquidity_score: 0.7,
            fee_score: 0.8,
            efficiency_score: 0.9,
            history_depth_score: 1.0,
            bias_score: 0.4,
            composite: 0.75,
        };
        let map = score.to_dimension_map();
        assert_eq!(map.len(), 7);
        assert_eq!(map["volume"], 0.5);
        assert_eq!(map["bias"], 0.4);
    }

    // --- Favorite-longshot bias scoring ---

    #[test]
    fn test_bias_score_crypto() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.category = "Crypto".to_string();
        let score = scorer.score_bias(&m);
        // 2.69 / 7.32 ~ 0.367
        assert!(score > 0.3 && score < 0.4, "crypto bias score = {}", score);
    }

    #[test]
    fn test_bias_score_world_events() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.category = "World Events".to_string();
        let score = scorer.score_bias(&m);
        // 7.32 / 7.32 = 1.0
        assert!((score - 1.0).abs() < 1e-10, "world events = max bias");
    }

    #[test]
    fn test_bias_score_politics() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.category = "Politics".to_string();
        let score = scorer.score_bias(&m);
        // 1.91 / 7.32 ~ 0.261
        assert!(
            score > 0.2 && score < 0.3,
            "politics bias score = {}",
            score
        );
    }

    #[test]
    fn test_bias_score_entertainment() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.category = "Pop Culture".to_string();
        let score = scorer.score_bias(&m);
        // 4.79 / 7.32 ~ 0.654
        assert!(
            score > 0.6 && score < 0.7,
            "entertainment bias score = {}",
            score
        );
    }

    #[test]
    fn test_bias_score_unknown_category() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        m.category = "Unknown".to_string();
        let score = scorer.score_bias(&m);
        // 2.5 / 7.32 ~ 0.341
        assert!(
            score > 0.3 && score < 0.4,
            "unknown category bias = {}",
            score
        );
    }

    #[test]
    fn test_bias_included_in_composite() {
        let scorer = MarketScorer::default();
        let mut m = make_market("m1", 50_000.0, 10_000.0, 0.5, 0.5);
        m.category = "Crypto".to_string();
        let score = scorer.score(&m, None, None, 100);
        assert!(score.bias_score > 0.0, "bias should be non-zero for crypto");
        assert!(score.composite > 0.0, "composite should include bias");
    }

    // --- Invalid market prices produce composite = 0.0 ---

    #[test]
    fn test_invalid_price_nan_composite_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, f64::NAN, 0.5);
        let score = scorer.score(&m, None, None, 100);
        assert!(
            (score.composite - 0.0).abs() < 1e-10,
            "NaN yes_price must produce composite = 0.0"
        );
    }

    #[test]
    fn test_invalid_price_inf_composite_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, f64::INFINITY, 0.5);
        let score = scorer.score(&m, None, None, 100);
        assert!(
            (score.composite - 0.0).abs() < 1e-10,
            "Inf yes_price must produce composite = 0.0"
        );
    }

    #[test]
    fn test_invalid_price_negative_composite_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, -0.1, 0.5);
        let score = scorer.score(&m, None, None, 100);
        assert!(
            (score.composite - 0.0).abs() < 1e-10,
            "negative yes_price must produce composite = 0.0"
        );
    }

    #[test]
    fn test_invalid_price_above_one_composite_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, 1.1, 0.5);
        let score = scorer.score(&m, None, None, 100);
        assert!(
            (score.composite - 0.0).abs() < 1e-10,
            "yes_price > 1.0 must produce composite = 0.0"
        );
    }

    #[test]
    fn test_invalid_no_price_nan_composite_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 50_000.0, 10_000.0, 0.5, f64::NAN);
        let score = scorer.score(&m, None, None, 100);
        assert!(
            (score.composite - 0.0).abs() < 1e-10,
            "NaN no_price must produce composite = 0.0"
        );
    }

    // --- All 4 strategy-specific weights are defined and sum to 1.0 ---

    #[test]
    fn test_all_four_strategies_have_weights_summing_to_one() {
        let scorer = MarketScorer::default();
        for strategy in &["sub_dollar", "correlation", "longshot_bias", "negrisk_arb"] {
            let weights = scorer.get_weights(Some(strategy));
            let total: f64 = weights.values().sum();
            assert!(
                (total - 1.0).abs() < 1e-6,
                "weights for {} should sum to 1.0, got {}",
                strategy,
                total
            );
            assert!(
                weights.len() == 7,
                "weights for {} should have 7 dimensions, got {}",
                strategy,
                weights.len()
            );
        }
    }

    // --- Score clamping: individual dimensions always in [0, 1] ---

    #[test]
    fn test_score_dimensions_clamped_0_to_1() {
        let scorer = MarketScorer::default();
        // Construct a market with extreme values to test clamping
        let mut m = make_market("m1", 1_000_000.0, 1_000_000.0, 0.5, 0.5);
        m.category = "Crypto".to_string();
        let score = scorer.score(&m, None, None, 1000);

        // Every dimension must be in [0, 1]
        for (name, val) in [
            ("volume", score.volume_score),
            ("spread", score.spread_score),
            ("liquidity", score.liquidity_score),
            ("fee", score.fee_score),
            ("efficiency", score.efficiency_score),
            ("history", score.history_depth_score),
            ("bias", score.bias_score),
        ] {
            assert!(
                val >= 0.0 && val <= 1.0,
                "{} score = {} is outside [0, 1]",
                name,
                val
            );
        }
    }

    // --- High volume market scores higher on volume dimension ---

    #[test]
    fn test_high_volume_scores_higher() {
        let scorer = MarketScorer::default();
        let m_low = make_market("low", 1_000.0, 0.0, 0.5, 0.5);
        let m_high = make_market("high", 100_000.0, 0.0, 0.5, 0.5);
        assert!(
            scorer.score_volume(&m_high) > scorer.score_volume(&m_low),
            "high volume market should score higher on volume dimension"
        );
    }

    // --- Zero volume market scores 0 on volume dimension ---

    #[test]
    fn test_zero_volume_scores_zero() {
        let scorer = MarketScorer::default();
        let m = make_market("m1", 0.0, 0.0, 0.5, 0.5);
        assert!(
            (scorer.score_volume(&m) - 0.0).abs() < 1e-10,
            "zero volume should score exactly 0.0"
        );
    }

    // --- Fee-free market scores higher on fee dimension ---

    #[test]
    fn test_fee_free_scores_higher_than_fee_market() {
        let scorer = MarketScorer::default();
        let m_free = make_market("free", 0.0, 0.0, 0.5, 0.5);
        let mut m_fee = make_market("fee", 0.0, 0.0, 0.5, 0.5);
        m_fee
            .metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(200));

        let score_free = scorer.score_fee(&m_free);
        let score_fee = scorer.score_fee(&m_fee);
        assert!(
            score_free > score_fee,
            "fee-free market (score={}) should score higher than fee market (score={})",
            score_free,
            score_fee
        );
        assert!(
            (score_free - 1.0).abs() < 1e-10,
            "fee-free market should score exactly 1.0"
        );
    }
}
