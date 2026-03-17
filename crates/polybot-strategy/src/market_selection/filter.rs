//! Strategy-level market filtering -- enforces config constraints per strategy.
//!
//! Port of `python/market_selection/filter.py`.

use std::collections::HashMap;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::market_selection::scorer::MarketScore;
use crate::models::Market;

/// Per-strategy filter constraints loaded from config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterCriteria {
    #[serde(default)]
    pub target_categories: Vec<String>,
    #[serde(default)]
    pub exclude_categories: Vec<String>,
    #[serde(default)]
    pub requires_fee_enabled: bool,
    #[serde(default)]
    pub prefer_fee_free: bool,
    #[serde(default)]
    pub min_volume: f64,
    #[serde(default)]
    pub min_liquidity: f64,
    #[serde(default)]
    pub min_composite_score: f64,
    /// Maximum days until market resolution. Markets resolving later are excluded.
    #[serde(default)]
    pub max_days_to_resolution: Option<f64>,
}

/// Enforces strategy-level config filters at runtime.
#[derive(Debug)]
pub struct MarketFilter {
    criteria: HashMap<String, FilterCriteria>,
}

impl MarketFilter {
    pub fn new(config: &HashMap<String, serde_json::Value>) -> Self {
        let mut criteria = HashMap::new();

        let defaults = config
            .get("market_selection")
            .and_then(|v| v.get("defaults"))
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        let default_min_volume = defaults
            .get("min_volume")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let default_min_liquidity = defaults
            .get("min_liquidity")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        if let Some(strategies) = config.get("strategies").and_then(|v| v.as_object()) {
            for (name, strat_cfg) in strategies {
                let strat_obj = match strat_cfg.as_object() {
                    Some(o) => o,
                    None => continue,
                };

                let target_categories = strat_obj
                    .get("target_categories")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();

                let exclude_categories = strat_obj
                    .get("exclude_categories")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();

                criteria.insert(
                    name.clone(),
                    FilterCriteria {
                        target_categories,
                        exclude_categories,
                        requires_fee_enabled: strat_obj
                            .get("requires_fee_enabled")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false),
                        prefer_fee_free: strat_obj
                            .get("prefer_fee_free")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false),
                        min_volume: strat_obj
                            .get("min_volume")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(default_min_volume),
                        min_liquidity: strat_obj
                            .get("min_liquidity")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(default_min_liquidity),
                        min_composite_score: strat_obj
                            .get("min_composite_score")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0),
                        max_days_to_resolution: strat_obj
                            .get("max_days_to_resolution")
                            .and_then(|v| v.as_f64())
                            .or_else(|| {
                                // Fall back to global market_selection default
                                config
                                    .get("market_selection")
                                    .and_then(|v| v.get("max_days_to_resolution"))
                                    .and_then(|v| v.as_f64())
                            }),
                    },
                );
            }
        }

        Self { criteria }
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Return `true` if the market satisfies all filters for the strategy.
    pub fn passes(&self, market: &Market, strategy: &str, score: Option<&MarketScore>) -> bool {
        let criteria = match self.criteria.get(strategy) {
            Some(c) => c,
            None => return true,
        };

        // Category inclusion
        if !criteria.target_categories.is_empty()
            && !criteria.target_categories.contains(&market.category)
        {
            debug!(
                market_id = market.market_id.as_str(),
                strategy = strategy,
                reason = "category_not_targeted",
                "market_filtered"
            );
            return false;
        }

        // Category exclusion
        if criteria.exclude_categories.contains(&market.category) {
            debug!(
                market_id = market.market_id.as_str(),
                strategy = strategy,
                reason = "category_excluded",
                "market_filtered"
            );
            return false;
        }

        // Fee filter
        if criteria.requires_fee_enabled {
            let fee_bps = market
                .metadata
                .get("fee_rate_bps")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            if fee_bps == 0 {
                debug!(
                    market_id = market.market_id.as_str(),
                    strategy = strategy,
                    reason = "fee_not_enabled",
                    "market_filtered"
                );
                return false;
            }
        }

        // Volume minimum
        if market.volume < criteria.min_volume {
            debug!(
                market_id = market.market_id.as_str(),
                strategy = strategy,
                reason = "volume_below_min",
                "market_filtered"
            );
            return false;
        }

        // Liquidity minimum
        if market.liquidity < criteria.min_liquidity {
            debug!(
                market_id = market.market_id.as_str(),
                strategy = strategy,
                reason = "liquidity_below_min",
                "market_filtered"
            );
            return false;
        }

        // Composite score threshold
        if let Some(s) = score
            && s.composite < criteria.min_composite_score
        {
            debug!(
                market_id = market.market_id.as_str(),
                strategy = strategy,
                reason = "composite_below_min",
                "market_filtered"
            );
            return false;
        }

        // Max days to resolution
        if let Some(max_days) = criteria.max_days_to_resolution {
            match market.expiry {
                Some(exp) => {
                    let days_until = (exp - Utc::now()).num_seconds() as f64 / 86400.0;
                    if days_until > max_days || days_until <= 0.0 {
                        debug!(
                            market_id = market.market_id.as_str(),
                            strategy = strategy,
                            days_until = days_until,
                            max_days = max_days,
                            reason = "resolution_too_far",
                            "market_filtered"
                        );
                        return false;
                    }
                }
                None => {
                    debug!(
                        market_id = market.market_id.as_str(),
                        strategy = strategy,
                        reason = "no_expiry_date",
                        "market_filtered"
                    );
                    return false;
                }
            }
        }

        true
    }

    /// Filter markets for a strategy, sort by composite score, return top N.
    pub fn filter_and_rank(
        &self,
        markets: &[Market],
        scores: &HashMap<String, MarketScore>,
        strategy: &str,
        top_n: usize,
    ) -> Vec<Market> {
        let mut passed: Vec<&Market> = markets
            .iter()
            .filter(|m| self.passes(m, strategy, scores.get(&m.market_id)))
            .collect();
        passed.sort_by(|a, b| {
            let sa = scores.get(&a.market_id).map_or(0.0, |s| s.composite);
            let sb = scores.get(&b.market_id).map_or(0.0, |s| s.composite);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        passed.into_iter().take(top_n).cloned().collect()
    }

    /// Return the FilterCriteria for a strategy, or None.
    pub fn get_criteria(&self, strategy: &str) -> Option<&FilterCriteria> {
        self.criteria.get(strategy)
    }

    /// Return `true` if the market has zero fees.
    pub fn is_fee_free(market: &Market) -> bool {
        market
            .metadata
            .get("fee_rate_bps")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            == 0
    }
}

impl Default for MarketFilter {
    fn default() -> Self {
        Self::new(&HashMap::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str, category: &str, volume: f64, liquidity: f64) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: "Test?".to_string(),
            yes_price: 0.5,
            no_price: 0.5,
            volume,
            liquidity,
            expiry: None,
            category: category.to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    fn make_config(strategies: serde_json::Value) -> HashMap<String, serde_json::Value> {
        let mut config = HashMap::new();
        config.insert("strategies".to_string(), strategies);
        config
    }

    // --- No criteria -> passes ---

    #[test]
    fn test_unknown_strategy_passes() {
        let filter = MarketFilter::default();
        let m = make_market("m1", "crypto", 1000.0, 500.0);
        assert!(filter.passes(&m, "unknown_strat", None));
    }

    // --- Category filtering ---

    #[test]
    fn test_target_category_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "target_categories": ["crypto"]
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "crypto", 0.0, 0.0);
        assert!(filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_target_category_fails() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "target_categories": ["crypto"]
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "politics", 0.0, 0.0);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_exclude_category() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "exclude_categories": ["politics"]
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "politics", 0.0, 0.0);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_exclude_category_passes_other() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "exclude_categories": ["politics"]
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "crypto", 0.0, 0.0);
        assert!(filter.passes(&m, "test_strat", None));
    }

    // --- Volume filtering ---

    #[test]
    fn test_min_volume_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_volume": 1000.0
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 1500.0, 0.0);
        assert!(filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_min_volume_fails() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_volume": 1000.0
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 500.0, 0.0);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    // --- Liquidity filtering ---

    #[test]
    fn test_min_liquidity_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_liquidity": 500.0
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 0.0, 600.0);
        assert!(filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_min_liquidity_fails() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_liquidity": 500.0
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 0.0, 100.0);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    // --- Composite score filtering ---

    #[test]
    fn test_composite_score_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_composite_score": 0.5
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 0.0, 0.0);
        let score = MarketScore {
            market_id: "m1".to_string(),
            composite: 0.7,
            ..MarketScore {
                market_id: String::new(),
                volume_score: 0.0,
                spread_score: 0.0,
                liquidity_score: 0.0,
                fee_score: 0.0,
                efficiency_score: 0.0,
                history_depth_score: 0.0,
                bias_score: 0.0,
                composite: 0.0,
            }
        };
        assert!(filter.passes(&m, "test_strat", Some(&score)));
    }

    #[test]
    fn test_composite_score_fails() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_composite_score": 0.5
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 0.0, 0.0);
        let score = MarketScore {
            market_id: "m1".to_string(),
            composite: 0.3,
            volume_score: 0.0,
            spread_score: 0.0,
            liquidity_score: 0.0,
            fee_score: 0.0,
            efficiency_score: 0.0,
            history_depth_score: 0.0,
            bias_score: 0.0,
        };
        assert!(!filter.passes(&m, "test_strat", Some(&score)));
    }

    // --- Fee filtering ---

    #[test]
    fn test_requires_fee_enabled_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "requires_fee_enabled": true
            }
        }));
        let filter = MarketFilter::new(&config);
        let mut m = make_market("m1", "", 0.0, 0.0);
        m.metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(200));
        assert!(filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_requires_fee_enabled_fails() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "requires_fee_enabled": true
            }
        }));
        let filter = MarketFilter::new(&config);
        let m = make_market("m1", "", 0.0, 0.0);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    // --- is_fee_free ---

    #[test]
    fn test_is_fee_free_true() {
        let m = make_market("m1", "", 0.0, 0.0);
        assert!(MarketFilter::is_fee_free(&m));
    }

    #[test]
    fn test_is_fee_free_false() {
        let mut m = make_market("m1", "", 0.0, 0.0);
        m.metadata
            .insert("fee_rate_bps".to_string(), serde_json::json!(100));
        assert!(!MarketFilter::is_fee_free(&m));
    }

    // --- Resolution time filtering ---

    fn make_market_with_expiry(
        market_id: &str,
        category: &str,
        volume: f64,
        liquidity: f64,
        expiry: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: "Test?".to_string(),
            yes_price: 0.5,
            no_price: 0.5,
            volume,
            liquidity,
            expiry,
            category: category.to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    #[test]
    fn test_max_days_to_resolution_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // Market resolves in 3 days — should pass
        let expiry = chrono::Utc::now() + chrono::Duration::days(3);
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_max_days_to_resolution_fails_too_far() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // Market resolves in 30 days — should fail
        let expiry = chrono::Utc::now() + chrono::Duration::days(30);
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(!filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_max_days_to_resolution_fails_already_expired() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // Market already expired yesterday — should fail
        let expiry = chrono::Utc::now() - chrono::Duration::days(1);
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(!filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_max_days_to_resolution_fails_no_expiry() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // No expiry date — should fail when filter is active
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, None);
        assert!(!filter.passes(&m, "test_strat", None));
    }

    #[test]
    fn test_no_max_days_config_allows_no_expiry() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_volume": 0.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // No max_days_to_resolution configured — should pass regardless
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, None);
        assert!(filter.passes(&m, "test_strat", None));
    }

    // --- filter_and_rank ---

    #[test]
    fn test_filter_and_rank() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_volume": 100.0
            }
        }));
        let filter = MarketFilter::new(&config);
        let markets = vec![
            make_market("low", "", 50.0, 0.0), // filtered out
            make_market("high", "", 500.0, 0.0),
            make_market("mid", "", 200.0, 0.0),
        ];
        let mut scores = HashMap::new();
        scores.insert(
            "high".to_string(),
            MarketScore {
                market_id: "high".to_string(),
                composite: 0.9,
                volume_score: 0.0,
                spread_score: 0.0,
                liquidity_score: 0.0,
                fee_score: 0.0,
                efficiency_score: 0.0,
                history_depth_score: 0.0,
                bias_score: 0.0,
            },
        );
        scores.insert(
            "mid".to_string(),
            MarketScore {
                market_id: "mid".to_string(),
                composite: 0.5,
                volume_score: 0.0,
                spread_score: 0.0,
                liquidity_score: 0.0,
                fee_score: 0.0,
                efficiency_score: 0.0,
                history_depth_score: 0.0,
                bias_score: 0.0,
            },
        );

        let ranked = filter.filter_and_rank(&markets, &scores, "test_strat", 10);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].market_id, "high");
        assert_eq!(ranked[1].market_id, "mid");
    }

    #[test]
    fn test_filter_and_rank_top_n() {
        let filter = MarketFilter::default();
        let markets: Vec<Market> = (0..10)
            .map(|i| make_market(&format!("m{}", i), "", 1000.0, 500.0))
            .collect();
        let scores: HashMap<String, MarketScore> = markets
            .iter()
            .enumerate()
            .map(|(i, m)| {
                (
                    m.market_id.clone(),
                    MarketScore {
                        market_id: m.market_id.clone(),
                        composite: i as f64 * 0.1,
                        volume_score: 0.0,
                        spread_score: 0.0,
                        liquidity_score: 0.0,
                        fee_score: 0.0,
                        efficiency_score: 0.0,
                        history_depth_score: 0.0,
                        bias_score: 0.0,
                    },
                )
            })
            .collect();
        let ranked = filter.filter_and_rank(&markets, &scores, "any", 3);
        assert_eq!(ranked.len(), 3);
    }

    #[test]
    fn test_get_criteria() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "min_volume": 1000.0
            }
        }));
        let filter = MarketFilter::new(&config);
        assert!(filter.get_criteria("test_strat").is_some());
        assert!(filter.get_criteria("unknown").is_none());
    }

    // --- max_days_to_resolution: exact boundary ---

    #[test]
    fn test_max_days_to_resolution_exact_boundary() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);
        // Market resolves in exactly 7 days — 7.0 days vs 7.0 max
        // The check is `days_until > max_days`, so exactly 7.0 should pass.
        // Use 7 days + a small buffer to account for test execution time.
        let expiry = chrono::Utc::now() + chrono::Duration::days(7);
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        // days_until will be ~7.0 (slightly under due to execution time),
        // which is <= 7.0, so it should pass.
        assert!(
            filter.passes(&m, "test_strat", None),
            "market at exactly max_days boundary should pass"
        );
    }

    // --- Combined filters: category + volume + resolution ---

    #[test]
    fn test_combined_filters_all_applied() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "target_categories": ["crypto"],
                "min_volume": 1000.0,
                "max_days_to_resolution": 30.0
            }
        }));
        let filter = MarketFilter::new(&config);

        // Passes all: right category, enough volume, within resolution window
        let expiry = chrono::Utc::now() + chrono::Duration::days(10);
        let m_pass = make_market_with_expiry("m1", "crypto", 5000.0, 0.0, Some(expiry));
        assert!(filter.passes(&m_pass, "test_strat", None));

        // Fails category
        let m_wrong_cat = make_market_with_expiry("m2", "politics", 5000.0, 0.0, Some(expiry));
        assert!(!filter.passes(&m_wrong_cat, "test_strat", None));

        // Fails volume
        let m_low_vol = make_market_with_expiry("m3", "crypto", 500.0, 0.0, Some(expiry));
        assert!(!filter.passes(&m_low_vol, "test_strat", None));

        // Fails resolution (too far)
        let far_expiry = chrono::Utc::now() + chrono::Duration::days(60);
        let m_too_far = make_market_with_expiry("m4", "crypto", 5000.0, 0.0, Some(far_expiry));
        assert!(!filter.passes(&m_too_far, "test_strat", None));
    }

    // --- Global max_days_to_resolution inherited by strategy ---

    #[test]
    fn test_global_max_days_inherited_when_not_overridden() {
        let mut config = HashMap::new();
        config.insert(
            "strategies".to_string(),
            serde_json::json!({
                "test_strat": {
                    "min_volume": 0.0
                }
            }),
        );
        config.insert(
            "market_selection".to_string(),
            serde_json::json!({
                "max_days_to_resolution": 14.0
            }),
        );
        let filter = MarketFilter::new(&config);

        // Strategy doesn't set max_days_to_resolution, so global 14.0 is inherited
        let criteria = filter.get_criteria("test_strat").unwrap();
        assert!(
            (criteria.max_days_to_resolution.unwrap() - 14.0).abs() < 1e-10,
            "strategy should inherit global max_days_to_resolution"
        );

        // Market within 14 days passes
        let expiry = chrono::Utc::now() + chrono::Duration::days(10);
        let m_pass = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(filter.passes(&m_pass, "test_strat", None));

        // Market beyond 14 days fails
        let far_expiry = chrono::Utc::now() + chrono::Duration::days(20);
        let m_fail = make_market_with_expiry("m2", "", 0.0, 0.0, Some(far_expiry));
        assert!(!filter.passes(&m_fail, "test_strat", None));
    }

    // --- Per-strategy max_days_to_resolution overrides global ---

    #[test]
    fn test_per_strategy_max_days_overrides_global() {
        let mut config = HashMap::new();
        config.insert(
            "strategies".to_string(),
            serde_json::json!({
                "test_strat": {
                    "max_days_to_resolution": 5.0
                }
            }),
        );
        config.insert(
            "market_selection".to_string(),
            serde_json::json!({
                "max_days_to_resolution": 30.0
            }),
        );
        let filter = MarketFilter::new(&config);

        // Strategy overrides global: should use 5.0, not 30.0
        let criteria = filter.get_criteria("test_strat").unwrap();
        assert!(
            (criteria.max_days_to_resolution.unwrap() - 5.0).abs() < 1e-10,
            "per-strategy max_days should override global"
        );

        // Market at 4 days passes (within 5)
        let expiry_4d = chrono::Utc::now() + chrono::Duration::days(4);
        let m_pass = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry_4d));
        assert!(filter.passes(&m_pass, "test_strat", None));

        // Market at 10 days fails (beyond per-strategy 5, even though global is 30)
        let expiry_10d = chrono::Utc::now() + chrono::Duration::days(10);
        let m_fail = make_market_with_expiry("m2", "", 0.0, 0.0, Some(expiry_10d));
        assert!(!filter.passes(&m_fail, "test_strat", None));
    }

    // --- Market with expiry exactly now (days_until = 0) -> filtered out ---

    #[test]
    fn test_expiry_exactly_now_filtered_out() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);

        // Expiry is exactly now — days_until ~ 0, which is <= 0 -> filtered out
        let expiry = chrono::Utc::now();
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(
            !filter.passes(&m, "test_strat", None),
            "market expiring exactly now should be filtered out (days_until <= 0)"
        );
    }

    // --- Market with expiry 0.5 days from now -> passes within 7 days ---

    #[test]
    fn test_expiry_half_day_from_now_passes() {
        let config = make_config(serde_json::json!({
            "test_strat": {
                "max_days_to_resolution": 7.0
            }
        }));
        let filter = MarketFilter::new(&config);

        // Expiry is 12 hours from now — days_until ~ 0.5, within (0, 7]
        let expiry = chrono::Utc::now() + chrono::Duration::hours(12);
        let m = make_market_with_expiry("m1", "", 0.0, 0.0, Some(expiry));
        assert!(
            filter.passes(&m, "test_strat", None),
            "market expiring in 0.5 days should pass (within 7 days, > 0)"
        );
    }
}
