//! Bounded, TTL-managed market universe.
//!
//! Port of `python/market_selection/universe.py`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::market_selection::scorer::MarketScore;
use crate::models::Market;

/// Internal container pairing a market with its score and metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketEntry {
    pub market: Market,
    pub score: MarketScore,
    pub last_updated: f64,
    #[serde(default)]
    pub subscribed_strategies: Vec<String>,
    #[serde(default)]
    pub has_position: bool,
}

/// Bounded collection of markets with TTL-based expiry and eviction.
#[derive(Debug)]
pub struct MarketUniverse {
    max_size: usize,
    ttl_seconds: f64,
    entries: HashMap<String, MarketEntry>,
}

impl MarketUniverse {
    pub fn new(max_size: usize, ttl_seconds: f64) -> Self {
        Self {
            max_size,
            ttl_seconds,
            entries: HashMap::new(),
        }
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Add or update a market in the universe.
    pub fn upsert(&mut self, market: Market, score: Option<MarketScore>, now: f64) {
        let mid = market.market_id.clone();

        if let Some(entry) = self.entries.get_mut(&mid) {
            entry.market = market;
            if let Some(s) = score {
                entry.score = s;
            }
            entry.last_updated = now;
            return;
        }

        // New market -- check capacity
        if self.entries.len() >= self.max_size && !self.evict_one() {
            warn!(
                market_id = mid.as_str(),
                size = self.entries.len(),
                "universe_at_capacity_all_protected"
            );
            return;
        }

        self.entries.insert(
            mid.clone(),
            MarketEntry {
                market,
                score: score.unwrap_or(MarketScore {
                    market_id: mid,
                    volume_score: 0.0,
                    spread_score: 0.0,
                    liquidity_score: 0.0,
                    fee_score: 0.0,
                    efficiency_score: 0.0,
                    history_depth_score: 0.0,
                    bias_score: 0.0,
                    composite: 0.0,
                }),
                last_updated: now,
                subscribed_strategies: Vec::new(),
                has_position: false,
            },
        );
    }

    /// Return the market if it exists.
    pub fn get(&self, market_id: &str) -> Option<&Market> {
        self.entries.get(market_id).map(|e| &e.market)
    }

    /// Return the full entry if it exists.
    pub fn get_entry(&self, market_id: &str) -> Option<&MarketEntry> {
        self.entries.get(market_id)
    }

    /// Return markets subscribed to a strategy.
    pub fn get_for_strategy(&self, strategy: &str) -> Vec<&Market> {
        let subscribed: Vec<&Market> = self
            .entries
            .values()
            .filter(|e| e.subscribed_strategies.contains(&strategy.to_string()))
            .map(|e| &e.market)
            .collect();

        if !subscribed.is_empty() {
            return subscribed;
        }

        // Backward compat: if nothing is subscribed anywhere, return all
        let any_subscribed = self
            .entries
            .values()
            .any(|e| !e.subscribed_strategies.is_empty());
        if !any_subscribed {
            return self.entries.values().map(|e| &e.market).collect();
        }

        Vec::new()
    }

    /// Register a strategy as interested in a market.
    pub fn subscribe(&mut self, market_id: &str, strategy: &str) {
        if let Some(entry) = self.entries.get_mut(market_id) {
            let s = strategy.to_string();
            if !entry.subscribed_strategies.contains(&s) {
                entry.subscribed_strategies.push(s);
            }
        }
    }

    /// Remove a strategy's subscription from a market.
    pub fn unsubscribe(&mut self, market_id: &str, strategy: &str) {
        if let Some(entry) = self.entries.get_mut(market_id) {
            entry.subscribed_strategies.retain(|s| s != strategy);
        }
    }

    /// Mark whether a market has an active position (prevents eviction).
    pub fn set_has_position(&mut self, market_id: &str, has_position: bool) {
        if let Some(entry) = self.entries.get_mut(market_id) {
            entry.has_position = has_position;
        }
    }

    /// Remove stale entries that exceed the TTL.
    pub fn prune(&mut self, now: f64) -> usize {
        let to_remove: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                if entry.has_position || !entry.subscribed_strategies.is_empty() {
                    return false;
                }
                now - entry.last_updated > self.ttl_seconds
            })
            .map(|(mid, _)| mid.clone())
            .collect();

        let count = to_remove.len();
        for mid in &to_remove {
            self.entries.remove(mid);
        }

        if count > 0 {
            info!(count = count, "universe_pruned");
        }
        count
    }

    /// Return all markets.
    pub fn all_markets(&self) -> Vec<&Market> {
        self.entries.values().map(|e| &e.market).collect()
    }

    /// Return {market_id: Market} map.
    pub fn as_map(&self) -> HashMap<String, &Market> {
        self.entries
            .iter()
            .map(|(k, v)| (k.clone(), &v.market))
            .collect()
    }

    /// Return the number of markets in the universe.
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    /// Check whether a market is in the universe.
    pub fn contains(&self, market_id: &str) -> bool {
        self.entries.contains_key(market_id)
    }

    // ------------------------------------------------------------------
    // Private helpers
    // ------------------------------------------------------------------

    /// Evict the lowest-scored unprotected entry.
    fn evict_one(&mut self) -> bool {
        let worst = self
            .entries
            .iter()
            .filter(|(_, e)| !e.has_position && e.subscribed_strategies.is_empty())
            .min_by(|(_, a), (_, b)| {
                a.score
                    .composite
                    .partial_cmp(&b.score.composite)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(mid, entry)| (mid.clone(), entry.score.composite));

        match worst {
            Some((mid, composite)) => {
                self.entries.remove(&mid);
                info!(
                    market_id = mid.as_str(),
                    composite = composite,
                    "universe_evicted"
                );
                true
            }
            None => false,
        }
    }
}

impl Default for MarketUniverse {
    fn default() -> Self {
        Self::new(500, 3600.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: "Test?".to_string(),
            yes_price: 0.5,
            no_price: 0.5,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    fn make_score(market_id: &str, composite: f64) -> MarketScore {
        MarketScore {
            market_id: market_id.to_string(),
            volume_score: 0.0,
            spread_score: 0.0,
            liquidity_score: 0.0,
            fee_score: 0.0,
            efficiency_score: 0.0,
            history_depth_score: 0.0,
            bias_score: 0.0,
            composite,
        }
    }

    // --- Basic operations ---

    #[test]
    fn test_upsert_and_get() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        assert!(u.get("m1").is_some());
        assert_eq!(u.size(), 1);
    }

    #[test]
    fn test_get_nonexistent() {
        let u = MarketUniverse::new(10, 3600.0);
        assert!(u.get("missing").is_none());
    }

    #[test]
    fn test_upsert_updates_existing() {
        let mut u = MarketUniverse::new(10, 3600.0);
        let mut m = make_market("m1");
        m.yes_price = 0.3;
        u.upsert(m, None, 0.0);
        assert_eq!(u.size(), 1);
        assert!((u.get("m1").unwrap().yes_price - 0.3).abs() < 1e-10);

        let mut m2 = make_market("m1");
        m2.yes_price = 0.7;
        u.upsert(m2, None, 1.0);
        assert_eq!(u.size(), 1);
        assert!((u.get("m1").unwrap().yes_price - 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_contains() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        assert!(u.contains("m1"));
        assert!(!u.contains("m2"));
    }

    // --- Capacity and eviction ---

    #[test]
    fn test_eviction_at_capacity() {
        let mut u = MarketUniverse::new(2, 3600.0);
        u.upsert(make_market("m1"), Some(make_score("m1", 0.1)), 0.0);
        u.upsert(make_market("m2"), Some(make_score("m2", 0.9)), 0.0);
        // At capacity, inserting m3 evicts lowest (m1)
        u.upsert(make_market("m3"), Some(make_score("m3", 0.5)), 0.0);
        assert_eq!(u.size(), 2);
        assert!(!u.contains("m1")); // evicted
        assert!(u.contains("m2"));
        assert!(u.contains("m3"));
    }

    #[test]
    fn test_protected_not_evicted() {
        let mut u = MarketUniverse::new(2, 3600.0);
        u.upsert(make_market("m1"), Some(make_score("m1", 0.1)), 0.0);
        u.set_has_position("m1", true);
        u.upsert(make_market("m2"), Some(make_score("m2", 0.9)), 0.0);
        u.subscribe("m2", "strat_a");
        // Both protected -- new market cannot enter
        u.upsert(make_market("m3"), Some(make_score("m3", 0.5)), 0.0);
        assert_eq!(u.size(), 2);
        assert!(!u.contains("m3"));
    }

    // --- Strategy subscriptions ---

    #[test]
    fn test_subscribe_and_get_for_strategy() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.upsert(make_market("m2"), None, 0.0);
        u.subscribe("m1", "strat_a");
        let for_a = u.get_for_strategy("strat_a");
        assert_eq!(for_a.len(), 1);
        assert_eq!(for_a[0].market_id, "m1");
    }

    #[test]
    fn test_unsubscribe() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.subscribe("m1", "strat_a");
        u.unsubscribe("m1", "strat_a");
        // Now nothing subscribed, backward compat returns all
        let for_a = u.get_for_strategy("strat_a");
        assert_eq!(for_a.len(), 1); // backward compat
    }

    #[test]
    fn test_get_for_strategy_backward_compat() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.upsert(make_market("m2"), None, 0.0);
        // No subscriptions at all -> returns everything
        let all = u.get_for_strategy("any");
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn test_get_for_strategy_returns_empty_when_others_subscribed() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.upsert(make_market("m2"), None, 0.0);
        u.subscribe("m1", "strat_a");
        // strat_b has no subscriptions, but strat_a does -> empty
        let for_b = u.get_for_strategy("strat_b");
        assert!(for_b.is_empty());
    }

    // --- TTL pruning ---

    #[test]
    fn test_prune_stale() {
        let mut u = MarketUniverse::new(10, 100.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.upsert(make_market("m2"), None, 50.0);
        let pruned = u.prune(151.0);
        // m1: age=151, m2: age=101 -- both > ttl=100
        assert_eq!(pruned, 2);
        assert_eq!(u.size(), 0);
    }

    #[test]
    fn test_prune_protected_not_removed() {
        let mut u = MarketUniverse::new(10, 100.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.set_has_position("m1", true);
        u.upsert(make_market("m2"), None, 0.0);
        let pruned = u.prune(200.0);
        assert_eq!(pruned, 1); // only m2 pruned
        assert!(u.contains("m1"));
    }

    #[test]
    fn test_prune_subscribed_not_removed() {
        let mut u = MarketUniverse::new(10, 100.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.subscribe("m1", "strat_a");
        let pruned = u.prune(200.0);
        assert_eq!(pruned, 0);
        assert!(u.contains("m1"));
    }

    #[test]
    fn test_prune_fresh_not_removed() {
        let mut u = MarketUniverse::new(10, 100.0);
        u.upsert(make_market("m1"), None, 90.0);
        let pruned = u.prune(100.0);
        assert_eq!(pruned, 0);
    }

    // --- Utility methods ---

    #[test]
    fn test_all_markets() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.upsert(make_market("m2"), None, 0.0);
        assert_eq!(u.all_markets().len(), 2);
    }

    #[test]
    fn test_as_map() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        let map = u.as_map();
        assert!(map.contains_key("m1"));
    }

    #[test]
    fn test_get_entry() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), Some(make_score("m1", 0.5)), 0.0);
        let entry = u.get_entry("m1").unwrap();
        assert!((entry.score.composite - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_set_has_position() {
        let mut u = MarketUniverse::new(10, 3600.0);
        u.upsert(make_market("m1"), None, 0.0);
        u.set_has_position("m1", true);
        assert!(u.get_entry("m1").unwrap().has_position);
        u.set_has_position("m1", false);
        assert!(!u.get_entry("m1").unwrap().has_position);
    }

    #[test]
    fn test_default() {
        let u = MarketUniverse::default();
        assert_eq!(u.max_size, 500);
        assert!((u.ttl_seconds - 3600.0).abs() < 1e-10);
    }
}
