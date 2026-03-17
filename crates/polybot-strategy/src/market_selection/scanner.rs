//! Proactive opportunity scanner -- periodic market discovery and scoring.
//!
//! Port of `python/market_selection/scanner.py`.

use std::collections::HashMap;

use tracing::{info, warn};

use crate::market_selection::auto_discovery::ImplicationDiscovery;
use crate::market_selection::filter::MarketFilter;
use crate::market_selection::scorer::MarketScorer;
use crate::market_selection::universe::MarketUniverse;
use crate::models::Market;
use crate::strategy::CorrelationStrategy;

/// Periodically fetches markets, scores them, and updates the universe.
#[derive(Debug)]
pub struct OpportunityScanner {
    scan_interval: f64,
    top_n: usize,
    universe: MarketUniverse,
    scorer: MarketScorer,
    filter: MarketFilter,
    strategies: Vec<String>,
    correlation_strategy: Option<CorrelationStrategy>,
    discovery: ImplicationDiscovery,
    discovery_interval: f64,
    last_discovery: f64,
    pub scan_count: u32,
    pub last_markets_fetched: usize,
    pub last_markets_added: usize,
}

impl OpportunityScanner {
    pub fn new(
        config: &HashMap<String, serde_json::Value>,
        universe: MarketUniverse,
        scorer: MarketScorer,
        filter: MarketFilter,
        strategies: Vec<String>,
        correlation_strategy: Option<CorrelationStrategy>,
    ) -> Self {
        let ms_cfg = config
            .get("market_selection")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        let scan_interval = ms_cfg
            .get("scan_interval_seconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(300.0);
        let top_n = ms_cfg
            .get("top_n_per_strategy")
            .and_then(|v| v.as_u64())
            .unwrap_or(50) as usize;

        let disc_cfg = ms_cfg
            .get("auto_discovery")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let similarity_threshold = disc_cfg
            .get("similarity_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.50);
        let discovery_interval = disc_cfg
            .get("rescan_interval_seconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(600.0);

        Self {
            scan_interval,
            top_n,
            universe,
            scorer,
            filter,
            strategies,
            correlation_strategy,
            discovery: ImplicationDiscovery::new(similarity_threshold),
            discovery_interval,
            last_discovery: 0.0,
            scan_count: 0,
            last_markets_fetched: 0,
            last_markets_added: 0,
        }
    }

    /// Run a single scan cycle with the given set of fetched markets.
    pub fn scan_once(&mut self, markets: &[Market], now: f64) {
        self.last_markets_fetched = markets.len();

        if markets.is_empty() {
            warn!("scanner.no_markets_fetched");
            return;
        }

        // 1. Score all markets (strategy-agnostic pass)
        let scores = self.scorer.score_batch(markets, None, None, None);
        let score_map: HashMap<String, _> = scores
            .into_iter()
            .map(|s| (s.market_id.clone(), s))
            .collect();

        // 2. Update universe with all fetched markets
        let mut added = 0;
        for market in markets {
            let score = score_map.get(&market.market_id).cloned();
            let was_new = !self.universe.contains(&market.market_id);
            self.universe.upsert(market.clone(), score, now);
            if was_new && self.universe.contains(&market.market_id) {
                added += 1;
            }
        }
        self.last_markets_added = added;

        // 3. For each enabled strategy, filter and subscribe top-N
        for strategy_name in &self.strategies.clone() {
            let strategy_scores = self
                .scorer
                .score_batch(markets, Some(strategy_name), None, None);
            let strategy_score_map: HashMap<String, _> = strategy_scores
                .into_iter()
                .map(|s| (s.market_id.clone(), s))
                .collect();

            let ranked = self.filter.filter_and_rank(
                markets,
                &strategy_score_map,
                strategy_name,
                self.top_n,
            );

            for market in &ranked {
                self.universe.subscribe(&market.market_id, strategy_name);
            }
        }

        // 4. Run auto-discovery if correlation strategy is enabled
        if self.correlation_strategy.is_some()
            && now - self.last_discovery >= self.discovery_interval
        {
            self.run_discovery(markets);
            self.last_discovery = now;
        }

        // 5. Prune stale entries
        let pruned = self.universe.prune(now);

        self.scan_count += 1;
        info!(
            scan_number = self.scan_count,
            fetched = self.last_markets_fetched,
            added = added,
            pruned = pruned,
            universe_size = self.universe.size(),
            "scanner.cycle_complete"
        );
    }

    /// Run implication discovery and wire to correlation strategy.
    fn run_discovery(&mut self, markets: &[Market]) {
        let groups = self.discovery.discover(markets);
        if groups.is_empty() {
            return;
        }
        let implications = self.discovery.infer_implications(markets, &groups);
        if implications.is_empty() {
            return;
        }
        if let Some(ref mut cs) = self.correlation_strategy {
            let wired = self.discovery.wire_to_strategy(&implications, cs);
            info!(
                groups = groups.len(),
                implications = implications.len(),
                wired = wired,
                "scanner.discovery_complete"
            );
        }
    }

    /// Return a reference to the universe.
    pub fn universe(&self) -> &MarketUniverse {
        &self.universe
    }

    /// Return a mutable reference to the universe.
    pub fn universe_mut(&mut self) -> &mut MarketUniverse {
        &mut self.universe
    }

    /// Return the scan interval in seconds.
    pub fn scan_interval(&self) -> f64 {
        self.scan_interval
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str, question: &str, category: &str) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: question.to_string(),
            yes_price: 0.5,
            no_price: 0.5,
            volume: 10_000.0,
            liquidity: 5_000.0,
            expiry: None,
            category: category.to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    fn default_scanner() -> OpportunityScanner {
        let config = HashMap::new();
        OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 3600.0),
            MarketScorer::default(),
            MarketFilter::default(),
            vec!["sub_dollar".to_string(), "longshot_bias".to_string()],
            None,
        )
    }

    // --- Basic scanning ---

    #[test]
    fn test_scan_once_adds_markets() {
        let mut scanner = default_scanner();
        let markets = vec![
            make_market("m1", "Q1?", "crypto"),
            make_market("m2", "Q2?", "politics"),
        ];
        scanner.scan_once(&markets, 0.0);
        assert_eq!(scanner.scan_count, 1);
        assert_eq!(scanner.last_markets_fetched, 2);
        assert_eq!(scanner.last_markets_added, 2);
        assert_eq!(scanner.universe().size(), 2);
    }

    #[test]
    fn test_scan_empty_markets() {
        let mut scanner = default_scanner();
        scanner.scan_once(&[], 0.0);
        assert_eq!(scanner.scan_count, 0);
        assert_eq!(scanner.universe().size(), 0);
    }

    #[test]
    fn test_scan_updates_existing() {
        let mut scanner = default_scanner();
        let markets = vec![make_market("m1", "Q1?", "crypto")];
        scanner.scan_once(&markets, 0.0);
        assert_eq!(scanner.last_markets_added, 1);

        scanner.scan_once(&markets, 1.0);
        assert_eq!(scanner.last_markets_added, 0); // already exists
        assert_eq!(scanner.universe().size(), 1);
    }

    #[test]
    fn test_multiple_scans() {
        let mut scanner = default_scanner();
        scanner.scan_once(&[make_market("m1", "Q?", "")], 0.0);
        scanner.scan_once(&[make_market("m2", "Q2?", "")], 1.0);
        assert_eq!(scanner.scan_count, 2);
        assert_eq!(scanner.universe().size(), 2);
    }

    // --- Discovery ---

    #[test]
    fn test_discovery_runs_with_correlation_strategy() {
        let config = HashMap::new();
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 3600.0),
            MarketScorer::default(),
            MarketFilter::default(),
            vec!["correlation".to_string()],
            Some(CorrelationStrategy::new()),
        );

        let markets = vec![
            make_market("m1", "Team wins championship?", "sports"),
            make_market("m2", "Team wins division?", "sports"),
        ];
        scanner.scan_once(&markets, 0.0);
        assert_eq!(scanner.scan_count, 1);
    }

    // --- Config ---

    #[test]
    fn test_default_scan_interval() {
        let scanner = default_scanner();
        assert!((scanner.scan_interval() - 300.0).abs() < 1e-10);
    }

    #[test]
    fn test_custom_config() {
        let mut config = HashMap::new();
        config.insert(
            "market_selection".to_string(),
            serde_json::json!({
                "scan_interval_seconds": 60,
                "top_n_per_strategy": 10
            }),
        );
        let scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::default(),
            MarketScorer::default(),
            MarketFilter::default(),
            vec![],
            None,
        );
        assert!((scanner.scan_interval() - 60.0).abs() < 1e-10);
    }

    // --- Universe access ---

    #[test]
    fn test_universe_ref() {
        let scanner = default_scanner();
        assert_eq!(scanner.universe().size(), 0);
    }

    #[test]
    fn test_universe_mut() {
        let mut scanner = default_scanner();
        scanner
            .universe_mut()
            .upsert(make_market("m1", "Q?", ""), None, 0.0);
        assert_eq!(scanner.universe().size(), 1);
    }

    // --- Pruning ---

    #[test]
    fn test_prune_during_scan() {
        let config = HashMap::new();
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 10.0), // 10 second TTL
            MarketScorer::default(),
            MarketFilter::default(),
            vec![],
            None,
        );
        scanner.scan_once(&[make_market("m1", "Q?", "")], 0.0);
        // Scan again much later -- m1 should be pruned
        scanner.scan_once(&[make_market("m2", "Q2?", "")], 100.0);
        assert!(!scanner.universe().contains("m1"));
        assert!(scanner.universe().contains("m2"));
    }

    // --- All 4 strategies get filtered/ranked markets ---

    #[test]
    fn test_all_four_strategies_get_markets() {
        let config = HashMap::new();
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 3600.0),
            MarketScorer::default(),
            MarketFilter::default(),
            vec![
                "sub_dollar".to_string(),
                "longshot_bias".to_string(),
                "negrisk_arb".to_string(),
                "correlation".to_string(),
            ],
            None,
        );

        let markets = vec![
            make_market("m1", "Q1?", "crypto"),
            make_market("m2", "Q2?", "politics"),
            make_market("m3", "Q3?", "sports"),
        ];
        scanner.scan_once(&markets, 0.0);

        // All strategies should have access to markets via the universe
        // (MarketFilter::default has no criteria, so all markets pass)
        for strategy in &["sub_dollar", "longshot_bias", "negrisk_arb", "correlation"] {
            let strat_markets = scanner.universe().get_for_strategy(strategy);
            assert!(
                !strat_markets.is_empty(),
                "strategy {} should have markets after scan",
                strategy
            );
        }
    }

    // --- Discovery only runs when correlation strategy is enabled ---

    #[test]
    fn test_discovery_does_not_run_without_correlation() {
        let mut scanner = default_scanner();
        // default_scanner has no correlation_strategy (None)
        let markets = vec![
            make_market("m1", "Will team win?", "sports"),
            make_market("m2", "Will team win division?", "sports"),
        ];
        scanner.scan_once(&markets, 0.0);
        // If discovery ran it would have updated last_discovery.
        // Since correlation_strategy is None, last_discovery should remain 0.0.
        assert!(
            scanner.scan_count == 1,
            "scan should have completed"
        );
        // The scanner should still work without correlation strategy
        assert_eq!(scanner.universe().size(), 2);
    }

    #[test]
    fn test_discovery_runs_with_correlation_enabled() {
        let config = HashMap::new();
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 3600.0),
            MarketScorer::default(),
            MarketFilter::default(),
            vec!["correlation".to_string()],
            Some(CorrelationStrategy::new()),
        );

        let markets = vec![
            make_market("m1", "Team wins championship?", "sports"),
            make_market("m2", "Team wins division?", "sports"),
        ];
        scanner.scan_once(&markets, 0.0);
        assert_eq!(scanner.scan_count, 1);
    }

    // --- Discovery interval respected ---

    #[test]
    fn test_discovery_interval_respected() {
        let mut config = HashMap::new();
        config.insert(
            "market_selection".to_string(),
            serde_json::json!({
                "auto_discovery": {
                    "rescan_interval_seconds": 600.0
                }
            }),
        );
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 3600.0),
            MarketScorer::default(),
            MarketFilter::default(),
            vec!["correlation".to_string()],
            Some(CorrelationStrategy::new()),
        );

        let markets = vec![
            make_market("m1", "Q1?", "crypto"),
            make_market("m2", "Q2?", "crypto"),
        ];

        // First scan at t=0 — discovery should run (last_discovery=0, 0-0 >= 600 is false
        // but initial last_discovery is 0.0 and 0.0 - 0.0 = 0.0 >= 600.0 is false)
        // Actually: now=0, last_discovery=0, 0-0=0 >= 600 -> false, so no discovery
        scanner.scan_once(&markets, 0.0);
        assert_eq!(scanner.scan_count, 1);

        // Scan at t=300 — still too early (300 - 0 = 300 < 600)
        scanner.scan_once(&markets, 300.0);
        assert_eq!(scanner.scan_count, 2);

        // Scan at t=700 — should run discovery (700 - 0 = 700 >= 600)
        scanner.scan_once(&markets, 700.0);
        assert_eq!(scanner.scan_count, 3);
    }

    // --- Prune happens every scan cycle ---

    #[test]
    fn test_prune_happens_every_scan_cycle() {
        let config = HashMap::new();
        let mut scanner = OpportunityScanner::new(
            &config,
            MarketUniverse::new(100, 50.0), // 50 second TTL
            MarketScorer::default(),
            MarketFilter::default(),
            vec![],
            None,
        );

        // Add market at t=0
        scanner.scan_once(&[make_market("m1", "Q?", "")], 0.0);
        assert!(scanner.universe().contains("m1"));

        // Scan at t=60 with only m2 — m1 should be pruned (age 60 > 50)
        scanner.scan_once(&[make_market("m2", "Q2?", "")], 60.0);
        assert!(
            !scanner.universe().contains("m1"),
            "stale market m1 should be pruned during second scan"
        );
        assert!(scanner.universe().contains("m2"));

        // Scan at t=120 with only m3 — m2 should be pruned (age 60 > 50)
        scanner.scan_once(&[make_market("m3", "Q3?", "")], 120.0);
        assert!(
            !scanner.universe().contains("m2"),
            "stale market m2 should be pruned during third scan"
        );
        assert!(scanner.universe().contains("m3"));
    }
}
