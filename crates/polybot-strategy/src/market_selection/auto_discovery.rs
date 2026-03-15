//! Automatic discovery of market correlation groups and implications.
//!
//! Port of `python/market_selection/auto_discovery.py`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::info;

use crate::models::Market;
use crate::strategy::CorrelationStrategy;

// ---------------------------------------------------------------------------
// Text similarity
// ---------------------------------------------------------------------------

fn text_similarity(a: &str, b: &str) -> f64 {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();
    let tokens_a: std::collections::HashSet<&str> = a_lower.split_whitespace().collect();
    let tokens_b: std::collections::HashSet<&str> = b_lower.split_whitespace().collect();
    if tokens_a.is_empty() || tokens_b.is_empty() {
        return 0.0;
    }
    let intersection = tokens_a.intersection(&tokens_b).count();
    let union = tokens_a.union(&tokens_b).count();
    intersection as f64 / union as f64
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

fn stop_words() -> std::collections::HashSet<&'static str> {
    [
        "the", "a", "an", "is", "are", "will", "be", "to", "in", "of", "and", "or", "on", "at",
        "by", "for", "with", "this", "that", "it",
    ]
    .into_iter()
    .collect()
}

fn subset_markers() -> std::collections::HashSet<&'static str> {
    [
        "by", "more", "over", "above", "least", "10+", "20+", "30+", "50+", "100+",
    ]
    .into_iter()
    .collect()
}

static HIERARCHY: &[(&[&str], &[&str])] = &[
    (
        &["wins championship", "wins title"],
        &["wins division", "wins conference"],
    ),
    (
        &["wins division", "wins conference"],
        &["makes playoffs", "qualifies"],
    ),
    (
        &["wins election", "wins primary"],
        &["runs for", "is candidate"],
    ),
];

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/// A group of related markets discovered by automated analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketGroup {
    pub group_id: String,
    pub markets: Vec<String>,
    pub group_type: String,
    #[serde(default)]
    pub description: String,
}

/// A logical implication between two markets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Implication {
    pub source_id: String,
    pub target_id: String,
    pub implication_type: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub description: String,
}

fn default_confidence() -> f64 {
    1.0
}

// ---------------------------------------------------------------------------
// Union-Find
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: HashMap<String, String>,
}

impl UnionFind {
    fn new() -> Self {
        Self {
            parent: HashMap::new(),
        }
    }

    fn find(&mut self, x: &str) -> String {
        if !self.parent.contains_key(x) {
            self.parent.insert(x.to_string(), x.to_string());
        }
        let mut current = x.to_string();
        while self.parent[&current] != current {
            let grandparent = self.parent[&self.parent[&current]].clone();
            self.parent.insert(current.clone(), grandparent.clone());
            current = self.parent[&current].clone();
        }
        current
    }

    fn union(&mut self, a: &str, b: &str) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent.insert(ra, rb);
        }
    }

    fn components(&mut self) -> HashMap<String, Vec<String>> {
        let keys: Vec<String> = self.parent.keys().cloned().collect();
        let mut groups: HashMap<String, Vec<String>> = HashMap::new();
        for item in keys {
            let root = self.find(&item);
            groups.entry(root).or_default().push(item);
        }
        groups
    }
}

// ---------------------------------------------------------------------------
// ImplicationDiscovery
// ---------------------------------------------------------------------------

/// Discovers correlation groups and infers logical implications
/// between prediction markets using CPU-only heuristics.
#[derive(Debug)]
pub struct ImplicationDiscovery {
    similarity_threshold: f64,
}

impl ImplicationDiscovery {
    pub fn new(similarity_threshold: f64) -> Self {
        Self {
            similarity_threshold,
        }
    }

    // ------------------------------------------------------------------
    // Discovery methods
    // ------------------------------------------------------------------

    /// Group markets by category and by event slug prefix.
    pub fn discover_event_groups(&self, markets: &[Market]) -> Vec<MarketGroup> {
        let mut by_category: HashMap<String, Vec<String>> = HashMap::new();
        for m in markets {
            if !m.category.is_empty() {
                by_category
                    .entry(m.category.clone())
                    .or_default()
                    .push(m.market_id.clone());
            }
        }

        let mut by_slug: HashMap<String, Vec<String>> = HashMap::new();
        for m in markets {
            if let Some(slug_val) = m.metadata.get("slug").and_then(|v| v.as_str()) {
                let tokens: Vec<&str> = slug_val.split('-').take(3).collect();
                if tokens.len() >= 2 {
                    let prefix = tokens.join("-");
                    by_slug.entry(prefix).or_default().push(m.market_id.clone());
                }
            }
        }

        let mut uf = UnionFind::new();
        for members in by_category.values() {
            for i in 1..members.len() {
                uf.union(&members[0], &members[i]);
            }
        }
        for members in by_slug.values() {
            for i in 1..members.len() {
                uf.union(&members[0], &members[i]);
            }
        }

        let mut groups = Vec::new();
        for (root, mut members) in uf.components() {
            if members.len() >= 2 {
                members.sort();
                groups.push(MarketGroup {
                    group_id: format!("event-{}", root),
                    markets: members,
                    group_type: "event".to_string(),
                    description: format!("Event group rooted at {}", root),
                });
            }
        }

        info!(count = groups.len(), "discovery.event_groups");
        groups
    }

    /// Group markets with similar questions using Jaccard similarity.
    pub fn discover_text_similarity_groups(&self, markets: &[Market]) -> Vec<MarketGroup> {
        let mut by_category: HashMap<String, Vec<&Market>> = HashMap::new();
        for m in markets {
            let cat = if m.category.is_empty() {
                "__uncategorized__"
            } else {
                &m.category
            };
            by_category.entry(cat.to_string()).or_default().push(m);
        }

        let mut uf = UnionFind::new();
        for cat_markets in by_category.values() {
            for i in 0..cat_markets.len() {
                for j in (i + 1)..cat_markets.len() {
                    let sim = text_similarity(&cat_markets[i].question, &cat_markets[j].question);
                    if sim >= self.similarity_threshold {
                        uf.union(&cat_markets[i].market_id, &cat_markets[j].market_id);
                    }
                }
            }
        }

        let mut groups = Vec::new();
        for (root, mut members) in uf.components() {
            if members.len() >= 2 {
                members.sort();
                groups.push(MarketGroup {
                    group_id: format!("text-{}", root),
                    markets: members,
                    group_type: "text_similarity".to_string(),
                    description: format!("Text similarity group rooted at {}", root),
                });
            }
        }

        info!(count = groups.len(), "discovery.text_similarity_groups");
        groups
    }

    /// Group markets that share token IDs.
    pub fn discover_condition_links(&self, markets: &[Market]) -> Vec<MarketGroup> {
        let mut token_to_markets: HashMap<String, Vec<String>> = HashMap::new();
        for m in markets {
            if let Some(token_ids) = m.metadata.get("token_ids").and_then(|v| v.as_array()) {
                for tid in token_ids {
                    let tid_str = tid.to_string();
                    token_to_markets
                        .entry(tid_str)
                        .or_default()
                        .push(m.market_id.clone());
                }
            }
        }

        let mut uf = UnionFind::new();
        for members in token_to_markets.values() {
            for i in 1..members.len() {
                uf.union(&members[0], &members[i]);
            }
        }

        let mut groups = Vec::new();
        for (root, mut members) in uf.components() {
            if members.len() >= 2 {
                members.sort();
                groups.push(MarketGroup {
                    group_id: format!("token-{}", root),
                    markets: members,
                    group_type: "condition_link".to_string(),
                    description: format!("Shared token_id group rooted at {}", root),
                });
            }
        }

        info!(count = groups.len(), "discovery.condition_links");
        groups
    }

    /// Run all discovery methods and merge overlapping groups.
    pub fn discover(&self, markets: &[Market]) -> Vec<MarketGroup> {
        let event = self.discover_event_groups(markets);
        let text = self.discover_text_similarity_groups(markets);
        let condition = self.discover_condition_links(markets);

        let all_groups: Vec<&MarketGroup> = event
            .iter()
            .chain(text.iter())
            .chain(condition.iter())
            .collect();

        let mut uf = UnionFind::new();
        for group in &all_groups {
            if group.markets.is_empty() {
                continue;
            }
            let anchor = &group.markets[0];
            for mid in &group.markets[1..] {
                uf.union(anchor, mid);
            }
        }

        let mut merged = Vec::new();
        for (root, mut members) in uf.components() {
            if members.len() >= 2 {
                members.sort();
                merged.push(MarketGroup {
                    group_id: format!("merged-{}", root),
                    markets: members,
                    group_type: "merged".to_string(),
                    description: format!("Merged group rooted at {}", root),
                });
            }
        }

        info!(
            input_groups = all_groups.len(),
            merged_groups = merged.len(),
            "discovery.merged"
        );
        merged
    }

    // ------------------------------------------------------------------
    // Implication inference
    // ------------------------------------------------------------------

    /// Infer logical implications from discovered groups.
    pub fn infer_implications(
        &self,
        markets: &[Market],
        groups: &[MarketGroup],
    ) -> Vec<Implication> {
        let market_map: HashMap<&str, &Market> =
            markets.iter().map(|m| (m.market_id.as_str(), m)).collect();
        let mut implications = Vec::new();

        for group in groups {
            let group_markets: Vec<&&Market> = group
                .markets
                .iter()
                .filter_map(|mid| market_map.get(mid.as_str()))
                .collect();
            if group_markets.len() < 2 {
                continue;
            }

            implications.extend(self.detect_subsets(&group_markets));
            implications.extend(self.detect_mutual_exclusion(&group_markets));
            implications.extend(self.detect_hierarchical(&group_markets));
        }

        info!(count = implications.len(), "discovery.implications");
        implications
    }

    fn detect_subsets(&self, group_markets: &[&&Market]) -> Vec<Implication> {
        let stop = stop_words();
        let markers = subset_markers();
        let mut results = Vec::new();

        for i in 0..group_markets.len() {
            for j in 0..group_markets.len() {
                if i == j {
                    continue;
                }
                let a = group_markets[i];
                let b = group_markets[j];

                let a_lower = a.question.to_lowercase();
                let b_lower = b.question.to_lowercase();

                let a_tokens: std::collections::HashSet<String> = a_lower
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .filter(|t| !stop.contains(t.as_str()))
                    .collect();
                let b_tokens: std::collections::HashSet<String> = b_lower
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .filter(|t| !stop.contains(t.as_str()))
                    .collect();

                if a_tokens.is_empty() || b_tokens.is_empty() {
                    continue;
                }

                // A is stronger if it contains B's core tokens plus extra qualifying tokens
                if b_tokens.is_subset(&a_tokens) {
                    let extra: std::collections::HashSet<&str> =
                        a_tokens.difference(&b_tokens).map(|s| s.as_str()).collect();
                    if extra.iter().any(|e| markers.contains(e)) {
                        results.push(Implication {
                            source_id: a.market_id.clone(),
                            target_id: b.market_id.clone(),
                            implication_type: "subset".to_string(),
                            confidence: 0.8,
                            description: format!(
                                "'{}' is a stronger version of '{}'",
                                a.question, b.question
                            ),
                        });
                    }
                }
            }
        }

        results
    }

    fn detect_mutual_exclusion(&self, group_markets: &[&&Market]) -> Vec<Implication> {
        let mut results = Vec::new();
        let price_sum: f64 = group_markets.iter().map(|m| m.yes_price).sum();

        if price_sum > 1.0 && group_markets.len() >= 2 {
            for i in 0..group_markets.len() {
                for j in (i + 1)..group_markets.len() {
                    let a = group_markets[i];
                    let b = group_markets[j];
                    results.push(Implication {
                        source_id: a.market_id.clone(),
                        target_id: b.market_id.clone(),
                        implication_type: "mutual_exclusion".to_string(),
                        confidence: ((price_sum - 1.0) / 0.5).min(1.0),
                        description: format!(
                            "Mutual exclusion: combined YES prices {:.2} > 1.0",
                            price_sum
                        ),
                    });
                }
            }
        }

        results
    }

    fn detect_hierarchical(&self, group_markets: &[&&Market]) -> Vec<Implication> {
        let mut results = Vec::new();

        for (specific_keywords, general_keywords) in HIERARCHY {
            let specific_markets: Vec<&&Market> = group_markets
                .iter()
                .filter(|m| {
                    let q = m.question.to_lowercase();
                    specific_keywords.iter().any(|kw| q.contains(kw))
                })
                .copied()
                .collect();
            let general_markets: Vec<&&Market> = group_markets
                .iter()
                .filter(|m| {
                    let q = m.question.to_lowercase();
                    general_keywords.iter().any(|kw| q.contains(kw))
                })
                .copied()
                .collect();

            for spec in &specific_markets {
                for general in &general_markets {
                    if spec.market_id == general.market_id {
                        continue;
                    }
                    results.push(Implication {
                        source_id: spec.market_id.clone(),
                        target_id: general.market_id.clone(),
                        implication_type: "hierarchical".to_string(),
                        confidence: 0.9,
                        description: format!("'{}' implies '{}'", spec.question, general.question),
                    });
                }
            }
        }

        results
    }

    // ------------------------------------------------------------------
    // Wiring
    // ------------------------------------------------------------------

    /// Wire discovered implications into a CorrelationStrategy.
    pub fn wire_to_strategy(
        &self,
        implications: &[Implication],
        strategy: &mut CorrelationStrategy,
    ) -> usize {
        let mut count = 0;
        for imp in implications {
            strategy.add_implication(&imp.source_id, &imp.target_id, &imp.description);
            count += 1;
        }
        info!(count = count, "discovery.wired");
        count
    }
}

impl Default for ImplicationDiscovery {
    fn default() -> Self {
        Self::new(0.50)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str, question: &str, category: &str, yes_price: f64) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: question.to_string(),
            yes_price,
            no_price: 1.0 - yes_price,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: category.to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    // --- Text similarity ---

    #[test]
    fn test_text_similarity_identical() {
        let sim = text_similarity("Will it rain tomorrow", "Will it rain tomorrow");
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_text_similarity_empty() {
        assert_eq!(text_similarity("", "hello"), 0.0);
    }

    // --- Event groups ---

    #[test]
    fn test_event_groups_by_category() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "Q1?", "crypto", 0.5),
            make_market("m2", "Q2?", "crypto", 0.5),
            make_market("m3", "Q3?", "politics", 0.5),
        ];
        let groups = discovery.discover_event_groups(&markets);
        assert!(!groups.is_empty());
        // crypto group should have m1 and m2
        let crypto_group = groups.iter().find(|g| {
            g.markets.contains(&"m1".to_string()) && g.markets.contains(&"m2".to_string())
        });
        assert!(crypto_group.is_some());
    }

    #[test]
    fn test_event_groups_no_category() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "Q1?", "", 0.5),
            make_market("m2", "Q2?", "", 0.5),
        ];
        let groups = discovery.discover_event_groups(&markets);
        assert!(groups.is_empty());
    }

    // --- Text similarity groups ---

    #[test]
    fn test_text_similarity_groups() {
        let discovery = ImplicationDiscovery::new(0.50);
        let markets = vec![
            make_market("m1", "Bitcoin price 100k target", "crypto", 0.5),
            make_market("m2", "Bitcoin price 100k target December", "crypto", 0.5),
            make_market("m3", "Will ETH flip BTC?", "crypto", 0.3),
        ];
        let groups = discovery.discover_text_similarity_groups(&markets);
        // m1 and m2 should be grouped (high similarity)
        let found = groups.iter().any(|g| {
            g.markets.contains(&"m1".to_string()) && g.markets.contains(&"m2".to_string())
        });
        assert!(found);
    }

    // --- Condition links ---

    #[test]
    fn test_condition_links() {
        let discovery = ImplicationDiscovery::default();
        let mut m1 = make_market("m1", "Q1?", "", 0.5);
        m1.metadata
            .insert("token_ids".to_string(), serde_json::json!(["token-abc"]));
        let mut m2 = make_market("m2", "Q2?", "", 0.5);
        m2.metadata
            .insert("token_ids".to_string(), serde_json::json!(["token-abc"]));
        let groups = discovery.discover_condition_links(&[m1, m2]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].markets.len(), 2);
    }

    // --- Discover (merged) ---

    #[test]
    fn test_discover_merges_groups() {
        let discovery = ImplicationDiscovery::new(0.60);
        let markets = vec![
            make_market("m1", "Will Bitcoin reach 100k?", "crypto", 0.5),
            make_market("m2", "Will Bitcoin reach 100k by December?", "crypto", 0.5),
        ];
        let merged = discovery.discover(&markets);
        assert!(!merged.is_empty());
        // m1 and m2 should be in the same merged group
        let found = merged.iter().any(|g| {
            g.markets.contains(&"m1".to_string()) && g.markets.contains(&"m2".to_string())
        });
        assert!(found);
    }

    #[test]
    fn test_discover_empty() {
        let discovery = ImplicationDiscovery::default();
        let merged = discovery.discover(&[]);
        assert!(merged.is_empty());
    }

    // --- Mutual exclusion ---

    #[test]
    fn test_mutual_exclusion_detection() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "Team A wins?", "sports", 0.6),
            make_market("m2", "Team B wins?", "sports", 0.6),
        ];
        let groups = vec![MarketGroup {
            group_id: "test".to_string(),
            markets: vec!["m1".to_string(), "m2".to_string()],
            group_type: "event".to_string(),
            description: String::new(),
        }];
        let implications = discovery.infer_implications(&markets, &groups);
        let me: Vec<_> = implications
            .iter()
            .filter(|i| i.implication_type == "mutual_exclusion")
            .collect();
        assert_eq!(me.len(), 1);
        // price_sum = 1.2 > 1.0, confidence = (1.2-1.0)/0.5 = 0.4
        assert!((me[0].confidence - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_no_mutual_exclusion_when_sum_below_one() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "Team A wins?", "sports", 0.3),
            make_market("m2", "Team B wins?", "sports", 0.3),
        ];
        let groups = vec![MarketGroup {
            group_id: "test".to_string(),
            markets: vec!["m1".to_string(), "m2".to_string()],
            group_type: "event".to_string(),
            description: String::new(),
        }];
        let implications = discovery.infer_implications(&markets, &groups);
        let me: Vec<_> = implications
            .iter()
            .filter(|i| i.implication_type == "mutual_exclusion")
            .collect();
        assert!(me.is_empty());
    }

    // --- Hierarchical ---

    #[test]
    fn test_hierarchical_detection() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "Team wins championship", "sports", 0.3),
            make_market("m2", "Team wins division", "sports", 0.5),
        ];
        let groups = vec![MarketGroup {
            group_id: "test".to_string(),
            markets: vec!["m1".to_string(), "m2".to_string()],
            group_type: "event".to_string(),
            description: String::new(),
        }];
        let implications = discovery.infer_implications(&markets, &groups);
        let hier: Vec<_> = implications
            .iter()
            .filter(|i| i.implication_type == "hierarchical")
            .collect();
        assert!(!hier.is_empty());
    }

    // --- Wire to strategy ---

    #[test]
    fn test_wire_to_strategy() {
        let discovery = ImplicationDiscovery::default();
        let implications = vec![
            Implication {
                source_id: "A".to_string(),
                target_id: "B".to_string(),
                implication_type: "subset".to_string(),
                confidence: 0.8,
                description: "test".to_string(),
            },
            Implication {
                source_id: "C".to_string(),
                target_id: "D".to_string(),
                implication_type: "hierarchical".to_string(),
                confidence: 0.9,
                description: "test2".to_string(),
            },
        ];
        let mut cs = CorrelationStrategy::new();
        let count = discovery.wire_to_strategy(&implications, &mut cs);
        assert_eq!(count, 2);
    }

    // --- Subset detection ---

    #[test]
    fn test_subset_detection() {
        let discovery = ImplicationDiscovery::default();
        let markets = vec![
            make_market("m1", "GDP growth over 3% by December", "econ", 0.4),
            make_market("m2", "GDP growth by December", "econ", 0.6),
        ];
        let groups = vec![MarketGroup {
            group_id: "test".to_string(),
            markets: vec!["m1".to_string(), "m2".to_string()],
            group_type: "event".to_string(),
            description: String::new(),
        }];
        let implications = discovery.infer_implications(&markets, &groups);
        let subsets: Vec<_> = implications
            .iter()
            .filter(|i| i.implication_type == "subset")
            .collect();
        // "over" is a subset marker; m1 is stronger version of m2
        assert!(!subsets.is_empty());
    }

    #[test]
    fn test_union_find_basic() {
        let mut uf = UnionFind::new();
        uf.union("a", "b");
        uf.union("b", "c");
        assert_eq!(uf.find("a"), uf.find("c"));

        let comps = uf.components();
        let group: Vec<_> = comps.values().find(|v| v.len() == 3).unwrap().clone();
        assert_eq!(group.len(), 3);
    }
}
