//! Cross-platform arbitrage -- compares equivalent markets on Polymarket and Kalshi.
//!
//! Port of `python/strategy/cross_platform.py`.

use std::collections::HashMap;

use rust_decimal::Decimal;
use tracing::info;

use crate::models::{
    ArbOpportunity, ConfidenceLevel, Market, MatchedMarket, Order, OrderType, Side, Signal,
    SignalDirection,
};

const MATCH_THRESHOLD: f64 = 0.60;
const MIN_DIVERGENCE: f64 = 0.05;

/// Jaccard similarity on lowered word tokens.
pub fn text_similarity(a: &str, b: &str) -> f64 {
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
// Kalshi API client (basic read-only)
// ---------------------------------------------------------------------------

/// Lightweight Kalshi API client for market listing and price fetching.
///
/// Uses the public v2 REST API.  Only read-only endpoints are
/// implemented (no auth / trading).
#[derive(Debug)]
pub struct KalshiClient {
    pub base_url: String,
    client: reqwest::Client,
}

impl KalshiClient {
    const DEFAULT_BASE_URL: &'static str = "https://api.elections.kalshi.com/trade-api/v2";

    pub fn new(base_url: Option<&str>, client: Option<reqwest::Client>) -> Self {
        Self {
            base_url: base_url
                .unwrap_or(Self::DEFAULT_BASE_URL)
                .trim_end_matches('/')
                .to_string(),
            client: client.unwrap_or_else(|| {
                reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(15))
                    .build()
                    .unwrap_or_default()
            }),
        }
    }

    /// Fetch active Kalshi markets and convert to Market models.
    pub async fn list_markets(
        &self,
        limit: u32,
        status: &str,
        cursor: Option<&str>,
    ) -> Result<Vec<Market>, reqwest::Error> {
        let mut params = vec![("limit", limit.to_string()), ("status", status.to_string())];
        if let Some(c) = cursor {
            params.push(("cursor", c.to_string()));
        }

        let resp = self
            .client
            .get(format!("{}/markets", self.base_url))
            .query(&params)
            .send()
            .await?;
        let resp = resp.error_for_status()?;
        let data: serde_json::Value = resp.json().await?;

        let mut markets = Vec::new();
        if let Some(market_list) = data.get("markets").and_then(|v| v.as_array()) {
            for m in market_list {
                let yes_price = m.get("yes_ask").and_then(|v| v.as_f64()).unwrap_or(0.0) / 100.0;
                let no_price = m.get("no_ask").and_then(|v| v.as_f64()).unwrap_or(0.0) / 100.0;
                markets.push(Market {
                    market_id: m
                        .get("ticker")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    question: m
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    yes_price,
                    no_price,
                    volume: m.get("volume").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    liquidity: 0.0,
                    expiry: None,
                    category: m
                        .get("category")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    platform: "kalshi".to_string(),
                    fee_category: polybot_core::types::FeeCategory::default(),
                    metadata: HashMap::new(),
                });
            }
        }

        info!(count = markets.len(), "kalshi.list_markets");
        Ok(markets)
    }

    /// Fetch a single Kalshi market by ticker.
    pub async fn get_market(&self, ticker: &str) -> Result<Option<Market>, reqwest::Error> {
        let resp = self
            .client
            .get(format!("{}/markets/{}", self.base_url, ticker))
            .send()
            .await?;
        let resp = resp.error_for_status()?;
        let data: serde_json::Value = resp.json().await?;

        let m = match data.get("market") {
            Some(m) => m,
            None => return Ok(None),
        };

        let yes_price = m.get("yes_ask").and_then(|v| v.as_f64()).unwrap_or(0.0) / 100.0;
        let no_price = m.get("no_ask").and_then(|v| v.as_f64()).unwrap_or(0.0) / 100.0;

        Ok(Some(Market {
            market_id: m
                .get("ticker")
                .and_then(|v| v.as_str())
                .unwrap_or(ticker)
                .to_string(),
            question: m
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            yes_price,
            no_price,
            volume: m.get("volume").and_then(|v| v.as_f64()).unwrap_or(0.0),
            liquidity: 0.0,
            expiry: None,
            category: m
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            platform: "kalshi".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }))
    }
}

impl Default for KalshiClient {
    fn default() -> Self {
        Self::new(None, None)
    }
}

// ---------------------------------------------------------------------------
// Strategy
// ---------------------------------------------------------------------------

/// Compare equivalent markets across Polymarket and Kalshi.
///
/// When the combined cost of buying YES on one platform and YES on the
/// other sums to less than $1.00 an arbitrage exists.
#[derive(Debug)]
pub struct CrossPlatformStrategy {
    pub match_threshold: f64,
    pub min_profit: Decimal,
    pub min_divergence: f64,
    polymarket_markets: Vec<Market>,
    kalshi_markets: Vec<Market>,
}

impl CrossPlatformStrategy {
    pub fn new(match_threshold: f64, min_profit: Decimal, min_divergence: f64) -> Self {
        Self {
            match_threshold,
            min_profit,
            min_divergence,
            polymarket_markets: Vec::new(),
            kalshi_markets: Vec::new(),
        }
    }

    /// Load market lists from both platforms.
    pub fn load_markets(&mut self, polymarket: Vec<Market>, kalshi: Vec<Market>) {
        self.polymarket_markets = polymarket;
        self.kalshi_markets = kalshi;
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Find pairs of markets across platforms that refer to the same event.
    pub fn match_markets(&self) -> Vec<MatchedMarket> {
        let mut matched = Vec::new();

        for pm in &self.polymarket_markets {
            let mut best_sim = 0.0_f64;
            let mut best_kalshi: Option<&Market> = None;

            for km in &self.kalshi_markets {
                let sim = text_similarity(&pm.question, &km.question);
                if sim > best_sim {
                    best_sim = sim;
                    best_kalshi = Some(km);
                }
            }

            if let Some(kalshi) = best_kalshi
                && best_sim >= self.match_threshold
            {
                matched.push(MatchedMarket {
                    polymarket: pm.clone(),
                    kalshi: kalshi.clone(),
                    similarity: (best_sim * 10000.0).round() / 10000.0,
                });
                info!(
                    poly_id = pm.market_id.as_str(),
                    kalshi_id = kalshi.market_id.as_str(),
                    similarity = format!("{:.4}", best_sim).as_str(),
                    "cross_platform.matched"
                );
            }
        }

        matched
    }

    /// Check a matched pair for arbitrage.
    pub fn find_arb(&self, matched: &MatchedMarket) -> Option<ArbOpportunity> {
        let poly_yes = Decimal::try_from(matched.polymarket.yes_price).unwrap_or(Decimal::ZERO);
        let kalshi_yes = Decimal::try_from(matched.kalshi.yes_price).unwrap_or(Decimal::ZERO);

        let one = Decimal::ONE;
        // Scenario 1: buy YES on Polymarket, buy NO on Kalshi
        let cost_1 = poly_yes + (one - kalshi_yes);
        // Scenario 2: buy NO on Polymarket, buy YES on Kalshi
        let cost_2 = (one - poly_yes) + kalshi_yes;

        let best_cost = cost_1.min(cost_2);
        if best_cost >= one - self.min_profit {
            return None;
        }

        let profit = (one - best_cost).round_dp(4);

        let legs = if cost_1 <= cost_2 {
            vec![
                Order::new(
                    &matched.polymarket.market_id,
                    Side::Buy,
                    poly_yes,
                    Decimal::ONE,
                )
                .with_order_type(OrderType::Limit)
                .with_strategy("cross_platform")
                .with_metadata("platform".to_string(), serde_json::json!("polymarket"))
                .with_metadata("outcome".to_string(), serde_json::json!("YES")),
                Order::new(
                    &matched.kalshi.market_id,
                    Side::Buy,
                    one - kalshi_yes,
                    Decimal::ONE,
                )
                .with_order_type(OrderType::Limit)
                .with_strategy("cross_platform")
                .with_metadata("platform".to_string(), serde_json::json!("kalshi"))
                .with_metadata("outcome".to_string(), serde_json::json!("NO")),
            ]
        } else {
            vec![
                Order::new(
                    &matched.polymarket.market_id,
                    Side::Buy,
                    one - poly_yes,
                    Decimal::ONE,
                )
                .with_order_type(OrderType::Limit)
                .with_strategy("cross_platform")
                .with_metadata("platform".to_string(), serde_json::json!("polymarket"))
                .with_metadata("outcome".to_string(), serde_json::json!("NO")),
                Order::new(
                    &matched.kalshi.market_id,
                    Side::Buy,
                    kalshi_yes,
                    Decimal::ONE,
                )
                .with_order_type(OrderType::Limit)
                .with_strategy("cross_platform")
                .with_metadata("platform".to_string(), serde_json::json!("kalshi"))
                .with_metadata("outcome".to_string(), serde_json::json!("YES")),
            ]
        };

        let opp = ArbOpportunity {
            market_ids: vec![
                matched.polymarket.market_id.clone(),
                matched.kalshi.market_id.clone(),
            ],
            expected_profit: profit,
            legs,
            description: format!(
                "Cross-platform arb: combined cost {:.4} < 1.00. Profit: {:.4}",
                best_cost, profit
            ),
            confidence: 1.0,
        };

        info!(
            poly_id = matched.polymarket.market_id.as_str(),
            kalshi_id = matched.kalshi.market_id.as_str(),
            profit = %profit,
            "cross_platform.arb"
        );

        Some(opp)
    }

    /// Generate a trading signal when cross-platform price divergence
    /// exceeds `min_divergence`.
    pub fn generate_signal(&self, matched: &MatchedMarket) -> Option<Signal> {
        let poly_yes = matched.polymarket.yes_price;
        let kalshi_yes = matched.kalshi.yes_price;
        let divergence = poly_yes - kalshi_yes;

        if divergence.abs() < self.min_divergence {
            return None;
        }

        let direction = if divergence > 0.0 {
            SignalDirection::Short
        } else {
            SignalDirection::Long
        };
        let market_id = matched.polymarket.market_id.clone();

        let strength = (divergence.abs() / 0.20).min(1.0);

        let conf = if strength >= 0.8 {
            ConfidenceLevel::VeryHigh
        } else if strength >= 0.6 {
            ConfidenceLevel::High
        } else if strength >= 0.4 {
            ConfidenceLevel::Medium
        } else {
            ConfidenceLevel::Low
        };

        let price =
            Decimal::try_from((poly_yes * 10000.0).round() / 10000.0).unwrap_or(Decimal::ZERO);

        let signal = Signal {
            direction,
            strength,
            price,
            quantity: Decimal::ONE,
            market_id,
            strategy: "cross_platform".to_string(),
            confidence: conf,
            metadata: [
                (
                    "poly_yes".to_string(),
                    serde_json::json!((poly_yes * 10000.0).round() / 10000.0),
                ),
                (
                    "kalshi_yes".to_string(),
                    serde_json::json!((kalshi_yes * 10000.0).round() / 10000.0),
                ),
                (
                    "divergence".to_string(),
                    serde_json::json!((divergence * 10000.0).round() / 10000.0),
                ),
                (
                    "similarity".to_string(),
                    serde_json::json!(matched.similarity),
                ),
            ]
            .into_iter()
            .collect(),
            timestamp: chrono::Utc::now(),
        };

        info!(
            direction = ?direction,
            divergence = format!("{:.4}", divergence).as_str(),
            strength = format!("{:.4}", strength).as_str(),
            "cross_platform.signal"
        );

        Some(signal)
    }

    /// Match all loaded markets and generate signals for divergent pairs.
    pub fn scan_all(&self) -> Vec<Signal> {
        let matched_pairs = self.match_markets();
        let mut signals = Vec::new();
        for pair in &matched_pairs {
            if let Some(sig) = self.generate_signal(pair) {
                signals.push(sig);
            }
        }
        info!(
            matched = matched_pairs.len(),
            signals = signals.len(),
            "cross_platform.scan_complete"
        );
        signals
    }

    /// Fetch markets from Kalshi via the API client.
    pub async fn fetch_kalshi_markets(
        &mut self,
        client: &KalshiClient,
        limit: u32,
    ) -> Result<Vec<Market>, reqwest::Error> {
        let markets = client.list_markets(limit, "open", None).await?;
        self.kalshi_markets = markets.clone();
        Ok(markets)
    }
}

impl Default for CrossPlatformStrategy {
    fn default() -> Self {
        Self::new(MATCH_THRESHOLD, Decimal::new(1, 2), MIN_DIVERGENCE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market(market_id: &str, question: &str, yes_price: f64, platform: &str) -> Market {
        Market {
            market_id: market_id.to_string(),
            question: question.to_string(),
            yes_price,
            no_price: 1.0 - yes_price,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            platform: platform.to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    fn make_matched(
        poly_question: &str,
        poly_yes: f64,
        kalshi_question: &str,
        kalshi_yes: f64,
    ) -> MatchedMarket {
        MatchedMarket {
            polymarket: make_market("poly-1", poly_question, poly_yes, "polymarket"),
            kalshi: make_market("kalshi-1", kalshi_question, kalshi_yes, "kalshi"),
            similarity: 0.8,
        }
    }

    // --- Text similarity ---

    #[test]
    fn test_identical_strings() {
        let sim = text_similarity("Will it rain tomorrow", "Will it rain tomorrow");
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_no_overlap() {
        let sim = text_similarity("cats dogs", "fish birds");
        assert!((sim - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_partial_overlap() {
        let sim = text_similarity("Will it rain", "Will it snow");
        // tokens: {will, it, rain} vs {will, it, snow}
        // intersection = 2, union = 4 -> 0.5
        assert!((sim - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_case_insensitive() {
        let sim = text_similarity("WILL IT RAIN", "will it rain");
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_empty_string() {
        assert_eq!(text_similarity("", "hello"), 0.0);
        assert_eq!(text_similarity("hello", ""), 0.0);
        assert_eq!(text_similarity("", ""), 0.0);
    }

    // --- Market matching ---

    #[test]
    fn test_match_markets_finds_similar() {
        let mut strat = CrossPlatformStrategy::default();
        strat.load_markets(
            vec![make_market(
                "poly-1",
                "Will BTC reach 100k?",
                0.60,
                "polymarket",
            )],
            vec![make_market(
                "kalshi-1",
                "Will BTC reach 100k?",
                0.55,
                "kalshi",
            )],
        );
        let matched = strat.match_markets();
        assert_eq!(matched.len(), 1);
        assert!((matched[0].similarity - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_match_markets_no_match_below_threshold() {
        let mut strat = CrossPlatformStrategy::default();
        strat.load_markets(
            vec![make_market(
                "poly-1",
                "Will BTC reach 100k?",
                0.60,
                "polymarket",
            )],
            vec![make_market(
                "kalshi-1",
                "Federal Reserve interest rate decision",
                0.55,
                "kalshi",
            )],
        );
        let matched = strat.match_markets();
        assert!(matched.is_empty());
    }

    #[test]
    fn test_match_markets_empty() {
        let strat = CrossPlatformStrategy::default();
        assert!(strat.match_markets().is_empty());
    }

    // --- Arbitrage ---

    #[test]
    fn test_arb_when_combined_cost_below_one() {
        let strat = CrossPlatformStrategy::default();
        // cost_1 = 0.40 + (1 - 0.80) = 0.60
        // cost_2 = (1 - 0.40) + 0.80 = 1.40
        // best_cost = 0.60 < 0.99
        let matched = make_matched("Q?", 0.40, "Q?", 0.80);
        let arb = strat.find_arb(&matched);
        assert!(arb.is_some());
        let opp = arb.unwrap();
        assert!(opp.expected_profit > Decimal::ZERO);
    }

    #[test]
    fn test_no_arb_when_cost_near_one() {
        let strat = CrossPlatformStrategy::default();
        // cost_1 = 0.50 + (1 - 0.50) = 1.00
        // cost_2 = (1 - 0.50) + 0.50 = 1.00
        let matched = make_matched("Q?", 0.50, "Q?", 0.50);
        assert!(strat.find_arb(&matched).is_none());
    }

    #[test]
    fn test_arb_legs_strategy_tag() {
        let strat = CrossPlatformStrategy::default();
        let matched = make_matched("Q?", 0.30, "Q?", 0.90);
        let opp = strat.find_arb(&matched).unwrap();
        for leg in &opp.legs {
            assert_eq!(leg.strategy, "cross_platform");
        }
    }

    #[test]
    fn test_arb_legs_both_buys() {
        let strat = CrossPlatformStrategy::default();
        let matched = make_matched("Q?", 0.30, "Q?", 0.90);
        let opp = strat.find_arb(&matched).unwrap();
        for leg in &opp.legs {
            assert_eq!(leg.side, Side::Buy);
        }
    }

    #[test]
    fn test_arb_market_ids() {
        let strat = CrossPlatformStrategy::default();
        let matched = make_matched("Q?", 0.30, "Q?", 0.90);
        let opp = strat.find_arb(&matched).unwrap();
        assert!(opp.market_ids.contains(&"poly-1".to_string()));
        assert!(opp.market_ids.contains(&"kalshi-1".to_string()));
    }

    // --- Signal generation ---

    #[test]
    fn test_signal_when_divergence_exceeds_min() {
        let strat = CrossPlatformStrategy::default();
        // divergence = 0.60 - 0.40 = 0.20 > 0.05
        let matched = make_matched("Q?", 0.60, "Q?", 0.40);
        let sig = strat.generate_signal(&matched);
        assert!(sig.is_some());
        let sig = sig.unwrap();
        assert_eq!(sig.direction, SignalDirection::Short); // poly is higher
        assert_eq!(sig.strategy, "cross_platform");
    }

    #[test]
    fn test_signal_long_when_kalshi_higher() {
        let strat = CrossPlatformStrategy::default();
        // divergence = 0.40 - 0.60 = -0.20
        let matched = make_matched("Q?", 0.40, "Q?", 0.60);
        let sig = strat.generate_signal(&matched).unwrap();
        assert_eq!(sig.direction, SignalDirection::Long);
    }

    #[test]
    fn test_no_signal_when_divergence_small() {
        let strat = CrossPlatformStrategy::default();
        let matched = make_matched("Q?", 0.50, "Q?", 0.48);
        assert!(strat.generate_signal(&matched).is_none());
    }

    #[test]
    fn test_signal_strength_normalized() {
        let strat = CrossPlatformStrategy::default();
        // divergence = 0.10, strength = 0.10/0.20 = 0.5
        let matched = make_matched("Q?", 0.60, "Q?", 0.50);
        let sig = strat.generate_signal(&matched).unwrap();
        assert!((sig.strength - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_signal_strength_capped_at_one() {
        let strat = CrossPlatformStrategy::default();
        // divergence = 0.40, strength = 0.40/0.20 = 2.0 -> capped at 1.0
        let matched = make_matched("Q?", 0.80, "Q?", 0.40);
        let sig = strat.generate_signal(&matched).unwrap();
        assert!((sig.strength - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_signal_confidence_levels() {
        let strat = CrossPlatformStrategy::default();

        // strength 0.25 -> Low
        let m1 = make_matched("Q?", 0.55, "Q?", 0.50);
        let s1 = strat.generate_signal(&m1).unwrap();
        assert_eq!(s1.confidence, ConfidenceLevel::Low);

        // strength 0.5 -> Medium
        let m2 = make_matched("Q?", 0.60, "Q?", 0.50);
        let s2 = strat.generate_signal(&m2).unwrap();
        assert_eq!(s2.confidence, ConfidenceLevel::Medium);

        // strength 1.0 -> VeryHigh
        let m3 = make_matched("Q?", 0.80, "Q?", 0.40);
        let s3 = strat.generate_signal(&m3).unwrap();
        assert_eq!(s3.confidence, ConfidenceLevel::VeryHigh);
    }

    #[test]
    fn test_signal_metadata() {
        let strat = CrossPlatformStrategy::default();
        let matched = make_matched("Q?", 0.70, "Q?", 0.50);
        let sig = strat.generate_signal(&matched).unwrap();
        assert!(sig.metadata.contains_key("poly_yes"));
        assert!(sig.metadata.contains_key("kalshi_yes"));
        assert!(sig.metadata.contains_key("divergence"));
        assert!(sig.metadata.contains_key("similarity"));
    }

    // --- Scan all ---

    #[test]
    fn test_scan_all_end_to_end() {
        let mut strat = CrossPlatformStrategy::default();
        strat.load_markets(
            vec![
                make_market("poly-1", "Will BTC reach 100k?", 0.70, "polymarket"),
                make_market("poly-2", "Will ETH reach 5k?", 0.50, "polymarket"),
            ],
            vec![
                make_market("kalshi-1", "Will BTC reach 100k?", 0.50, "kalshi"),
                make_market("kalshi-2", "Will ETH reach 5k?", 0.48, "kalshi"),
            ],
        );
        let signals = strat.scan_all();
        // poly-1 vs kalshi-1: div = 0.20, signal generated
        // poly-2 vs kalshi-2: div = 0.02, no signal (below min_divergence)
        assert_eq!(signals.len(), 1);
    }

    #[test]
    fn test_default_values() {
        let strat = CrossPlatformStrategy::default();
        assert!((strat.match_threshold - 0.60).abs() < 1e-10);
        assert!((strat.min_divergence - 0.05).abs() < 1e-10);
    }
}
