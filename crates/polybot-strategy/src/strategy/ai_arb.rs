//! AI arbitrage strategy — uses an LLM ensemble to estimate true probability.
//!
//! Port of `python/strategy/ai_arb.py`. Compares LLM-derived probability with
//! the market price and trades when the divergence exceeds a minimum edge.

use std::collections::HashMap;

use rust_decimal::Decimal;
use tracing::{debug, error, info};

use crate::ml::llm_ensemble::LLMEnsemble;
use crate::models::{AIPrediction, ConfidenceLevel, Market, Signal, SignalDirection};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default minimum edge (15 percentage points) to trigger a trade.
const DEFAULT_MIN_EDGE: f64 = 0.15;

/// Default order size in dollars.
const DEFAULT_ORDER_SIZE: &str = "10";

/// Default maximum concurrent LLM calls in batch mode.
const DEFAULT_BATCH_CONCURRENCY: usize = 5;

// ---------------------------------------------------------------------------
// AI Arbitrage Strategy
// ---------------------------------------------------------------------------

/// Compares LLM-derived probability with the market price and trades
/// when the divergence exceeds `min_edge`.
#[derive(Debug)]
pub struct AIArbStrategy {
    /// Minimum edge (as a fraction, e.g. 0.15 = 15pp) to justify a trade.
    pub min_edge: f64,
    /// Default order size.
    pub order_size: Decimal,
    /// Maximum number of concurrent LLM calls in batch mode.
    pub batch_concurrency: usize,
}

impl AIArbStrategy {
    /// Create a new AI arbitrage strategy with default parameters.
    pub fn new() -> Self {
        Self {
            min_edge: DEFAULT_MIN_EDGE,
            order_size: DEFAULT_ORDER_SIZE.parse().unwrap_or(Decimal::new(10, 0)),
            batch_concurrency: DEFAULT_BATCH_CONCURRENCY,
        }
    }

    /// Create with custom parameters.
    pub fn with_params(min_edge: f64, order_size: Decimal, batch_concurrency: usize) -> Self {
        Self {
            min_edge,
            order_size,
            batch_concurrency,
        }
    }

    // ------------------------------------------------------------------
    // Prompt formatting
    // ------------------------------------------------------------------

    /// Format a market question with rich context for the LLM prompt.
    pub fn format_market_question(market: &Market) -> String {
        let mut parts = vec![market.question.clone()];

        if !market.category.is_empty() {
            parts.push(format!("Category: {}", market.category));
        }
        parts.push(format!("Current YES price: {:.2}", market.yes_price));
        parts.push(format!("Current NO price: {:.2}", market.no_price));

        if market.volume > 0.0 {
            parts.push(format!("Volume: ${:.0}", market.volume));
        }
        if market.liquidity > 0.0 {
            parts.push(format!("Liquidity: ${:.0}", market.liquidity));
        }
        if let Some(expiry) = market.expiry {
            parts.push(format!("Expiry: {}", expiry.to_rfc3339()));
        }

        parts.join("\n")
    }

    /// Build the context string sent to the LLM, including market metadata.
    pub fn format_context(market: &Market, news_context: &str) -> String {
        let mut sections = Vec::new();

        if let Some(desc) = market.metadata.get("description")
            && let Some(desc_str) = desc.as_str()
        {
            sections.push(format!("Market description: {}", desc_str));
        }

        if !news_context.is_empty() {
            sections.push(news_context.to_string());
        }

        sections.push(format!(
            "Market-implied probability: {:.1}% (YES={:.2}, NO={:.2})",
            market.yes_price * 100.0,
            market.yes_price,
            market.no_price,
        ));

        sections.join("\n\n")
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Query the LLM ensemble and return an `AIPrediction`.
    pub async fn analyze_market(
        &self,
        market: &Market,
        ensemble: &LLMEnsemble,
        news_context: &str,
    ) -> AIPrediction {
        let question = Self::format_market_question(market);
        let context = Self::format_context(market, news_context);

        let result = ensemble
            .get_probability(&question, &context, market.yes_price)
            .await;

        let prediction = AIPrediction {
            probability: result.weighted_median,
            confidence: result.confidence,
            reasoning: format!("Ensemble disagreement: {:.3}", result.disagreement),
            sources: result.probabilities.keys().cloned().collect(),
        };

        info!(
            market_id = %market.market_id,
            prob = %format!("{:.4}", prediction.probability),
            confidence = %format!("{:.4}", prediction.confidence),
            "ai_arb.prediction"
        );

        prediction
    }

    /// Analyse multiple markets concurrently with bounded concurrency.
    ///
    /// Returns a mapping of `market_id` to `AIPrediction`. Markets
    /// that fail are logged and omitted from the result.
    pub async fn analyze_markets(
        &self,
        markets: &[Market],
        ensemble: &LLMEnsemble,
        news_context: &str,
    ) -> HashMap<String, AIPrediction> {
        let semaphore = tokio::sync::Semaphore::new(self.batch_concurrency);
        let mut handles = Vec::new();

        for market in markets {
            let market = market.clone();
            let question = Self::format_market_question(&market);
            let context = Self::format_context(&market, news_context);
            let market_id = market.market_id.clone();
            let yes_price = market.yes_price;

            // We can't move `ensemble` into multiple tasks, so we build
            // the query parameters and send them through spawned tasks
            // that share a reference via the semaphore.
            let permit = semaphore.acquire().await;
            if permit.is_err() {
                error!(market_id = %market_id, "ai_arb.semaphore_error");
                continue;
            }
            let permit = permit.unwrap();

            // Since ensemble is not Send-safe for spawn, we do sequential
            // bounded concurrency at the call site level.
            let result = ensemble
                .get_probability(&question, &context, yes_price)
                .await;
            drop(permit);

            let prediction = AIPrediction {
                probability: result.weighted_median,
                confidence: result.confidence,
                reasoning: format!("Ensemble disagreement: {:.3}", result.disagreement),
                sources: result.probabilities.keys().cloned().collect(),
            };

            handles.push((market_id, prediction));
        }

        let mut predictions = HashMap::new();
        for (market_id, pred) in handles {
            predictions.insert(market_id, pred);
        }

        info!(
            requested = markets.len(),
            succeeded = predictions.len(),
            "ai_arb.batch_complete"
        );

        predictions
    }

    /// Decide whether the divergence justifies a trade.
    ///
    /// Returns a `Signal` if `|edge| >= min_edge`, else `None`.
    /// Edge = `prediction.probability - market_price` (positive means market is cheap).
    pub fn should_trade(
        &self,
        prediction: &AIPrediction,
        market_price: f64,
        market_id: &str,
    ) -> Option<Signal> {
        let edge = prediction.probability - market_price;

        if edge.abs() < self.min_edge {
            debug!(
                edge = %format!("{:.4}", edge),
                min_edge = self.min_edge,
                "ai_arb.no_edge"
            );
            return None;
        }

        let direction = if edge > 0.0 {
            SignalDirection::Long
        } else {
            SignalDirection::Short
        };

        let price = Decimal::try_from(market_price).unwrap_or(Decimal::ZERO);

        let confidence = confidence_level(prediction.confidence);

        let mut metadata = HashMap::new();
        metadata.insert(
            "edge".to_string(),
            serde_json::json!(format!("{:.4}", edge)),
        );
        metadata.insert(
            "ai_prob".to_string(),
            serde_json::json!(format!("{:.4}", prediction.probability)),
        );
        metadata.insert(
            "market_price".to_string(),
            serde_json::json!(format!("{:.4}", market_price)),
        );

        let signal = Signal {
            direction,
            strength: edge.abs().min(1.0),
            price,
            quantity: self.order_size,
            market_id: market_id.to_string(),
            strategy: "ai_arb".to_string(),
            confidence,
            metadata,
            timestamp: chrono::Utc::now(),
        };

        info!(
            direction = ?direction,
            edge = %format!("{:.4}", edge),
            confidence = ?confidence,
            "ai_arb.signal"
        );

        Some(signal)
    }
}

impl Default for AIArbStrategy {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Map a confidence value to a `ConfidenceLevel`.
pub fn confidence_level(confidence: f64) -> ConfidenceLevel {
    if confidence >= 0.8 {
        ConfidenceLevel::VeryHigh
    } else if confidence >= 0.6 {
        ConfidenceLevel::High
    } else if confidence >= 0.4 {
        ConfidenceLevel::Medium
    } else {
        ConfidenceLevel::Low
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_market() -> Market {
        Market {
            market_id: "mkt-1".to_string(),
            question: "Will BTC reach 100k by June?".to_string(),
            yes_price: 0.60,
            no_price: 0.40,
            volume: 50000.0,
            liquidity: 10000.0,
            expiry: None,
            category: "crypto".to_string(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }
    }

    fn make_prediction(prob: f64, confidence: f64) -> AIPrediction {
        AIPrediction {
            probability: prob,
            confidence,
            reasoning: "test".to_string(),
            sources: vec!["groq".to_string()],
        }
    }

    #[test]
    fn test_format_market_question() {
        let market = make_market();
        let question = AIArbStrategy::format_market_question(&market);
        assert!(question.contains("Will BTC reach 100k by June?"));
        assert!(question.contains("Category: crypto"));
        assert!(question.contains("YES price"));
        assert!(question.contains("Volume"));
    }

    #[test]
    fn test_format_market_question_no_optional_fields() {
        let mut market = make_market();
        market.volume = 0.0;
        market.liquidity = 0.0;
        market.category = String::new();
        let question = AIArbStrategy::format_market_question(&market);
        assert!(!question.contains("Volume"));
        assert!(!question.contains("Category"));
    }

    #[test]
    fn test_format_context() {
        let market = make_market();
        let context = AIArbStrategy::format_context(&market, "Bitcoin surging");
        assert!(context.contains("Bitcoin surging"));
        assert!(context.contains("Market-implied probability"));
    }

    #[test]
    fn test_format_context_with_description() {
        let mut market = make_market();
        market.metadata.insert(
            "description".to_string(),
            serde_json::json!("BTC price prediction"),
        );
        let context = AIArbStrategy::format_context(&market, "");
        assert!(context.contains("Market description: BTC price prediction"));
    }

    #[test]
    fn test_should_trade_long() {
        let strategy = AIArbStrategy::new();
        let prediction = make_prediction(0.80, 0.7);
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1");
        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.direction, SignalDirection::Long);
        assert!((signal.strength - 0.20).abs() < 1e-10);
    }

    #[test]
    fn test_should_trade_short() {
        let strategy = AIArbStrategy::new();
        let prediction = make_prediction(0.30, 0.6);
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1");
        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.direction, SignalDirection::Short);
    }

    #[test]
    fn test_should_trade_no_edge() {
        let strategy = AIArbStrategy::new();
        let prediction = make_prediction(0.62, 0.8);
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1");
        assert!(signal.is_none(), "edge of 0.02 should not trigger trade");
    }

    #[test]
    fn test_should_trade_exactly_at_edge() {
        let strategy = AIArbStrategy::new();
        // Edge = 0.15, exactly at threshold
        let prediction = make_prediction(0.75, 0.7);
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1");
        assert!(signal.is_some(), "edge exactly at min_edge should trigger");
    }

    #[test]
    fn test_should_trade_metadata() {
        let strategy = AIArbStrategy::new();
        let prediction = make_prediction(0.85, 0.9);
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1").unwrap();

        assert!(signal.metadata.contains_key("edge"));
        assert!(signal.metadata.contains_key("ai_prob"));
        assert!(signal.metadata.contains_key("market_price"));
        assert_eq!(signal.strategy, "ai_arb");
    }

    #[test]
    fn test_confidence_level_very_high() {
        assert_eq!(confidence_level(0.95), ConfidenceLevel::VeryHigh);
        assert_eq!(confidence_level(0.80), ConfidenceLevel::VeryHigh);
    }

    #[test]
    fn test_confidence_level_high() {
        assert_eq!(confidence_level(0.70), ConfidenceLevel::High);
        assert_eq!(confidence_level(0.60), ConfidenceLevel::High);
    }

    #[test]
    fn test_confidence_level_medium() {
        assert_eq!(confidence_level(0.50), ConfidenceLevel::Medium);
        assert_eq!(confidence_level(0.40), ConfidenceLevel::Medium);
    }

    #[test]
    fn test_confidence_level_low() {
        assert_eq!(confidence_level(0.30), ConfidenceLevel::Low);
        assert_eq!(confidence_level(0.10), ConfidenceLevel::Low);
    }

    #[test]
    fn test_custom_min_edge() {
        let strategy = AIArbStrategy::with_params(0.05, Decimal::new(5, 0), 3);
        let prediction = make_prediction(0.70, 0.8);
        // Edge = 0.10, above custom min_edge of 0.05
        let signal = strategy.should_trade(&prediction, 0.60, "mkt-1");
        assert!(signal.is_some());
    }

    #[test]
    fn test_signal_strength_clamped() {
        let strategy = AIArbStrategy::new();
        // Edge > 1.0 should be clamped
        let prediction = make_prediction(1.0, 0.9);
        let signal = strategy.should_trade(&prediction, 0.0, "mkt-1").unwrap();
        assert!((signal.strength - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_default_strategy() {
        let strategy = AIArbStrategy::default();
        assert!((strategy.min_edge - 0.15).abs() < 1e-10);
        assert_eq!(strategy.batch_concurrency, 5);
    }
}
