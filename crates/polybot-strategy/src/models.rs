//! Shared domain models used across the polybot strategy system.
//!
//! This is the Rust port of `python/models.py`. All monetary values use
//! `rust_decimal::Decimal` (never `f64`), timestamps use `chrono::DateTime<Utc>`,
//! and every struct derives `Serialize` + `Deserialize` for Redis/JSON round-trips.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

/// Side of an order (buy or sell).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Buy,
    Sell,
}

/// Type of order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrderType {
    Limit,
    Market,
}

/// Direction of a trading signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SignalDirection {
    Long,
    Short,
    Flat,
}

/// Market regime classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    LowVol,
    HighVol,
    Trending,
}

/// Action returned by the circuit breaker after evaluating a trade result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CircuitAction {
    Continue,
    Pause,
    Halt,
    Shutdown,
}

/// Confidence level for a signal or prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceLevel {
    Low,
    Medium,
    High,
    VeryHigh,
}

// ---------------------------------------------------------------------------
// Core models
// ---------------------------------------------------------------------------

/// Represents a single order to be placed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Order {
    pub market_id: String,
    pub side: Side,
    pub price: Decimal,
    pub quantity: Decimal,
    #[serde(default = "default_order_type")]
    pub order_type: OrderType,
    #[serde(default)]
    pub strategy: String,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

fn default_order_type() -> OrderType {
    OrderType::Limit
}

impl Order {
    /// Create a new order with sensible defaults.
    pub fn new(
        market_id: impl Into<String>,
        side: Side,
        price: Decimal,
        quantity: Decimal,
    ) -> Self {
        Self {
            market_id: market_id.into(),
            side,
            price,
            quantity,
            order_type: OrderType::Limit,
            strategy: String::new(),
            timestamp: Utc::now(),
            metadata: HashMap::new(),
        }
    }

    /// Builder: set the order type.
    pub fn with_order_type(mut self, order_type: OrderType) -> Self {
        self.order_type = order_type;
        self
    }

    /// Builder: set the strategy tag.
    pub fn with_strategy(mut self, strategy: impl Into<String>) -> Self {
        self.strategy = strategy.into();
        self
    }

    /// Builder: set a metadata key-value pair.
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

/// Trading signal emitted by a strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Signal {
    pub direction: SignalDirection,
    /// Strength in [0.0, 1.0].
    pub strength: f64,
    pub price: Decimal,
    pub quantity: Decimal,
    #[serde(default)]
    pub market_id: String,
    #[serde(default)]
    pub strategy: String,
    #[serde(default = "default_confidence")]
    pub confidence: ConfidenceLevel,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
}

fn default_confidence() -> ConfidenceLevel {
    ConfidenceLevel::Medium
}

/// Represents a prediction market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Market {
    pub market_id: String,
    pub question: String,
    pub yes_price: f64,
    pub no_price: f64,
    #[serde(default)]
    pub volume: f64,
    #[serde(default)]
    pub liquidity: f64,
    pub expiry: Option<DateTime<Utc>>,
    #[serde(default)]
    pub category: String,
    #[serde(default = "default_platform")]
    pub platform: String,
    /// Fee model for this market, derived from category.
    #[serde(default)]
    pub fee_category: polybot_core::types::FeeCategory,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

fn default_platform() -> String {
    "polymarket".to_string()
}

/// A single price level in the order book.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderbookLevel {
    pub price: Decimal,
    pub quantity: Decimal,
}

/// Snapshot of an order book for a given market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Orderbook {
    pub market_id: String,
    #[serde(default)]
    pub bids: Vec<OrderbookLevel>,
    #[serde(default)]
    pub asks: Vec<OrderbookLevel>,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
}

/// A single executed trade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trade {
    pub market_id: String,
    pub side: Side,
    pub price: Decimal,
    pub quantity: Decimal,
    #[serde(default)]
    pub fee: Decimal,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
    #[serde(default)]
    pub strategy: String,
}

/// Current position in a market.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    pub market_id: String,
    #[serde(default)]
    pub quantity: Decimal,
    #[serde(default)]
    pub avg_entry_price: Decimal,
    #[serde(default)]
    pub unrealized_pnl: Decimal,
    #[serde(default)]
    pub realized_pnl: Decimal,
    #[serde(default = "default_side")]
    pub side: Side,
}

fn default_side() -> Side {
    Side::Buy
}

/// Data for the late-window strategy evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowData {
    pub current_price: f64,
    pub open_price: f64,
    pub remaining_seconds: f64,
    #[serde(default = "default_epoch_duration")]
    pub epoch_duration_seconds: f64,
    #[serde(default)]
    pub volume: f64,
    #[serde(default)]
    pub market_id: String,
}

fn default_epoch_duration() -> f64 {
    60.0
}

/// Result from the AI / LLM analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AIPrediction {
    /// Probability in [0.0, 1.0].
    pub probability: f64,
    /// Confidence in [0.0, 1.0].
    pub confidence: f64,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub sources: Vec<String>,
}

/// Aggregated result from multiple LLM providers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsembleResult {
    #[serde(default)]
    pub probabilities: HashMap<String, f64>,
    #[serde(default)]
    pub weighted_median: f64,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub disagreement: f64,
}

/// Describes an arbitrage opportunity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArbOpportunity {
    #[serde(default)]
    pub market_ids: Vec<String>,
    #[serde(default)]
    pub expected_profit: Decimal,
    #[serde(default)]
    pub legs: Vec<Order>,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_confidence_f64")]
    pub confidence: f64,
}

fn default_confidence_f64() -> f64 {
    1.0
}

/// A market matched across platforms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedMarket {
    pub polymarket: Market,
    pub kalshi: Market,
    /// Similarity in [0.0, 1.0].
    pub similarity: f64,
}

/// A news item relevant to market analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsItem {
    pub title: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub source: String,
    #[serde(default = "Utc::now")]
    pub published: DateTime<Utc>,
    #[serde(default)]
    pub relevance_score: f64,
}

/// Generic strategy configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyConfig {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_max_position")]
    pub max_position: Decimal,
    #[serde(default)]
    pub params: HashMap<String, serde_json::Value>,
}

fn default_true() -> bool {
    true
}

fn default_max_position() -> Decimal {
    Decimal::new(1000, 0)
}

/// Results from a backtest run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestResult {
    #[serde(default)]
    pub strategy: String,
    #[serde(default)]
    pub trades: Vec<Trade>,
    #[serde(default)]
    pub pnl: Decimal,
    #[serde(default)]
    pub sharpe: f64,
    #[serde(default)]
    pub sortino: f64,
    #[serde(default)]
    pub max_drawdown: f64,
    #[serde(default)]
    pub win_rate: f64,
    #[serde(default)]
    pub profit_factor: f64,
    #[serde(default)]
    pub calmar: f64,
    #[serde(default)]
    pub total_fees: Decimal,
    #[serde(default)]
    pub equity_curve: Vec<f64>,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Best parameters found by optimizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestParams {
    #[serde(default)]
    pub params: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub n_trials: u32,
}

/// Result from one walk-forward fold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardResult {
    pub train_start: DateTime<Utc>,
    pub train_end: DateTime<Utc>,
    pub test_start: DateTime<Utc>,
    pub test_end: DateTime<Utc>,
    #[serde(default)]
    pub in_sample_sharpe: f64,
    #[serde(default)]
    pub out_of_sample_sharpe: f64,
    #[serde(default)]
    pub best_params: HashMap<String, serde_json::Value>,
}

/// Result from a time-series price forecast.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForecastResult {
    pub median: Vec<f64>,
    pub low: Vec<f64>,
    pub high: Vec<f64>,
    pub prediction_length: usize,
}

/// Open-High-Low-Close bar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OHLC {
    pub timestamp: DateTime<Utc>,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    #[serde(default)]
    pub volume: f64,
}

// ---------------------------------------------------------------------------
// Cross-crate conversions
// ---------------------------------------------------------------------------

/// Convert a `polybot_core::types::Market` into the strategy-layer `Market`.
///
/// The core `Market` is a bare-bones struct (id, condition_id, question, tokens,
/// active). The strategy `Market` is the richer type used by all 10 strategies.
/// Price, volume, and liquidity fields are set to neutral defaults because the
/// core type does not carry that data — callers should fill them from live
/// price feeds after conversion.
///
/// The strategy layer intentionally uses `f64` for yes_price / no_price (rather
/// than `Decimal`) because strategy and ML code performs heavy math (exp, log,
/// sigmoid, matrix ops) that would require constant f64<->Decimal round-trips.
/// Conversion to `Decimal` happens at the execution boundary.
impl From<polybot_core::types::Market> for Market {
    fn from(core: polybot_core::types::Market) -> Self {
        Market {
            market_id: core.id,
            question: core.question,
            yes_price: 0.5,
            no_price: 0.5,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            fee_category: polybot_core::types::FeeCategory::default(),
            platform: "polymarket".to_string(),
            metadata: HashMap::new(),
        }
    }
}

/// Convert a strategy `&Market` back into a `polybot_core::types::Market`.
///
/// Used when the execution layer needs a core `Market` (e.g., for order
/// routing). Fields that don't exist on the strategy Market (condition_id,
/// token addresses) are set to empty strings — the execution layer fills
/// them from its own lookup tables.
impl From<&Market> for polybot_core::types::Market {
    fn from(strat: &Market) -> Self {
        polybot_core::types::Market {
            id: strat.market_id.clone(),
            condition_id: String::new(),
            question: strat.question.clone(),
            outcome_yes_token: String::new(),
            outcome_no_token: String::new(),
            active: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_side_serde_roundtrip() {
        let json = serde_json::to_string(&Side::Buy).unwrap();
        assert_eq!(json, r#""buy""#);
        let back: Side = serde_json::from_str(&json).unwrap();
        assert_eq!(back, Side::Buy);

        let json = serde_json::to_string(&Side::Sell).unwrap();
        assert_eq!(json, r#""sell""#);
    }

    #[test]
    fn test_order_type_serde() {
        let json = serde_json::to_string(&OrderType::Limit).unwrap();
        assert_eq!(json, r#""limit""#);
        let json = serde_json::to_string(&OrderType::Market).unwrap();
        assert_eq!(json, r#""market""#);
    }

    #[test]
    fn test_signal_direction_serde() {
        assert_eq!(
            serde_json::to_string(&SignalDirection::Long).unwrap(),
            r#""long""#
        );
        assert_eq!(
            serde_json::to_string(&SignalDirection::Short).unwrap(),
            r#""short""#
        );
        assert_eq!(
            serde_json::to_string(&SignalDirection::Flat).unwrap(),
            r#""flat""#
        );
    }

    #[test]
    fn test_circuit_action_serde() {
        for (action, expected) in [
            (CircuitAction::Continue, r#""continue""#),
            (CircuitAction::Pause, r#""pause""#),
            (CircuitAction::Halt, r#""halt""#),
            (CircuitAction::Shutdown, r#""shutdown""#),
        ] {
            assert_eq!(serde_json::to_string(&action).unwrap(), expected);
        }
    }

    #[test]
    fn test_regime_serde() {
        assert_eq!(
            serde_json::to_string(&Regime::LowVol).unwrap(),
            r#""low_vol""#
        );
        assert_eq!(
            serde_json::to_string(&Regime::HighVol).unwrap(),
            r#""high_vol""#
        );
    }

    #[test]
    fn test_confidence_level_serde() {
        assert_eq!(
            serde_json::to_string(&ConfidenceLevel::VeryHigh).unwrap(),
            r#""very_high""#
        );
    }

    #[test]
    fn test_order_builder() {
        let order = Order::new("mkt-1", Side::Buy, dec!(0.50), dec!(10))
            .with_strategy("sub_dollar")
            .with_order_type(OrderType::Limit)
            .with_metadata("outcome".to_string(), serde_json::json!("NO"));

        assert_eq!(order.market_id, "mkt-1");
        assert_eq!(order.side, Side::Buy);
        assert_eq!(order.price, dec!(0.50));
        assert_eq!(order.quantity, dec!(10));
        assert_eq!(order.strategy, "sub_dollar");
        assert_eq!(order.order_type, OrderType::Limit);
        assert_eq!(order.metadata.get("outcome").unwrap(), "NO");
    }

    #[test]
    fn test_order_serde_roundtrip() {
        let order = Order::new("mkt-1", Side::Buy, dec!(0.50), dec!(10)).with_strategy("test");

        let json = serde_json::to_string(&order).unwrap();
        let back: Order = serde_json::from_str(&json).unwrap();
        assert_eq!(back.market_id, "mkt-1");
        assert_eq!(back.side, Side::Buy);
        assert_eq!(back.price, dec!(0.50));
        assert_eq!(back.quantity, dec!(10));
        assert_eq!(back.strategy, "test");
    }

    #[test]
    fn test_market_defaults() {
        let json = r#"{
            "market_id": "m1",
            "question": "Will X happen?",
            "yes_price": 0.6,
            "no_price": 0.4
        }"#;
        let market: Market = serde_json::from_str(json).unwrap();
        assert_eq!(market.platform, "polymarket");
        assert_eq!(market.volume, 0.0);
        assert_eq!(market.liquidity, 0.0);
        assert!(market.expiry.is_none());
    }

    #[test]
    fn test_position_defaults() {
        let json = r#"{"market_id": "m1"}"#;
        let pos: Position = serde_json::from_str(json).unwrap();
        assert_eq!(pos.quantity, Decimal::ZERO);
        assert_eq!(pos.avg_entry_price, Decimal::ZERO);
        assert_eq!(pos.side, Side::Buy);
    }

    #[test]
    fn test_strategy_config_defaults() {
        let json = r#"{"name": "test_strat"}"#;
        let cfg: StrategyConfig = serde_json::from_str(json).unwrap();
        assert!(cfg.enabled);
        assert_eq!(cfg.max_position, dec!(1000));
        assert!(cfg.params.is_empty());
    }

    #[test]
    fn test_backtest_result_defaults() {
        let json = "{}";
        let result: BacktestResult = serde_json::from_str(json).unwrap();
        assert_eq!(result.pnl, Decimal::ZERO);
        assert_eq!(result.sharpe, 0.0);
        assert!(result.trades.is_empty());
        assert!(result.equity_curve.is_empty());
    }

    #[test]
    fn test_forecast_result() {
        let fr = ForecastResult {
            median: vec![0.5, 0.6, 0.7],
            low: vec![0.4, 0.5, 0.6],
            high: vec![0.6, 0.7, 0.8],
            prediction_length: 3,
        };
        assert_eq!(fr.median.len(), 3);
        assert_eq!(fr.prediction_length, 3);
    }

    #[test]
    fn test_ohlc_serde_roundtrip() {
        let ohlc = OHLC {
            timestamp: Utc::now(),
            open: 100.0,
            high: 105.0,
            low: 99.0,
            close: 103.0,
            volume: 1000.0,
        };
        let json = serde_json::to_string(&ohlc).unwrap();
        let back: OHLC = serde_json::from_str(&json).unwrap();
        assert_eq!(back.open, 100.0);
        assert_eq!(back.close, 103.0);
    }

    #[test]
    fn test_arb_opportunity_defaults() {
        let json = "{}";
        let arb: ArbOpportunity = serde_json::from_str(json).unwrap();
        assert!(arb.market_ids.is_empty());
        assert_eq!(arb.expected_profit, Decimal::ZERO);
        assert!(arb.legs.is_empty());
        assert_eq!(arb.confidence, 1.0);
    }

    #[test]
    fn test_ensemble_result_defaults() {
        let json = "{}";
        let er: EnsembleResult = serde_json::from_str(json).unwrap();
        assert!(er.probabilities.is_empty());
        assert_eq!(er.weighted_median, 0.0);
    }

    #[test]
    fn test_ai_prediction() {
        let pred = AIPrediction {
            probability: 0.75,
            confidence: 0.8,
            reasoning: "Strong trend".to_string(),
            sources: vec!["groq".to_string(), "ollama".to_string()],
        };
        let json = serde_json::to_string(&pred).unwrap();
        let back: AIPrediction = serde_json::from_str(&json).unwrap();
        assert_eq!(back.probability, 0.75);
        assert_eq!(back.sources.len(), 2);
    }

    #[test]
    fn test_window_data_defaults() {
        let json = r#"{
            "current_price": 105.0,
            "open_price": 100.0,
            "remaining_seconds": 5.0
        }"#;
        let wd: WindowData = serde_json::from_str(json).unwrap();
        assert_eq!(wd.epoch_duration_seconds, 60.0);
        assert_eq!(wd.volume, 0.0);
        assert_eq!(wd.market_id, "");
    }

    #[test]
    fn test_best_params_defaults() {
        let json = "{}";
        let bp: BestParams = serde_json::from_str(json).unwrap();
        assert!(bp.params.is_empty());
        assert_eq!(bp.score, 0.0);
        assert_eq!(bp.n_trials, 0);
    }

    #[test]
    fn test_news_item() {
        let item = NewsItem {
            title: "Breaking news".to_string(),
            summary: String::new(),
            url: "https://example.com".to_string(),
            source: "reuters".to_string(),
            published: Utc::now(),
            relevance_score: 0.95,
        };
        let json = serde_json::to_string(&item).unwrap();
        let back: NewsItem = serde_json::from_str(&json).unwrap();
        assert_eq!(back.title, "Breaking news");
        assert_eq!(back.relevance_score, 0.95);
    }

    #[test]
    fn test_matched_market() {
        let poly = Market {
            market_id: "poly-1".to_string(),
            question: "Will X?".to_string(),
            yes_price: 0.6,
            no_price: 0.4,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            fee_category: polybot_core::types::FeeCategory::default(),
            platform: "polymarket".to_string(),
            metadata: HashMap::new(),
        };
        let kalshi = Market {
            market_id: "kalshi-1".to_string(),
            question: "Will X happen?".to_string(),
            yes_price: 0.65,
            no_price: 0.35,
            volume: 0.0,
            liquidity: 0.0,
            expiry: None,
            category: String::new(),
            fee_category: polybot_core::types::FeeCategory::default(),
            platform: "kalshi".to_string(),
            metadata: HashMap::new(),
        };
        let mm = MatchedMarket {
            polymarket: poly,
            kalshi,
            similarity: 0.92,
        };
        assert_eq!(mm.similarity, 0.92);
    }

    // ====================================================================
    // Cross-crate From conversion tests
    // ====================================================================

    #[test]
    fn test_from_core_market_to_strategy_market() {
        let core_market = polybot_core::types::Market {
            id: "0x1234".to_string(),
            condition_id: "cond-abc".to_string(),
            question: "Will BTC hit 100k?".to_string(),
            outcome_yes_token: "tok-yes".to_string(),
            outcome_no_token: "tok-no".to_string(),
            active: true,
        };

        let strat_market: Market = core_market.into();

        assert_eq!(strat_market.market_id, "0x1234");
        assert_eq!(strat_market.question, "Will BTC hit 100k?");
        assert_eq!(strat_market.yes_price, 0.5);
        assert_eq!(strat_market.no_price, 0.5);
        assert_eq!(strat_market.volume, 0.0);
        assert_eq!(strat_market.liquidity, 0.0);
        assert!(strat_market.expiry.is_none());
        assert_eq!(strat_market.category, "");
        assert_eq!(strat_market.platform, "polymarket");
        assert!(strat_market.metadata.is_empty());
    }

    #[test]
    fn test_from_strategy_market_ref_to_core_market() {
        let strat_market = Market {
            market_id: "mkt-42".to_string(),
            question: "Will it rain?".to_string(),
            yes_price: 0.7,
            no_price: 0.3,
            volume: 50_000.0,
            liquidity: 10_000.0,
            expiry: None,
            category: "weather".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            platform: "polymarket".to_string(),
            metadata: HashMap::new(),
        };

        let core_market: polybot_core::types::Market = (&strat_market).into();

        assert_eq!(core_market.id, "mkt-42");
        assert_eq!(core_market.question, "Will it rain?");
        assert_eq!(core_market.condition_id, "");
        assert_eq!(core_market.outcome_yes_token, "");
        assert_eq!(core_market.outcome_no_token, "");
        assert!(core_market.active);
    }

    #[test]
    fn test_roundtrip_core_to_strategy_and_back() {
        let original = polybot_core::types::Market {
            id: "roundtrip-id".to_string(),
            condition_id: "cond-123".to_string(),
            question: "Roundtrip test?".to_string(),
            outcome_yes_token: "yes-tok".to_string(),
            outcome_no_token: "no-tok".to_string(),
            active: true,
        };

        let strat: Market = original.into();
        let back: polybot_core::types::Market = (&strat).into();

        // id and question survive the roundtrip
        assert_eq!(back.id, "roundtrip-id");
        assert_eq!(back.question, "Roundtrip test?");
        // condition_id and token addresses are lost (strategy Market doesn't carry them)
        assert_eq!(back.condition_id, "");
        assert_eq!(back.outcome_yes_token, "");
        assert_eq!(back.outcome_no_token, "");
        assert!(back.active);
    }

    #[test]
    fn test_from_core_market_preserves_unicode_question() {
        let core_market = polybot_core::types::Market {
            id: "unicode-test".to_string(),
            condition_id: String::new(),
            question: "Will \u{1f4b0} Bitcoin moon? \u{1f680}".to_string(),
            outcome_yes_token: String::new(),
            outcome_no_token: String::new(),
            active: false,
        };

        let strat: Market = core_market.into();
        assert_eq!(strat.question, "Will \u{1f4b0} Bitcoin moon? \u{1f680}");
    }
}
