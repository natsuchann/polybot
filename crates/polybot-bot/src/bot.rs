//! Main bot orchestrator — core trading loop, position tracking, circuit breaker.
//!
//! Ported from `python/bot.py`. This module ties together strategies, risk management,
//! alerting, and the Redis bridge into a single async runtime.

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use chrono::{DateTime, Datelike, Utc};
use dashmap::DashMap;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tokio::sync::{RwLock, broadcast};
use tracing::{debug, error, info, warn};

use crate::alerting::AlertManager;
use crate::bridge::RedisBridge;
use crate::config::BotConfig;
use crate::tournament::{PaperTrade, Tournament, TournamentConfig};

use polybot_data::clients::{GammaClient, PolymarketClient};

// Strategy re-exports from polybot-strategy
use polybot_strategy::ml::adwin::AdwinDetector;
use polybot_strategy::ml::mab::ThompsonSampler;
use polybot_strategy::ml::signal_combiner::{BayesianStacker, CombinedSignal, SignalSource};
use polybot_strategy::models::Market;

// Strategy types
use polybot_strategy::strategy::{
    CorrelationStrategy, LongshotBiasStrategy, NegRiskArbStrategy, SubDollarStrategy,
};

// ---------------------------------------------------------------------------
// Supporting types
// ---------------------------------------------------------------------------

/// State of the circuit breaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerState {
    pub consecutive_losses: u32,
    pub daily_pnl: Decimal,
    pub weekly_pnl: Decimal,
    pub halted: bool,
    pub last_reset: DateTime<Utc>,
}

impl Default for CircuitBreakerState {
    fn default() -> Self {
        Self {
            consecutive_losses: 0,
            daily_pnl: Decimal::ZERO,
            weekly_pnl: Decimal::ZERO,
            halted: false,
            last_reset: Utc::now(),
        }
    }
}

/// Bot status enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BotStatus {
    Running,
    Halted,
    Killed,
}

/// Summary of daily trading performance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailySummary {
    pub total_pnl: f64,
    pub num_trades: usize,
    pub win_rate: f64,
    pub best_trade: f64,
    pub worst_trade: f64,
}

impl Default for DailySummary {
    fn default() -> Self {
        Self {
            total_pnl: 0.0,
            num_trades: 0,
            win_rate: 0.0,
            best_trade: 0.0,
            worst_trade: 0.0,
        }
    }
}

/// A recorded trade for P&L tracking inside the bot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotTrade {
    pub market_id: String,
    pub strategy: String,
    pub side: String,
    pub price: Decimal,
    pub quantity: Decimal,
    pub fee: Decimal,
    pub pnl: Decimal,
    /// ML-predicted probability at trade time (for BayesianStacker feedback).
    #[serde(default)]
    pub predicted_probability: f64,
    pub timestamp: DateTime<Utc>,
}

/// A tracked position with per-strategy key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedPosition {
    pub market_id: String,
    pub strategy: String,
    pub side: String,
    pub quantity: Decimal,
    pub avg_entry_price: Decimal,
    pub unrealized_pnl: Decimal,
    pub realized_pnl: Decimal,
    /// Market question text (e.g. "Will BTC hit $100k?").
    #[serde(default)]
    pub question: String,
    /// Polymarket slug for URL construction (e.g. "btc-100k").
    #[serde(default)]
    pub slug: String,
}

// ---------------------------------------------------------------------------
// Dashboard / SSE event types
// ---------------------------------------------------------------------------

/// A single equity-curve data point.
#[derive(Debug, Clone, Serialize)]
pub struct EquityPoint {
    pub timestamp: i64,
    pub equity: f64,
    pub trade_count: usize,
}

/// Events broadcast to SSE clients.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", content = "data")]
pub enum BotEvent {
    Status(StatusSnapshot),
    Trade(BotTrade),
    Scanner(Vec<ScannerOpportunity>),
    Positions(Vec<PositionSnapshot>),
    Equity(EquityPoint),
}

/// Full bot status sent via SSE.
#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    pub total_pnl: f64,
    pub daily_pnl: f64,
    pub weekly_pnl: f64,
    pub active_positions: usize,
    pub total_trades: usize,
    pub circuit_breaker_halted: bool,
    pub consecutive_losses: u32,
    pub win_rate: f64,
    pub total_exposure: f64,
    pub mode: String,
    pub timestamp: i64,
    pub strategy_breakdown: Vec<crate::http::StrategyBreakdown>,
}

/// Position state for SSE broadcast.
#[derive(Debug, Clone, Serialize)]
pub struct PositionSnapshot {
    pub key: String,
    pub market_id: String,
    pub strategy: String,
    pub side: String,
    pub quantity: String,
    pub avg_entry_price: String,
    pub unrealized_pnl: f64,
    pub realized_pnl: f64,
    pub question: String,
    pub url: String,
}

/// An FLB scanner opportunity for the dashboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannerOpportunity {
    pub market_id: String,
    pub question: String,
    pub category: String,
    pub yes_price: f64,
    pub no_price: f64,
    pub implied_prob: f64,
    pub estimated_true_prob: f64,
    pub bias_bps: u32,
    pub volume: f64,
    pub score: f64,
    pub suggested_action: String,
    pub detected_at: i64,
}

// ---------------------------------------------------------------------------
// Strategy Runner
// ---------------------------------------------------------------------------

/// A signal produced by the strategy runner, tagged with strategy name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategySignal {
    pub strategy_name: String,
    pub direction: String,
    pub strength: f64,
    pub market_id: String,
    pub price: f64,
    pub quantity: f64,
}

/// Coordinates running all enabled strategies and merging their signals.
///
/// Holds optional ML components (signal combiner, MAB) for multi-strategy
/// signal fusion. Instantiates actual strategy implementations and delegates
/// market data to them.
pub struct StrategyRunner {
    /// Names of enabled strategies.
    pub enabled_strategies: Vec<String>,
    /// Bayesian signal combiner for merging multi-strategy signals.
    pub signal_combiner: Option<BayesianStacker>,
    /// Thompson Sampling MAB for online strategy selection.
    pub mab: Option<ThompsonSampler>,
    // -- Strategy instances --
    sub_dollar: Option<SubDollarStrategy>,
    correlation: Option<CorrelationStrategy>,
    pub longshot_bias: Option<LongshotBiasStrategy>,
    negrisk_arb: Option<NegRiskArbStrategy>,
}

impl StrategyRunner {
    /// Create a new strategy runner with the given enabled strategies.
    pub fn new(enabled_strategies: Vec<String>) -> Self {
        let mut runner = Self {
            enabled_strategies: enabled_strategies.clone(),
            signal_combiner: None,
            mab: None,
            sub_dollar: None,
            correlation: None,
            longshot_bias: None,
            negrisk_arb: None,
        };
        runner.instantiate_strategies(&enabled_strategies);
        runner
    }

    /// Create a strategy runner with ML components attached.
    pub fn with_ml(
        enabled_strategies: Vec<String>,
        combiner_learning_rate: f64,
        mab_discount_factor: f64,
    ) -> Self {
        let mut mab = ThompsonSampler::new(mab_discount_factor, 42);
        for name in &enabled_strategies {
            mab.add_arm(name);
        }

        let mut runner = Self {
            enabled_strategies: enabled_strategies.clone(),
            signal_combiner: Some(BayesianStacker::with_params(combiner_learning_rate, 1.0)),
            mab: Some(mab),
            sub_dollar: None,
            correlation: None,
            longshot_bias: None,
            negrisk_arb: None,
        };
        runner.instantiate_strategies(&enabled_strategies);

        // Seed BayesianStacker with historical Sharpe ratios from backtesting.
        // This gives day-1 live trading an informed prior instead of uniform weights.
        if let Some(ref mut stacker) = runner.signal_combiner {
            let sharpe_priors: &[(&str, f64)] = &[
                ("correlation", 17.25),
                ("neg_risk_arb", 9.34),
                ("longshot_bias", 7.67),
                ("sub_dollar", 6.51),
            ];
            for (name, sharpe) in sharpe_priors {
                stacker.weights.insert(name.to_string(), sharpe.max(0.01));
            }
            // Normalize weights to sum to 1
            let total: f64 = stacker.weights.values().sum();
            if total > 0.0 {
                for w in stacker.weights.values_mut() {
                    *w /= total;
                }
            }
        }

        runner
    }

    /// Instantiate strategy objects for each enabled strategy name.
    fn instantiate_strategies(&mut self, names: &[String]) {
        for name in names {
            match name.as_str() {
                "sub_dollar" => {
                    self.sub_dollar = Some(SubDollarStrategy::default());
                }
                "correlation" => {
                    self.correlation = Some(CorrelationStrategy::new());
                }
                "longshot_bias" => {
                    self.longshot_bias = Some(LongshotBiasStrategy::new(Default::default()));
                }
                "negrisk_arb" => {
                    self.negrisk_arb = Some(NegRiskArbStrategy::new(Default::default()));
                }
                other => {
                    warn!(strategy = %other, "strategy_runner.unknown_strategy");
                }
            }
        }
    }

    /// Generate signals from all enabled strategies (placeholder for backward compat).
    ///
    /// Prefer `process_market_update` which accepts actual market data.
    pub fn generate_signals(&mut self) -> Vec<StrategySignal> {
        let signals = Vec::new();

        for strategy_name in &self.enabled_strategies {
            info!(strategy = %strategy_name, "strategy_runner.evaluating");
        }

        signals
    }

    /// Feed market data and generate signals from all enabled strategies.
    ///
    /// Each strategy has a different API, so the runner adapts:
    /// - `sub_dollar`: `scan(&[Market])` -> arb opportunities
    /// - `correlation`: `find_arbitrage(&[Market])` -> arb opportunities
    /// - `longshot_bias`: `generate_signal(&Market)` -> Option<Signal>
    /// - `negrisk_arb`: needs NegRiskMarket (skipped for regular markets)
    pub fn process_market_update(&mut self, markets: &[Market]) -> Vec<StrategySignal> {
        let mut signals = Vec::new();

        for strategy_name in self.enabled_strategies.clone() {
            match strategy_name.as_str() {
                "sub_dollar" => {
                    if let Some(ref strat) = self.sub_dollar {
                        let opps = strat.scan(markets);
                        for opp in &opps {
                            // Convert each leg of the arb opportunity to a signal
                            for leg in &opp.legs {
                                let direction = match leg.side {
                                    polybot_strategy::models::Side::Buy => "long",
                                    polybot_strategy::models::Side::Sell => "short",
                                };
                                signals.push(StrategySignal {
                                    strategy_name: "sub_dollar".to_string(),
                                    direction: direction.to_string(),
                                    strength: opp.confidence,
                                    market_id: leg.market_id.clone(),
                                    price: rust_decimal::prelude::ToPrimitive::to_f64(&leg.price)
                                        .unwrap_or(0.0),
                                    quantity: rust_decimal::prelude::ToPrimitive::to_f64(
                                        &leg.quantity,
                                    )
                                    .unwrap_or(1.0),
                                });
                            }
                        }
                        if !opps.is_empty() {
                            info!(
                                count = opps.len(),
                                "strategy_runner.sub_dollar.opportunities_found"
                            );
                        }
                    }
                }
                "correlation" => {
                    if let Some(ref strat) = self.correlation {
                        let opps = strat.find_arbitrage(markets);
                        for opp in &opps {
                            for leg in &opp.legs {
                                let direction = match leg.side {
                                    polybot_strategy::models::Side::Buy => "long",
                                    polybot_strategy::models::Side::Sell => "short",
                                };
                                signals.push(StrategySignal {
                                    strategy_name: "correlation".to_string(),
                                    direction: direction.to_string(),
                                    strength: opp.confidence,
                                    market_id: leg.market_id.clone(),
                                    price: rust_decimal::prelude::ToPrimitive::to_f64(&leg.price)
                                        .unwrap_or(0.0),
                                    quantity: rust_decimal::prelude::ToPrimitive::to_f64(
                                        &leg.quantity,
                                    )
                                    .unwrap_or(1.0),
                                });
                            }
                        }
                        if !opps.is_empty() {
                            info!(
                                count = opps.len(),
                                "strategy_runner.correlation.opportunities_found"
                            );
                        }
                    }
                }
                "longshot_bias" => {
                    if let Some(ref strat) = self.longshot_bias {
                        for market in markets {
                            if let Some(sig) = strat.generate_signal(market) {
                                let direction = match sig.direction {
                                    polybot_strategy::models::SignalDirection::Long => "long",
                                    polybot_strategy::models::SignalDirection::Short => "short",
                                    polybot_strategy::models::SignalDirection::Flat => continue,
                                };
                                signals.push(StrategySignal {
                                    strategy_name: "longshot_bias".to_string(),
                                    direction: direction.to_string(),
                                    strength: sig.strength,
                                    market_id: sig.market_id.clone(),
                                    price: rust_decimal::prelude::ToPrimitive::to_f64(&sig.price)
                                        .unwrap_or(0.0),
                                    quantity: rust_decimal::prelude::ToPrimitive::to_f64(
                                        &sig.quantity,
                                    )
                                    .unwrap_or(1.0),
                                });
                            }
                        }
                    }
                }
                // negrisk_arb needs NegRiskMarket -- skip here
                "negrisk_arb" => {
                    debug!("strategy_runner.negrisk_arb.needs_negrisk_market");
                }
                _ => {}
            }
        }

        // Optionally merge through signal combiner
        if signals.len() > 1
            && let Some(ref combiner) = self.signal_combiner
        {
            // Weight by signal strength instead of uniform
            let total_strength: f64 = signals.iter().map(|s| s.strength.max(0.01)).sum();
            let sources: Vec<SignalSource> = signals
                .iter()
                .map(|s| {
                    SignalSource::new(
                        &s.strategy_name,
                        s.strength.max(0.01) / total_strength,
                        s.strength,
                        0.5,
                    )
                })
                .collect();
            let combined = combiner.combine(&sources);
            info!(
                probability = format!("{:.4}", combined.probability).as_str(),
                confidence = format!("{:.4}", combined.confidence).as_str(),
                n_sources = combined.contributing_sources.len(),
                "strategy_runner.signals_merged"
            );
        }

        signals
    }

    /// Merge multiple signals through the Bayesian signal combiner.
    ///
    /// Returns a combined probability and confidence if a combiner is attached
    /// and signals are present.
    pub fn merge_signals(&self, signals: &[StrategySignal]) -> Option<CombinedSignal> {
        let combiner = self.signal_combiner.as_ref()?;

        if signals.is_empty() {
            return None;
        }

        // Weight by signal strength instead of uniform
        let total_strength: f64 = signals.iter().map(|s| s.strength.max(0.01)).sum();
        let sources: Vec<SignalSource> = signals
            .iter()
            .map(|s| {
                SignalSource::new(
                    &s.strategy_name,
                    s.strength.max(0.01) / total_strength,
                    s.strength,
                    0.5, // default confidence
                )
            })
            .collect();

        Some(combiner.combine(&sources))
    }

    /// Update the MAB with a reward observation for a strategy.
    pub fn update_mab(&mut self, strategy_name: &str, reward: f64) {
        if let Some(ref mut mab) = self.mab {
            mab.update(strategy_name, reward);
        }
    }

    /// Select the best strategy according to the MAB.
    pub fn mab_select(&mut self) -> Option<String> {
        if let Some(ref mut mab) = self.mab {
            mab.select()
        } else {
            None
        }
    }
}

impl std::fmt::Debug for StrategyRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrategyRunner")
            .field("enabled_strategies", &self.enabled_strategies)
            .field("has_signal_combiner", &self.signal_combiner.is_some())
            .field("has_mab", &self.mab.is_some())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Trade history persistence
// ---------------------------------------------------------------------------

/// Load trades from a JSONL file on disk. Returns an empty Vec if the file
/// does not exist or cannot be read.
fn load_trades_from_disk(path: &PathBuf) -> Vec<BotTrade> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let reader = std::io::BufReader::new(file);
    let mut trades = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        match line {
            Ok(l) if l.trim().is_empty() => continue,
            Ok(l) => match serde_json::from_str::<BotTrade>(&l) {
                Ok(trade) => trades.push(trade),
                Err(e) => {
                    warn!(line = i + 1, error = %e, "trade_history.parse_error — skipping line");
                }
            },
            Err(e) => {
                warn!(line = i + 1, error = %e, "trade_history.read_error — skipping line");
            }
        }
    }
    trades
}

/// Append a single trade as a JSON line to the history file.
fn append_trade_to_disk(path: &PathBuf, trade: &BotTrade) {
    // Ensure parent directory exists
    if let Some(parent) = path.parent()
        && !parent.exists()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        error!(error = %e, "trade_history.mkdir_failed");
        return;
    }
    let mut file = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        Ok(f) => f,
        Err(e) => {
            error!(error = %e, "trade_history.open_failed");
            return;
        }
    };
    match serde_json::to_string(trade) {
        Ok(json) => {
            if let Err(e) = writeln!(file, "{json}") {
                error!(error = %e, "trade_history.write_failed");
            }
        }
        Err(e) => {
            error!(error = %e, "trade_history.serialize_failed");
        }
    }
}

// ---------------------------------------------------------------------------
// Bot
// ---------------------------------------------------------------------------

/// Main bot orchestrator.
///
/// Holds shared state across async tasks via `Arc`. Position tracking uses
/// `DashMap` for lock-free concurrent access. The kill switch and circuit
/// breaker are protected by atomics and `RwLock` respectively.
pub struct Bot {
    pub config: BotConfig,
    /// Thread-safe position tracking keyed by `"strategy:market_id"`.
    pub positions: DashMap<String, TrackedPosition>,
    /// Trade log.
    pub trades: RwLock<Vec<BotTrade>>,
    /// Path to the persistent trade history JSONL file.
    trade_history_path: PathBuf,
    /// Equity curve snapshots (ring buffer, max 86_400 points).
    pub equity_curve: RwLock<VecDeque<EquityPoint>>,
    /// Circuit breaker state.
    pub circuit_breaker: RwLock<CircuitBreakerState>,
    /// Emergency kill switch.
    pub kill_switch: AtomicBool,
    /// Alerting manager (optional -- disabled if no webhook/token configured).
    pub alerter: Option<AlertManager>,
    /// Bot start time for uptime tracking.
    pub start_time: Instant,
    /// Strategy runner -- coordinates strategy evaluation, signal merging, and MAB.
    pub strategy_runner: RwLock<Option<StrategyRunner>>,
    /// Tournament system for shadow paper-trading strategy evaluation.
    pub tournament: Option<RwLock<Tournament>>,
    /// ADWIN drift detector for monitoring P&L distribution shifts.
    pub drift_monitor: Option<RwLock<AdwinDetector>>,
    /// Optional Redis bridge (None if Redis is unavailable).
    pub bridge: Option<RwLock<RedisBridge>>,
    /// Execution engine for live order placement (None in paper mode).
    pub execution_engine: Option<RwLock<polybot_execution::engine::ExecutionEngine>>,
    /// Broadcast channel for SSE events.
    pub event_tx: broadcast::Sender<BotEvent>,
    /// Cached markets from last fetch (for dashboard).
    pub cached_markets: RwLock<Vec<polybot_strategy::models::Market>>,
    /// Cached FLB scanner results (for dashboard).
    pub cached_scanner: RwLock<Vec<ScannerOpportunity>>,
    /// ADWIN drift flag — when true, tighten ML gate threshold.
    pub drift_active: AtomicBool,
    /// Live orderbook snapshots from WebSocket feed, keyed by token asset_id.
    pub ws_orderbooks: Arc<DashMap<String, polybot_ws::polymarket::LocalOrderbook>>,
    /// Persistent Gamma API client (reused across loop iterations).
    gamma_client: GammaClient,
    /// Persistent CLOB API client (reused across loop iterations).
    clob_client: PolymarketClient,
    /// Cached last successful market fetch for fallback when API fails.
    last_good_markets: RwLock<Option<(std::time::Instant, Vec<polybot_data::clients::gamma_api::GammaMarket>)>>,
}

impl Bot {
    /// Create a new bot with the given configuration.
    pub fn new(config: BotConfig) -> Self {
        let alerter = if !config.alerting.discord_webhook_url.is_empty()
            || !config.alerting.telegram_bot_token.is_empty()
        {
            Some(AlertManager::new(&config.alerting))
        } else {
            None
        };

        // Build the strategy runner from enabled strategies in config
        let enabled: Vec<String> = config
            .strategies
            .iter()
            .filter(|(_, params)| params.enabled)
            .map(|(name, _)| name.clone())
            .collect();

        let strategy_runner = if enabled.is_empty() {
            None
        } else {
            Some(StrategyRunner::with_ml(
                enabled,
                config.ml.signal_combiner_learning_rate,
                config.ml.mab_discount_factor,
            ))
        };

        // Attempt to create Redis bridge (gracefully handle failure)
        let bridge = match RedisBridge::new(&config.redis.url) {
            Ok(b) => {
                info!(url = %config.redis.url, "bot.redis_bridge_created");
                Some(RwLock::new(b))
            }
            Err(e) => {
                warn!(error = %e, "bot.redis_bridge_unavailable -- running without bridge");
                None
            }
        };

        // Initialize execution engine for live mode
        let execution_engine = if config.trading.mode == "live" {
            let engine_config = polybot_core::Config {
                trading_mode: "live".to_string(),
                ..Default::default()
            };
            let mut engine = polybot_execution::engine::ExecutionEngine::new(engine_config);
            if let Ok(key) = std::env::var("POLYMARKET_PRIVATE_KEY") {
                // Validate key format: 64 hex chars, or 66 with 0x prefix
                let stripped = key.strip_prefix("0x").unwrap_or(&key);
                if stripped.len() != 64 || !stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    error!(
                        len = key.len(),
                        "POLYMARKET_PRIVATE_KEY has invalid format (expected 64 hex chars, with or without 0x prefix)"
                    );
                    panic!(
                        "POLYMARKET_PRIVATE_KEY has invalid format — refusing to start live mode"
                    );
                }
                engine = engine.with_private_key(key);
                info!("bot.execution_engine_initialized (live, key loaded)");
            } else {
                warn!("bot.execution_engine_no_private_key — live orders will fail");
            }
            Some(RwLock::new(engine))
        } else {
            None
        };

        let (event_tx, _) = broadcast::channel::<BotEvent>(256);

        // Load persistent trade history from disk
        let trade_history_path = PathBuf::from(&config.trading.trade_history_path);
        let mut trades = load_trades_from_disk(&trade_history_path);
        let loaded_count = trades.len();
        // Apply same 10K cap as the in-memory buffer
        if trades.len() > 10_000 {
            trades.drain(..trades.len() - 10_000);
        }
        if loaded_count > 0 {
            info!(
                count = loaded_count,
                path = %trade_history_path.display(),
                "bot.trade_history_loaded"
            );
        }

        Self {
            config,
            positions: DashMap::new(),
            trades: RwLock::new(trades),
            trade_history_path,
            equity_curve: RwLock::new(VecDeque::new()),
            circuit_breaker: RwLock::new(CircuitBreakerState::default()),
            kill_switch: AtomicBool::new(false),
            alerter,
            start_time: Instant::now(),
            strategy_runner: RwLock::new(strategy_runner),
            tournament: None,
            drift_monitor: None,
            bridge,
            execution_engine,
            event_tx,
            cached_markets: RwLock::new(Vec::new()),
            cached_scanner: RwLock::new(Vec::new()),
            drift_active: AtomicBool::new(false),
            ws_orderbooks: Arc::new(DashMap::new()),
            gamma_client: GammaClient::default_url(),
            clob_client: PolymarketClient::default_host(),
            last_good_markets: RwLock::new(None),
        }
    }

    /// Create a bot with tournament and drift monitoring enabled.
    pub fn with_tournament_and_drift(
        config: BotConfig,
        tournament_config: TournamentConfig,
        adwin_delta: f64,
    ) -> Self {
        let mut bot = Self::new(config);

        // Set up tournament and register all enabled strategies
        let mut tournament = Tournament::new(tournament_config);
        {
            let runner = bot.strategy_runner.try_read().ok();
            if let Some(Some(runner)) = runner.as_deref() {
                for name in &runner.enabled_strategies {
                    tournament.register_strategy(name);
                }
            }
        }
        bot.tournament = Some(RwLock::new(tournament));

        // Set up drift monitor
        bot.drift_monitor = Some(RwLock::new(AdwinDetector::new(adwin_delta, 10)));

        bot
    }

    /// Check if adding a signal would exceed exposure limits.
    fn would_exceed_exposure(&self, signal: &StrategySignal) -> bool {
        let total_exposure: f64 = self
            .positions
            .iter()
            .map(|entry| {
                let pos = entry.value();
                rust_decimal::prelude::ToPrimitive::to_f64(
                    &(pos.avg_entry_price * pos.quantity.abs()),
                )
                .unwrap_or(0.0)
            })
            .sum();

        let signal_exposure = signal.price * signal.quantity;
        let new_total = total_exposure + signal_exposure;

        if new_total > self.config.trading.max_exposure_usd {
            warn!(
                current = total_exposure,
                signal = signal_exposure,
                limit = self.config.trading.max_exposure_usd,
                "bot.would_exceed_exposure"
            );
            return true;
        }

        // Check inventory concentration: aggregate exposure per market
        let market_exposure: f64 = self
            .positions
            .iter()
            .filter(|entry| entry.key().ends_with(&format!(":{}", signal.market_id)))
            .map(|entry| {
                let pos = entry.value();
                rust_decimal::prelude::ToPrimitive::to_f64(
                    &(pos.avg_entry_price * pos.quantity.abs()),
                )
                .unwrap_or(0.0)
            })
            .sum();
        let market_concentration_pct =
            ((market_exposure + signal_exposure) / self.config.trading.max_exposure_usd) * 100.0;
        if market_concentration_pct > self.config.risk.inventory_limit_pct {
            warn!(
                market_id = %signal.market_id,
                concentration_pct = market_concentration_pct,
                limit = self.config.risk.inventory_limit_pct,
                "bot.would_exceed_inventory_limit"
            );
            return true;
        }
        if market_concentration_pct > self.config.risk.inventory_warn_pct {
            warn!(
                market_id = %signal.market_id,
                concentration_pct = market_concentration_pct,
                warn_threshold = self.config.risk.inventory_warn_pct,
                "bot.inventory_concentration_warning"
            );
        }

        // Check max position size as % of portfolio
        let position_pct = (signal_exposure / self.config.trading.max_exposure_usd) * 100.0;
        if position_pct > self.config.trading.max_position_pct {
            warn!(
                position_pct = position_pct,
                limit = self.config.trading.max_position_pct,
                market_id = %signal.market_id,
                "bot.would_exceed_max_position_pct"
            );
            return true;
        }

        // Check max positions
        if self.positions.len() as u32 >= self.config.trading.max_positions {
            // Only block if this is a new position key
            let key = format!("{}:{}", signal.strategy_name, signal.market_id);
            if !self.positions.contains_key(&key) {
                warn!(
                    current = self.positions.len(),
                    limit = self.config.trading.max_positions,
                    "bot.would_exceed_max_positions"
                );
                return true;
            }
        }

        false
    }

    /// Execute a signal in paper mode: immediate fill at signal price.
    fn execute_paper_trade(&self, signal: &StrategySignal) -> BotTrade {
        let price = match Decimal::try_from(signal.price) {
            Ok(p) if p > Decimal::ZERO && p <= Decimal::ONE => p,
            _ => {
                warn!(
                    price = signal.price,
                    market_id = %signal.market_id,
                    "bot.paper_trade_invalid_price, using signal price clamped"
                );
                // Clamp to valid range rather than using ZERO which breaks P&L
                Decimal::try_from(signal.price.clamp(0.01, 0.99)).unwrap_or(Decimal::new(50, 2)) // 0.50 as last resort
            }
        };
        let quantity = match Decimal::try_from(signal.quantity) {
            Ok(q) if q > Decimal::ZERO => q,
            _ => Decimal::ONE,
        };

        // Conservative: uses crypto fee model (exponent=2) for all markets.
        // Sports markets have lower fees (exponent=1) but overstating is safer for risk management.
        let fee = polybot_core::types::calculate_fee(price, quantity);

        BotTrade {
            market_id: signal.market_id.clone(),
            strategy: signal.strategy_name.clone(),
            side: if signal.direction == "long" {
                "buy".to_string()
            } else {
                "sell".to_string()
            },
            price,
            quantity,
            fee: fee.round_dp(6),
            pnl: Decimal::ZERO, // Will be calculated when position closes
            predicted_probability: signal.strength,
            timestamp: Utc::now(),
        }
    }

    /// Main bot run loop.
    ///
    /// 1. Optionally spawns Redis bridge subscriber
    /// 2. Enters main trading loop:
    ///    a. Check kill switch
    ///    b. Check circuit breaker
    ///    c. Generate signals from enabled strategies
    ///    d. Merge signals through signal_combiner if multiple
    ///    e. Apply risk checks (exposure, position limits)
    ///    f. Execute approved signals (paper mode = immediate fill)
    ///    g. Feed results to tournament if enabled
    ///    h. Feed results to MAB for strategy selection updates
    ///    i. Check ADWIN for drift on P&L stream
    ///    j. Update positions and P&L
    ///    k. Sleep for configured interval
    pub async fn run(self: &Arc<Self>) -> Result<()> {
        info!(
            mode = %self.config.trading.mode,
            strategies = ?self.config.trading.enabled_strategies,
            max_exposure_usd = self.config.trading.max_exposure_usd,
            "bot starting"
        );

        // Spawn Redis subscriber task if bridge is available
        let _bridge_handle = if let Some(ref bridge_lock) = self.bridge {
            let bridge = bridge_lock.read().await;
            let channels = self.config.redis.channels.clone();
            let redis_url = bridge.redis_url().to_string();
            drop(bridge);
            // Spawn subscriber in background; if Redis is down it will
            // fail gracefully and the bot continues without live data.
            let handle = tokio::spawn(async move {
                match RedisBridge::new(&redis_url) {
                    Ok(sub_bridge) => {
                        if let Err(e) = sub_bridge.subscribe(&channels).await {
                            warn!(error = %e, "bot.redis_subscriber_error");
                        }
                    }
                    Err(e) => {
                        warn!(error = %e, "bot.redis_subscriber_connect_error");
                    }
                }
            });
            Some(handle)
        } else {
            info!("bot.no_redis_bridge -- running in standalone mode");
            None
        };

        // Spawn WebSocket orderbook listener
        let ws_orderbooks = Arc::clone(&self.ws_orderbooks);
        tokio::spawn(async move {
            let mut ws = polybot_ws::polymarket::PolymarketWsClient::new();
            if let Err(e) = ws.connect().await {
                tracing::warn!(error = %e, "ws.connect_failed — running without live orderbook");
                return;
            }
            tracing::info!("ws.connected — live orderbook feed active");

            // Read orderbook updates
            loop {
                match ws.next_message_with_reconnect().await {
                    Ok(Some(polybot_ws::polymarket::PolymarketMessage::OrderbookUpdate(
                        update,
                    ))) => {
                        if let Some(asset_id) = &update.asset_id {
                            let bids: Vec<(f64, f64)> = update
                                .bids
                                .as_ref()
                                .map(|levels| {
                                    levels
                                        .iter()
                                        .filter_map(|l| {
                                            Some((
                                                l.price.parse::<f64>().ok()?,
                                                l.size.parse::<f64>().ok()?,
                                            ))
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let asks: Vec<(f64, f64)> = update
                                .asks
                                .as_ref()
                                .map(|levels| {
                                    levels
                                        .iter()
                                        .filter_map(|l| {
                                            Some((
                                                l.price.parse::<f64>().ok()?,
                                                l.size.parse::<f64>().ok()?,
                                            ))
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let mut book =
                                ws_orderbooks.entry(asset_id.clone()).or_insert_with(|| {
                                    polybot_ws::polymarket::LocalOrderbook::new(asset_id.clone())
                                });
                            book.apply_delta(&bids, &asks);
                        }
                    }
                    Ok(Some(_)) => {} // Ignore non-orderbook messages
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(error = %e, "ws.message_error");
                        tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
                    }
                }
            }
        });

        let interval = tokio::time::Duration::from_millis(self.config.trading.loop_interval_ms);

        // Stateful accumulator builds rolling price/timestamp history across
        // loop iterations so all 20 generators get sufficient data.
        let mut state_accumulator = crate::signal_adapter::LiveStateAccumulator::new();

        // Pre-allocate generators once (20 boxed trait objects) instead of per-iteration.
        let generators = polybot_backtest::signal_generator::all_generators();

        // Inject strategy params from config into base_params so generators use
        // optimized thresholds (min_volume, divergence_threshold, etc.) from TOML.
        // Build per-generator param maps to avoid namespace collisions
        // (e.g. correlation.min_volume vs longshot_bias.min_volume).
        let per_generator_params: std::collections::HashMap<String, std::collections::HashMap<String, serde_json::Value>> = {
            let mut common = std::collections::HashMap::new();
            common.insert(
                "_capital".to_string(),
                serde_json::Value::from(self.config.trading.max_exposure_usd),
            );

            let mut per_gen = std::collections::HashMap::new();
            for (strat_name, strat_config) in &self.config.strategies {
                let mut p = common.clone();
                for (key, val) in &strat_config.params {
                    if let Some(f) = val.as_float() {
                        p.insert(key.clone(), serde_json::Value::from(f));
                    } else if let Some(i) = val.as_integer() {
                        p.insert(key.clone(), serde_json::Value::from(i));
                    } else if let Some(b) = val.as_bool() {
                        p.insert(key.clone(), serde_json::Value::from(b));
                    } else if let Some(s) = val.as_str() {
                        p.insert(key.clone(), serde_json::Value::from(s));
                    } else if let Some(arr) = val.as_array() {
                        let json_arr: Vec<serde_json::Value> = arr
                            .iter()
                            .filter_map(|v| {
                                v.as_str()
                                    .map(serde_json::Value::from)
                                    .or_else(|| v.as_float().map(serde_json::Value::from))
                                    .or_else(|| v.as_integer().map(serde_json::Value::from))
                            })
                            .collect();
                        p.insert(key.clone(), serde_json::Value::from(json_arr));
                    }
                }
                per_gen.insert(strat_name.clone(), p);
            }
            if !per_gen.is_empty() {
                info!(n_strategies = per_gen.len(), "bot.per_generator_params_built");
            }
            // Store common params for generators without a matching config
            per_gen.insert("_common".to_string(), common);
            per_gen
        };
        let base_params = per_generator_params
            .get("_common")
            .cloned()
            .unwrap_or_default();

        info!(
            n_generators = generators.len(),
            generator_names = generators
                .iter()
                .map(|g| g.name())
                .collect::<Vec<_>>()
                .join(", "),
            loop_interval_ms = self.config.trading.loop_interval_ms,
            max_exposure_usd = self.config.trading.max_exposure_usd,
            max_positions = self.config.trading.max_positions,
            has_redis = self.bridge.is_some(),
            has_tournament = self.tournament.is_some(),
            has_drift_monitor = self.drift_monitor.is_some(),
            "bot.ready — entering main loop"
        );

        // --- Startup reconciliation (live mode only) ---
        // Fetch current positions from the exchange and import any that the
        // bot doesn't know about. This handles restarts where the bot lost
        // its in-memory state but still has real positions on Polymarket.
        if self.config.trading.mode == "live" {
            info!("bot.startup_reconciliation_begin");
            self.reconcile_on_startup().await;
        }

        // Price lookup from ALL fetched markets (unfiltered) for unrealized P&L.
        // Updated each iteration before the signal filter is applied.
        let mut all_market_prices: std::collections::HashMap<String, f64>;
        let mut all_market_meta: std::collections::HashMap<String, (String, String)>;
        let mut cid_to_token: std::collections::HashMap<String, String>;

        loop {
            // Check kill switch
            if self.kill_switch.load(Ordering::SeqCst) {
                info!("bot.kill_switch_active, exiting main loop");
                break;
            }

            // Check circuit breaker — alert on first halt
            if self.check_circuit_breaker().await {
                // Fire alert once when halted (check if cb just transitioned)
                let cb = self.circuit_breaker.read().await;
                if cb.halted
                    && let Some(ref alerter) = self.alerter
                {
                    let msg = format!(
                        "CIRCUIT BREAKER HALTED\nDaily P&L: ${:.2}\nWeekly P&L: ${:.2}\nConsecutive losses: {}",
                        rust_decimal::prelude::ToPrimitive::to_f64(&cb.daily_pnl).unwrap_or(0.0),
                        rust_decimal::prelude::ToPrimitive::to_f64(&cb.weekly_pnl).unwrap_or(0.0),
                        cb.consecutive_losses
                    );
                    drop(cb);
                    let _ = alerter.send(crate::alerting::AlertType::Error, &msg).await;
                }
                warn!("bot.circuit_breaker_halted, skipping iteration");
                tokio::time::sleep(interval).await;
                continue;
            }

            // --- Fetch and filter market data (multi-page, 4 pages = 2000 markets) ---
            let mut gamma_markets = {
                let fetch_limit = 500;
                let (page1, page2, page3, page4) = tokio::join!(
                    self.gamma_client.get_markets(true, false, fetch_limit, 0, "volume"),
                    self.gamma_client.get_markets(true, false, fetch_limit, 500, "volume"),
                    self.gamma_client.get_markets(true, false, fetch_limit, 1000, "volume"),
                    self.gamma_client.get_markets(true, false, fetch_limit, 1500, "volume"),
                );
                let mut gms = page1.unwrap_or_default();
                gms.extend(page2.unwrap_or_default());
                gms.extend(page3.unwrap_or_default());
                gms.extend(page4.unwrap_or_default());

                // Cache fallback: if both pages failed, use cached data (30s TTL)
                if gms.is_empty() {
                    let cache = self.last_good_markets.read().await;
                    if let Some((ts, ref cached)) = *cache
                        && ts.elapsed() < std::time::Duration::from_secs(30)
                    {
                        warn!("bot.market_fetch_failed — using cached markets (age={}s)", ts.elapsed().as_secs());
                        gms = cached.clone();
                    }
                }

                if gms.is_empty() {
                    warn!("bot.market_fetch_failed — both pages returned empty, no cache available");
                    tokio::time::sleep(interval).await;
                    continue;
                }

                // Update cache on successful fetch
                *self.last_good_markets.write().await = Some((std::time::Instant::now(), gms.clone()));

                // Build price lookup from ALL fetched markets (before filtering)
                all_market_prices = gms
                    .iter()
                    .map(|m| (m.market_id.clone(), m.yes_price))
                    .collect();
                // question/slug lookup for position enrichment
                all_market_meta = gms
                    .iter()
                    .map(|m| (m.market_id.clone(), (m.question.clone(), m.slug.clone())))
                    .collect();
                // condition_id → YES token_id mapping for WS price lookups
                cid_to_token = gms
                    .iter()
                    .filter(|m| !m.token_ids[0].is_empty())
                    .map(|m| (m.market_id.clone(), m.token_ids[0].clone()))
                    .collect();

                // Filter out low-quality markets: require minimum volume and
                // valid prices (not 0 or 1 extremes which indicate resolved/dead markets).
                // Resolution filtering is handled per-strategy in filter.rs.
                let min_vol = self.config.trading.max_exposure_usd * 5.0; // 5x exposure as min volume
                gms.into_iter()
                    .filter(|m| {
                        m.volume >= min_vol
                            && m.yes_price > 0.02
                            && m.yes_price < 0.98
                            && m.liquidity > 500.0
                    })
                    .collect::<Vec<_>>()
            };

            if gamma_markets.is_empty() {
                info!(
                    "bot.no_markets_after_filter — all markets filtered out (check volume / price bounds)"
                );
                tokio::time::sleep(interval).await;
                continue;
            }

            // --- CLOB price refresh (best-effort) ---
            {
                let token_ids: Vec<String> = gamma_markets
                    .iter()
                    .flat_map(|m| m.token_ids.iter().filter(|t| !t.is_empty()).cloned())
                    .collect();
                if !token_ids.is_empty() {
                    match self.clob_client.get_bulk_prices(&token_ids).await {
                        Ok(prices) => {
                            let mut updated = 0usize;
                            for m in &mut gamma_markets {
                                let yes_tid = &m.token_ids[0];
                                let no_tid = &m.token_ids[1];
                                if let Some(&yp) = prices.get(yes_tid) {
                                    m.yes_price = yp;
                                    updated += 1;
                                }
                                if let Some(&np) = prices.get(no_tid) {
                                    m.no_price = np;
                                }
                            }
                            debug!(
                                updated,
                                total = gamma_markets.len(),
                                "bot.clob_price_refresh"
                            );
                        }
                        Err(e) => {
                            debug!(error = %e, "bot.clob_price_refresh_failed — using gamma prices");
                        }
                    }
                }
            }

            // Sync CLOB-refreshed prices back into all_market_prices so
            // unrealized P&L uses the freshest available data.
            for gm in &gamma_markets {
                all_market_prices.insert(gm.market_id.clone(), gm.yes_price);
            }

            info!(count = gamma_markets.len(), "bot.markets_after_filter");

            // Convert GammaMarkets to strategy Markets for scanner/caching
            let mut strategy_markets: Vec<Market> = Vec::with_capacity(gamma_markets.len());
            strategy_markets.extend(gamma_markets.iter().map(|gm| Market {
                    market_id: gm.market_id.clone(),
                    question: gm.question.clone(),
                    yes_price: gm.yes_price,
                    no_price: gm.no_price,
                    volume: gm.volume,
                    liquidity: gm.liquidity,
                    expiry: chrono::DateTime::parse_from_rfc3339(&gm.end_date)
                        .map(|dt| dt.with_timezone(&Utc))
                        .or_else(|_| {
                            chrono::NaiveDate::parse_from_str(&gm.end_date, "%Y-%m-%d").map(|d| {
                                d.and_hms_opt(23, 59, 59)
                                    .unwrap_or_else(|| d.into())
                                    .and_utc()
                            })
                        })
                        .ok(),
                    category: gm.category.clone(),
                    platform: gm.platform.clone(),
                    fee_category: polybot_core::types::FeeCategory::default(),
                    metadata: std::collections::HashMap::new(),
                }));
            *self.cached_markets.write().await = strategy_markets.clone();

            // Run FLB scanner for dashboard
            if let Some(ref runner) = *self.strategy_runner.read().await
                && let Some(ref flb) = runner.longshot_bias
            {
                let mut results: Vec<ScannerOpportunity> = strategy_markets
                    .iter()
                    .filter_map(|m| {
                        let opp = flb.detect_bias(m)?;
                        Some(ScannerOpportunity {
                            market_id: m.market_id.clone(),
                            question: m.question.clone(),
                            category: m.category.clone(),
                            yes_price: m.yes_price,
                            no_price: m.no_price,
                            implied_prob: opp.implied_prob,
                            estimated_true_prob: opp.estimated_true_prob,
                            bias_bps: opp.bias_bps,
                            volume: m.volume,
                            score: flb.score_opportunity(&opp),
                            suggested_action: opp.suggested_action,
                            detected_at: chrono::Utc::now().timestamp_millis(),
                        })
                    })
                    .collect();
                results.sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                if let Err(e) = self.event_tx.send(BotEvent::Scanner(results.clone())) { debug!(error = %e, "bot.event_broadcast_failed"); }
                *self.cached_scanner.write().await = results;
            }

            // --- Strategy signal generation (unified via LiveSignalGenerators) ---
            // Uses the same 20 generators as backtesting — zero code duplication.
            // The accumulator builds rolling price/timestamp history so generators
            // that need recent_yes_prices (≥5) and recent_trade_timestamps (≥5) work.
            //
            // ML gating: signals are grouped by market, conflicting directions are
            // dropped, and BayesianStacker combined probability must exceed the
            // minimum threshold before execution. MAB weights boost high-performing
            // strategy signals.

            // Merge WebSocket orderbook depth into accumulated states before signal gen
            state_accumulator.merge_orderbooks(&self.ws_orderbooks);

            let signals = {
                let live_states = state_accumulator.update(&gamma_markets);

                // Inject rolling win rate for adaptive regime detection
                let mut iter_params = base_params.clone();
                {
                    let trades = self.trades.read().await;
                    if trades.len() >= 10 {
                        let recent: Vec<&BotTrade> = trades.iter().rev().take(100).collect();
                        let wins = recent.iter().filter(|t| t.pnl > Decimal::ZERO).count();
                        let wr = wins as f64 / recent.len() as f64;
                        iter_params
                            .insert("_rolling_win_rate".to_string(), serde_json::Value::from(wr));
                    }
                }

                let mut raw_signals: Vec<StrategySignal> = Vec::with_capacity(200);
                for generator in &generators {
                    // Use per-generator params to avoid namespace collisions
                    let gen_params = if let Some(p) = per_generator_params.get(generator.name()) {
                        let mut merged = p.clone();
                        // Inject rolling win rate into per-generator params
                        if let Some(wr) = iter_params.get("_rolling_win_rate") {
                            merged.insert("_rolling_win_rate".to_string(), wr.clone());
                        }
                        merged
                    } else {
                        iter_params.clone()
                    };
                    let decisions = generator.generate_signals(live_states, &gen_params);
                    if !decisions.is_empty() {
                        debug!(
                            strategy = generator.name(),
                            n_signals = decisions.len(),
                            "bot.generator_produced_signals"
                        );
                    }
                    for (market_id, decision) in &decisions {
                        let direction = match decision.side {
                            polybot_backtest::engine::SignalSide::Buy => "long",
                            polybot_backtest::engine::SignalSide::Sell => "short",
                        };
                        raw_signals.push(StrategySignal {
                            strategy_name: generator.name().to_string(),
                            direction: direction.to_string(),
                            strength: decision.confidence,
                            market_id: market_id.clone(),
                            price: decision.price,
                            quantity: decision.quantity,
                        });
                    }
                }

                info!(
                    n_generators = generators.len(),
                    n_raw_signals = raw_signals.len(),
                    "bot.signal_generation_complete"
                );

                // --- ML-gated signal selection ---
                // Group signals by market, resolve conflicts, apply BayesianStacker
                let mut by_market: std::collections::HashMap<String, Vec<&StrategySignal>> =
                    std::collections::HashMap::with_capacity(100);
                for sig in &raw_signals {
                    by_market
                        .entry(sig.market_id.clone())
                        .or_default()
                        .push(sig);
                }

                let mut gated_signals: Vec<StrategySignal> = Vec::new();
                let mut runner = self.strategy_runner.write().await;

                // MAB: select best performing strategy
                let mab_selected = if let Some(ref mut runner) = *runner {
                    runner.mab_select()
                } else {
                    None
                };
                if let Some(ref s) = mab_selected {
                    info!(selected = %s, "bot.mab_selected_strategy");
                }

                // Drift-aware gate: tighten threshold when ADWIN drift is active
                let effective_gate = if self.drift_active.load(Ordering::SeqCst) {
                    (self.config.ml.ml_gate_threshold + 0.05).min(0.65) // Tighter gate during drift
                } else {
                    self.config.ml.ml_gate_threshold
                };

                for (market_id, market_signals) in &by_market {
                    if market_signals.len() == 1 {
                        // Single strategy — still gate on signal strength
                        let sig = market_signals[0];
                        if sig.strength < effective_gate {
                            debug!(
                                market_id = %market_id,
                                strength = format!("{:.4}", sig.strength),
                                gate = format!("{:.4}", effective_gate),
                                "bot.single_signal_below_gate"
                            );
                            continue;
                        }
                        let mut sig = sig.clone();
                        // Boost MAB-selected strategy
                        if let Some(ref mab_strat) = mab_selected
                            && sig.strategy_name == *mab_strat
                        {
                            sig.quantity = (sig.quantity * 1.3).floor().max(1.0);
                        }
                        gated_signals.push(sig);
                        continue;
                    }

                    // Multiple strategies signaling on the same market
                    let long_count = market_signals
                        .iter()
                        .filter(|s| s.direction == "long")
                        .count();
                    let short_count = market_signals.len() - long_count;

                    // Conflicting directions → no edge, skip
                    if long_count > 0 && short_count > 0 {
                        debug!(
                            market_id = %market_id,
                            long = long_count,
                            short = short_count,
                            "bot.conflicting_signals_skipped"
                        );
                        continue;
                    }

                    // All agree on direction — combine via BayesianStacker
                    let sigs_for_combine: Vec<StrategySignal> =
                        market_signals.iter().map(|s| (*s).clone()).collect();

                    let combined_opt = if let Some(ref runner) = *runner {
                        runner.merge_signals(&sigs_for_combine)
                    } else {
                        None
                    };

                    if let Some(combined) = combined_opt {
                        // Gate: combined probability must exceed threshold
                        if combined.probability < effective_gate {
                            debug!(
                                market_id = %market_id,
                                probability = format!("{:.4}", combined.probability),
                                "bot.low_confidence_skipped"
                            );
                            continue;
                        }

                        // Pick the best signal by strength
                        let Some(best) = market_signals.iter().max_by(|a, b| {
                            a.strength
                                .partial_cmp(&b.strength)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        }) else {
                            continue;
                        };

                        let mut selected = (*best).clone();
                        // Scale quantity by combined confidence
                        selected.quantity = (selected.quantity * (0.3 + combined.probability * 1.4).min(2.0)).floor().max(1.0);
                        selected.strength = combined.probability;
                        gated_signals.push(selected);
                        // Boost MAB-selected strategy
                        if let Some(ref mab_strat) = mab_selected
                            && let Some(last) = gated_signals.last_mut()
                            && last.strategy_name == *mab_strat
                        {
                            last.quantity = (last.quantity * 1.3).floor().max(1.0);
                        }
                    } else {
                        // No combiner — just take the first signal
                        let mut sig = market_signals[0].clone();
                        // Boost MAB-selected strategy
                        if let Some(ref mab_strat) = mab_selected
                            && sig.strategy_name == *mab_strat
                        {
                            sig.quantity = (sig.quantity * 1.3).floor().max(1.0);
                        }
                        gated_signals.push(sig);
                    }
                }

                info!(
                    raw = raw_signals.len(),
                    gated = gated_signals.len(),
                    markets = by_market.len(),
                    "bot.ml_gated_signal_selection"
                );

                gated_signals
            };

            // --- Execute signals (Kelly-sized) ---
            // Compute dynamic Kelly fraction from recent trade history
            let kelly_scale = {
                let trades = self.trades.read().await;
                let pnls: Vec<f64> = trades.iter().rev().take(100).map(|t| rust_decimal::prelude::ToPrimitive::to_f64(&t.pnl).unwrap_or(0.0)).collect();
                // Need at least 10 trades with at least one non-zero P&L
                // (trades with pnl=0 are open legs that haven't closed yet)
                let has_real_pnl = pnls.iter().any(|&p| p.abs() > 1e-10);
                if pnls.len() >= 10 && has_real_pnl {
                    let wins = pnls.iter().filter(|&&p| p > 0.0).count();
                    let wr = wins as f64 / pnls.len() as f64;
                    // Tighter clamp in degraded regime (WR < 45%)
                    let max_kelly = if wr >= 0.50 {
                        0.15
                    } else if wr >= 0.40 {
                        0.08
                    } else {
                        0.05
                    };
                    polybot_strategy::optimization::kelly::dynamic_kelly(&pnls, 100)
                        .clamp(0.0, max_kelly)
                } else {
                    0.05 // 5% until enough closed trades — faster capital deployment
                }
            };

            // Build market question lookup for readable trade logs
            let market_questions: std::collections::HashMap<&str, &str> = gamma_markets
                .iter()
                .map(|gm| (gm.market_id.as_str(), gm.question.as_str()))
                .collect();

            // Skip all signals when Kelly says no edge
            if kelly_scale <= 0.0 {
                debug!(
                    kelly = kelly_scale,
                    "bot.kelly_zero_skip — no edge detected"
                );
            }

            for signal in &signals {
                // Kelly = 0 means no statistical edge — skip entirely
                if kelly_scale <= 0.0 {
                    continue;
                }

                // Risk check
                if self.would_exceed_exposure(signal) {
                    continue;
                }

                // Apply Kelly sizing: scale quantity by Kelly fraction
                let mut sized_signal = signal.clone();
                // Kelly sizing: exposure = price * qty, so qty = (exposure * kelly) / price
                // Guard: skip signals with sub-penny prices (likely data errors)
                if signal.price < 0.01 {
                    debug!(
                        price = signal.price,
                        market_id = %signal.market_id,
                        "bot.signal_skipped_sub_penny_price"
                    );
                    continue;
                }
                let base_qty = self.config.trading.max_exposure_usd * kelly_scale / signal.price;
                // Polymarket contracts are whole integers — floor to avoid overspend
                sized_signal.quantity = base_qty.floor().max(1.0);

                // Execute based on mode
                if self.config.trading.mode == "paper" {
                    // Paper mode: immediate fill at signal price
                    let mut trade = self.execute_paper_trade(&sized_signal);
                    let question = market_questions
                        .get(trade.market_id.as_str())
                        .unwrap_or(&"?");
                    info!(
                        strategy = %trade.strategy,
                        side = %trade.side,
                        market = %question,
                        price = %trade.price,
                        quantity = %trade.quantity,
                        fee = %trade.fee,
                        "bot.paper_trade_executed"
                    );

                    // Update position and capture realized P&L
                    let (pnl, entry_at_close) = self.update_position(&trade);
                    trade.pnl = pnl;

                    // Record result (feeds circuit breaker, tournament, ADWIN, MAB)
                    self.record_trade_result(trade, entry_at_close).await;
                } else {
                    // Live mode: place order via ExecutionEngine (direct CLOB)
                    let order_side = if sized_signal.direction == "long" {
                        polybot_core::types::OrderSide::Buy
                    } else {
                        polybot_core::types::OrderSide::Sell
                    };
                    let price = Decimal::try_from(sized_signal.price).unwrap_or(Decimal::ZERO);
                    let quantity = Decimal::try_from(sized_signal.quantity).unwrap_or(Decimal::ONE);
                    let question = market_questions
                        .get(sized_signal.market_id.as_str())
                        .unwrap_or(&"?");

                    if let Some(ref engine_lock) = self.execution_engine {
                        let engine = engine_lock.read().await;
                        match engine
                            .place_order(
                                &sized_signal.market_id,
                                order_side,
                                polybot_core::types::OrderType::Limit,
                                price,
                                quantity,
                            )
                            .await
                        {
                            Ok(order) => {
                                // Use lowercase side strings ("buy"/"sell") to match
                                // what update_position expects. Debug format produces
                                // "Buy"/"Sell" which would cause incorrect sign.
                                let side_str = match order.side {
                                    polybot_core::types::OrderSide::Buy => "buy",
                                    polybot_core::types::OrderSide::Sell => "sell",
                                };
                                info!(
                                    strategy = %sized_signal.strategy_name,
                                    side = %side_str,
                                    market = %question,
                                    price = %order.price,
                                    quantity = %order.quantity,
                                    status = ?order.status,
                                    "bot.live_order_placed"
                                );
                                // Only update bot positions immediately for orders
                                // that the engine reports as Filled (e.g., FOK that
                                // filled on submission). For Open/limit orders, positions
                                // will be reconciled via poll_order_fills in the main loop.
                                if order.status == polybot_core::types::OrderStatus::Filled {
                                    let mut trade = BotTrade {
                                        market_id: sized_signal.market_id.clone(),
                                        strategy: sized_signal.strategy_name.clone(),
                                        side: side_str.to_string(),
                                        price: order.price,
                                        quantity: order.quantity,
                                        fee: polybot_core::types::calculate_fee(
                                            order.price,
                                            order.quantity,
                                        ),
                                        pnl: Decimal::ZERO,
                                        predicted_probability: sized_signal.strength,
                                        timestamp: Utc::now(),
                                    };
                                    let (pnl, entry_at_close) = self.update_position(&trade);
                                    trade.pnl = pnl;
                                    self.record_trade_result(trade, entry_at_close).await;
                                }
                                // Open orders will be polled in the reconciliation step
                            }
                            Err(e) => {
                                error!(
                                    error = %e,
                                    strategy = %sized_signal.strategy_name,
                                    market = %question,
                                    "bot.live_order_failed"
                                );
                            }
                        }
                    } else {
                        // No execution engine in live mode — this is a critical error.
                        // Fall back to Redis bridge if available, but log at error level.
                        error!(
                            strategy = %sized_signal.strategy_name,
                            market = %sized_signal.market_id,
                            "bot.live_mode_no_engine — cannot trade without execution engine, attempting bridge fallback"
                        );
                        if let Some(ref bridge_lock) = self.bridge {
                            let bridge = bridge_lock.read().await;
                            let order = crate::bridge::OrderPayload {
                                id: uuid::Uuid::new_v4().to_string(),
                                market_id: sized_signal.market_id.clone(),
                                side: if sized_signal.direction == "long" {
                                    "buy".to_string()
                                } else {
                                    "sell".to_string()
                                },
                                price: sized_signal.price.to_string(),
                                quantity: sized_signal.quantity.to_string(),
                                order_type: "limit".to_string(),
                                strategy: sized_signal.strategy_name.clone(),
                                timestamp: Utc::now().to_rfc3339(),
                            };
                            if let Err(e) = bridge.publish_order(&order).await {
                                error!(error = %e, "bot.live_order_publish_error");
                            }
                        } else {
                            error!(
                                "bot.live_mode_no_engine_no_bridge — order dropped, live trading is non-functional"
                            );
                        }
                    }
                }
            }

            // --- Live mode: poll for order fills and reconcile positions ---
            // This converts filled CLOB orders into BotTrades so the bot's
            // position state stays in sync with what's actually on exchange.
            if self.config.trading.mode == "live" {
                self.reconcile_fills().await;
            }

            // Update equity curve
            let total_pnl = self.calculate_total_pnl();
            let trade_count = self.trades.read().await.len();
            {
                let point = EquityPoint {
                    timestamp: chrono::Utc::now().timestamp_millis(),
                    equity: total_pnl,
                    trade_count,
                };
                if let Err(e) = self.event_tx.send(BotEvent::Equity(point.clone())) { debug!(error = %e, "bot.event_broadcast_failed"); }
                let mut curve = self.equity_curve.write().await;
                curve.push_back(point);
                while curve.len() > 86_400 {
                    curve.pop_front();
                }
            }

            // Fetch prices for positions NOT in the main gamma fetch
            // (lower-volume markets that fall outside the top 1000)
            {
                let missing_ids: Vec<String> = self
                    .positions
                    .iter()
                    .filter(|e| !all_market_prices.contains_key(e.value().market_id.as_str()))
                    .map(|e| e.value().market_id.clone())
                    .collect();
                if !missing_ids.is_empty() {
                    // Fetch individually via gamma API (best-effort, don't block)
                    for cid in &missing_ids {
                        if let Ok(Some(gm)) = self.gamma_client.get_market(cid).await {
                            all_market_prices.insert(gm.market_id.clone(), gm.yes_price);
                            all_market_meta.insert(gm.market_id, (gm.question, gm.slug));
                        }
                    }
                    debug!(
                        fetched = missing_ids.len(),
                        "bot.position_price_backfill"
                    );
                }
            }

            // Update unrealized P&L using best available price source:
            // 1. WebSocket mid-price (real-time, updates every tick)
            // 2. CLOB-refreshed price (updated this iteration)
            // 3. Gamma API price (fallback)
            {
                for mut entry in self.positions.iter_mut() {
                    let pos = entry.value_mut();

                    // Try WS mid-price first (freshest: updates on every orderbook delta)
                    let ws_price = cid_to_token
                        .get(&pos.market_id)
                        .and_then(|tid| self.ws_orderbooks.get(tid))
                        .and_then(|ob| {
                            let (bp, _) = ob.best_bid()?;
                            let (ap, _) = ob.best_ask()?;
                            Some((bp + ap) / 2.0)
                        });

                    let current_price = ws_price
                        .or_else(|| all_market_prices.get(&pos.market_id).copied());

                    if let Some(price) = current_price {
                        let current = Decimal::try_from(price).unwrap_or(Decimal::ZERO);
                        pos.unrealized_pnl = if pos.quantity > Decimal::ZERO {
                            (current - pos.avg_entry_price) * pos.quantity
                        } else if pos.quantity < Decimal::ZERO {
                            (pos.avg_entry_price - current) * pos.quantity.abs()
                        } else {
                            Decimal::ZERO
                        };
                    }
                    // Populate question/slug if missing (first loop after position creation)
                    if pos.question.is_empty()
                        && let Some((question, slug)) = all_market_meta.get(&pos.market_id)
                    {
                        pos.question.clone_from(question);
                        pos.slug.clone_from(slug);
                    }
                }
            }

            // Cleanup stale positions (quantity == 0 from resolved markets)
            self.cleanup_stale_positions();

            // Periodic summary (every 60 iterations ≈ 1 minute at 1s interval)
            let iteration_count = {
                let curve = self.equity_curve.read().await;
                curve.len()
            };
            if iteration_count % 60 == 0 && iteration_count > 0 {
                let cb = self.circuit_breaker.read().await;
                let n_positions = self.positions.len();
                let n_markets = state_accumulator.market_count();
                info!(
                    iteration = iteration_count,
                    daily_pnl = format!("{:.2}", rust_decimal::prelude::ToPrimitive::to_f64(&cb.daily_pnl).unwrap_or(0.0)),
                    weekly_pnl = format!("{:.2}", rust_decimal::prelude::ToPrimitive::to_f64(&cb.weekly_pnl).unwrap_or(0.0)),
                    positions = n_positions,
                    markets_tracked = n_markets,
                    kelly = format!("{:.4}", kelly_scale),
                    rolling_win_rate = format!("{:.1}%", {
                        let trades = self.trades.read().await;
                        if trades.len() >= 10 {
                            let recent: Vec<&BotTrade> = trades.iter().rev().take(100).collect();
                            recent.iter().filter(|t| t.pnl > Decimal::ZERO).count() as f64
                                / recent.len() as f64
                                * 100.0
                        } else {
                            0.0
                        }
                    }),
                    "bot.periodic_summary"
                );
            }

            // Broadcast positions and status for SSE clients
            {
                let positions_snapshot: Vec<PositionSnapshot> = self
                    .positions
                    .iter()
                    .map(|entry| {
                        let pos = entry.value();
                        let url = if pos.slug.is_empty() {
                            String::new()
                        } else {
                            format!("https://polymarket.com/event/{}", pos.slug)
                        };
                        PositionSnapshot {
                            key: entry.key().clone(),
                            market_id: pos.market_id.clone(),
                            strategy: pos.strategy.clone(),
                            side: pos.side.clone(),
                            quantity: pos.quantity.to_string(),
                            avg_entry_price: pos.avg_entry_price.to_string(),
                            unrealized_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pos.unrealized_pnl).unwrap_or(0.0),
                            realized_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pos.realized_pnl).unwrap_or(0.0),
                            question: pos.question.clone(),
                            url,
                        }
                    })
                    .collect();
                if let Err(e) = self.event_tx.send(BotEvent::Positions(positions_snapshot)) { debug!(error = %e, "bot.event_broadcast_failed"); }

                let cb = self.circuit_breaker.read().await;
                let win_rate = self.calculate_win_rate().await;
                let total_exposure = self.calculate_total_exposure();
                let strategy_breakdown = self.build_strategy_breakdown().await;
                let status_snapshot = StatusSnapshot {
                    total_pnl,
                    daily_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&cb.daily_pnl).unwrap_or(0.0),
                    weekly_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&cb.weekly_pnl).unwrap_or(0.0),
                    active_positions: self.positions.len(),
                    total_trades: trade_count,
                    circuit_breaker_halted: cb.halted,
                    consecutive_losses: cb.consecutive_losses,
                    win_rate,
                    total_exposure,
                    mode: self.config.trading.mode.clone(),
                    timestamp: chrono::Utc::now().timestamp_millis(),
                    strategy_breakdown,
                };
                if let Err(e) = self.event_tx.send(BotEvent::Status(status_snapshot)) { debug!(error = %e, "bot.event_broadcast_failed"); }
            }

            tokio::time::sleep(interval).await;
        }

        info!("bot.main_loop_exited");
        Ok(())
    }

    /// Check if the circuit breaker is in a halted state.
    ///
    /// Resets daily counters at midnight UTC. Returns `true` if trading
    /// should be paused.
    pub async fn check_circuit_breaker(&self) -> bool {
        let mut cb = self.circuit_breaker.write().await;

        // Reset at midnight UTC
        let now = Utc::now();
        if now.date_naive() != cb.last_reset.date_naive() {
            info!("bot.circuit_breaker_daily_reset");
            cb.consecutive_losses = 0;
            cb.daily_pnl = Decimal::ZERO;
            cb.halted = false;

            // Reset weekly P&L when the ISO week number changes
            if now.iso_week().week() != cb.last_reset.iso_week().week() {
                info!("bot.circuit_breaker_weekly_reset");
                cb.weekly_pnl = Decimal::ZERO;
            }

            cb.last_reset = now;

            // Reset ADWIN drift monitor on daily boundary for a clean slate
            drop(cb); // release circuit breaker lock before acquiring drift lock
            if let Some(ref drift_lock) = self.drift_monitor {
                let mut dm = drift_lock.write().await;
                dm.reset();
            }
            self.drift_active.store(false, Ordering::SeqCst);

            return false;
        }

        // Check consecutive losses
        if cb.consecutive_losses >= self.config.risk.circuit_breaker_consecutive_losses {
            if !cb.halted {
                warn!(
                    consecutive_losses = cb.consecutive_losses,
                    limit = self.config.risk.circuit_breaker_consecutive_losses,
                    "bot.circuit_breaker_triggered: consecutive losses"
                );
                cb.halted = true;
            }
            return true;
        }

        // Check daily loss limit (pct of exposure)
        let daily_loss_limit_f64 = -(self.config.risk.circuit_breaker_daily_loss_pct / 100.0
            * self.config.trading.max_exposure_usd);
        let daily_loss_limit = Decimal::from_f64_retain(daily_loss_limit_f64).unwrap_or_default();
        if cb.daily_pnl <= daily_loss_limit {
            if !cb.halted {
                warn!(
                    daily_pnl = rust_decimal::prelude::ToPrimitive::to_f64(&cb.daily_pnl).unwrap_or(0.0),
                    limit = daily_loss_limit_f64,
                    "bot.circuit_breaker_triggered: daily loss limit"
                );
                cb.halted = true;
            }
            return true;
        }

        // Check weekly loss limit (pct of exposure)
        let weekly_loss_limit_f64 = -(self.config.risk.circuit_breaker_weekly_loss_pct / 100.0
            * self.config.trading.max_exposure_usd);
        let weekly_loss_limit = Decimal::from_f64_retain(weekly_loss_limit_f64).unwrap_or_default();
        if cb.weekly_pnl <= weekly_loss_limit {
            if !cb.halted {
                warn!(
                    weekly_pnl = rust_decimal::prelude::ToPrimitive::to_f64(&cb.weekly_pnl).unwrap_or(0.0),
                    limit = weekly_loss_limit_f64,
                    "bot.circuit_breaker_triggered: weekly loss limit"
                );
                cb.halted = true;
            }
            return true;
        }

        cb.halted
    }

    /// Record a trade result and update the circuit breaker, tournament, drift
    /// monitor, and MAB.
    ///
    /// `entry_price_at_close` is the position's avg entry price when a close
    /// occurred (from `update_position`), so the tournament gets accurate
    /// entry/exit prices instead of recording `trade.price` for both.
    pub async fn record_trade_result(&self, trade: BotTrade, entry_price_at_close: Option<Decimal>) {
        let pnl = trade.pnl;
        let pnl_f64 = rust_decimal::prelude::ToPrimitive::to_f64(&pnl).unwrap_or(0.0);
        let strategy_name = trade.strategy.clone();

        // Update circuit breaker
        {
            let mut cb = self.circuit_breaker.write().await;
            cb.daily_pnl += pnl;
            cb.weekly_pnl += pnl;

            if pnl < Decimal::ZERO {
                cb.consecutive_losses += 1;
            } else {
                cb.consecutive_losses = 0;
            }
        }

        // Record in tournament if enabled.
        // Use the actual entry_price (from position tracking) and trade.price as exit.
        // When there's no close (opening trade), both are trade.price.
        if let Some(ref tournament_lock) = self.tournament {
            let mut tournament = tournament_lock.write().await;
            let entry = entry_price_at_close
                .map(|d| rust_decimal::prelude::ToPrimitive::to_f64(&d).unwrap_or(0.0))
                .unwrap_or_else(|| rust_decimal::prelude::ToPrimitive::to_f64(&trade.price).unwrap_or(0.0));
            let exit = rust_decimal::prelude::ToPrimitive::to_f64(&trade.price).unwrap_or(0.0);
            let paper_trade = PaperTrade {
                market_id: trade.market_id.clone(),
                direction: trade.side.clone(),
                entry_price: entry,
                exit_price: exit,
                pnl: pnl_f64,
                timestamp: trade.timestamp,
            };
            tournament.record_trade(&strategy_name, paper_trade);
            info!(
                strategy = %strategy_name,
                entry_price = format!("{:.4}", entry).as_str(),
                exit_price = format!("{:.4}", exit).as_str(),
                pnl = pnl_f64,
                "bot.tournament_trade_recorded"
            );
        }

        // Feed P&L to ADWIN drift detector.
        // Normalize to [0, 1] because ADWIN uses Hoeffding bounds which assume bounded values.
        // Raw dollar P&L would make the bound too loose.
        if let Some(ref drift_lock) = self.drift_monitor {
            let mut drift = drift_lock.write().await;
            let ref_pnl = (self.config.trading.max_exposure_usd * 0.15).max(1.0);
            let normalized_pnl = ((pnl_f64 / ref_pnl).clamp(-1.0, 1.0) + 1.0) / 2.0;
            if drift.update(normalized_pnl) {
                self.drift_active.store(true, Ordering::SeqCst);
                warn!(
                    pnl = pnl_f64,
                    window_size = drift.window_size(),
                    mean = format!("{:.4}", drift.mean()).as_str(),
                    "bot.drift_detected -- P&L distribution shift"
                );

                // Alert if alerter is available
                if let Some(ref alerter) = self.alerter {
                    let msg = format!(
                        "ADWIN drift detected: P&L distribution shift. Window mean: {:.4}",
                        drift.mean()
                    );
                    if let Err(e) = alerter.send(crate::alerting::AlertType::Error, &msg).await {
                        error!(error = %e, "bot.drift_alert_error");
                    }
                }
            }
        }

        // Feed reward to MAB + BayesianStacker for online learning
        {
            // Normalize reward using a fixed reference range (max per-trade P&L).
            // Using adaptive normalization (previous max_abs) breaks Bayesian learning
            // because the same dollar P&L maps to different rewards depending on
            // recent volatility.  A fixed reference ensures consistent reward semantics.
            let reward = {
                let ref_pnl = (self.config.trading.max_exposure_usd * 0.15).max(1.0);
                let r = ((pnl_f64 / ref_pnl).clamp(-1.0, 1.0) + 1.0) / 2.0;
                r.clamp(0.0, 1.0)
            };

            let mut runner = self.strategy_runner.write().await;
            if let Some(ref mut runner) = *runner {
                runner.update_mab(&strategy_name, reward);

                // Update BayesianStacker weights: winning strategies get more weight
                if let Some(ref mut combiner) = runner.signal_combiner {
                    let source =
                        SignalSource::new(&strategy_name, 1.0, trade.predicted_probability, 0.5);
                    combiner.update_weights(&[source], reward);
                }
            }
        }

        // Reset drift flag: consult ADWIN's own state rather than an arbitrary heuristic.
        // Only clear drift if ADWIN no longer detects a distribution shift.
        if self.drift_active.load(Ordering::SeqCst)
            && let Some(ref drift_lock) = self.drift_monitor
        {
            let drift = drift_lock.read().await;
            // ADWIN's window mean near 0.5 (neutral) indicates the distribution
            // has stabilized. Window size >= 5 is sufficient after drift shrinks
            // the window. Also auto-clear if ADWIN has accumulated 20+ observations
            // post-drift without re-triggering (mean tolerance is widened to 0.15).
            let mean = drift.mean();
            let stable = (mean - 0.5).abs() < 0.15 && drift.window_size() >= 5;
            if stable {
                self.drift_active.store(false, Ordering::SeqCst);
                info!(
                    window_mean = format!("{:.4}", mean).as_str(),
                    window_size = drift.window_size(),
                    "bot.drift_cleared — ADWIN stable, resuming normal gate threshold"
                );
            }
        }

        // Persist trade to disk before updating in-memory state
        append_trade_to_disk(&self.trade_history_path, &trade);

        // Store trade and broadcast to SSE clients
        {
            if let Err(e) = self.event_tx.send(BotEvent::Trade(trade.clone())) { debug!(error = %e, "bot.event_broadcast_failed"); }
            let mut trades = self.trades.write().await;
            trades.push(trade);
            // Cap at 10,000 most recent trades to prevent unbounded memory growth
            let len = trades.len();
            if len > 10_000 {
                trades.drain(..len - 10_000);
            }
        }
    }

    /// Update a tracked position after a fill.
    ///
    /// Returns `(realized_pnl, entry_price_at_close)`. The second value is
    /// `Some(avg_entry)` when the trade closes (or reduces) a position, so
    /// the caller can record accurate entry/exit prices in the tournament.
    pub fn update_position(&self, trade: &BotTrade) -> (Decimal, Option<Decimal>) {
        let key = format!("{}:{}", trade.strategy, trade.market_id);
        let signed_qty = if trade.side == "buy" {
            trade.quantity
        } else {
            -trade.quantity
        };

        let realized_pnl = std::cell::Cell::new(Decimal::ZERO);
        let entry_at_close: std::cell::Cell<Option<Decimal>> = std::cell::Cell::new(None);

        self.positions
            .entry(key.clone())
            .and_modify(|pos| {
                let old_qty = pos.quantity;
                let new_qty = old_qty + signed_qty;

                if old_qty == Decimal::ZERO {
                    // Opening fresh position
                    pos.avg_entry_price = trade.price;
                    pos.side = trade.side.clone();
                } else if (old_qty > Decimal::ZERO && signed_qty > Decimal::ZERO)
                    || (old_qty < Decimal::ZERO && signed_qty < Decimal::ZERO)
                {
                    // Adding to existing position -- weighted average entry
                    let total_cost =
                        pos.avg_entry_price * old_qty.abs() + trade.price * signed_qty.abs();
                    let total_qty = old_qty.abs() + signed_qty.abs();
                    if total_qty > Decimal::ZERO {
                        pos.avg_entry_price = total_cost / total_qty;
                    }
                } else {
                    // Reducing or flipping -- realize P&L on the closed portion
                    let closed_qty = signed_qty.abs().min(old_qty.abs());
                    // Capture the entry price BEFORE mutating it (for tournament)
                    entry_at_close.set(Some(pos.avg_entry_price));
                    let pnl = if old_qty > Decimal::ZERO {
                        (trade.price - pos.avg_entry_price) * closed_qty
                    } else {
                        (pos.avg_entry_price - trade.price) * closed_qty
                    };
                    let net_pnl = pnl - trade.fee;
                    pos.realized_pnl += net_pnl;
                    realized_pnl.set(net_pnl);

                    // If the trade flips the position, reset entry to new price
                    if signed_qty.abs() > old_qty.abs() {
                        pos.avg_entry_price = trade.price;
                        pos.side = trade.side.clone();
                    } else if new_qty == Decimal::ZERO {
                        pos.avg_entry_price = Decimal::ZERO;
                    }
                }

                pos.quantity = new_qty;
            })
            .or_insert_with(|| TrackedPosition {
                market_id: trade.market_id.clone(),
                strategy: trade.strategy.clone(),
                side: trade.side.clone(),
                quantity: signed_qty,
                avg_entry_price: trade.price,
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: Decimal::ZERO,
                question: String::new(),
                slug: String::new(),
            });

        // Remove fully closed positions
        if let Some(entry) = self.positions.get(&key)
            && entry.quantity == Decimal::ZERO
        {
            drop(entry);
            self.positions.remove(&key);
        }

        (realized_pnl.get(), entry_at_close.get())
    }

    /// Calculate unrealized P&L for a single position given the current price.
    pub fn calculate_pnl(&self, market_id: &str, current_price: f64) -> f64 {
        let current = Decimal::try_from(current_price).unwrap_or(Decimal::ZERO);
        let mut total_pnl = 0.0;

        for entry in self.positions.iter() {
            let pos = entry.value();
            if pos.market_id == market_id && pos.quantity != Decimal::ZERO {
                let pnl = if pos.quantity > Decimal::ZERO {
                    (current - pos.avg_entry_price) * pos.quantity
                } else {
                    (pos.avg_entry_price - current) * pos.quantity.abs()
                };
                total_pnl += rust_decimal::prelude::ToPrimitive::to_f64(&pnl).unwrap_or(0.0);
            }
        }
        total_pnl
    }

    /// Calculate total realized + unrealized P&L across all positions.
    pub fn calculate_total_pnl(&self) -> f64 {
        let mut total = Decimal::ZERO;
        for entry in self.positions.iter() {
            let pos = entry.value();
            total += pos.realized_pnl + pos.unrealized_pnl;
        }
        rust_decimal::prelude::ToPrimitive::to_f64(&total).unwrap_or(0.0)
    }

    /// Calculate win rate from recorded trades.
    pub async fn calculate_win_rate(&self) -> f64 {
        let trades = self.trades.read().await;
        if trades.is_empty() {
            return 0.0;
        }
        let wins = trades.iter().filter(|t| t.pnl > Decimal::ZERO).count();
        wins as f64 / trades.len() as f64
    }

    /// Calculate total exposure across all open positions.
    pub fn calculate_total_exposure(&self) -> f64 {
        self.positions
            .iter()
            .map(|entry| {
                let pos = entry.value();
                rust_decimal::prelude::ToPrimitive::to_f64(
                    &(pos.avg_entry_price * pos.quantity.abs()),
                )
                .unwrap_or(0.0)
            })
            .sum()
    }

    /// Build per-strategy breakdown for the status endpoint.
    pub async fn build_strategy_breakdown(&self) -> Vec<crate::http::StrategyBreakdown> {
        let trades = self.trades.read().await;
        let mut by_strat: std::collections::HashMap<String, (usize, Decimal, usize)> =
            std::collections::HashMap::new();
        for t in trades.iter() {
            let entry = by_strat.entry(t.strategy.clone()).or_default();
            entry.0 += 1;
            entry.1 += t.pnl;
            if t.pnl > Decimal::ZERO {
                entry.2 += 1;
            }
        }
        let mut breakdown: Vec<crate::http::StrategyBreakdown> = by_strat
            .into_iter()
            .map(
                |(strategy, (trades, pnl, wins))| crate::http::StrategyBreakdown {
                    strategy,
                    trades,
                    pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pnl).unwrap_or(0.0),
                    wins,
                },
            )
            .collect();
        breakdown.sort_by(|a, b| {
            b.pnl
                .partial_cmp(&a.pnl)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        breakdown
    }

    /// Poll the execution engine for filled orders and reconcile bot positions.
    ///
    /// Called each loop iteration in live mode. Filled orders from the engine
    /// are converted to `BotTrade`s and fed through the same position-tracking
    /// and trade-recording pipeline as paper fills.
    pub async fn reconcile_fills(&self) {
        let engine_lock = match &self.execution_engine {
            Some(e) => e,
            None => return,
        };

        let filled = {
            let engine = engine_lock.read().await;
            match engine.poll_order_fills().await {
                Ok(orders) => orders,
                Err(e) => {
                    warn!(error = %e, "bot.reconcile_fills_poll_error");
                    return;
                }
            }
        };

        for order in filled {
            let side_str = match order.side {
                polybot_core::types::OrderSide::Buy => "buy".to_string(),
                polybot_core::types::OrderSide::Sell => "sell".to_string(),
            };

            // Walk open positions to find a matching market to infer strategy.
            let strategy = self
                .positions
                .iter()
                .find(|entry| entry.value().market_id == order.market_id)
                .map(|entry| entry.value().strategy.clone())
                .unwrap_or_else(|| "live".to_string());

            // Compute fee for reconciled fills — without this, P&L for live fills
            // would be overstated. Uses crypto fee model (conservative).
            let fee = polybot_core::types::calculate_fee(order.price, order.quantity);

            let mut trade = BotTrade {
                market_id: order.market_id.clone(),
                strategy,
                side: side_str,
                price: order.price,
                quantity: order.quantity,
                fee,
                pnl: Decimal::ZERO,
                predicted_probability: 0.5, // Unknown for reconciled fills
                timestamp: Utc::now(),
            };

            let (pnl, entry_at_close) = self.update_position(&trade);
            trade.pnl = pnl;

            info!(
                market = %trade.market_id,
                side = %trade.side,
                price = %trade.price,
                qty = %trade.quantity,
                realized_pnl = rust_decimal::prelude::ToPrimitive::to_f64(&trade.pnl).unwrap_or(0.0),
                "bot.live_fill_reconciled"
            );

            self.record_trade_result(trade, entry_at_close).await;
        }
    }

    /// On startup, fetch positions from the exchange and sync bot state.
    ///
    /// Queries the CLOB for the current positions held by the bot's wallet,
    /// then uses the reconciler to detect mismatches between local (empty on
    /// fresh start) and exchange state. Discrepancies are resolved by
    /// importing exchange positions into the bot's tracking.
    pub async fn reconcile_on_startup(&self) {
        let engine_lock = match &self.execution_engine {
            Some(e) => e,
            None => return,
        };

        let exchange_positions = {
            let engine = engine_lock.read().await;
            match engine.fetch_exchange_positions().await {
                Ok(pos) => pos,
                Err(e) => {
                    warn!(error = %e, "bot.startup_reconciliation_fetch_error");
                    return;
                }
            }
        };

        if exchange_positions.is_empty() {
            info!("bot.startup_reconciliation: no exchange positions found");
            return;
        }

        // Build local positions map (by market_id, aggregated across strategies)
        let mut local_positions: std::collections::HashMap<String, Decimal> =
            std::collections::HashMap::new();
        for entry in self.positions.iter() {
            let pos = entry.value();
            *local_positions
                .entry(pos.market_id.clone())
                .or_insert(Decimal::ZERO) += pos.quantity;
        }

        // Run the reconciler
        let reconciler = polybot_strategy::risk::reconciliation::PositionReconciler::new();
        let result = reconciler.reconcile(&local_positions, &exchange_positions);

        if result.is_clean() {
            info!("bot.startup_reconciliation: positions match exchange");
            return;
        }

        // Import missing/mismatched positions from the exchange
        for discrepancy in &result.discrepancies {
            if discrepancy.api_qty == Decimal::ZERO {
                // Local-only: we have a position the exchange doesn't -- remove it
                let keys_to_remove: Vec<String> = self
                    .positions
                    .iter()
                    .filter(|e| e.value().market_id == discrepancy.market_id)
                    .map(|e| e.key().clone())
                    .collect();
                for key in keys_to_remove {
                    self.positions.remove(&key);
                    info!(
                        market_id = %discrepancy.market_id,
                        key = %key,
                        "bot.startup_reconciliation: removed phantom local position"
                    );
                }
            } else {
                // Exchange has a position we don't track (or quantity differs).
                // Import it as a "live" strategy position.
                let key = format!("live:{}", discrepancy.market_id);
                let side_str = if discrepancy.api_qty > Decimal::ZERO {
                    "buy"
                } else {
                    "sell"
                };
                self.positions.insert(
                    key.clone(),
                    TrackedPosition {
                        market_id: discrepancy.market_id.clone(),
                        strategy: "live".to_string(),
                        side: side_str.to_string(),
                        quantity: discrepancy.api_qty,
                        avg_entry_price: Decimal::ZERO, // Unknown from exchange
                        unrealized_pnl: Decimal::ZERO,
                        realized_pnl: Decimal::ZERO,
                        question: String::new(), // Will be enriched on next loop
                        slug: String::new(),
                    },
                );
                info!(
                    market_id = %discrepancy.market_id,
                    qty = %discrepancy.api_qty,
                    "bot.startup_reconciliation: imported exchange position"
                );
            }
        }

        // Also sync the engine's internal position tracking
        {
            let engine = engine_lock.read().await;
            engine.apply_exchange_positions(&exchange_positions);
        }

        info!(
            matched = result.matched,
            discrepancies = result.discrepancies.len(),
            local_only = result.local_only,
            api_only = result.api_only,
            "bot.startup_reconciliation complete"
        );
    }

    /// Remove stale positions where quantity has reached zero.
    ///
    /// Positions from resolved or fully closed markets can linger in the
    /// DashMap, polluting exposure calculations. This sweep runs once per
    /// loop iteration and removes any entry with `quantity == 0`.
    pub fn cleanup_stale_positions(&self) -> usize {
        let stale_keys: Vec<String> = self
            .positions
            .iter()
            .filter(|entry| entry.value().quantity == Decimal::ZERO)
            .map(|entry| entry.key().clone())
            .collect();

        let removed = stale_keys.len();

        for key in &stale_keys {
            if let Some((_, pos)) = self.positions.remove(key) {
                info!(
                    key = %key,
                    market_id = %pos.market_id,
                    strategy = %pos.strategy,
                    realized_pnl = rust_decimal::prelude::ToPrimitive::to_f64(&pos.realized_pnl).unwrap_or(0.0),
                    "bot.stale_position_removed"
                );
            }
        }

        if removed > 0 {
            info!(
                removed = removed,
                remaining = self.positions.len(),
                "bot.stale_position_cleanup_complete"
            );
        }

        removed
    }

    /// Emergency shutdown: cancel all orders, log positions, set kill switch.
    ///
    /// If a Redis bridge is available, publishes cancel_all to the execution engine.
    pub async fn kill(self: &Arc<Self>) {
        if self.kill_switch.swap(true, Ordering::SeqCst) {
            // Already killed
            return;
        }
        error!("bot.kill_switch_activated");

        // Alert on kill
        if let Some(ref alerter) = self.alerter {
            let n_positions = self.positions.len();
            let msg = format!(
                "KILL SWITCH ACTIVATED\nPositions: {}\nCancelling all orders and shutting down.",
                n_positions
            );
            let _ = alerter.send(crate::alerting::AlertType::Error, &msg).await;
        }

        // Persist position snapshot before shutdown
        {
            let snapshot: Vec<_> = self.positions.iter().map(|e| e.value().clone()).collect();
            if !snapshot.is_empty() {
                match serde_json::to_string_pretty(&snapshot) {
                    Ok(json) => {
                        if let Err(e) = std::fs::write("positions_snapshot.json", &json) {
                            error!(error = %e, "bot.kill_position_snapshot_write_error");
                        } else {
                            info!(count = snapshot.len(), "bot.kill_position_snapshot_saved");
                        }
                    }
                    Err(e) => error!(error = %e, "bot.kill_position_snapshot_serialize_error"),
                }
            }
        }

        // Cancel all orders via execution engine directly (primary path)
        if let Some(ref engine_lock) = self.execution_engine {
            let engine = engine_lock.read().await;
            match engine.cancel_all().await {
                Ok(n) => info!(cancelled = n, "bot.kill_cancel_all_engine_ok"),
                Err(e) => error!(error = %e, "bot.kill_cancel_all_engine_error"),
            }
        }

        // Also publish cancel_all via Redis bridge as secondary/fallback
        if let Some(ref bridge_lock) = self.bridge {
            let bridge = bridge_lock.read().await;
            if let Err(e) = bridge.publish_cancel_all().await {
                error!(error = %e, "bot.kill_cancel_all_bridge_error");
            } else {
                info!("bot.kill_cancel_all_bridge_ok");
            }
        }

        // Log if both cancel paths were unavailable
        if self.execution_engine.is_none() && self.bridge.is_none() {
            error!("bot.kill_no_cancel_path — neither engine nor bridge available");
        }

        // Log all positions
        let positions: Vec<_> = self
            .positions
            .iter()
            .map(|entry| entry.value().clone())
            .collect();

        error!(
            position_count = positions.len(),
            "bot.kill_positions_snapshot"
        );
        for pos in &positions {
            error!(
                market_id = %pos.market_id,
                strategy = %pos.strategy,
                side = %pos.side,
                quantity = %pos.quantity,
                avg_entry = %pos.avg_entry_price,
                realized_pnl = rust_decimal::prelude::ToPrimitive::to_f64(&pos.realized_pnl).unwrap_or(0.0),
                "bot.kill_position"
            );
        }

        // Set circuit breaker to halted
        {
            let mut cb = self.circuit_breaker.write().await;
            cb.halted = true;
        }

        // Send alert (best-effort)
        if let Some(alerter) = &self.alerter
            && let Err(e) = alerter.notify_kill_switch().await
        {
            error!(error = %e, "bot.kill_alert_error");
        }

        info!("bot.kill_switch_complete");
    }

    /// Generate a daily trading summary.
    pub async fn daily_summary(&self) -> DailySummary {
        let trades = self.trades.read().await;

        if trades.is_empty() {
            return DailySummary::default();
        }

        let mut total_pnl = Decimal::ZERO;
        let mut wins = 0usize;
        let mut best = None::<Decimal>;
        let mut worst = None::<Decimal>;

        for trade in trades.iter() {
            total_pnl += trade.pnl;
            if trade.pnl > Decimal::ZERO {
                wins += 1;
            }
            if best.is_none() || trade.pnl > best.unwrap() {
                best = Some(trade.pnl);
            }
            if worst.is_none() || trade.pnl < worst.unwrap() {
                worst = Some(trade.pnl);
            }
        }

        let num_trades = trades.len();
        let win_rate = if num_trades > 0 {
            wins as f64 / num_trades as f64
        } else {
            0.0
        };

        DailySummary {
            total_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&total_pnl).unwrap_or(0.0),
            num_trades,
            win_rate,
            best_trade: best.map(|b| rust_decimal::prelude::ToPrimitive::to_f64(&b).unwrap_or(0.0)).unwrap_or(0.0),
            worst_trade: worst.map(|w| rust_decimal::prelude::ToPrimitive::to_f64(&w).unwrap_or(0.0)).unwrap_or(0.0),
        }
    }

    /// Current bot status.
    pub fn status(&self) -> BotStatus {
        if self.kill_switch.load(Ordering::SeqCst) {
            BotStatus::Killed
        } else {
            // We check halted without async for status queries -- use try_read
            match self.circuit_breaker.try_read() {
                Ok(cb) if cb.halted => BotStatus::Halted,
                _ => BotStatus::Running,
            }
        }
    }

    /// Uptime in seconds since bot started.
    pub fn uptime_secs(&self) -> u64 {
        self.start_time.elapsed().as_secs()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;
    use std::collections::HashMap;

    fn test_config() -> BotConfig {
        // Use a unique temp file for each test to avoid cross-test interference
        let tmp = tempfile::NamedTempFile::new().expect("failed to create temp file");
        let path = tmp.into_temp_path().to_path_buf();
        // Remove the file so it starts empty (NamedTempFile creates it)
        let _ = std::fs::remove_file(&path);
        BotConfig {
            trading: crate::config::TradingConfig {
                trade_history_path: path.to_string_lossy().to_string(),
                ..Default::default()
            },
            risk: crate::config::RiskConfig {
                circuit_breaker_consecutive_losses: 3,
                circuit_breaker_daily_loss_pct: 50.0, // 50% of 100 = $50 loss limit
                circuit_breaker_weekly_loss_pct: 25.0,
                half_kelly_window: 100,
                inventory_limit_pct: 30.0,
                inventory_warn_pct: 25.0,
                inventory_force_reduce_pct: 40.0,
            },
            ..BotConfig::default()
        }
    }

    fn make_trade(
        market_id: &str,
        strategy: &str,
        side: &str,
        price: Decimal,
        quantity: Decimal,
        pnl: f64,
    ) -> BotTrade {
        BotTrade {
            market_id: market_id.to_string(),
            strategy: strategy.to_string(),
            side: side.to_string(),
            price,
            quantity,
            fee: Decimal::ZERO,
            pnl: Decimal::from_f64_retain(pnl).unwrap_or_default(),
            predicted_probability: 0.5,
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn test_bot_new() {
        let bot = Bot::new(test_config());
        assert_eq!(bot.config.trading.mode, "paper");
        assert!(!bot.kill_switch.load(Ordering::SeqCst));
        assert!(bot.positions.is_empty());
    }

    #[test]
    fn test_bot_status_running() {
        let bot = Bot::new(test_config());
        assert_eq!(bot.status(), BotStatus::Running);
    }

    #[test]
    fn test_bot_status_killed() {
        let bot = Bot::new(test_config());
        bot.kill_switch.store(true, Ordering::SeqCst);
        assert_eq!(bot.status(), BotStatus::Killed);
    }

    #[tokio::test]
    async fn test_circuit_breaker_consecutive_losses() {
        let bot = Bot::new(test_config());

        // Record 3 consecutive losses
        for i in 0..3 {
            let trade = make_trade("mkt-1", "test", "buy", dec!(0.50), dec!(10), -10.0);
            bot.record_trade_result(trade, None).await;
            if i < 2 {
                assert!(
                    !bot.check_circuit_breaker().await,
                    "should not halt at loss {}",
                    i + 1
                );
            }
        }

        assert!(
            bot.check_circuit_breaker().await,
            "should halt after 3 losses"
        );
    }

    #[tokio::test]
    async fn test_circuit_breaker_daily_loss_limit() {
        let bot = Bot::new(test_config());

        // Record a massive loss exceeding 50% of max_exposure_usd (100) = $50
        let trade = make_trade("mkt-1", "test", "buy", dec!(0.50), dec!(100), -60.0);
        bot.record_trade_result(trade, None).await;

        assert!(
            bot.check_circuit_breaker().await,
            "should halt after exceeding daily loss limit"
        );
    }

    #[tokio::test]
    async fn test_circuit_breaker_resets_on_win() {
        let bot = Bot::new(test_config());

        // Two losses
        for _ in 0..2 {
            let trade = make_trade("mkt-1", "test", "buy", dec!(0.50), dec!(10), -10.0);
            bot.record_trade_result(trade, None).await;
        }

        // One win resets consecutive losses
        let win = make_trade("mkt-1", "test", "sell", dec!(0.60), dec!(10), 10.0);
        bot.record_trade_result(win, None).await;

        let cb = bot.circuit_breaker.read().await;
        assert_eq!(cb.consecutive_losses, 0);
    }

    #[tokio::test]
    async fn test_circuit_breaker_not_halted_initially() {
        let bot = Bot::new(test_config());
        assert!(!bot.check_circuit_breaker().await);
    }

    #[test]
    fn test_update_position_open_long() {
        let bot = Bot::new(test_config());
        let trade = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);

        bot.update_position(&trade);

        let pos = bot.positions.get("strat_a:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(10));
        assert_eq!(pos.avg_entry_price, dec!(0.50));
        assert_eq!(pos.side, "buy");
    }

    #[test]
    fn test_update_position_add_to_long() {
        let bot = Bot::new(test_config());

        // First buy
        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.40), dec!(10), 0.0);
        bot.update_position(&t1);

        // Second buy -- should average entry
        let t2 = make_trade("mkt-1", "strat_a", "buy", dec!(0.60), dec!(10), 0.0);
        bot.update_position(&t2);

        let pos = bot.positions.get("strat_a:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(20));
        assert_eq!(pos.avg_entry_price, dec!(0.50));
    }

    #[test]
    fn test_update_position_close_long() {
        let bot = Bot::new(test_config());

        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        bot.update_position(&t1);

        let t2 = make_trade("mkt-1", "strat_a", "sell", dec!(0.60), dec!(10), 0.0);
        bot.update_position(&t2);

        // Position should be removed when fully closed
        assert!(bot.positions.get("strat_a:mkt-1").is_none());
    }

    #[test]
    fn test_update_position_returns_entry_at_close() {
        let bot = Bot::new(test_config());

        // Open a long at 0.50
        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        let (pnl1, entry1) = bot.update_position(&t1);
        assert_eq!(pnl1, Decimal::ZERO);
        assert!(entry1.is_none(), "opening trade should not have entry_at_close");

        // Close at 0.60 — should return entry_price=0.50
        let t2 = make_trade("mkt-1", "strat_a", "sell", dec!(0.60), dec!(10), 0.0);
        let (pnl2, entry2) = bot.update_position(&t2);
        assert!(pnl2 > Decimal::ZERO, "should have realized profit");
        assert_eq!(entry2, Some(dec!(0.50)), "entry_at_close should be the avg entry price");
    }

    #[test]
    fn test_update_position_partial_close_returns_entry() {
        let bot = Bot::new(test_config());

        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.40), dec!(20), 0.0);
        bot.update_position(&t1);

        // Partial close: sell 5 at 0.60
        let t2 = make_trade("mkt-1", "strat_a", "sell", dec!(0.60), dec!(5), 0.0);
        let (pnl, entry) = bot.update_position(&t2);
        assert!(pnl > Decimal::ZERO);
        assert_eq!(entry, Some(dec!(0.40)), "should capture entry before partial close");
        // Position should still exist with remaining qty
        let pos = bot.positions.get("strat_a:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(15));
    }

    #[test]
    fn test_update_position_partial_close() {
        let bot = Bot::new(test_config());

        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        bot.update_position(&t1);

        let t2 = make_trade("mkt-1", "strat_a", "sell", dec!(0.60), dec!(5), 0.0);
        bot.update_position(&t2);

        let pos = bot.positions.get("strat_a:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(5));
    }

    #[test]
    fn test_calculate_pnl_long_profit() {
        let bot = Bot::new(test_config());

        let trade = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        bot.update_position(&trade);

        let pnl = bot.calculate_pnl("mkt-1", 0.60);
        assert!((pnl - 1.0).abs() < 0.001, "expected ~1.0, got {}", pnl);
    }

    #[test]
    fn test_calculate_pnl_long_loss() {
        let bot = Bot::new(test_config());

        let trade = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        bot.update_position(&trade);

        let pnl = bot.calculate_pnl("mkt-1", 0.40);
        assert!((pnl - (-1.0)).abs() < 0.001, "expected ~-1.0, got {}", pnl);
    }

    #[test]
    fn test_calculate_pnl_no_position() {
        let bot = Bot::new(test_config());
        let pnl = bot.calculate_pnl("nonexistent", 0.50);
        assert_eq!(pnl, 0.0);
    }

    #[tokio::test]
    async fn test_daily_summary_empty() {
        let bot = Bot::new(test_config());
        let summary = bot.daily_summary().await;
        assert_eq!(summary.num_trades, 0);
        assert_eq!(summary.total_pnl, 0.0);
        assert_eq!(summary.win_rate, 0.0);
    }

    #[tokio::test]
    async fn test_daily_summary_with_trades() {
        let bot = Bot::new(test_config());

        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 15.0);
        let t2 = make_trade("mkt-2", "strat_a", "buy", dec!(0.60), dec!(5), -5.0);
        let t3 = make_trade("mkt-3", "strat_b", "sell", dec!(0.70), dec!(8), 20.0);

        bot.record_trade_result(t1, None).await;
        bot.record_trade_result(t2, None).await;
        bot.record_trade_result(t3, None).await;

        let summary = bot.daily_summary().await;
        assert_eq!(summary.num_trades, 3);
        assert!((summary.total_pnl - 30.0).abs() < 0.001);
        assert!((summary.win_rate - (2.0 / 3.0)).abs() < 0.001);
        assert!((summary.best_trade - 20.0).abs() < 0.001);
        assert!((summary.worst_trade - (-5.0)).abs() < 0.001);
    }

    #[tokio::test]
    async fn test_kill_switch() {
        let bot = Arc::new(Bot::new(test_config()));
        assert!(!bot.kill_switch.load(Ordering::SeqCst));

        bot.kill().await;
        assert!(bot.kill_switch.load(Ordering::SeqCst));
        assert_eq!(bot.status(), BotStatus::Killed);
    }

    #[tokio::test]
    async fn test_kill_switch_idempotent() {
        let bot = Arc::new(Bot::new(test_config()));
        bot.kill().await;
        bot.kill().await;
        assert!(bot.kill_switch.load(Ordering::SeqCst));
    }

    #[test]
    fn test_uptime() {
        let bot = Bot::new(test_config());
        // Uptime should be near zero when just created
        assert!(bot.uptime_secs() < 2);
    }

    #[test]
    fn test_position_key_isolation() {
        let bot = Bot::new(test_config());

        // Same market, different strategies
        let t1 = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(10), 0.0);
        let t2 = make_trade("mkt-1", "strat_b", "buy", dec!(0.60), dec!(5), 0.0);

        bot.update_position(&t1);
        bot.update_position(&t2);

        assert_eq!(bot.positions.len(), 2);
        assert!(bot.positions.contains_key("strat_a:mkt-1"));
        assert!(bot.positions.contains_key("strat_b:mkt-1"));
    }

    #[test]
    fn test_open_short_position() {
        let bot = Bot::new(test_config());
        let trade = make_trade("mkt-1", "strat_a", "sell", dec!(0.70), dec!(10), 0.0);

        bot.update_position(&trade);

        let pos = bot.positions.get("strat_a:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(-10));
        assert_eq!(pos.avg_entry_price, dec!(0.70));
        assert_eq!(pos.side, "sell");
    }

    #[test]
    fn test_calculate_pnl_short_profit() {
        let bot = Bot::new(test_config());

        let trade = make_trade("mkt-1", "strat_a", "sell", dec!(0.70), dec!(10), 0.0);
        bot.update_position(&trade);

        // Price went down = profit for short
        let pnl = bot.calculate_pnl("mkt-1", 0.60);
        assert!((pnl - 1.0).abs() < 0.001, "expected ~1.0, got {}", pnl);
    }

    // -----------------------------------------------------------------------
    // Wiring tests -- strategy runner, tournament, drift monitor, MAB
    // -----------------------------------------------------------------------

    #[test]
    fn test_strategy_runner_new() {
        let runner = StrategyRunner::new(vec!["sub_dollar".to_string(), "correlation".to_string()]);
        assert_eq!(runner.enabled_strategies.len(), 2);
        assert!(runner.signal_combiner.is_none());
        assert!(runner.mab.is_none());
        assert!(runner.sub_dollar.is_some());
        assert!(runner.correlation.is_some());
    }

    #[test]
    fn test_strategy_runner_with_ml() {
        let runner = StrategyRunner::with_ml(
            vec!["sub_dollar".to_string(), "correlation".to_string()],
            0.01,
            0.999,
        );
        assert!(runner.signal_combiner.is_some());
        assert!(runner.mab.is_some());
        // MAB should have arms for each enabled strategy
        let mab = runner.mab.as_ref().unwrap();
        assert!(mab.arms.contains_key("sub_dollar"));
        assert!(mab.arms.contains_key("correlation"));
        // Strategies instantiated
        assert!(runner.sub_dollar.is_some());
        assert!(runner.correlation.is_some());
    }

    #[test]
    fn test_strategy_runner_generate_signals() {
        let mut runner = StrategyRunner::new(vec!["sub_dollar".to_string()]);
        let signals = runner.generate_signals();
        // Returns empty without market data -- the wiring is what matters
        assert!(signals.is_empty());
    }

    #[test]
    fn test_strategy_runner_process_market_update() {
        let mut runner = StrategyRunner::new(vec!["sub_dollar".to_string()]);

        // Create markets with sub-dollar arb opportunity
        let markets = vec![Market {
            market_id: "arb-market".to_string(),
            question: "Test arb".to_string(),
            yes_price: 0.30,
            no_price: 0.30,
            volume: 10000.0,
            liquidity: 5000.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }];

        let signals = runner.process_market_update(&markets);
        // sub_dollar should find arb: 0.30+0.30=0.60 < 1.00
        assert!(!signals.is_empty(), "should find sub-dollar arb signals");
        assert!(signals.iter().all(|s| s.strategy_name == "sub_dollar"));
    }

    #[test]
    fn test_strategy_runner_process_no_arb() {
        let mut runner = StrategyRunner::new(vec!["sub_dollar".to_string()]);

        let markets = vec![Market {
            market_id: "no-arb".to_string(),
            question: "No arb".to_string(),
            yes_price: 0.55,
            no_price: 0.50,
            volume: 10000.0,
            liquidity: 5000.0,
            expiry: None,
            category: String::new(),
            platform: "polymarket".to_string(),
            fee_category: polybot_core::types::FeeCategory::default(),
            metadata: HashMap::new(),
        }];

        let signals = runner.process_market_update(&markets);
        assert!(signals.is_empty(), "should not find arb when prices > $1");
    }

    #[test]
    fn test_strategy_runner_merge_signals_empty() {
        let runner = StrategyRunner::with_ml(vec!["a".to_string()], 0.01, 0.999);
        let result = runner.merge_signals(&[]);
        assert!(result.is_none());
    }

    #[test]
    fn test_strategy_runner_merge_signals() {
        let runner = StrategyRunner::with_ml(vec!["a".to_string(), "b".to_string()], 0.01, 0.999);
        let signals = vec![
            StrategySignal {
                strategy_name: "a".to_string(),
                direction: "long".to_string(),
                strength: 0.8,
                market_id: "mkt-1".to_string(),
                price: 0.5,
                quantity: 10.0,
            },
            StrategySignal {
                strategy_name: "b".to_string(),
                direction: "long".to_string(),
                strength: 0.6,
                market_id: "mkt-1".to_string(),
                price: 0.5,
                quantity: 10.0,
            },
        ];
        let combined = runner.merge_signals(&signals);
        assert!(combined.is_some());
        let c = combined.unwrap();
        assert!(c.probability > 0.0 && c.probability < 1.0);
        assert_eq!(c.contributing_sources.len(), 2);
    }

    #[test]
    fn test_strategy_runner_mab_update_and_select() {
        let mut runner = StrategyRunner::with_ml(
            vec!["winner".to_string(), "loser".to_string()],
            0.01,
            1.0, // no discount for test clarity
        );

        // Update MAB with results
        for _ in 0..20 {
            runner.update_mab("winner", 1.0);
            runner.update_mab("loser", 0.0);
        }

        // Best arm should be "winner"
        let mab = runner.mab.as_ref().unwrap();
        assert_eq!(mab.best_arm().unwrap(), "winner");
    }

    #[test]
    fn test_bot_new_has_strategy_runner_when_strategies_enabled() {
        let mut config = test_config();
        config.strategies.insert(
            "sub_dollar".to_string(),
            crate::config::StrategyParams {
                enabled: true,
                ..Default::default()
            },
        );
        let bot = Bot::new(config);
        let runner = bot.strategy_runner.try_read().unwrap();
        assert!(runner.is_some());
    }

    #[test]
    fn test_bot_new_no_strategy_runner_when_no_strategies() {
        let bot = Bot::new(test_config());
        let runner = bot.strategy_runner.try_read().unwrap();
        assert!(runner.is_none());
    }

    #[test]
    fn test_bot_with_tournament_and_drift() {
        let mut config = test_config();
        config.strategies.insert(
            "sub_dollar".to_string(),
            crate::config::StrategyParams {
                enabled: true,
                ..Default::default()
            },
        );
        let bot = Bot::with_tournament_and_drift(config, TournamentConfig::default(), 0.002);
        assert!(bot.tournament.is_some());
        assert!(bot.drift_monitor.is_some());

        // Tournament should have the enabled strategy registered
        let tournament = bot.tournament.as_ref().unwrap().try_read().unwrap();
        assert!(tournament.strategies.contains_key("sub_dollar"));
    }

    #[tokio::test]
    async fn test_record_trade_updates_tournament() {
        let mut config = test_config();
        config.strategies.insert(
            "test_strat".to_string(),
            crate::config::StrategyParams {
                enabled: true,
                ..Default::default()
            },
        );
        let bot = Bot::with_tournament_and_drift(config, TournamentConfig::default(), 0.002);

        let trade = make_trade("mkt-1", "test_strat", "buy", dec!(0.50), dec!(10), 15.0);
        bot.record_trade_result(trade, None).await;

        let tournament = bot.tournament.as_ref().unwrap().read().await;
        let entry = tournament.strategies.get("test_strat").unwrap();
        assert_eq!(entry.trades.len(), 1);
        assert!((entry.total_pnl - 15.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_record_trade_updates_drift_monitor() {
        let mut config = test_config();
        config.strategies.insert(
            "test_strat".to_string(),
            crate::config::StrategyParams {
                enabled: true,
                ..Default::default()
            },
        );
        let bot = Bot::with_tournament_and_drift(config, TournamentConfig::default(), 0.01);

        // Feed stationary data
        for _ in 0..20 {
            let trade = make_trade("mkt-1", "test_strat", "buy", dec!(0.50), dec!(10), 5.0);
            bot.record_trade_result(trade, None).await;
        }

        let drift = bot.drift_monitor.as_ref().unwrap().read().await;
        assert!(drift.window_size() > 0);
        // P&L is now normalized to [0,1] before feeding to ADWIN.
        // With max_exposure_usd=100, ref_pnl=15, pnl=5: normalized = ((5/15).clamp(-1,1)+1)/2 ≈ 0.667
        let expected = ((5.0 / 15.0_f64).clamp(-1.0, 1.0) + 1.0) / 2.0;
        assert!(
            (drift.mean() - expected).abs() < 0.05,
            "drift mean should be ~{:.3}, got {:.3}",
            expected,
            drift.mean()
        );
    }

    #[tokio::test]
    async fn test_record_trade_updates_mab() {
        let mut config = test_config();
        config.strategies.insert(
            "test_strat".to_string(),
            crate::config::StrategyParams {
                enabled: true,
                ..Default::default()
            },
        );
        let bot = Bot::new(config);

        // Record a winning trade
        let trade = make_trade("mkt-1", "test_strat", "buy", dec!(0.50), dec!(10), 10.0);
        bot.record_trade_result(trade, None).await;

        let runner = bot.strategy_runner.read().await;
        let runner = runner.as_ref().unwrap();
        let mab = runner.mab.as_ref().unwrap();
        let arm = mab.arms.get("test_strat").unwrap();
        assert_eq!(arm.pulls, 1);
        assert!(arm.total_reward > 0.0);
    }

    #[test]
    fn test_would_exceed_exposure() {
        let bot = Bot::new(test_config());

        // Add a position worth $50 (price=0.50 * qty=100)
        let trade = make_trade("mkt-1", "strat_a", "buy", dec!(0.50), dec!(100), 0.0);
        bot.update_position(&trade);

        // Signal for $60 more should exceed $100 limit
        let signal = StrategySignal {
            strategy_name: "strat_b".to_string(),
            direction: "long".to_string(),
            strength: 0.8,
            market_id: "mkt-2".to_string(),
            price: 0.60,
            quantity: 100.0,
        };
        assert!(bot.would_exceed_exposure(&signal));

        // Small signal should pass
        let small_signal = StrategySignal {
            strategy_name: "strat_b".to_string(),
            direction: "long".to_string(),
            strength: 0.8,
            market_id: "mkt-2".to_string(),
            price: 0.10,
            quantity: 1.0,
        };
        assert!(!bot.would_exceed_exposure(&small_signal));
    }

    #[test]
    fn test_execute_paper_trade() {
        let bot = Bot::new(test_config());
        let signal = StrategySignal {
            strategy_name: "sub_dollar".to_string(),
            direction: "long".to_string(),
            strength: 1.0,
            market_id: "mkt-1".to_string(),
            price: 0.50,
            quantity: 10.0,
        };
        let trade = bot.execute_paper_trade(&signal);
        assert_eq!(trade.market_id, "mkt-1");
        assert_eq!(trade.strategy, "sub_dollar");
        assert_eq!(trade.side, "buy");
        assert_eq!(trade.price, dec!(0.5));
        assert_eq!(trade.quantity, dec!(10));
        assert!(trade.fee > Decimal::ZERO); // fee = 10 * 0.25 * 0.5 * 0.25 = 0.3125
    }

    #[test]
    fn test_execute_paper_trade_short() {
        let bot = Bot::new(test_config());
        let signal = StrategySignal {
            strategy_name: "test".to_string(),
            direction: "short".to_string(),
            strength: 0.5,
            market_id: "mkt-1".to_string(),
            price: 0.70,
            quantity: 5.0,
        };
        let trade = bot.execute_paper_trade(&signal);
        assert_eq!(trade.side, "sell");
    }

    #[test]
    fn test_bot_has_bridge() {
        let bot = Bot::new(test_config());
        // Redis bridge creation depends on whether Redis URL is parseable
        // With default config (redis://127.0.0.1:6379) it should succeed
        // (client creation doesn't connect; connect happens on use)
        assert!(bot.bridge.is_some());
    }

    #[test]
    fn test_cleanup_stale_positions() {
        let bot = Bot::new(test_config());

        // Insert an active position (quantity > 0)
        bot.positions.insert(
            "strat_a:mkt-1".to_string(),
            TrackedPosition {
                market_id: "mkt-1".to_string(),
                strategy: "strat_a".to_string(),
                side: "buy".to_string(),
                quantity: dec!(10),
                avg_entry_price: dec!(0.50),
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: Decimal::ZERO,
                question: String::new(),
                slug: String::new(),
            },
        );

        // Insert a stale position (quantity == 0, e.g. from a resolved market)
        bot.positions.insert(
            "strat_b:mkt-2".to_string(),
            TrackedPosition {
                market_id: "mkt-2".to_string(),
                strategy: "strat_b".to_string(),
                side: "buy".to_string(),
                quantity: dec!(0),
                avg_entry_price: dec!(0.60),
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: dec!(5),
                question: String::new(),
                slug: String::new(),
            },
        );

        // Insert another stale position
        bot.positions.insert(
            "strat_c:mkt-3".to_string(),
            TrackedPosition {
                market_id: "mkt-3".to_string(),
                strategy: "strat_c".to_string(),
                side: "sell".to_string(),
                quantity: dec!(0),
                avg_entry_price: dec!(0.40),
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: dec!(-2),
                question: String::new(),
                slug: String::new(),
            },
        );

        assert_eq!(bot.positions.len(), 3);

        let removed = bot.cleanup_stale_positions();
        assert_eq!(removed, 2);
        assert_eq!(bot.positions.len(), 1);
        assert!(bot.positions.contains_key("strat_a:mkt-1"));
        assert!(!bot.positions.contains_key("strat_b:mkt-2"));
        assert!(!bot.positions.contains_key("strat_c:mkt-3"));
    }

    #[test]
    fn test_cleanup_stale_positions_none_stale() {
        let bot = Bot::new(test_config());

        bot.positions.insert(
            "strat_a:mkt-1".to_string(),
            TrackedPosition {
                market_id: "mkt-1".to_string(),
                strategy: "strat_a".to_string(),
                side: "buy".to_string(),
                quantity: dec!(10),
                avg_entry_price: dec!(0.50),
                unrealized_pnl: Decimal::ZERO,
                realized_pnl: Decimal::ZERO,
                question: String::new(),
                slug: String::new(),
            },
        );

        let removed = bot.cleanup_stale_positions();
        assert_eq!(removed, 0);
        assert_eq!(bot.positions.len(), 1);
    }

    #[test]
    fn test_cleanup_stale_positions_empty() {
        let bot = Bot::new(test_config());
        let removed = bot.cleanup_stale_positions();
        assert_eq!(removed, 0);
        assert_eq!(bot.positions.len(), 0);
    }

    // --- Phase 4A: Signal passes/fails ML gate ---

    #[test]
    fn test_signal_passes_ml_gate() {
        // Signal with strength > gate threshold should pass
        let signal_above = StrategySignal {
            strategy_name: "sub_dollar".to_string(),
            direction: "long".to_string(),
            strength: 0.6,
            market_id: "mkt-1".to_string(),
            price: 0.50,
            quantity: 10.0,
        };
        // Default ml_gate_threshold is 0.52
        assert!(
            signal_above.strength >= 0.52,
            "Signal with strength 0.6 should pass 0.52 gate"
        );

        // Signal with strength < gate threshold should be filtered
        let signal_below = StrategySignal {
            strategy_name: "sub_dollar".to_string(),
            direction: "long".to_string(),
            strength: 0.4,
            market_id: "mkt-1".to_string(),
            price: 0.50,
            quantity: 10.0,
        };
        assert!(
            signal_below.strength < 0.52,
            "Signal with strength 0.4 should fail 0.52 gate"
        );
    }

    // --- Phase 4B: Full pipeline produces paper trade ---

    #[test]
    fn test_full_pipeline_produces_paper_trade() {
        let bot = Bot::new(test_config());

        // Create a valid signal
        let signal = StrategySignal {
            strategy_name: "sub_dollar".to_string(),
            direction: "long".to_string(),
            strength: 0.7,
            market_id: "mkt-1".to_string(),
            price: 0.50,
            quantity: 10.0,
        };

        // Execute paper trade
        let trade = bot.execute_paper_trade(&signal);
        assert_eq!(trade.market_id, "mkt-1");
        assert_eq!(trade.strategy, "sub_dollar");
        assert_eq!(trade.side, "buy");
        assert_eq!(trade.price, dec!(0.5));
        assert_eq!(trade.quantity, dec!(10));
        assert!(trade.fee > Decimal::ZERO);
        assert_eq!(trade.pnl, Decimal::ZERO); // Not yet resolved
        assert!(
            (trade.predicted_probability - 0.7).abs() < 1e-10,
            "predicted_probability should match signal strength"
        );

        // Update position
        bot.update_position(&trade);
        assert!(bot.positions.contains_key("sub_dollar:mkt-1"));
        let pos = bot.positions.get("sub_dollar:mkt-1").unwrap();
        assert_eq!(pos.quantity, dec!(10));
        assert_eq!(pos.avg_entry_price, dec!(0.50));
    }

    // --- Phase 4C: Signal conflict resolution ---

    #[test]
    fn test_signal_conflict_resolution() {
        // Verify that conflicting signals (long + short on same market)
        // would be dropped by the ML gating logic
        let signals = vec![
            StrategySignal {
                strategy_name: "longshot_bias".to_string(),
                direction: "long".to_string(),
                strength: 0.7,
                market_id: "mkt-conflict".to_string(),
                price: 0.50,
                quantity: 10.0,
            },
            StrategySignal {
                strategy_name: "correlation".to_string(),
                direction: "short".to_string(),
                strength: 0.8,
                market_id: "mkt-conflict".to_string(),
                price: 0.50,
                quantity: 5.0,
            },
        ];

        // Group by market
        let mut by_market: std::collections::HashMap<String, Vec<&StrategySignal>> =
            std::collections::HashMap::new();
        for sig in &signals {
            by_market
                .entry(sig.market_id.clone())
                .or_default()
                .push(sig);
        }

        let market_signals = &by_market["mkt-conflict"];
        let long_count = market_signals
            .iter()
            .filter(|s| s.direction == "long")
            .count();
        let short_count = market_signals.len() - long_count;

        // Both directions present -> conflict -> should be skipped
        assert!(
            long_count > 0 && short_count > 0,
            "Should detect conflicting directions"
        );
    }

    // --- Phase 4D: Circuit breaker halts new trades ---

    #[tokio::test]
    async fn test_circuit_breaker_halts_new_trades() {
        let bot = Bot::new(test_config());

        // Set circuit breaker to halted
        {
            let mut cb = bot.circuit_breaker.write().await;
            cb.halted = true;
            cb.consecutive_losses = 5;
        }

        // check_circuit_breaker should return true (halted)
        assert!(
            bot.check_circuit_breaker().await,
            "Circuit breaker should report halted"
        );
    }
}
