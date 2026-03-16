//! Main bot orchestrator — core trading loop, position tracking, circuit breaker.
//!
//! Ported from `python/bot.py`. This module ties together strategies, risk management,
//! alerting, and the Redis bridge into a single async runtime.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use chrono::{DateTime, Datelike, Utc};
use dashmap::DashMap;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

use crate::alerting::AlertManager;
use crate::bridge::RedisBridge;
use crate::config::BotConfig;
use crate::tournament::{PaperTrade, Tournament, TournamentConfig};

use polybot_data::clients::GammaClient;

// Strategy re-exports from polybot-strategy
use polybot_strategy::ml::adwin::AdwinDetector;
use polybot_strategy::ml::mab::ThompsonSampler;
use polybot_strategy::ml::signal_combiner::{BayesianStacker, CombinedSignal, SignalSource};
use polybot_strategy::models::Market;

// Strategy types
use polybot_strategy::strategy::{
    CorrelationStrategy, LateWindowStrategy, LongshotBiasStrategy, MarketMakerStrategy,
    NegRiskArbStrategy, OracleWindowStrategy, SmartMoneyStrategy, SubDollarStrategy,
};

// ---------------------------------------------------------------------------
// Supporting types
// ---------------------------------------------------------------------------

/// State of the circuit breaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerState {
    pub consecutive_losses: u32,
    pub daily_pnl: f64,
    pub weekly_pnl: f64,
    pub halted: bool,
    pub last_reset: DateTime<Utc>,
}

impl Default for CircuitBreakerState {
    fn default() -> Self {
        Self {
            consecutive_losses: 0,
            daily_pnl: 0.0,
            weekly_pnl: 0.0,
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
    pub pnl: f64,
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
    pub unrealized_pnl: f64,
    pub realized_pnl: f64,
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
    late_window: Option<LateWindowStrategy>,
    longshot_bias: Option<LongshotBiasStrategy>,
    market_maker: Option<MarketMakerStrategy>,
    negrisk_arb: Option<NegRiskArbStrategy>,
    oracle_window: Option<OracleWindowStrategy>,
    smart_money: Option<SmartMoneyStrategy>,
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
            late_window: None,
            longshot_bias: None,
            market_maker: None,
            negrisk_arb: None,
            oracle_window: None,
            smart_money: None,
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
            late_window: None,
            longshot_bias: None,
            market_maker: None,
            negrisk_arb: None,
            oracle_window: None,
            smart_money: None,
        };
        runner.instantiate_strategies(&enabled_strategies);

        // Seed BayesianStacker with historical Sharpe ratios from backtesting.
        // This gives day-1 live trading an informed prior instead of uniform weights.
        if let Some(ref mut stacker) = runner.signal_combiner {
            let sharpe_priors: &[(&str, f64)] = &[
                ("correlation", 17.25),
                ("smart_money", 15.44),
                ("kalman_edge", 9.42),
                ("neg_risk_arb", 9.34),
                ("volatility", 9.18),
                ("vwap_divergence", 8.46),
                ("hawkes_informed", 8.18),
                ("longshot_bias", 7.67),
                ("mean_reversion_exit", 7.67),
                ("late_window", 1.52),
                ("sub_dollar", 6.51),
                ("ai_arb", 3.01),
                ("news_sentiment", 3.60),
                ("hmm_regime", 3.24),
                ("online_learner", 0.50),
                ("oracle_window", 0.50),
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
                "late_window" => {
                    self.late_window = Some(LateWindowStrategy::default());
                }
                "longshot_bias" => {
                    self.longshot_bias = Some(LongshotBiasStrategy::new(Default::default()));
                }
                "market_maker" => {
                    self.market_maker = Some(MarketMakerStrategy::default());
                }
                "negrisk_arb" => {
                    self.negrisk_arb = Some(NegRiskArbStrategy::new(Default::default()));
                }
                "oracle_window" => {
                    self.oracle_window = Some(OracleWindowStrategy::new(Default::default()));
                }
                "smart_money" => {
                    self.smart_money = Some(SmartMoneyStrategy::new(Default::default()));
                }
                // ai_arb and cross_platform require async; handled in process_async
                "ai_arb" | "cross_platform" => {
                    debug!(strategy = %name, "strategy_runner.async_strategy_registered");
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
    /// - `late_window`: `evaluate(WindowData)` -> Option<Signal>
    /// - `longshot_bias`: `generate_signal(&Market)` -> Option<Signal>
    /// - `oracle_window`: `generate_signal(&Market)` -> Option<Signal>
    /// - `smart_money`: `generate_signal(&Market)` -> Option<Signal>
    /// - `market_maker`: needs Orderbook + Position (skipped for market-only updates)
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
                "oracle_window" => {
                    if let Some(ref strat) = self.oracle_window {
                        for market in markets {
                            if let Some(sig) = strat.generate_signal(market) {
                                let direction = match sig.direction {
                                    polybot_strategy::models::SignalDirection::Long => "long",
                                    polybot_strategy::models::SignalDirection::Short => "short",
                                    polybot_strategy::models::SignalDirection::Flat => continue,
                                };
                                signals.push(StrategySignal {
                                    strategy_name: "oracle_window".to_string(),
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
                "smart_money" => {
                    if let Some(ref strat) = self.smart_money {
                        for market in markets {
                            if let Some(sig) = strat.generate_signal(market) {
                                let direction = match sig.direction {
                                    polybot_strategy::models::SignalDirection::Long => "long",
                                    polybot_strategy::models::SignalDirection::Short => "short",
                                    polybot_strategy::models::SignalDirection::Flat => continue,
                                };
                                signals.push(StrategySignal {
                                    strategy_name: "smart_money".to_string(),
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
                // late_window needs WindowData, not plain Markets -- skip here
                "late_window" => {
                    debug!("strategy_runner.late_window.needs_window_data");
                }
                // market_maker needs Orderbook+Position -- skip here
                "market_maker" => {
                    debug!("strategy_runner.market_maker.needs_orderbook");
                }
                // negrisk_arb needs NegRiskMarket -- skip here
                "negrisk_arb" => {
                    debug!("strategy_runner.negrisk_arb.needs_negrisk_market");
                }
                // ai_arb and cross_platform are async -- skip in sync path
                "ai_arb" | "cross_platform" => {
                    debug!(strategy = %strategy_name, "strategy_runner.requires_async");
                }
                _ => {}
            }
        }

        // Optionally merge through signal combiner
        if signals.len() > 1
            && let Some(ref combiner) = self.signal_combiner
        {
            let sources: Vec<SignalSource> = signals
                .iter()
                .map(|s| {
                    SignalSource::new(
                        &s.strategy_name,
                        1.0 / signals.len() as f64,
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

        let sources: Vec<SignalSource> = signals
            .iter()
            .map(|s| {
                SignalSource::new(
                    &s.strategy_name,
                    1.0 / signals.len() as f64,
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
    /// Equity curve snapshots.
    pub equity_curve: RwLock<Vec<f64>>,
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
                engine = engine.with_private_key(key);
                info!("bot.execution_engine_initialized (live, key loaded)");
            } else {
                warn!("bot.execution_engine_no_private_key — live orders will fail");
            }
            Some(RwLock::new(engine))
        } else {
            None
        };

        Self {
            config,
            positions: DashMap::new(),
            trades: RwLock::new(Vec::new()),
            equity_curve: RwLock::new(Vec::new()),
            circuit_breaker: RwLock::new(CircuitBreakerState::default()),
            kill_switch: AtomicBool::new(false),
            alerter,
            start_time: Instant::now(),
            strategy_runner: RwLock::new(strategy_runner),
            tournament: None,
            drift_monitor: None,
            bridge,
            execution_engine,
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
        let price = Decimal::try_from(signal.price).unwrap_or(Decimal::ZERO);
        let quantity = Decimal::try_from(signal.quantity).unwrap_or(Decimal::ONE);

        // Compute fee using Polymarket formula: fee = quantity * 0.25 * p * (1 - p)^2
        let quarter = Decimal::new(25, 2);
        let one = Decimal::ONE;
        let fee = quantity * quarter * price * (one - price) * (one - price);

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
            pnl: 0.0, // Will be calculated when position closes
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

        let interval = tokio::time::Duration::from_millis(self.config.trading.loop_interval_ms);

        // Stateful accumulator builds rolling price/timestamp history across
        // loop iterations so all 20 generators get sufficient data.
        let mut state_accumulator = crate::signal_adapter::LiveStateAccumulator::new();

        // Pre-allocate generators once (20 boxed trait objects) instead of per-iteration.
        let generators = polybot_backtest::signal_generator::all_generators();

        // Inject strategy params from config into base_params so generators use
        // optimized thresholds (min_volume, divergence_threshold, etc.) from TOML.
        let base_params = {
            let mut p = std::collections::HashMap::new();
            p.insert(
                "_capital".to_string(),
                serde_json::Value::from(self.config.trading.max_exposure_usd),
            );
            for strat_config in self.config.strategies.values() {
                // Inject all strategy-specific params (they share a flat namespace;
                // generators only read keys they recognize via get_f64/get_i64).
                for (key, val) in &strat_config.params {
                    if let Some(f) = val.as_float() {
                        p.insert(key.clone(), serde_json::Value::from(f));
                    } else if let Some(i) = val.as_integer() {
                        p.insert(key.clone(), serde_json::Value::from(i));
                    }
                }
            }
            if !p.is_empty() {
                info!(n_params = p.len(), "bot.strategy_params_injected");
            }
            p
        };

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
                        cb.daily_pnl, cb.weekly_pnl, cb.consecutive_losses
                    );
                    drop(cb);
                    let _ = alerter.send(crate::alerting::AlertType::Error, &msg).await;
                }
                warn!("bot.circuit_breaker_halted, skipping iteration");
                tokio::time::sleep(interval).await;
                continue;
            }

            // --- Fetch and filter market data ---
            let gamma_markets = {
                let gamma = GammaClient::default_url();
                let fetch_limit = (self.config.trading.max_positions * 5).max(50); // 5x positions
                match gamma
                    .get_markets(true, false, fetch_limit, 0, "volume")
                    .await
                {
                    Ok(gms) => {
                        // Filter out low-quality markets: require minimum volume and
                        // valid prices (not 0 or 1 extremes which indicate resolved/dead markets)
                        let min_vol = self.config.trading.max_exposure_usd * 5.0; // 5x exposure as min volume
                        gms.into_iter()
                            .filter(|m| {
                                m.volume >= min_vol
                                    && m.yes_price > 0.02
                                    && m.yes_price < 0.98
                                    && m.liquidity > 500.0
                            })
                            .collect::<Vec<_>>()
                    }
                    Err(e) => {
                        warn!(error = %e, "bot.market_fetch_failed, skipping iteration");
                        tokio::time::sleep(interval).await;
                        continue;
                    }
                }
            };

            if gamma_markets.is_empty() {
                debug!("bot.no_markets_after_filter");
                tokio::time::sleep(interval).await;
                continue;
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
            let signals = {
                let live_states = state_accumulator.update(&gamma_markets);

                // Inject rolling win rate for adaptive regime detection
                let mut iter_params = base_params.clone();
                {
                    let trades = self.trades.read().await;
                    if trades.len() >= 20 {
                        let recent: Vec<&BotTrade> = trades.iter().rev().take(100).collect();
                        let wins = recent.iter().filter(|t| t.pnl > 0.0).count();
                        let wr = wins as f64 / recent.len() as f64;
                        iter_params
                            .insert("_rolling_win_rate".to_string(), serde_json::Value::from(wr));
                    }
                }

                let mut raw_signals: Vec<StrategySignal> = Vec::with_capacity(200);
                for generator in &generators {
                    let decisions = generator.generate_signals(live_states, &iter_params);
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
                            strength: 0.5,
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

                for (market_id, market_signals) in &by_market {
                    if market_signals.len() == 1 {
                        // Single strategy conviction — execute directly
                        gated_signals.push(market_signals[0].clone());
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
                        if combined.probability < self.config.ml.ml_gate_threshold {
                            debug!(
                                market_id = %market_id,
                                probability = format!("{:.4}", combined.probability),
                                "bot.low_confidence_skipped"
                            );
                            continue;
                        }

                        // Pick the best signal by strength
                        let best = market_signals
                            .iter()
                            .max_by(|a, b| {
                                a.strength
                                    .partial_cmp(&b.strength)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .unwrap();

                        let mut selected = (*best).clone();
                        // Scale quantity by combined confidence
                        selected.quantity *= (0.5 + combined.probability).min(1.5);
                        selected.strength = combined.probability;
                        gated_signals.push(selected);
                    } else {
                        // No combiner — just take the first signal
                        gated_signals.push(market_signals[0].clone());
                    }
                }

                // MAB feedback: select best strategy for logging
                if let Some(ref mut runner) = *runner
                    && let Some(selected) = runner.mab_select()
                {
                    info!(selected = %selected, "bot.mab_selected_strategy");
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
                if trades.len() >= 10 {
                    let pnls: Vec<f64> = trades.iter().rev().take(100).map(|t| t.pnl).collect();
                    polybot_strategy::optimization::kelly::dynamic_kelly(&pnls, 100)
                        .clamp(0.01, 0.15)
                } else {
                    0.035 // flat 3.5% until enough history
                }
            };

            // Build market question lookup for readable trade logs
            let market_questions: std::collections::HashMap<&str, &str> = gamma_markets
                .iter()
                .map(|gm| (gm.market_id.as_str(), gm.question.as_str()))
                .collect();

            for signal in &signals {
                // Risk check
                if self.would_exceed_exposure(signal) {
                    continue;
                }

                // Apply Kelly sizing: scale quantity by Kelly fraction
                let mut sized_signal = signal.clone();
                let base_qty =
                    self.config.trading.max_exposure_usd * kelly_scale / signal.price.max(0.01);
                sized_signal.quantity = base_qty.max(1.0);

                // Execute based on mode
                if self.config.trading.mode == "paper" {
                    // Paper mode: immediate fill at signal price
                    let trade = self.execute_paper_trade(&sized_signal);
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

                    // Update position
                    self.update_position(&trade);

                    // Record result (feeds circuit breaker, tournament, ADWIN, MAB)
                    self.record_trade_result(trade).await;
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
                                info!(
                                    strategy = %sized_signal.strategy_name,
                                    side = %format!("{:?}", order.side),
                                    market = %question,
                                    price = %order.price,
                                    quantity = %order.quantity,
                                    "bot.live_order_placed"
                                );
                                // Track as BotTrade
                                let trade = BotTrade {
                                    market_id: sized_signal.market_id.clone(),
                                    strategy: sized_signal.strategy_name.clone(),
                                    side: format!("{:?}", order.side).to_string(),
                                    price: order.price,
                                    quantity: order.quantity,
                                    fee: Decimal::ZERO, // Actual fee from CLOB fill
                                    pnl: 0.0,
                                    timestamp: Utc::now(),
                                };
                                self.update_position(&trade);
                                self.record_trade_result(trade).await;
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
                        // Fallback: publish to Redis for external execution service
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
                            warn!("bot.live_mode_no_engine_no_bridge — order dropped");
                        }
                    }
                }
            }

            // Update equity curve
            {
                let total_pnl = self.calculate_total_pnl();
                let mut curve = self.equity_curve.write().await;
                curve.push(total_pnl);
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
                    daily_pnl = format!("{:.2}", cb.daily_pnl),
                    weekly_pnl = format!("{:.2}", cb.weekly_pnl),
                    positions = n_positions,
                    markets_tracked = n_markets,
                    kelly = format!("{:.4}", kelly_scale),
                    rolling_win_rate = format!("{:.1}%", {
                        let trades = self.trades.read().await;
                        if trades.len() >= 20 {
                            let recent: Vec<&BotTrade> = trades.iter().rev().take(100).collect();
                            recent.iter().filter(|t| t.pnl > 0.0).count() as f64
                                / recent.len() as f64
                                * 100.0
                        } else {
                            0.0
                        }
                    }),
                    "bot.periodic_summary"
                );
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
            cb.daily_pnl = 0.0;
            cb.halted = false;

            // Reset weekly P&L when the ISO week number changes
            if now.iso_week().week() != cb.last_reset.iso_week().week() {
                info!("bot.circuit_breaker_weekly_reset");
                cb.weekly_pnl = 0.0;
            }

            cb.last_reset = now;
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
        let daily_loss_limit = -(self.config.risk.circuit_breaker_daily_loss_pct / 100.0
            * self.config.trading.max_exposure_usd);
        if cb.daily_pnl <= daily_loss_limit {
            if !cb.halted {
                warn!(
                    daily_pnl = cb.daily_pnl,
                    limit = daily_loss_limit,
                    "bot.circuit_breaker_triggered: daily loss limit"
                );
                cb.halted = true;
            }
            return true;
        }

        // Check weekly loss limit (pct of exposure)
        let weekly_loss_limit = -(self.config.risk.circuit_breaker_weekly_loss_pct / 100.0
            * self.config.trading.max_exposure_usd);
        if cb.weekly_pnl <= weekly_loss_limit {
            if !cb.halted {
                warn!(
                    weekly_pnl = cb.weekly_pnl,
                    limit = weekly_loss_limit,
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
    pub async fn record_trade_result(&self, trade: BotTrade) {
        let pnl = trade.pnl;
        let strategy_name = trade.strategy.clone();

        // Update circuit breaker
        {
            let mut cb = self.circuit_breaker.write().await;
            cb.daily_pnl += pnl;
            cb.weekly_pnl += pnl;

            if pnl < 0.0 {
                cb.consecutive_losses += 1;
            } else {
                cb.consecutive_losses = 0;
            }
        }

        // Record in tournament if enabled
        if let Some(ref tournament_lock) = self.tournament {
            let mut tournament = tournament_lock.write().await;
            let paper_trade = PaperTrade {
                market_id: trade.market_id.clone(),
                direction: trade.side.clone(),
                entry_price: rust_decimal::prelude::ToPrimitive::to_f64(&trade.price)
                    .unwrap_or(0.0),
                exit_price: rust_decimal::prelude::ToPrimitive::to_f64(&trade.price).unwrap_or(0.0),
                pnl,
                timestamp: trade.timestamp,
            };
            tournament.record_trade(&strategy_name, paper_trade);
            info!(
                strategy = %strategy_name,
                pnl = pnl,
                "bot.tournament_trade_recorded"
            );
        }

        // Feed P&L to ADWIN drift detector
        if let Some(ref drift_lock) = self.drift_monitor {
            let mut drift = drift_lock.write().await;
            if drift.update(pnl) {
                warn!(
                    pnl = pnl,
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
            let mut runner = self.strategy_runner.write().await;
            if let Some(ref mut runner) = *runner {
                // Convert P&L to [0, 1] reward for the MAB
                let reward = if pnl > 0.0 { 1.0 } else { 0.0 };
                runner.update_mab(&strategy_name, reward);

                // Update BayesianStacker weights: winning strategies get more weight
                if let Some(ref mut combiner) = runner.signal_combiner {
                    let source = SignalSource::new(&strategy_name, 1.0, 0.5, 0.5);
                    combiner.update_weights(&[source], reward);
                }
            }
        }

        // Store trade
        {
            let mut trades = self.trades.write().await;
            trades.push(trade);
        }
    }

    /// Update a tracked position after a fill.
    pub fn update_position(&self, trade: &BotTrade) {
        let key = format!("{}:{}", trade.strategy, trade.market_id);
        let signed_qty = if trade.side == "buy" {
            trade.quantity
        } else {
            -trade.quantity
        };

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
                    let pnl = if old_qty > Decimal::ZERO {
                        (trade.price - pos.avg_entry_price) * closed_qty
                    } else {
                        (pos.avg_entry_price - trade.price) * closed_qty
                    };
                    let pnl_f64 = rust_decimal::prelude::ToPrimitive::to_f64(&pnl).unwrap_or(0.0);
                    let fee_f64 =
                        rust_decimal::prelude::ToPrimitive::to_f64(&trade.fee).unwrap_or(0.0);
                    pos.realized_pnl += pnl_f64 - fee_f64;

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
                unrealized_pnl: 0.0,
                realized_pnl: 0.0,
            });

        // Remove fully closed positions
        if let Some(entry) = self.positions.get(&key)
            && entry.quantity == Decimal::ZERO
        {
            drop(entry);
            self.positions.remove(&key);
        }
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
    fn calculate_total_pnl(&self) -> f64 {
        let mut total = 0.0;
        for entry in self.positions.iter() {
            let pos = entry.value();
            total += pos.realized_pnl + pos.unrealized_pnl;
        }
        total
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
                    realized_pnl = pos.realized_pnl,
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

        // Publish cancel_all via bridge if available
        if let Some(ref bridge_lock) = self.bridge {
            let bridge = bridge_lock.read().await;
            if let Err(e) = bridge.publish_cancel_all().await {
                error!(error = %e, "bot.kill_cancel_all_error");
            } else {
                info!("bot.kill_cancel_all_published");
            }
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
                realized_pnl = pos.realized_pnl,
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

        let mut total_pnl = 0.0;
        let mut wins = 0usize;
        let mut best = f64::NEG_INFINITY;
        let mut worst = f64::INFINITY;

        for trade in trades.iter() {
            total_pnl += trade.pnl;
            if trade.pnl > 0.0 {
                wins += 1;
            }
            if trade.pnl > best {
                best = trade.pnl;
            }
            if trade.pnl < worst {
                worst = trade.pnl;
            }
        }

        let num_trades = trades.len();
        let win_rate = if num_trades > 0 {
            wins as f64 / num_trades as f64
        } else {
            0.0
        };

        DailySummary {
            total_pnl,
            num_trades,
            win_rate,
            best_trade: if best == f64::NEG_INFINITY { 0.0 } else { best },
            worst_trade: if worst == f64::INFINITY { 0.0 } else { worst },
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
        BotConfig {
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
            pnl,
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
            bot.record_trade_result(trade).await;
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
        bot.record_trade_result(trade).await;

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
            bot.record_trade_result(trade).await;
        }

        // One win resets consecutive losses
        let win = make_trade("mkt-1", "test", "sell", dec!(0.60), dec!(10), 10.0);
        bot.record_trade_result(win).await;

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

        bot.record_trade_result(t1).await;
        bot.record_trade_result(t2).await;
        bot.record_trade_result(t3).await;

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
        let runner =
            StrategyRunner::new(vec!["sub_dollar".to_string(), "market_maker".to_string()]);
        assert_eq!(runner.enabled_strategies.len(), 2);
        assert!(runner.signal_combiner.is_none());
        assert!(runner.mab.is_none());
        assert!(runner.sub_dollar.is_some());
        assert!(runner.market_maker.is_some());
    }

    #[test]
    fn test_strategy_runner_with_ml() {
        let runner = StrategyRunner::with_ml(
            vec!["sub_dollar".to_string(), "market_maker".to_string()],
            0.01,
            0.999,
        );
        assert!(runner.signal_combiner.is_some());
        assert!(runner.mab.is_some());
        // MAB should have arms for each enabled strategy
        let mab = runner.mab.as_ref().unwrap();
        assert!(mab.arms.contains_key("sub_dollar"));
        assert!(mab.arms.contains_key("market_maker"));
        // Strategies instantiated
        assert!(runner.sub_dollar.is_some());
        assert!(runner.market_maker.is_some());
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
        bot.record_trade_result(trade).await;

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
            bot.record_trade_result(trade).await;
        }

        let drift = bot.drift_monitor.as_ref().unwrap().read().await;
        assert!(drift.window_size() > 0);
        assert!((drift.mean() - 5.0).abs() < 1.0);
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
        bot.record_trade_result(trade).await;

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
                unrealized_pnl: 0.0,
                realized_pnl: 0.0,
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
                unrealized_pnl: 0.0,
                realized_pnl: 5.0,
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
                unrealized_pnl: 0.0,
                realized_pnl: -2.0,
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
                unrealized_pnl: 0.0,
                realized_pnl: 0.0,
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
}
