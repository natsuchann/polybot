//! Event-driven tick-by-tick trading simulator.
//!
//! Unlike the batch backtest (which aggregates all ticks into a snapshot and
//! evaluates once), this simulator processes ticks chronologically:
//!
//! 1. Each tick updates the relevant market's rolling state
//! 2. Open positions are checked for exit conditions (TP, SL, time limit, resolution)
//! 3. Entry signals are evaluated on the updated state
//! 4. New positions are opened with a specific entry timestamp
//!
//! This produces results that reflect actual trading dynamics: entries
//! happen at specific points in time based on the state at that moment,
//! and exits happen when conditions are met on subsequent ticks.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde::Serialize;
use tracing::info;

use crate::engine::SignalSide;
use crate::fees::{FeeModel, compute_fee};
use crate::market_replay::{LiveMarketState, MarketResolution, TradeTick};
use crate::metrics::{max_drawdown, profit_factor, sharpe_ratio, sortino_ratio};
use crate::signal_generator::LiveSignalGenerator;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the tick simulator.
#[derive(Debug, Clone)]
pub struct TickSimConfig {
    /// Starting capital.
    pub capital: f64,
    /// Maximum hold time before forced exit (milliseconds).
    /// Default: 7 days = 604_800_000 ms.
    pub max_hold_ms: i64,
    /// Take-profit threshold as a fraction of entry price (e.g. 0.10 = 10%).
    pub take_profit_pct: f64,
    /// Stop-loss threshold as a fraction of entry price (e.g. 0.05 = 5%).
    pub stop_loss_pct: f64,
    /// Maximum concurrent open positions.
    pub max_positions: usize,
    /// Minimum ticks per market before evaluating signals.
    pub min_ticks_for_signal: usize,
    /// How often to evaluate signals (every N ticks processed).
    pub eval_interval: usize,
    /// Enable per-market first-evaluation trigger.
    /// Set to false for streaming mode with many markets (avoids O(markets) extra evals).
    pub first_eval_enabled: bool,
}

impl Default for TickSimConfig {
    fn default() -> Self {
        Self {
            capital: 10_000.0,
            max_hold_ms: 7 * 24 * 3600 * 1000, // 7 days
            take_profit_pct: 0.10,
            stop_loss_pct: 0.05,
            max_positions: 50,
            min_ticks_for_signal: 5,
            eval_interval: 200,
            first_eval_enabled: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Open position tracking
// ---------------------------------------------------------------------------

/// An open position in the simulator.
#[derive(Debug, Clone)]
struct OpenPosition {
    market_id: String,
    side: SignalSide,
    entry_price: f64,
    entry_ts: i64,
    quantity: f64,
    strategy: String,
    /// Per-signal exit specification (overrides global TP/SL if present).
    exit_spec: Option<crate::signal_generator::ExitSpec>,
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// Result of a completed trade (entry + exit).
#[derive(Debug, Clone, Serialize)]
pub struct SimTrade {
    pub market_id: String,
    pub strategy: String,
    pub side: String,
    pub entry_price: f64,
    pub exit_price: f64,
    pub entry_ts: i64,
    pub exit_ts: i64,
    pub hold_time_ms: i64,
    pub quantity: f64,
    pub pnl: f64,
    pub exit_reason: String,
    pub entry_month: String,
}

/// Aggregated results for one strategy.
#[derive(Debug, Clone, Serialize)]
pub struct SimStrategyResult {
    pub strategy: String,
    pub n_trades: usize,
    pub n_wins: usize,
    pub pnl: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub max_drawdown: f64,
    pub win_rate: f64,
    pub profit_factor: f64,
    pub avg_hold_hours: f64,
    pub exits_by_reason: HashMap<String, usize>,
}

/// Monthly performance breakdown.
#[derive(Debug, Clone, Serialize)]
pub struct MonthlyBreakdown {
    pub month: String,
    pub n_trades: usize,
    pub pnl: f64,
    pub win_rate: f64,
    pub sharpe: f64,
    pub avg_hold_hours: f64,
}

/// Full simulator output.
#[derive(Debug, Clone, Serialize)]
pub struct SimResult {
    pub strategies: Vec<SimStrategyResult>,
    pub total_trades: usize,
    pub total_pnl: f64,
    pub total_ticks_processed: usize,
    pub total_markets_seen: usize,
    pub monthly: Vec<MonthlyBreakdown>,
}

// ---------------------------------------------------------------------------
// Rolling market state (lightweight, for tick-by-tick updates)
// ---------------------------------------------------------------------------

const MAX_RECENT_PRICES: usize = 20;
const MAX_RECENT_TS: usize = 100;

/// Update a single market's state with one tick (used in tick-by-tick mode).
fn update_state_with_tick(state: &mut LiveMarketState, tick: &TradeTick, yes_normalized: bool) {
    state.n_trades += 1;
    state.total_volume_usd += tick.usd_amount;
    state.last_trade_ts = tick.timestamp;

    if state.recent_trade_timestamps.len() >= MAX_RECENT_TS {
        state.recent_trade_timestamps.pop_front();
    }
    state
        .recent_trade_timestamps
        .push_back(tick.timestamp as f64 / 1000.0);

    if tick.side == "BUY" {
        state.buy_volume_usd += tick.usd_amount;
    } else {
        state.sell_volume_usd += tick.usd_amount;
    }

    match tick.outcome.as_str() {
        "YES" => {
            state.last_yes_price = Some(tick.price);
            let old_vol = state.yes_volume_usd;
            state.yes_volume_usd += tick.usd_amount;
            if state.yes_volume_usd > 0.0 {
                state.vwap_yes = (state.vwap_yes * old_vol + tick.price * tick.usd_amount)
                    / state.yes_volume_usd;
            }
            state.yes_trade_count += 1;
            if state.recent_yes_prices.len() >= MAX_RECENT_PRICES {
                state.recent_yes_prices.pop_front();
            }
            state.recent_yes_prices.push_back(tick.price);

            if yes_normalized && tick.price > 0.0 && tick.price < 1.0 {
                let no_price = 1.0 - tick.price;
                state.last_no_price = Some(no_price);
                let old_no_vol = state.no_volume_usd;
                state.no_volume_usd += tick.usd_amount;
                if state.no_volume_usd > 0.0 {
                    state.vwap_no = (state.vwap_no * old_no_vol + no_price * tick.usd_amount)
                        / state.no_volume_usd;
                }
                state.no_trade_count += 1;
            }
        }
        "NO" => {
            state.last_no_price = Some(tick.price);
            let old_vol = state.no_volume_usd;
            state.no_volume_usd += tick.usd_amount;
            if state.no_volume_usd > 0.0 {
                state.vwap_no =
                    (state.vwap_no * old_vol + tick.price * tick.usd_amount) / state.no_volume_usd;
            }
            state.no_trade_count += 1;
        }
        _ => {}
    }
}

fn new_empty_state(tick: &TradeTick) -> LiveMarketState {
    LiveMarketState {
        condition_id: tick.condition_id.clone(),
        category: tick.category.clone(),
        fee_rate_bps: tick.fee_rate_bps,
        last_yes_price: None,
        last_no_price: None,
        vwap_yes: 0.0,
        vwap_no: 0.0,
        yes_volume_usd: 0.0,
        no_volume_usd: 0.0,
        yes_trade_count: 0,
        no_trade_count: 0,
        total_volume_usd: 0.0,
        buy_volume_usd: 0.0,
        sell_volume_usd: 0.0,
        n_trades: 0,
        first_trade_ts: tick.timestamp,
        last_trade_ts: tick.timestamp,
        recent_yes_prices: VecDeque::new(),
        recent_trade_timestamps: VecDeque::new(),
        question: String::new(),
        best_bid: None,
        best_ask: None,
        bid_depth_usd: None,
        ask_depth_usd: None,
        token_yes: String::new(),
        token_no: String::new(),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert millisecond timestamp to "YYYY-MM" string.
fn ts_to_month(ts_ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(ts_ms)
        .map(|dt| dt.format("%Y-%m").to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Check if an open position should be exited.
/// Returns `Some((reason, exit_price))` if the position should close.
fn check_exit(
    pos: &OpenPosition,
    current_price: f64,
    current_ts: i64,
    config: &TickSimConfig,
    resolution_map: &HashMap<String, MarketResolution>,
    last_tick_per_market: &HashMap<String, i64>,
) -> Option<(&'static str, f64)> {
    let hold_time = current_ts - pos.entry_ts;
    let price_change = match pos.side {
        SignalSide::Buy => current_price - pos.entry_price,
        SignalSide::Sell => pos.entry_price - current_price,
    };
    let pct_change = price_change / pos.entry_price;

    // 1. Take-profit / stop-loss — use per-position exit_spec if set, else global config
    let (tp_pct, sl_pct) = if let Some(ref spec) = pos.exit_spec {
        let tp = spec
            .take_profit
            .map(|tp| (tp - pos.entry_price).abs() / pos.entry_price)
            .unwrap_or(config.take_profit_pct);
        let sl = spec
            .stop_loss
            .map(|sl| (pos.entry_price - sl).abs() / pos.entry_price)
            .unwrap_or(config.stop_loss_pct);
        (tp, sl)
    } else {
        (config.take_profit_pct, config.stop_loss_pct)
    };

    if pct_change >= tp_pct {
        return Some(("take_profit", current_price));
    }
    if pct_change <= -sl_pct {
        return Some(("stop_loss", current_price));
    }

    // Per-position max hold time override
    let max_hold = pos
        .exit_spec
        .as_ref()
        .and_then(|s| s.max_hold_ms)
        .unwrap_or(config.max_hold_ms);

    // 2. Resolution exit: market's last tick reached and it resolved (0.0 or 1.0)
    if let Some(&last_ts) = last_tick_per_market.get(&pos.market_id)
        && current_ts >= last_ts
        && let Some(res) = resolution_map.get(&pos.market_id)
        && (res.resolved_price == 0.0 || res.resolved_price == 1.0)
    {
        return Some(("resolution", res.resolved_price));
    }

    // 3. Time limit — also check if market resolved within hold window
    if hold_time >= max_hold {
        if let Some(res) = resolution_map.get(&pos.market_id)
            && (res.resolved_price == 0.0 || res.resolved_price == 1.0)
            && let Some(&last_ts) = last_tick_per_market.get(&pos.market_id)
            && last_ts <= pos.entry_ts + max_hold
        {
            return Some(("resolution", res.resolved_price));
        }
        return Some(("time_limit", current_price));
    }

    None
}

/// Determine exit price and reason for force-closing a position at end of data.
fn resolve_force_close(
    pos: &OpenPosition,
    states: &HashMap<String, LiveMarketState>,
    resolution_map: &HashMap<String, MarketResolution>,
) -> (f64, &'static str) {
    // Use resolution price if market resolved
    if let Some(res) = resolution_map.get(&pos.market_id)
        && (res.resolved_price == 0.0 || res.resolved_price == 1.0)
    {
        return (res.resolved_price, "resolution");
    }
    // Otherwise use last known price
    let price = states
        .get(&pos.market_id)
        .and_then(|s| s.last_yes_price)
        .unwrap_or(pos.entry_price);
    (price, "end_of_data")
}

/// Close a position and record the trade.
fn close_position(
    pos: &OpenPosition,
    exit_price: f64,
    exit_ts: i64,
    reason: &str,
    trades: &mut Vec<SimTrade>,
) {
    let hold_time = exit_ts - pos.entry_ts;
    let fee_model = FeeModel::Crypto;
    let entry_fee = compute_fee(&fee_model, pos.entry_price, pos.quantity);
    let exit_fee = compute_fee(&fee_model, exit_price, pos.quantity);
    let gross_pnl = match pos.side {
        SignalSide::Buy => (exit_price - pos.entry_price) * pos.quantity,
        SignalSide::Sell => (pos.entry_price - exit_price) * pos.quantity,
    };
    trades.push(SimTrade {
        market_id: pos.market_id.clone(),
        strategy: pos.strategy.clone(),
        side: format!("{:?}", pos.side),
        entry_price: pos.entry_price,
        exit_price,
        entry_ts: pos.entry_ts,
        exit_ts,
        hold_time_ms: hold_time,
        quantity: pos.quantity,
        pnl: gross_pnl - entry_fee - exit_fee,
        exit_reason: reason.to_string(),
        entry_month: ts_to_month(pos.entry_ts),
    });
}

/// Evaluate generators and open new positions.
#[allow(clippy::too_many_arguments)]
fn evaluate_entries(
    generators: &[Box<dyn LiveSignalGenerator>],
    states: &HashMap<String, LiveMarketState>,
    base_params: &HashMap<String, serde_json::Value>,
    positions: &mut Vec<OpenPosition>,
    config: &TickSimConfig,
    resolution_map: &HashMap<String, MarketResolution>,
    current_ts: i64,
    last_tick_per_market: &HashMap<String, i64>,
) {
    let positioned_markets: HashSet<String> =
        positions.iter().map(|p| p.market_id.clone()).collect();
    let mut new_positions: Vec<OpenPosition> = Vec::new();

    for generator in generators {
        let decisions = generator.generate_signals(states, base_params);
        for (market_id, decision) in &decisions {
            if positions.len() + new_positions.len() >= config.max_positions {
                break;
            }
            if positioned_markets.contains(market_id) {
                continue;
            }
            // Verify this market has enough data
            if let Some(mkt_state) = states.get(market_id) {
                if mkt_state.n_trades < config.min_ticks_for_signal {
                    continue;
                }
            } else {
                continue;
            }
            // Must have a known resolution to compute final P&L
            if !resolution_map.contains_key(market_id) {
                continue;
            }
            // Skip dead markets: if the market's last tick has already passed,
            // it will never get another tick, so entering is pointless.
            if let Some(&last_ts) = last_tick_per_market.get(market_id)
                && current_ts >= last_ts
            {
                continue;
            }
            new_positions.push(OpenPosition {
                market_id: market_id.clone(),
                side: decision.side,
                entry_price: decision.price,
                entry_ts: current_ts,
                quantity: decision.quantity,
                strategy: generator.name().to_string(),
                exit_spec: decision.exit_spec.clone(),
            });
        }
    }
    positions.extend(new_positions);
}

/// Sweep ALL open positions for stale exits (resolution / time limit).
///
/// Unlike per-tick exit checks which only fire for the current tick's market,
/// this scans every position using the current timestamp. Called periodically
/// at eval intervals to prevent positions from getting stuck in dead markets.
fn sweep_stale_positions(
    positions: &mut Vec<OpenPosition>,
    completed_trades: &mut Vec<SimTrade>,
    current_ts: i64,
    config: &TickSimConfig,
    resolution_map: &HashMap<String, MarketResolution>,
    last_tick_per_market: &HashMap<String, i64>,
    states: &HashMap<String, LiveMarketState>,
) {
    let mut closed_indices = Vec::new();
    for (idx, pos) in positions.iter().enumerate() {
        let last_price = states
            .get(&pos.market_id)
            .and_then(|s| s.last_yes_price)
            .unwrap_or(pos.entry_price);

        // Resolution: past the market's last tick and market resolved
        if let Some(&last_ts) = last_tick_per_market.get(&pos.market_id)
            && current_ts >= last_ts
            && let Some(res) = resolution_map.get(&pos.market_id)
            && (res.resolved_price == 0.0 || res.resolved_price == 1.0)
        {
            close_position(
                pos,
                res.resolved_price,
                current_ts,
                "resolution",
                completed_trades,
            );
            closed_indices.push(idx);
            continue;
        }

        // Time limit (per-position override if exit_spec has max_hold_ms)
        let hold_time = current_ts - pos.entry_ts;
        let max_hold = pos
            .exit_spec
            .as_ref()
            .and_then(|s| s.max_hold_ms)
            .unwrap_or(config.max_hold_ms);
        if hold_time >= max_hold {
            // Check if market resolved within hold window
            if let Some(res) = resolution_map.get(&pos.market_id)
                && (res.resolved_price == 0.0 || res.resolved_price == 1.0)
                && let Some(&last_ts) = last_tick_per_market.get(&pos.market_id)
                && last_ts <= pos.entry_ts + max_hold
            {
                close_position(
                    pos,
                    res.resolved_price,
                    current_ts,
                    "resolution",
                    completed_trades,
                );
            } else {
                close_position(pos, last_price, current_ts, "time_limit", completed_trades);
            }
            closed_indices.push(idx);
        }
    }
    for &idx in closed_indices.iter().rev() {
        positions.swap_remove(idx);
    }
}

/// Compute monthly breakdown from completed trades.
fn compute_monthly(trades: &[SimTrade], capital: f64) -> Vec<MonthlyBreakdown> {
    let mut by_month: BTreeMap<String, Vec<&SimTrade>> = BTreeMap::new();
    for trade in trades {
        by_month
            .entry(trade.entry_month.clone())
            .or_default()
            .push(trade);
    }
    by_month
        .into_iter()
        .map(|(month, trades)| {
            let n = trades.len();
            let pnls: Vec<f64> = trades.iter().map(|t| t.pnl).collect();
            let pnl: f64 = pnls.iter().sum();
            let n_wins = pnls.iter().filter(|&&p| p > 0.0).count();
            let win_rate = if n > 0 { n_wins as f64 / n as f64 } else { 0.0 };
            let returns: Vec<f64> = pnls.iter().map(|p| p / capital).collect();
            let sharpe = sharpe_ratio(&returns, 0.0, 252);
            let avg_hold_hours = if n > 0 {
                trades.iter().map(|t| t.hold_time_ms as f64).sum::<f64>() / n as f64 / 3_600_000.0
            } else {
                0.0
            };
            MonthlyBreakdown {
                month,
                n_trades: n,
                pnl,
                win_rate,
                sharpe,
                avg_hold_hours,
            }
        })
        .collect()
}

/// Build aggregated SimResult from completed trades.
fn build_sim_result(
    completed_trades: &[SimTrade],
    config: &TickSimConfig,
    ticks_processed: usize,
    signals_evaluated: usize,
    markets_seen: usize,
) -> SimResult {
    let mut by_strategy: HashMap<String, Vec<&SimTrade>> = HashMap::new();
    for trade in completed_trades {
        by_strategy
            .entry(trade.strategy.clone())
            .or_default()
            .push(trade);
    }

    let mut strategies: Vec<SimStrategyResult> = by_strategy
        .into_iter()
        .map(|(name, trades)| {
            let n_trades = trades.len();
            let pnls: Vec<f64> = trades.iter().map(|t| t.pnl).collect();
            let n_wins = pnls.iter().filter(|&&p| p > 0.0).count();
            let total_pnl = pnls.iter().sum::<f64>();
            let win_rate = if n_trades > 0 {
                n_wins as f64 / n_trades as f64
            } else {
                0.0
            };

            let returns: Vec<f64> = pnls.iter().map(|p| p / config.capital).collect();
            let sharpe = sharpe_ratio(&returns, 0.0, 252);
            let sortino = sortino_ratio(&returns, 0.0, 252);
            let mdd = max_drawdown(&returns);
            let pf = profit_factor(&pnls);
            let avg_hold = if n_trades > 0 {
                trades.iter().map(|t| t.hold_time_ms as f64).sum::<f64>()
                    / n_trades as f64
                    / 3_600_000.0
            } else {
                0.0
            };

            let mut exits_by_reason: HashMap<String, usize> = HashMap::new();
            for t in &trades {
                *exits_by_reason.entry(t.exit_reason.clone()).or_insert(0) += 1;
            }

            SimStrategyResult {
                strategy: name,
                n_trades,
                n_wins,
                pnl: total_pnl,
                sharpe,
                sortino,
                max_drawdown: mdd,
                win_rate,
                profit_factor: pf,
                avg_hold_hours: avg_hold,
                exits_by_reason,
            }
        })
        .collect();

    strategies.sort_by(|a, b| {
        b.sharpe
            .partial_cmp(&a.sharpe)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_pnl = completed_trades.iter().map(|t| t.pnl).sum();
    let monthly = compute_monthly(completed_trades, config.capital);

    info!(
        total_trades = completed_trades.len(),
        total_pnl = format!("{:.2}", total_pnl),
        strategies = strategies.len(),
        signals_evaluated,
        "tick simulation complete"
    );

    SimResult {
        strategies,
        total_trades: completed_trades.len(),
        total_pnl,
        total_ticks_processed: ticks_processed,
        total_markets_seen: markets_seen,
        monthly,
    }
}

// ---------------------------------------------------------------------------
// Simulator
// ---------------------------------------------------------------------------

/// Run an event-driven tick-by-tick simulation.
///
/// Ticks MUST be sorted chronologically. Each tick updates the relevant
/// market's rolling state. At configurable intervals, strategies are
/// evaluated against the current state. Positions are tracked with
/// entry timestamps and checked for exit on every relevant tick.
///
/// `last_tick_per_market` maps each condition_id to its final timestamp in the
/// dataset. Used to detect market resolution within the hold window.
pub fn run_tick_simulation(
    ticks: &[TradeTick],
    generators: &[Box<dyn LiveSignalGenerator>],
    resolution_map: &HashMap<String, MarketResolution>,
    config: &TickSimConfig,
    yes_normalized: bool,
    question_map: &HashMap<String, String>,
    last_tick_per_market: &HashMap<String, i64>,
) -> SimResult {
    let mut states: HashMap<String, LiveMarketState> = HashMap::new();
    let mut positions: Vec<OpenPosition> = Vec::new();
    let mut completed_trades: Vec<SimTrade> = Vec::new();
    let mut first_eval_done: HashSet<String> = HashSet::new();
    let mut base_params: HashMap<String, serde_json::Value> = HashMap::new();
    base_params.insert(
        "_capital".to_string(),
        serde_json::Value::from(config.capital),
    );

    let mut ticks_processed = 0_usize;
    let mut signals_evaluated = 0_usize;

    for tick in ticks {
        ticks_processed += 1;

        // 1. Update market state for this tick
        let state = states.entry(tick.condition_id.clone()).or_insert_with(|| {
            let mut s = new_empty_state(tick);
            if let Some(q) = question_map.get(&tick.condition_id) {
                s.question = q.clone();
            }
            s
        });
        update_state_with_tick(state, tick, yes_normalized);

        // 2. Check open positions for exits (resolution-aware)
        let current_price = tick.price;
        let current_ts = tick.timestamp;
        let mut closed_indices = Vec::new();

        for (idx, pos) in positions.iter().enumerate() {
            if pos.market_id != tick.condition_id {
                continue;
            }
            if let Some((reason, exit_price)) = check_exit(
                pos,
                current_price,
                current_ts,
                config,
                resolution_map,
                last_tick_per_market,
            ) {
                close_position(pos, exit_price, current_ts, reason, &mut completed_trades);
                closed_indices.push(idx);
            }
        }

        // Remove closed positions (reverse order to preserve indices)
        for &idx in closed_indices.iter().rev() {
            positions.swap_remove(idx);
        }

        // Per-market first-eval trigger: immediately evaluate when a market
        // crosses min_ticks_for_signal for the first time.
        let first_eval_trigger = config.first_eval_enabled
            && if let Some(st) = states.get(&tick.condition_id) {
                if st.n_trades >= config.min_ticks_for_signal
                    && !first_eval_done.contains(&tick.condition_id)
                {
                    first_eval_done.insert(tick.condition_id.clone());
                    true
                } else {
                    false
                }
            } else {
                false
            };

        // 3. Evaluate entry signals at intervals or on first-eval trigger
        let should_eval =
            ticks_processed.is_multiple_of(config.eval_interval) || first_eval_trigger;
        if should_eval {
            // Sweep stale positions first to free up slots
            sweep_stale_positions(
                &mut positions,
                &mut completed_trades,
                current_ts,
                config,
                resolution_map,
                last_tick_per_market,
                &states,
            );

            if positions.len() < config.max_positions {
                signals_evaluated += 1;
                evaluate_entries(
                    generators,
                    &states,
                    &base_params,
                    &mut positions,
                    config,
                    resolution_map,
                    current_ts,
                    last_tick_per_market,
                );
            }
        }
    }

    // Force-close any remaining open positions (resolution-aware)
    for pos in &positions {
        let (exit_price, exit_reason) = resolve_force_close(pos, &states, resolution_map);
        let exit_ts = states
            .get(&pos.market_id)
            .map(|s| s.last_trade_ts)
            .unwrap_or(pos.entry_ts);
        close_position(pos, exit_price, exit_ts, exit_reason, &mut completed_trades);
    }

    build_sim_result(
        &completed_trades,
        config,
        ticks_processed,
        signals_evaluated,
        states.len(),
    )
}

// ---------------------------------------------------------------------------
// Streaming Tick Simulator
// ---------------------------------------------------------------------------

/// Streaming tick simulator that carries state between parquet chunks.
///
/// Usage:
/// 1. Create with `new()`
/// 2. Feed sorted tick chunks via `process_chunk()`
/// 3. Call `finish()` to force-close remaining positions and get results
///
/// Memory: ~15MB states + 30MB trades. Fits easily in 32GB with 750MB chunks.
pub struct StreamingTickSimulator<'a> {
    generators: &'a [Box<dyn LiveSignalGenerator>],
    resolution_map: &'a HashMap<String, MarketResolution>,
    config: &'a TickSimConfig,
    yes_normalized: bool,
    question_map: &'a HashMap<String, String>,
    last_tick_per_market: &'a HashMap<String, i64>,
    // Mutable state
    states: HashMap<String, LiveMarketState>,
    positions: Vec<OpenPosition>,
    completed_trades: Vec<SimTrade>,
    first_eval_done: HashSet<String>,
    base_params: HashMap<String, serde_json::Value>,
    ticks_processed: usize,
    signals_evaluated: usize,
}

impl<'a> StreamingTickSimulator<'a> {
    pub fn new(
        generators: &'a [Box<dyn LiveSignalGenerator>],
        resolution_map: &'a HashMap<String, MarketResolution>,
        config: &'a TickSimConfig,
        yes_normalized: bool,
        question_map: &'a HashMap<String, String>,
        last_tick_per_market: &'a HashMap<String, i64>,
    ) -> Self {
        let mut base_params = HashMap::new();
        base_params.insert(
            "_capital".to_string(),
            serde_json::Value::from(config.capital),
        );
        Self {
            generators,
            resolution_map,
            config,
            yes_normalized,
            question_map,
            last_tick_per_market,
            states: HashMap::new(),
            positions: Vec::new(),
            completed_trades: Vec::new(),
            first_eval_done: HashSet::new(),
            base_params,
            ticks_processed: 0,
            signals_evaluated: 0,
        }
    }

    /// Process a chunk of ticks. Ticks within the chunk must be sorted chronologically.
    pub fn process_chunk(&mut self, ticks: &[TradeTick]) {
        for tick in ticks {
            self.process_tick(tick);
        }
    }

    /// Number of completed trades so far.
    pub fn trade_count(&self) -> usize {
        self.completed_trades.len()
    }

    /// Number of markets seen so far.
    pub fn market_count(&self) -> usize {
        self.states.len()
    }

    /// Total ticks processed so far.
    pub fn ticks_processed(&self) -> usize {
        self.ticks_processed
    }

    fn process_tick(&mut self, tick: &TradeTick) {
        self.ticks_processed += 1;

        // 1. Update market state
        let state = self
            .states
            .entry(tick.condition_id.clone())
            .or_insert_with(|| {
                let mut s = new_empty_state(tick);
                if let Some(q) = self.question_map.get(&tick.condition_id) {
                    s.question = q.clone();
                }
                s
            });
        update_state_with_tick(state, tick, self.yes_normalized);

        // 2. Check exits
        let current_price = tick.price;
        let current_ts = tick.timestamp;
        let mut closed_indices = Vec::new();

        for (idx, pos) in self.positions.iter().enumerate() {
            if pos.market_id != tick.condition_id {
                continue;
            }
            if let Some((reason, exit_price)) = check_exit(
                pos,
                current_price,
                current_ts,
                self.config,
                self.resolution_map,
                self.last_tick_per_market,
            ) {
                close_position(
                    pos,
                    exit_price,
                    current_ts,
                    reason,
                    &mut self.completed_trades,
                );
                closed_indices.push(idx);
            }
        }

        for &idx in closed_indices.iter().rev() {
            self.positions.swap_remove(idx);
        }

        // Per-market first-eval trigger
        let first_eval_trigger = self.config.first_eval_enabled
            && if let Some(st) = self.states.get(&tick.condition_id) {
                if st.n_trades >= self.config.min_ticks_for_signal
                    && !self.first_eval_done.contains(&tick.condition_id)
                {
                    self.first_eval_done.insert(tick.condition_id.clone());
                    true
                } else {
                    false
                }
            } else {
                false
            };

        // 3. Evaluate entry signals
        let should_eval = self
            .ticks_processed
            .is_multiple_of(self.config.eval_interval)
            || first_eval_trigger;
        if should_eval {
            // Sweep stale positions first to free up slots
            sweep_stale_positions(
                &mut self.positions,
                &mut self.completed_trades,
                current_ts,
                self.config,
                self.resolution_map,
                self.last_tick_per_market,
                &self.states,
            );

            if self.positions.len() < self.config.max_positions {
                self.signals_evaluated += 1;
                evaluate_entries(
                    self.generators,
                    &self.states,
                    &self.base_params,
                    &mut self.positions,
                    self.config,
                    self.resolution_map,
                    current_ts,
                    self.last_tick_per_market,
                );
            }
        }
    }

    /// Finish the simulation: force-close remaining positions, compute results.
    pub fn finish(mut self) -> SimResult {
        for pos in &self.positions {
            let (exit_price, exit_reason) =
                resolve_force_close(pos, &self.states, self.resolution_map);
            let exit_ts = self
                .states
                .get(&pos.market_id)
                .map(|s| s.last_trade_ts)
                .unwrap_or(pos.entry_ts);
            close_position(
                pos,
                exit_price,
                exit_ts,
                exit_reason,
                &mut self.completed_trades,
            );
        }

        let markets_seen = self.states.len();
        build_sim_result(
            &self.completed_trades,
            self.config,
            self.ticks_processed,
            self.signals_evaluated,
            markets_seen,
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(ts: i64, cid: &str, side: &str, outcome: &str, price: f64, usd: f64) -> TradeTick {
        TradeTick {
            timestamp: ts,
            condition_id: cid.to_string(),
            category: "Crypto".to_string(),
            side: side.to_string(),
            outcome: outcome.to_string(),
            price,
            usd_amount: usd,
            fee_rate_bps: 0,
        }
    }

    #[test]
    fn test_empty_ticks_no_trades() {
        let ticks: Vec<TradeTick> = vec![];
        let generators = crate::signal_generator::all_generators();
        let resolution_map = HashMap::new();
        let config = TickSimConfig::default();
        let result = run_tick_simulation(
            &ticks,
            &generators,
            &resolution_map,
            &config,
            false,
            &HashMap::new(),
            &HashMap::new(),
        );
        assert_eq!(result.total_trades, 0);
        assert!(result.monthly.is_empty());
    }

    #[test]
    fn test_update_state_with_tick() {
        let t = tick(1000, "c1", "BUY", "YES", 0.60, 100.0);
        let mut state = new_empty_state(&t);
        update_state_with_tick(&mut state, &t, false);

        assert_eq!(state.n_trades, 1);
        assert_eq!(state.last_yes_price, Some(0.60));
        assert!((state.total_volume_usd - 100.0).abs() < 1e-10);
        assert_eq!(state.recent_trade_timestamps.len(), 1);
    }

    #[test]
    fn test_state_accumulates_across_ticks() {
        let t1 = tick(1000, "c1", "BUY", "YES", 0.50, 100.0);
        let t2 = tick(2000, "c1", "SELL", "YES", 0.55, 200.0);
        let mut state = new_empty_state(&t1);
        update_state_with_tick(&mut state, &t1, false);
        update_state_with_tick(&mut state, &t2, false);

        assert_eq!(state.n_trades, 2);
        assert_eq!(state.last_yes_price, Some(0.55));
        assert!((state.buy_volume_usd - 100.0).abs() < 1e-10);
        assert!((state.sell_volume_usd - 200.0).abs() < 1e-10);
        assert_eq!(state.recent_yes_prices.len(), 2);
    }

    #[test]
    fn test_time_limit_exit() {
        // Create a position that should hit time limit
        let config = TickSimConfig {
            max_hold_ms: 1000, // 1 second for testing
            eval_interval: 1,
            min_ticks_for_signal: 1,
            ..Default::default()
        };

        // Generate enough ticks for the same market
        let mut ticks: Vec<TradeTick> = Vec::new();
        // First: build up enough state
        for i in 0..20 {
            ticks.push(tick(i * 100, "c1", "BUY", "YES", 0.50, 100.0));
        }
        // Then: tick well past the 1-second hold limit
        ticks.push(tick(5000, "c1", "BUY", "YES", 0.52, 100.0));

        let mut resolution_map = HashMap::new();
        resolution_map.insert(
            "c1".to_string(),
            MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".to_string(),
                question: "Test?".to_string(),
            },
        );

        // Build last_tick_per_market
        let mut last_tick_per_market = HashMap::new();
        last_tick_per_market.insert("c1".to_string(), 5000_i64);

        let generators = crate::signal_generator::all_generators();
        let result = run_tick_simulation(
            &ticks,
            &generators,
            &resolution_map,
            &config,
            false,
            &HashMap::new(),
            &last_tick_per_market,
        );

        // Should have processed ticks and possibly generated trades
        assert!(result.total_ticks_processed > 0);
    }

    #[test]
    fn test_resolution_exit() {
        // Test that a position exits at resolution price when the market's last tick is reached
        let pos = OpenPosition {
            market_id: "c1".to_string(),
            side: SignalSide::Buy,
            entry_price: 0.30,
            entry_ts: 1000,
            quantity: 100.0,
            strategy: "test".to_string(),
            exit_spec: None,
        };

        let mut resolution_map = HashMap::new();
        resolution_map.insert(
            "c1".to_string(),
            MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".to_string(),
                question: "Test?".to_string(),
            },
        );

        let mut last_tick = HashMap::new();
        last_tick.insert("c1".to_string(), 5000_i64);

        let config = TickSimConfig::default();

        // Before last tick: no exit
        let result = check_exit(&pos, 0.32, 3000, &config, &resolution_map, &last_tick);
        assert!(result.is_none());

        // At last tick: resolution exit
        let result = check_exit(&pos, 0.32, 5000, &config, &resolution_map, &last_tick);
        assert!(result.is_some());
        let (reason, price) = result.unwrap();
        assert_eq!(reason, "resolution");
        assert!((price - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_ts_to_month() {
        // 2024-01-15 in ms
        assert_eq!(ts_to_month(1705276800000), "2024-01");
        // 2023-06-01 in ms
        assert_eq!(ts_to_month(1685577600000), "2023-06");
    }

    #[test]
    fn test_streaming_simulator_empty() {
        let generators = crate::signal_generator::all_generators();
        let resolution_map = HashMap::new();
        let config = TickSimConfig::default();
        let question_map = HashMap::new();
        let last_tick = HashMap::new();

        let sim = StreamingTickSimulator::new(
            &generators,
            &resolution_map,
            &config,
            false,
            &question_map,
            &last_tick,
        );
        let result = sim.finish();
        assert_eq!(result.total_trades, 0);
        assert_eq!(result.total_ticks_processed, 0);
    }

    // ------------------------------------------------------------------
    // Mock generator that always signals Buy on every market it sees
    // ------------------------------------------------------------------
    struct AlwaysBuyGenerator;

    impl crate::signal_generator::LiveSignalGenerator for AlwaysBuyGenerator {
        fn name(&self) -> &str {
            "always_buy"
        }
        fn param_space(&self) -> Vec<crate::optimizer::ParamSpace> {
            vec![]
        }
        fn generate_signals(
            &self,
            states: &HashMap<String, crate::market_replay::LiveMarketState>,
            _params: &HashMap<String, serde_json::Value>,
        ) -> Vec<(String, crate::signal_generator::SignalDecision)> {
            states
                .iter()
                .filter_map(|(id, s)| {
                    let price = s.last_yes_price?;
                    Some((
                        id.clone(),
                        crate::signal_generator::SignalDecision {
                            side: SignalSide::Buy,
                            price,
                            quantity: 100.0,
                            fee_model: crate::fees::FeeModel::Crypto,
                            volume_usd: s.total_volume_usd,
                            exit_spec: None,
                            confidence: 0.7,
                        },
                    ))
                })
                .collect()
        }
    }

    // ------------------------------------------------------------------
    // 1. sweep_stale_positions
    // ------------------------------------------------------------------
    #[test]
    fn test_sweep_stale_positions() {
        let config = TickSimConfig {
            max_hold_ms: 5000,
            ..Default::default()
        };

        // Three open positions:
        // pos_resolved: market "m1" resolved at 1.0, last tick at 3000
        // pos_timelimit: market "m2" unresolved, entered at ts=0, hold > 5000
        // pos_active: market "m3" still active
        let mut positions = vec![
            OpenPosition {
                market_id: "m1".into(),
                side: SignalSide::Buy,
                entry_price: 0.40,
                entry_ts: 1000,
                quantity: 100.0,
                strategy: "test".into(),
                exit_spec: None,
            },
            OpenPosition {
                market_id: "m2".into(),
                side: SignalSide::Buy,
                entry_price: 0.50,
                entry_ts: 0,
                quantity: 100.0,
                strategy: "test".into(),
                exit_spec: None,
            },
            OpenPosition {
                market_id: "m3".into(),
                side: SignalSide::Buy,
                entry_price: 0.60,
                entry_ts: 4000,
                quantity: 100.0,
                strategy: "test".into(),
                exit_spec: None,
            },
        ];

        let mut resolution_map = HashMap::new();
        resolution_map.insert(
            "m1".into(),
            MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".into(),
                question: "?".into(),
            },
        );
        // m2 has no resolution (or a non-binary one)
        // m3 has resolution but its last tick hasn't passed yet
        resolution_map.insert(
            "m3".into(),
            MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".into(),
                question: "?".into(),
            },
        );

        let mut last_tick_per_market = HashMap::new();
        last_tick_per_market.insert("m1".to_string(), 3000_i64); // resolved, last tick passed
        last_tick_per_market.insert("m2".to_string(), 20000_i64); // still has future ticks
        last_tick_per_market.insert("m3".to_string(), 20000_i64); // still has future ticks

        // Build states so sweep can read last_yes_price for time-limit close
        let mut states = HashMap::new();
        let t_m2 = tick(5000, "m2", "BUY", "YES", 0.55, 100.0);
        let mut s_m2 = new_empty_state(&t_m2);
        s_m2.last_yes_price = Some(0.55);
        states.insert("m2".to_string(), s_m2);

        let mut completed_trades = Vec::new();
        let current_ts = 6000; // past m1 last tick, past m2 max_hold (0+5000)

        sweep_stale_positions(
            &mut positions,
            &mut completed_trades,
            current_ts,
            &config,
            &resolution_map,
            &last_tick_per_market,
            &states,
        );

        // Two trades closed: m1 (resolution) and m2 (time_limit)
        assert_eq!(completed_trades.len(), 2);

        let m1_trade = completed_trades
            .iter()
            .find(|t| t.market_id == "m1")
            .unwrap();
        assert_eq!(m1_trade.exit_reason, "resolution");
        assert!((m1_trade.exit_price - 1.0).abs() < 1e-10);

        let m2_trade = completed_trades
            .iter()
            .find(|t| t.market_id == "m2")
            .unwrap();
        assert_eq!(m2_trade.exit_reason, "time_limit");
        assert!((m2_trade.exit_price - 0.55).abs() < 1e-10);

        // Only m3 remains open
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].market_id, "m3");
    }

    // ------------------------------------------------------------------
    // 2. check_exit: resolution takes priority over time_limit
    // ------------------------------------------------------------------
    #[test]
    fn test_check_exit_resolution_priority() {
        let config = TickSimConfig {
            max_hold_ms: 6000,
            ..Default::default()
        };

        let pos = OpenPosition {
            market_id: "c1".into(),
            side: SignalSide::Buy,
            entry_price: 0.40,
            entry_ts: 1000,
            quantity: 100.0,
            strategy: "test".into(),
            exit_spec: None,
        };

        let mut resolution_map = HashMap::new();
        resolution_map.insert(
            "c1".into(),
            MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".into(),
                question: "?".into(),
            },
        );

        let mut last_tick = HashMap::new();
        last_tick.insert("c1".to_string(), 5000_i64);

        // At t=3000: market still active (last tick at 5000), hold=2000 < 6000
        let result = check_exit(&pos, 0.42, 3000, &config, &resolution_map, &last_tick);
        assert!(result.is_none());

        // At t=5000: last tick reached -> resolution exit at 1.0
        let result = check_exit(&pos, 0.42, 5000, &config, &resolution_map, &last_tick);
        let (reason, price) = result.unwrap();
        assert_eq!(reason, "resolution");
        assert!((price - 1.0).abs() < 1e-10);

        // At t=8000: hold=7000 > max_hold=6000, but market resolved within hold window
        // (last_ts=5000 <= entry_ts+max_hold=7000), so still "resolution", not "time_limit"
        let result = check_exit(&pos, 0.42, 8000, &config, &resolution_map, &last_tick);
        let (reason, price) = result.unwrap();
        assert_eq!(reason, "resolution");
        assert!((price - 1.0).abs() < 1e-10);
    }

    // ------------------------------------------------------------------
    // 3. evaluate_entries skips dead markets
    // ------------------------------------------------------------------
    #[test]
    fn test_evaluate_entries_dead_market() {
        let config = TickSimConfig {
            min_ticks_for_signal: 1,
            max_positions: 10,
            ..Default::default()
        };

        // Two markets: "alive" (last tick in future) and "dead" (last tick in past)
        let mut states = HashMap::new();
        for cid in &["alive", "dead"] {
            let t = tick(1000, cid, "BUY", "YES", 0.50, 100.0);
            let mut s = new_empty_state(&t);
            s.n_trades = 5;
            s.last_yes_price = Some(0.50);
            states.insert(cid.to_string(), s);
        }

        let mut resolution_map = HashMap::new();
        for cid in &["alive", "dead"] {
            resolution_map.insert(
                cid.to_string(),
                MarketResolution {
                    resolved_price: 1.0,
                    fee_rate_bps: 0,
                    category: "Crypto".into(),
                    question: "?".into(),
                },
            );
        }

        let mut last_tick_per_market = HashMap::new();
        last_tick_per_market.insert("alive".to_string(), 10000_i64);
        last_tick_per_market.insert("dead".to_string(), 2000_i64);

        let generators: Vec<Box<dyn crate::signal_generator::LiveSignalGenerator>> =
            vec![Box::new(AlwaysBuyGenerator)];
        let base_params = HashMap::new();
        let mut positions = Vec::new();
        let current_ts = 3000; // past "dead" last tick, before "alive" last tick

        evaluate_entries(
            &generators,
            &states,
            &base_params,
            &mut positions,
            &config,
            &resolution_map,
            current_ts,
            &last_tick_per_market,
        );

        // Only "alive" should have a position opened
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].market_id, "alive");
    }

    // ------------------------------------------------------------------
    // 4. StreamingTickSimulator multi-chunk
    // ------------------------------------------------------------------
    #[test]
    fn test_streaming_multi_chunk() {
        let config = TickSimConfig {
            eval_interval: 1,
            min_ticks_for_signal: 1,
            max_positions: 10,
            max_hold_ms: 2000,
            take_profit_pct: 0.50,
            stop_loss_pct: 0.50,
            first_eval_enabled: true,
            ..Default::default()
        };

        let mut resolution_map = HashMap::new();
        for cid in &["mA", "mB"] {
            resolution_map.insert(
                cid.to_string(),
                MarketResolution {
                    resolved_price: 1.0,
                    fee_rate_bps: 0,
                    category: "Crypto".into(),
                    question: "?".into(),
                },
            );
        }

        let mut last_tick_per_market = HashMap::new();
        last_tick_per_market.insert("mA".to_string(), 6000_i64);
        last_tick_per_market.insert("mB".to_string(), 6000_i64);

        let generators: Vec<Box<dyn crate::signal_generator::LiveSignalGenerator>> =
            vec![Box::new(AlwaysBuyGenerator)];
        let question_map = HashMap::new();

        let mut sim = StreamingTickSimulator::new(
            &generators,
            &resolution_map,
            &config,
            false,
            &question_map,
            &last_tick_per_market,
        );

        // Chunk 1: initial ticks for both markets
        let chunk1 = vec![
            tick(1000, "mA", "BUY", "YES", 0.40, 100.0),
            tick(1100, "mB", "BUY", "YES", 0.35, 100.0),
            tick(1200, "mA", "BUY", "YES", 0.42, 100.0),
        ];
        sim.process_chunk(&chunk1);
        assert_eq!(sim.ticks_processed(), 3);

        // Chunk 2: more ticks, time passes
        let chunk2 = vec![
            tick(2000, "mB", "BUY", "YES", 0.36, 100.0),
            tick(3000, "mA", "BUY", "YES", 0.45, 100.0),
            tick(3500, "mB", "SELL", "YES", 0.38, 100.0),
        ];
        sim.process_chunk(&chunk2);
        assert_eq!(sim.ticks_processed(), 6);

        // Chunk 3: past max_hold for early entries, triggers time-limit / resolution exits
        let chunk3 = vec![
            tick(5000, "mA", "BUY", "YES", 0.50, 100.0),
            tick(5500, "mB", "BUY", "YES", 0.40, 100.0),
            tick(6000, "mA", "BUY", "YES", 0.55, 100.0),
        ];
        sim.process_chunk(&chunk3);
        assert_eq!(sim.ticks_processed(), 9);

        assert_eq!(sim.market_count(), 2);

        let result = sim.finish();
        assert_eq!(result.total_ticks_processed, 9);
        assert!(
            result.total_trades > 0,
            "expected trades from multi-chunk streaming sim"
        );
    }
}
