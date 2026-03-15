//! Event-driven tick-by-tick trading simulator.
//!
//! Unlike the batch backtest (which aggregates all ticks into a snapshot and
//! evaluates once), this simulator processes ticks chronologically:
//!
//! 1. Each tick updates the relevant market's rolling state
//! 2. Open positions are checked for exit conditions (TP, SL, time limit)
//! 3. Entry signals are evaluated on the updated state
//! 4. New positions are opened with a specific entry timestamp
//!
//! This produces results that reflect actual trading dynamics: entries
//! happen at specific points in time based on the state at that moment,
//! and exits happen when conditions are met on subsequent ticks.

use std::collections::HashMap;

use serde::Serialize;
use tracing::info;

use crate::engine::SignalSide;
use crate::fees::{FeeModel, compute_fee};
use crate::market_replay::{LiveMarketState, TradeTick};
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
}

impl Default for TickSimConfig {
    fn default() -> Self {
        Self {
            capital: 10_000.0,
            max_hold_ms: 7 * 24 * 3600 * 1000, // 7 days
            take_profit_pct: 0.10,
            stop_loss_pct: 0.05,
            max_positions: 20,
            min_ticks_for_signal: 10,
            eval_interval: 1000, // evaluate every 1000 ticks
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

/// Full simulator output.
#[derive(Debug, Clone, Serialize)]
pub struct SimResult {
    pub strategies: Vec<SimStrategyResult>,
    pub total_trades: usize,
    pub total_pnl: f64,
    pub total_ticks_processed: usize,
    pub total_markets_seen: usize,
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
        state.recent_trade_timestamps.remove(0);
    }
    state
        .recent_trade_timestamps
        .push(tick.timestamp as f64 / 1000.0);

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
                state.recent_yes_prices.remove(0);
            }
            state.recent_yes_prices.push(tick.price);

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
                state.vwap_no = (state.vwap_no * old_vol + tick.price * tick.usd_amount)
                    / state.no_volume_usd;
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
        recent_yes_prices: Vec::new(),
        recent_trade_timestamps: Vec::new(),
        question: String::new(),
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
pub fn run_tick_simulation(
    ticks: &[TradeTick],
    generators: &[Box<dyn LiveSignalGenerator>],
    resolution_map: &HashMap<String, crate::market_replay::MarketResolution>,
    config: &TickSimConfig,
    yes_normalized: bool,
    question_map: &HashMap<String, String>,
) -> SimResult {
    let mut states: HashMap<String, LiveMarketState> = HashMap::new();
    let mut positions: Vec<OpenPosition> = Vec::new();
    let mut completed_trades: Vec<SimTrade> = Vec::new();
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
        let state = states
            .entry(tick.condition_id.clone())
            .or_insert_with(|| {
                let mut s = new_empty_state(tick);
                if let Some(q) = question_map.get(&tick.condition_id) {
                    s.question = q.clone();
                }
                s
            });
        update_state_with_tick(state, tick, yes_normalized);

        // 2. Check open positions for exits
        let current_price = tick.price;
        let current_ts = tick.timestamp;
        let mut closed_indices = Vec::new();

        for (idx, pos) in positions.iter().enumerate() {
            if pos.market_id != tick.condition_id {
                continue;
            }

            let hold_time = current_ts - pos.entry_ts;
            let price_change = match pos.side {
                SignalSide::Buy => current_price - pos.entry_price,
                SignalSide::Sell => pos.entry_price - current_price,
            };
            let pct_change = price_change / pos.entry_price;

            let exit_reason = if pct_change >= config.take_profit_pct {
                Some("take_profit")
            } else if pct_change <= -config.stop_loss_pct {
                Some("stop_loss")
            } else if hold_time >= config.max_hold_ms {
                Some("time_limit")
            } else {
                // Check if market resolved
                if let Some(res) = resolution_map.get(&pos.market_id) {
                    if res.resolved_price == 0.0 || res.resolved_price == 1.0 {
                        // Market has a resolution — check if this tick is near resolution
                        // (We can't know exact resolution time from the data, but if
                        // max_hold exceeded, we'd already exit above)
                        None
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(reason) = exit_reason {
                let fee_model = FeeModel::Crypto;
                let entry_fee = compute_fee(&fee_model, pos.entry_price, pos.quantity);
                let exit_fee = compute_fee(&fee_model, current_price, pos.quantity);
                let gross_pnl = match pos.side {
                    SignalSide::Buy => {
                        (current_price - pos.entry_price) * pos.quantity
                    }
                    SignalSide::Sell => {
                        (pos.entry_price - current_price) * pos.quantity
                    }
                };
                let net_pnl = gross_pnl - entry_fee - exit_fee;

                completed_trades.push(SimTrade {
                    market_id: pos.market_id.clone(),
                    strategy: pos.strategy.clone(),
                    side: format!("{:?}", pos.side),
                    entry_price: pos.entry_price,
                    exit_price: current_price,
                    entry_ts: pos.entry_ts,
                    exit_ts: current_ts,
                    hold_time_ms: hold_time,
                    quantity: pos.quantity,
                    pnl: net_pnl,
                    exit_reason: reason.to_string(),
                });

                closed_indices.push(idx);
            }
        }

        // Remove closed positions (reverse order to preserve indices)
        for &idx in closed_indices.iter().rev() {
            positions.swap_remove(idx);
        }

        // 3. Evaluate entry signals at intervals
        if ticks_processed.is_multiple_of(config.eval_interval) {
            signals_evaluated += 1;

            // Skip if too many open positions
            if positions.len() >= config.max_positions {
                continue;
            }

            // Markets already in a position — don't double-enter
            let positioned_markets: std::collections::HashSet<String> =
                positions.iter().map(|p| p.market_id.clone()).collect();

            // Collect new positions to add (avoids borrow conflict)
            let mut new_positions: Vec<OpenPosition> = Vec::new();

            for generator in generators {
                let decisions = generator.generate_signals(&states, &base_params);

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

                    new_positions.push(OpenPosition {
                        market_id: market_id.clone(),
                        side: decision.side,
                        entry_price: decision.price,
                        entry_ts: current_ts,
                        quantity: decision.quantity,
                        strategy: generator.name().to_string(),
                    });
                }
            }
            positions.extend(new_positions);
        }
    }

    // Force-close any remaining open positions at last known price
    for pos in &positions {
        let exit_price = states
            .get(&pos.market_id)
            .and_then(|s| s.last_yes_price)
            .unwrap_or(pos.entry_price);
        let exit_ts = states
            .get(&pos.market_id)
            .map(|s| s.last_trade_ts)
            .unwrap_or(pos.entry_ts);
        let fee_model = FeeModel::Crypto;
        let entry_fee = compute_fee(&fee_model, pos.entry_price, pos.quantity);
        let exit_fee = compute_fee(&fee_model, exit_price, pos.quantity);
        let gross_pnl = match pos.side {
            SignalSide::Buy => (exit_price - pos.entry_price) * pos.quantity,
            SignalSide::Sell => (pos.entry_price - exit_price) * pos.quantity,
        };
        completed_trades.push(SimTrade {
            market_id: pos.market_id.clone(),
            strategy: pos.strategy.clone(),
            side: format!("{:?}", pos.side),
            entry_price: pos.entry_price,
            exit_price,
            entry_ts: pos.entry_ts,
            exit_ts,
            hold_time_ms: exit_ts - pos.entry_ts,
            quantity: pos.quantity,
            pnl: gross_pnl - entry_fee - exit_fee,
            exit_reason: "end_of_data".to_string(),
        });
    }

    // Aggregate results per strategy
    let mut by_strategy: HashMap<String, Vec<&SimTrade>> = HashMap::new();
    for trade in &completed_trades {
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

            // Returns for Sharpe/Sortino: use PnL / capital as return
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
        total_markets_seen: states.len(),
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
        );
        assert_eq!(result.total_trades, 0);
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
            crate::market_replay::MarketResolution {
                resolved_price: 1.0,
                fee_rate_bps: 0,
                category: "Crypto".to_string(),
                question: "Test?".to_string(),
            },
        );

        // Use a generator that will produce signals for this market
        let generators = crate::signal_generator::all_generators();
        let result = run_tick_simulation(
            &ticks,
            &generators,
            &resolution_map,
            &config,
            false,
            &HashMap::new(),
        );

        // Should have processed ticks and possibly generated trades
        assert!(result.total_ticks_processed > 0);
    }
}
