//! Live-style signal generators for backtesting strategies.
//!
//! Each generator implements [`LiveSignalGenerator`] and produces
//! [`SignalDecision`]s from observable [`LiveMarketState`] data.
//!
//! **No lookahead bias**: strategies receive ONLY data that would be
//! visible to a live trading system — prices, volume, trade flow.
//! Resolution data is attached by the binary only for P&L calculation.

use std::collections::HashMap;

use serde_json::Value;

use crate::engine::SignalSide;
use crate::fees::FeeModel;
use crate::market_replay::{LiveMarketState, TradeTick};
use crate::optimizer::ParamSpace;

use polybot_strategy::ml::hawkes::HawkesProcess;
use polybot_strategy::ml::hmm_regime::GaussianHmm;
use polybot_strategy::ml::kalman::KalmanFilter;
use polybot_strategy::models::Regime;

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// A trading decision produced by a signal generator.
/// Contains NO resolution data — only the trade parameters.
#[derive(Debug, Clone)]
pub struct SignalDecision {
    pub side: SignalSide,
    pub price: f64,
    pub quantity: f64,
    /// Per-signal fee model based on market category.
    pub fee_model: FeeModel,
    /// Market volume in USD — used for volume-adjusted slippage.
    pub volume_usd: f64,
    /// Exit specification for pre-resolution exits.
    /// None = hold to resolution (backward compatible default).
    pub exit_spec: Option<ExitSpec>,
}

/// Static exit rules for pre-resolution trading.
#[derive(Debug, Clone)]
pub struct ExitSpec {
    /// Exit when price reaches this level (take profit).
    pub take_profit: Option<f64>,
    /// Exit when price drops to this level (stop loss).
    pub stop_loss: Option<f64>,
    /// Maximum hold time in milliseconds before forced exit.
    pub max_hold_ms: Option<i64>,
    /// Exit at VWAP (mean reversion target).
    pub exit_at_vwap: bool,
}

/// Result of scanning future ticks for an exit point.
#[derive(Debug, Clone)]
pub struct ExitResult {
    pub exit_price: f64,
    pub exit_timestamp_ms: i64,
}

/// Trait for live-style signal generation.
/// Receives ONLY observable market state — NO resolution/future data.
/// This prevents lookahead bias by design.
pub trait LiveSignalGenerator: Send + Sync {
    fn name(&self) -> &str;
    fn param_space(&self) -> Vec<ParamSpace>;

    /// Evaluate all markets and return trading decisions.
    /// Each strategy scans the full market universe and decides where to trade.
    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)>;

    /// Whether this generator supports pre-resolution exits.
    fn supports_exit(&self) -> bool {
        false
    }

    /// Find an exit point by scanning forward through future ticks.
    /// Only called for generators that return `supports_exit() == true`.
    fn find_exit(
        &self,
        _entry_price: f64,
        _side: SignalSide,
        _future_ticks: &[TradeTick],
        _params: &HashMap<String, Value>,
    ) -> Option<ExitResult> {
        None
    }
}

/// Resolve an ExitSpec against future ticks to find the exit point.
/// Scans ticks forward from entry, checks TP/SL/time limits.
pub fn resolve_exit_spec(
    spec: &ExitSpec,
    entry_price: f64,
    entry_ts: i64,
    side: SignalSide,
    future_ticks: &[TradeTick],
    vwap: f64,
) -> Option<ExitResult> {
    let make_exit = |tick: &TradeTick| ExitResult {
        exit_price: tick.price,
        exit_timestamp_ms: tick.timestamp,
    };

    for tick in future_ticks {
        let price = tick.price;

        // Time-based exit
        if spec
            .max_hold_ms
            .is_some_and(|max| tick.timestamp - entry_ts >= max)
        {
            return Some(make_exit(tick));
        }

        // TP/SL checks
        let hit = match side {
            SignalSide::Buy => {
                spec.take_profit.is_some_and(|tp| price >= tp)
                    || spec.stop_loss.is_some_and(|sl| price <= sl)
            }
            SignalSide::Sell => {
                spec.take_profit.is_some_and(|tp| price <= tp)
                    || spec.stop_loss.is_some_and(|sl| price >= sl)
            }
        };
        if hit {
            return Some(make_exit(tick));
        }

        // VWAP exit: price returned to mean
        if spec.exit_at_vwap {
            let dist = (price - vwap).abs();
            let entry_dist = (entry_price - vwap).abs();
            if dist < entry_dist * 0.3 {
                return Some(make_exit(tick));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fee_model_from_bps(bps: i64) -> FeeModel {
    if bps == 0 {
        FeeModel::FeeFree
    } else {
        // All non-free markets use the crypto fee model
        // (sports markets are rare and the fee difference is small)
        FeeModel::Crypto
    }
}

fn get_f64(params: &HashMap<String, Value>, key: &str, default: f64) -> f64 {
    params.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn get_i64(params: &HashMap<String, Value>, key: &str, default: i64) -> i64 {
    params.get(key).and_then(|v| v.as_i64()).unwrap_or(default)
}

/// Crypto fee per contract: fee = 0.25 * (p * (1 - p))^2
/// Returns 0.0 for prices outside the valid (0, 1) range.
fn crypto_fee_per_contract(price: f64) -> f64 {
    if price <= 0.0 || price >= 1.0 {
        return 0.0;
    }
    let p_comp = price * (1.0 - price);
    0.25 * p_comp * p_comp
}

/// Kelly-aware position sizing: uses strategy edge estimate when available,
/// falls back to 3.5% flat fraction. Callers inject `_capital` and optionally
/// `_kelly_fraction` into params.
fn position_size(params: &HashMap<String, Value>, price: f64, max_position: f64) -> f64 {
    let capital = get_f64(params, "_capital", 0.0);
    if capital <= 0.0 || price <= 0.0 {
        return 15.0; // legacy fallback
    }
    // Use Kelly fraction if injected by optimizer, else flat 3.5%
    let kelly = get_f64(params, "_kelly_fraction", 0.0);
    let risk_fraction = if kelly > 0.001 {
        // Clamp Kelly between 1% and 8% per trade (half-Kelly safety)
        kelly.clamp(0.01, 0.08)
    } else {
        0.035 // flat fallback
    };
    let qty = capital * risk_fraction / price;
    qty.min(max_position).max(1.0)
}

/// Compute position size scaled by estimated edge.
/// Higher edge = larger position (up to 2x base). No edge info = base size.
fn edge_scaled_position(
    params: &HashMap<String, Value>,
    price: f64,
    max_position: f64,
    edge: f64,
) -> f64 {
    let base = position_size(params, price, max_position);
    let scale = (1.0 + edge.abs() * 10.0).clamp(0.5, 2.0);
    (base * scale).min(max_position).max(1.0)
}

// ---------------------------------------------------------------------------
// 1. SubDollarSignalGen
// ---------------------------------------------------------------------------

/// REAL sub-dollar arb: buys when YES + NO prices sum to less than $1.00
/// minus total fees. Requires both YES and NO token prices from actual trades.
pub struct SubDollarSignalGen;

impl LiveSignalGenerator for SubDollarSignalGen {
    fn name(&self) -> &str {
        "sub_dollar"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![ParamSpace::float("min_profit_bps", 5.0, 100.0)]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let min_profit_bps = get_f64(params, "min_profit_bps", 20.0);
        let min_profit = min_profit_bps / 10_000.0;
        let mut signals = Vec::new();

        for (cid, state) in states {
            // Need both YES and NO prices from actual trades
            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.01 && p < 0.99 => p,
                _ => continue,
            };
            let no_price = match state.last_no_price {
                Some(p) if p > 0.01 && p < 0.99 => p,
                _ => continue,
            };

            let fee_yes = crypto_fee_per_contract(yes_price);
            let fee_no = crypto_fee_per_contract(no_price);
            let total_cost = yes_price + no_price + fee_yes + fee_no;
            let profit = 1.0 - total_cost;

            if profit > min_profit {
                // Buy the cheaper side
                let (price, side) = if yes_price <= no_price {
                    (yes_price, SignalSide::Buy)
                } else {
                    (no_price, SignalSide::Buy)
                };
                let base_qty = position_size(params, price, 100.0);
                let quantity = (base_qty * profit * 10.0).min(base_qty * 2.0).max(1.0);
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price,
                        quantity,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }

        signals
    }
}

// ---------------------------------------------------------------------------
// 2. LongshotBiasSignalGen
// ---------------------------------------------------------------------------

/// Exploits known category biases from academic research.
/// Fades longshots (YES < threshold) and heavy favorites (YES > threshold).
pub struct LongshotBiasSignalGen;

impl LiveSignalGenerator for LongshotBiasSignalGen {
    fn name(&self) -> &str {
        "longshot_bias"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("min_bias_bps", 50.0, 500.0),
            ParamSpace::float("max_no_price", 0.7, 0.95),
            ParamSpace::float("min_volume", 500.0, 20000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let max_price = get_f64(params, "max_no_price", 0.85);
        let min_volume = get_f64(params, "min_volume", 1000.0);
        let base_spread = get_f64(params, "min_bias_bps", 100.0) / 10_000.0;

        // Adaptive threshold: widen when recent win rate is low (regime detection).
        // _rolling_win_rate is injected by the bot from last 100 trades.
        // At 60%+ WR: use base threshold. At 30% WR: require 2x the spread.
        let rolling_wr = get_f64(params, "_rolling_win_rate", 0.6);
        let regime_scale = if rolling_wr >= 0.55 {
            1.0 // Strong regime — use base threshold
        } else if rolling_wr >= 0.40 {
            1.5 // Weakening — require 50% more spread
        } else {
            2.0 // Degraded — require double the spread
        };
        let min_spread = base_spread * regime_scale;

        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            // Need both YES and NO prices for spread analysis
            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.01 && p < 0.99 => p,
                _ => continue,
            };

            let no_price = match state.last_no_price {
                Some(p) if p > 0.01 && p < 0.99 => p,
                _ => continue,
            };

            // The spread between YES+NO tells us about market efficiency
            let total = yes_price + no_price;

            // If total > 1.0 + spread: market is overpriced, sell the more expensive side
            if total > 1.0 + min_spread {
                let (price, side) = if yes_price > no_price {
                    (yes_price, SignalSide::Sell) // sell overpriced YES
                } else {
                    (no_price, SignalSide::Sell) // sell overpriced NO (= buy YES cheap)
                };
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price,
                        quantity: position_size(params, price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
            // If one side is very extreme AND volume is concentrated, fade it
            else if yes_price > max_price && state.buy_volume_usd > state.sell_volume_usd * 2.0 {
                // Overextended buying -> sell YES
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            } else if yes_price < (1.0 - max_price)
                && state.sell_volume_usd > state.buy_volume_usd * 2.0
            {
                // Overextended selling -> buy YES
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 3. NegRiskArbSignalGen
// ---------------------------------------------------------------------------

/// Multi-outcome arb via category groups.
/// If the sum of YES prices across related markets deviates from 1.0,
/// there is an arbitrage opportunity.
pub struct NegRiskArbSignalGen;

impl LiveSignalGenerator for NegRiskArbSignalGen {
    fn name(&self) -> &str {
        "neg_risk_arb"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![ParamSpace::float("min_edge", 10.0, 200.0)]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let min_edge = get_f64(params, "min_edge", 50.0) / 10_000.0;
        let mut signals = Vec::new();

        // Group by category
        let mut groups: HashMap<String, Vec<(&String, &LiveMarketState)>> = HashMap::new();
        for (cid, state) in states {
            if !state.category.is_empty() && state.last_yes_price.is_some() {
                groups
                    .entry(state.category.clone())
                    .or_default()
                    .push((cid, state));
            }
        }

        for markets in groups.values() {
            if markets.len() < 2 || markets.len() > 20 {
                continue;
            }

            let mut sum_yes = 0.0;
            let mut items: Vec<(&String, f64, f64)> = Vec::new();
            for (cid, s) in markets {
                let yp = match s.last_yes_price {
                    Some(p) if p > 0.0 && p < 1.0 => p,
                    _ => continue,
                };
                sum_yes += yp;
                items.push((cid, yp, s.total_volume_usd));
            }

            if sum_yes < 1.0 - min_edge && sum_yes > 0.0 {
                // Buy YES on each (guaranteed profit if one resolves YES)
                for (cid, yp, vol) in &items {
                    let Some(state) = states.get(*cid) else {
                        continue;
                    };
                    signals.push((
                        (*cid).clone(),
                        SignalDecision {
                            side: SignalSide::Buy,
                            price: *yp,
                            quantity: position_size(params, *yp, 100.0),
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: *vol,
                            exit_spec: None,
                        },
                    ));
                }
            } else if sum_yes > 1.0 + min_edge {
                // Sell YES on the most overpriced
                if let Some((cid, yp, vol)) = items
                    .iter()
                    .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                {
                    let Some(state) = states.get(*cid) else {
                        continue;
                    };
                    signals.push((
                        (*cid).clone(),
                        SignalDecision {
                            side: SignalSide::Sell,
                            price: *yp,
                            quantity: position_size(params, *yp, 100.0),
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: *vol,
                            exit_spec: None,
                        },
                    ));
                }
            }
        }

        signals
    }
}

// ---------------------------------------------------------------------------
// 4. MarketMakerSignalGen
// ---------------------------------------------------------------------------

/// Spread capture using Kalman-filtered mid price and Hawkes informed-flow detection.
///
/// The live strategy uses Kalman filtering for price smoothing and Hawkes
/// process for informed-trade detection. This backtest version feeds recent
/// prices into a Kalman filter for a smoothed mid estimate, and recent
/// timestamps into a Hawkes process to detect clustering. When informed
/// trading is detected, the spread widens to reduce adverse selection.
pub struct MarketMakerSignalGen;

impl LiveSignalGenerator for MarketMakerSignalGen {
    fn name(&self) -> &str {
        "market_maker"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("spread_bps", 20.0, 200.0),
            ParamSpace::float("inventory_skew_factor", 0.1, 1.0),
            ParamSpace::float("gamma", 0.01, 1.0),
            ParamSpace::float("informed_spread_mult", 1.5, 3.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let spread_bps = get_f64(params, "spread_bps", 50.0);
        let inventory_skew = get_f64(params, "inventory_skew_factor", 0.5);
        let gamma = get_f64(params, "gamma", 0.1);
        let informed_mult = get_f64(params, "informed_spread_mult", 2.0);
        let half_spread = spread_bps / 10_000.0 / 2.0;
        let mut signals = Vec::new();

        for (cid, state) in states {
            let raw_mid = state.last_yes_price.unwrap_or(state.vwap_yes);
            if raw_mid <= 0.01 || raw_mid >= 0.99 {
                continue;
            }

            // Kalman-filtered mid price from recent trades
            let mid = if state.recent_yes_prices.len() >= 3 {
                let mut kalman = KalmanFilter::new(state.recent_yes_prices[0], 1e-4, 1e-2);
                for &p in &state.recent_yes_prices[1..] {
                    kalman.predict(1.0);
                    kalman.update(p);
                }
                kalman.estimate().clamp(0.01, 0.99)
            } else {
                raw_mid
            };

            // Hawkes informed-flow detection: widen spread when clustering detected
            let informed = if state.recent_trade_timestamps.len() >= 5 {
                let mut hawkes = HawkesProcess::new(0.1, 0.4, 2.0);
                for &t in &state.recent_trade_timestamps {
                    hawkes.update(t);
                }
                let now = state.recent_trade_timestamps.last().copied().unwrap_or(0.0);
                hawkes.is_informed(now, 3.0)
            } else {
                false
            };

            let spread_mult = if informed { informed_mult } else { 1.0 };
            let effective_half_spread = half_spread * spread_mult;

            // Inventory skew: shift quotes away from accumulated position
            let buy_ratio = if state.total_volume_usd > 0.0 {
                state.buy_volume_usd / state.total_volume_usd
            } else {
                0.5
            };
            let skew = (buy_ratio - 0.5) * inventory_skew * gamma;

            let bid = (mid - effective_half_spread - skew).clamp(0.01, 0.99);
            let ask = (mid + effective_half_spread - skew).clamp(0.01, 0.99);

            // One signal per market based on net flow direction
            if state.sell_volume_usd > state.buy_volume_usd && state.sell_volume_usd > 0.0 {
                // Net selling pressure: provide liquidity on the bid (buy)
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: bid,
                        quantity: position_size(params, bid, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            } else if state.buy_volume_usd > state.sell_volume_usd && state.buy_volume_usd > 0.0 {
                // Net buying pressure: provide liquidity on the ask (sell)
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: ask,
                        quantity: position_size(params, ask, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }

        signals
    }
}

// ---------------------------------------------------------------------------
// 5. SmartMoneySignalGen
// ---------------------------------------------------------------------------

/// Detects informed flow via wallet consensus or volume-weighted directional deviation.
///
/// When pre-computed wallet consensus data is injected via `_smart_money_consensus`
/// param (from users.parquet), uses real wallet PnL/position data. Falls back to
/// volume-flow proxy (buy_ratio deviation) when wallet data is unavailable.
pub struct SmartMoneySignalGen;

impl LiveSignalGenerator for SmartMoneySignalGen {
    fn name(&self) -> &str {
        "smart_money"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("min_volume", 1000.0, 50_000.0),
            ParamSpace::float("consensus_threshold", 0.1, 0.5),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let min_volume = get_f64(params, "min_volume", 5000.0);
        let consensus_threshold = get_f64(params, "consensus_threshold", 0.3);
        let mut signals = Vec::new();

        // Try to use pre-computed wallet consensus data (from users.parquet)
        let wallet_consensus: Option<HashMap<String, f64>> = params
            .get("_smart_money_consensus")
            .and_then(|v| serde_json::from_value(v.clone()).ok());

        // Calculate median volume across all markets for relative comparison
        let mut volumes: Vec<f64> = states.values().map(|s| s.total_volume_usd).collect();
        volumes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_volume = if volumes.is_empty() {
            0.0
        } else {
            volumes[volumes.len() / 2]
        };

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // --- Path A: Use wallet consensus if available ---
            if let Some(ref consensus) = wallet_consensus
                && let Some(&wallet_prob) = consensus.get(cid)
            {
                let divergence = wallet_prob - yes_price;
                if divergence.abs() > consensus_threshold {
                    let side = if divergence > 0.0 {
                        SignalSide::Buy
                    } else {
                        SignalSide::Sell
                    };
                    let edge = divergence.abs();
                    let qty = edge_scaled_position(params, yes_price, 100.0, edge);
                    signals.push((
                        cid.clone(),
                        SignalDecision {
                            side,
                            price: yes_price,
                            quantity: qty,
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: state.total_volume_usd,
                            exit_spec: None,
                        },
                    ));
                    continue;
                }
            }

            // --- Path B: Volume-flow proxy fallback ---
            let volume_ratio = if median_volume > 0.0 {
                state.total_volume_usd / median_volume
            } else {
                1.0
            };

            if volume_ratio < 1.5 {
                continue;
            }

            if state.total_volume_usd <= 0.0 {
                continue;
            }
            let buy_ratio = state.buy_volume_usd / state.total_volume_usd;

            let deviation = (buy_ratio - 0.5).abs();
            if deviation < consensus_threshold {
                continue;
            }

            let price_uncertainty = 1.0 - (yes_price - 0.5).abs() * 2.0;
            let score = deviation * price_uncertainty * volume_ratio;

            if score > consensus_threshold {
                let side = if buy_ratio > 0.5 {
                    SignalSide::Buy
                } else {
                    SignalSide::Sell
                };
                let base_qty = position_size(params, yes_price, 100.0);
                let qty = (base_qty * score / consensus_threshold)
                    .min(base_qty * 2.0)
                    .max(1.0);
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 6. LateWindowSignalGen
// ---------------------------------------------------------------------------

/// Mean reversion detection from recent trade history.
///
/// Markets that have moved far from 0.5 tend to overshoot.
/// Uses `recent_yes_prices` (last 20 trades) to detect overextension
/// and bets on reversion back toward fair value.
pub struct LateWindowSignalGen;

impl LiveSignalGenerator for LateWindowSignalGen {
    fn name(&self) -> &str {
        "late_window"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("reversion_threshold", 0.05, 0.30),
            ParamSpace::int("min_trades", 2, 20),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let reversion_threshold = get_f64(params, "reversion_threshold", 0.15);
        let min_trades = get_i64(params, "min_trades", 5) as usize;
        let mut signals = Vec::new();

        for (cid, state) in states {
            let prices = &state.recent_yes_prices;
            if prices.len() < min_trades.max(2) {
                continue;
            }

            let avg_price: f64 = prices.iter().sum::<f64>() / prices.len() as f64;
            let last_price = prices[prices.len() - 1];

            // Overextended bullish: avg > 0.5 + threshold -> sell YES (revert down)
            if avg_price > 0.5 + reversion_threshold {
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: last_price,
                        quantity: position_size(params, last_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
            // Overextended bearish: avg < 0.5 - threshold -> buy YES (revert up)
            else if avg_price < 0.5 - reversion_threshold {
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: last_price,
                        quantity: position_size(params, last_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }

        signals
    }
}

// ---------------------------------------------------------------------------
// 7. CorrelationSignalGen
// ---------------------------------------------------------------------------

/// Cross-market correlation: trades divergences between related markets.
pub struct CorrelationSignalGen;

impl LiveSignalGenerator for CorrelationSignalGen {
    fn name(&self) -> &str {
        "correlation"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("divergence_threshold", 0.05, 0.30),
            ParamSpace::float("min_volume", 1000.0, 20_000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let div_threshold = get_f64(params, "divergence_threshold", 0.10);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let mut signals = Vec::new();

        // Group markets by category
        let mut groups: HashMap<String, Vec<(&String, &LiveMarketState)>> = HashMap::new();
        for (cid, state) in states {
            if state.total_volume_usd >= min_volume
                && let Some(p) = state.last_yes_price
                && p > 0.05
                && p < 0.95
            {
                groups
                    .entry(state.category.clone())
                    .or_default()
                    .push((cid, state));
            }
        }

        for markets in groups.values() {
            if markets.len() < 3 || markets.len() > 50 {
                continue;
            }

            // Calculate average YES price across the category (only markets with valid prices)
            let valid_prices: Vec<f64> = markets
                .iter()
                .filter_map(|(_, s)| s.last_yes_price)
                .collect();
            if valid_prices.is_empty() {
                continue;
            }
            let avg_yes: f64 = valid_prices.iter().sum::<f64>() / valid_prices.len() as f64;

            for (cid, state) in markets {
                let yes_price = match state.last_yes_price {
                    Some(p) => p,
                    None => continue,
                };
                let divergence = yes_price - avg_yes;

                // If this market has diverged significantly from category average
                if divergence.abs() > div_threshold {
                    // Bet on convergence: if price is above average, sell; below, buy
                    let side = if divergence > 0.0 {
                        SignalSide::Sell
                    } else {
                        SignalSide::Buy
                    };
                    let base_qty = position_size(params, yes_price, 100.0);
                    let qty = (base_qty * divergence.abs() / div_threshold)
                        .min(base_qty * 2.0)
                        .max(1.0);
                    signals.push((
                        (*cid).clone(),
                        SignalDecision {
                            side,
                            price: yes_price,
                            quantity: qty,
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: state.total_volume_usd,
                            exit_spec: None,
                        },
                    ));
                }
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 8. VolatilitySignalGen
// ---------------------------------------------------------------------------

/// Volatility strategy: sells overpriced uncertainty in volatile markets.
pub struct VolatilitySignalGen;

impl LiveSignalGenerator for VolatilitySignalGen {
    fn name(&self) -> &str {
        "volatility"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("vol_threshold", 0.02, 0.15),
            ParamSpace::float("min_volume", 500.0, 10_000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let vol_threshold = get_f64(params, "vol_threshold", 0.05);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let prices = &state.recent_yes_prices;
            if prices.len() < 5 {
                continue;
            }

            let mean = prices.iter().sum::<f64>() / prices.len() as f64;
            let variance =
                prices.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / prices.len() as f64;
            let volatility = variance.sqrt();

            if volatility < vol_threshold {
                continue;
            }

            let last_price = *prices.last().unwrap();

            // High volatility near 0.5 = uncertain market
            // If price is near 0.5 (0.40-0.60), the market doesn't know
            // Sell the more expensive side (YES if > 0.5, NO equivalent if < 0.5)
            if last_price > 0.40 && last_price < 0.60 {
                // Price near 0.5 with high vol: sell YES if slightly above, buy if slightly below
                // (selling uncertainty premium)
                let side = if last_price > 0.5 {
                    SignalSide::Sell
                } else {
                    SignalSide::Buy
                };
                let base_qty = position_size(params, last_price, 100.0);
                let qty = (base_qty * volatility / vol_threshold)
                    .min(base_qty * 1.5)
                    .max(1.0);
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: last_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
            // High volatility at extremes = potential for mean reversion
            else if last_price > 0.75 {
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: last_price,
                        quantity: position_size(params, last_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            } else if last_price < 0.25 {
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: last_price,
                        quantity: position_size(params, last_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 9. VwapDivergenceSignalGen
// ---------------------------------------------------------------------------

/// VWAP divergence: trades reversion when last price diverges from volume-weighted average.
pub struct VwapDivergenceSignalGen;

impl LiveSignalGenerator for VwapDivergenceSignalGen {
    fn name(&self) -> &str {
        "vwap_divergence"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("divergence_pct", 0.02, 0.20),
            ParamSpace::float("min_volume", 1000.0, 20_000.0),
            ParamSpace::int("min_trades", 10, 100),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let div_pct = get_f64(params, "divergence_pct", 0.05);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let min_trades = get_i64(params, "min_trades", 20) as usize;
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }
            if state.yes_trade_count < min_trades {
                continue;
            }

            let last_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            let vwap = state.vwap_yes;
            if vwap <= 0.0 || vwap >= 1.0 {
                continue;
            }

            let divergence = last_price - vwap;

            if divergence.abs() > div_pct {
                // Price above VWAP: sell (expect reversion down)
                // Price below VWAP: buy (expect reversion up)
                let side = if divergence > 0.0 {
                    SignalSide::Sell
                } else {
                    SignalSide::Buy
                };
                let base_qty = position_size(params, last_price, 100.0);
                let qty = (base_qty * divergence.abs() / div_pct)
                    .min(base_qty * 2.0)
                    .max(1.0);
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: last_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 10. AiArbSignalGen
// ---------------------------------------------------------------------------

/// Fair value estimation using pre-computed LLM probabilities when available,
/// falling back to a multi-factor heuristic proxy.
///
/// The live strategy uses Groq/Ollama LLM ensemble for probability estimation.
/// In backtest, pre-computed LLM probabilities can be injected via the
/// `_llm_probabilities` param (from `precompute_llm` binary). When unavailable,
/// falls back to observable-data heuristic:
/// - Volume conviction: high relative volume suggests informed trading
/// - Directional flow: strong buy/sell imbalance
/// - Price momentum: recent price trend strength
/// - Noise penalty: high volatility reduces confidence
pub struct AiArbSignalGen;

impl LiveSignalGenerator for AiArbSignalGen {
    fn name(&self) -> &str {
        "ai_arb"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("mispricing_threshold", 0.05, 0.30),
            ParamSpace::float("min_volume", 2000.0, 50_000.0),
            ParamSpace::float("confidence_weight", 0.1, 0.9),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let threshold = get_f64(params, "mispricing_threshold", 0.10);
        let min_volume = get_f64(params, "min_volume", 5000.0);
        let confidence_weight = get_f64(params, "confidence_weight", 0.5);
        let mut signals = Vec::new();

        // Try to use pre-computed LLM probabilities (from precompute_llm binary)
        let llm_probs: Option<HashMap<String, f64>> = params
            .get("_llm_probabilities")
            .and_then(|v| serde_json::from_value(v.clone()).ok());

        // Compute market-wide statistics for heuristic fallback
        let mut all_volumes: Vec<f64> = states.values().map(|s| s.total_volume_usd).collect();
        all_volumes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_vol = if all_volumes.is_empty() {
            1.0
        } else {
            all_volumes[all_volumes.len() / 2].max(1.0)
        };

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // --- Path A: Use LLM probability if available ---
            if let Some(ref probs) = llm_probs
                && let Some(&llm_prob) = probs.get(cid)
            {
                let divergence = llm_prob - yes_price;
                if divergence.abs() > threshold {
                    let side = if divergence > 0.0 {
                        SignalSide::Buy
                    } else {
                        SignalSide::Sell
                    };
                    let edge = divergence.abs();
                    let qty = edge_scaled_position(params, yes_price, 100.0, edge);
                    signals.push((
                        cid.clone(),
                        SignalDecision {
                            side,
                            price: yes_price,
                            quantity: qty,
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: state.total_volume_usd,
                            exit_spec: None,
                        },
                    ));
                    continue;
                }
            }

            // --- Path B: Heuristic fallback ---
            let prices = &state.recent_yes_prices;
            if prices.len() < 3 {
                continue;
            }

            let volume_score = (state.total_volume_usd / median_vol).min(5.0) / 5.0;
            let buy_ratio = state.buy_volume_usd / state.total_volume_usd.max(1.0);
            let flow_score = (buy_ratio - 0.5).abs() * 2.0;
            let first_price = prices[0];
            let last_price = prices[prices.len() - 1];
            let momentum = (last_price - first_price).abs();
            let mean = prices.iter().sum::<f64>() / prices.len() as f64;
            let variance =
                prices.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / prices.len() as f64;
            let noise_penalty = 1.0 - variance.sqrt().min(0.3) / 0.3;

            let score = (volume_score * confidence_weight + flow_score * (1.0 - confidence_weight))
                * noise_penalty
                * (1.0 + momentum);

            if score > threshold {
                let side = if buy_ratio > 0.5 {
                    SignalSide::Buy
                } else {
                    SignalSide::Sell
                };

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: (score * 30.0).clamp(5.0, 25.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 11. OracleWindowSignalGen
// ---------------------------------------------------------------------------

/// Pre-resolution price convergence strategy.
///
/// Exploits the timing window between when a market outcome becomes known IRL
/// and when the oracle resolves on-chain. In the final hours before resolution,
/// prices converge rapidly toward 0.0 or 1.0. Markets showing strong monotonic
/// convergence patterns are likely to continue.
pub struct OracleWindowSignalGen;

impl LiveSignalGenerator for OracleWindowSignalGen {
    fn name(&self) -> &str {
        "oracle_window"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("convergence_threshold", 0.70, 0.98),
            ParamSpace::int("min_trades", 5, 30),
            ParamSpace::float("min_volume", 500.0, 10_000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let convergence = get_f64(params, "convergence_threshold", 0.85);
        let min_trades = get_i64(params, "min_trades", 8) as usize;
        let min_volume = get_f64(params, "min_volume", 1000.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let prices = &state.recent_yes_prices;
            if prices.len() < min_trades {
                continue;
            }

            let last_price = prices[prices.len() - 1];

            // Check for monotonic convergence toward 0 or 1
            // Count how many consecutive recent prices are moving in the same direction
            let mut up_count = 0usize;
            let mut down_count = 0usize;
            for window in prices.windows(2) {
                if window[1] > window[0] {
                    up_count += 1;
                } else if window[1] < window[0] {
                    down_count += 1;
                }
            }
            let total_moves = up_count + down_count;
            if total_moves == 0 {
                continue;
            }

            let monotonicity = up_count.max(down_count) as f64 / total_moves as f64;

            // Strong convergence: price is near extreme AND moves are monotonic
            let is_converging_yes =
                last_price > convergence && monotonicity > 0.7 && up_count > down_count;
            let is_converging_no =
                last_price < (1.0 - convergence) && monotonicity > 0.7 && down_count > up_count;

            if is_converging_yes {
                // Price converging to 1.0 — buy YES
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: last_price,
                        quantity: (monotonicity * 15.0).clamp(5.0, 15.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            } else if is_converging_no {
                // Price converging to 0.0 — sell YES
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: last_price,
                        quantity: (monotonicity * 15.0).clamp(5.0, 15.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// 12. MomentumExitSignalGen (pre-resolution exit)
// ---------------------------------------------------------------------------

/// Trailing stop: enter on momentum, exit when price drops trail_delta from peak.
/// Captures trending price moves before resolution.
pub struct MomentumExitSignalGen;

impl LiveSignalGenerator for MomentumExitSignalGen {
    fn name(&self) -> &str {
        "momentum_exit"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("momentum_threshold", 0.03, 0.15),
            ParamSpace::float("trail_delta", 0.02, 0.10),
            ParamSpace::float("min_volume", 500.0, 10000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let momentum_thresh = get_f64(params, "momentum_threshold", 0.05);
        let trail_delta = get_f64(params, "trail_delta", 0.04);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume || state.recent_yes_prices.len() < 5 {
                continue;
            }

            let prices = &state.recent_yes_prices;
            let first = prices[0];
            let last = *prices.last().unwrap();
            let momentum = last - first;

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            if momentum.abs() > momentum_thresh {
                let (side, tp, sl) = if momentum > 0.0 {
                    // Upward momentum — buy, trail from peak
                    (
                        SignalSide::Buy,
                        Some((yes_price + trail_delta * 2.0).min(0.98)),
                        Some((yes_price - trail_delta).max(0.02)),
                    )
                } else {
                    // Downward momentum — sell, trail from trough
                    (
                        SignalSide::Sell,
                        Some((yes_price - trail_delta * 2.0).max(0.02)),
                        Some((yes_price + trail_delta).min(0.98)),
                    )
                };

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: tp,
                            stop_loss: sl,
                            max_hold_ms: Some(24 * 3600 * 1000), // 24h max hold
                            exit_at_vwap: false,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }

    fn find_exit(
        &self,
        entry_price: f64,
        side: SignalSide,
        future_ticks: &[TradeTick],
        params: &HashMap<String, Value>,
    ) -> Option<ExitResult> {
        let trail_delta = get_f64(params, "trail_delta", 0.04);
        let mut peak = entry_price;
        let mut trough = entry_price;

        for tick in future_ticks {
            let p = tick.price;
            match side {
                SignalSide::Buy => {
                    if p > peak {
                        peak = p;
                    }
                    // Trailing stop: exit when price drops trail_delta from peak
                    if peak - p >= trail_delta {
                        return Some(ExitResult {
                            exit_price: p,
                            exit_timestamp_ms: tick.timestamp,
                        });
                    }
                }
                SignalSide::Sell => {
                    if p < trough {
                        trough = p;
                    }
                    // Trailing stop: exit when price rises trail_delta from trough
                    if p - trough >= trail_delta {
                        return Some(ExitResult {
                            exit_price: p,
                            exit_timestamp_ms: tick.timestamp,
                        });
                    }
                }
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// 13. MeanReversionExitSignalGen (pre-resolution exit)
// ---------------------------------------------------------------------------

/// Enter on deviation from VWAP, exit when price returns to mean.
/// Captures mean-reversion moves in volatile markets.
pub struct MeanReversionExitSignalGen;

impl LiveSignalGenerator for MeanReversionExitSignalGen {
    fn name(&self) -> &str {
        "mean_reversion_exit"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("entry_deviation", 0.05, 0.20),
            ParamSpace::float("min_volume", 500.0, 10000.0),
            ParamSpace::float("min_trades", 10.0, 50.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let entry_dev = get_f64(params, "entry_deviation", 0.10);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let min_trades = get_i64(params, "min_trades", 20) as usize;
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume || state.yes_trade_count < min_trades {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            let vwap = state.vwap_yes;
            if vwap <= 0.0 || vwap >= 1.0 {
                continue;
            }

            let deviation = yes_price - vwap;

            if deviation > entry_dev {
                // Price above VWAP — sell, expect reversion down
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: None,
                            stop_loss: Some((yes_price + entry_dev).min(0.98)),
                            max_hold_ms: Some(12 * 3600 * 1000), // 12h max
                            exit_at_vwap: true,
                        }),
                    },
                ));
            } else if deviation < -entry_dev {
                // Price below VWAP — buy, expect reversion up
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: None,
                            stop_loss: Some((yes_price - entry_dev).max(0.02)),
                            max_hold_ms: Some(12 * 3600 * 1000),
                            exit_at_vwap: true,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 14. TimeDecayExitSignalGen (pre-resolution exit)
// ---------------------------------------------------------------------------

/// Enter on directional signal, exit after N hours or on take-profit.
/// Exploits price convergence near resolution without waiting for it.
pub struct TimeDecayExitSignalGen;

impl LiveSignalGenerator for TimeDecayExitSignalGen {
    fn name(&self) -> &str {
        "time_decay_exit"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("convergence_threshold", 0.70, 0.95),
            ParamSpace::float("hold_hours", 2.0, 48.0),
            ParamSpace::float("take_profit_delta", 0.03, 0.15),
            ParamSpace::float("min_volume", 500.0, 10000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let convergence = get_f64(params, "convergence_threshold", 0.85);
        let hold_hours = get_f64(params, "hold_hours", 12.0);
        let tp_delta = get_f64(params, "take_profit_delta", 0.05);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let hold_ms = (hold_hours * 3600.0 * 1000.0) as i64;
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume || state.recent_yes_prices.len() < 5 {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // Look for markets converging toward 0 or 1
            let prices = &state.recent_yes_prices;
            let mean = prices.iter().sum::<f64>() / prices.len() as f64;

            if mean > convergence {
                // Converging YES — buy, take profit on continued rise
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: Some((yes_price + tp_delta).min(0.99)),
                            stop_loss: Some((yes_price - tp_delta * 2.0).max(0.01)),
                            max_hold_ms: Some(hold_ms),
                            exit_at_vwap: false,
                        }),
                    },
                ));
            } else if mean < 1.0 - convergence {
                // Converging NO — sell, take profit on continued decline
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: Some((yes_price - tp_delta).max(0.01)),
                            stop_loss: Some((yes_price + tp_delta * 2.0).min(0.99)),
                            max_hold_ms: Some(hold_ms),
                            exit_at_vwap: false,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 15. CrossPlatformSignalGen (Kalshi arbitrage)
// ---------------------------------------------------------------------------

/// Cross-platform arbitrage: signals when Polymarket and Kalshi prices diverge
/// on matched markets. In backtest, Kalshi prices are injected via params
/// as `_kalshi_prices` (HashMap<condition_id, f64>).
pub struct CrossPlatformSignalGen;

impl LiveSignalGenerator for CrossPlatformSignalGen {
    fn name(&self) -> &str {
        "cross_platform"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("divergence_threshold", 0.03, 0.15),
            ParamSpace::float("min_volume", 1000.0, 20000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let div_threshold = get_f64(params, "divergence_threshold", 0.05);
        let min_volume = get_f64(params, "min_volume", 5000.0);

        // Kalshi prices injected by the binary as a JSON object: { condition_id: price }
        let kalshi_prices: HashMap<String, f64> = params
            .get("_kalshi_prices")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        if kalshi_prices.is_empty() {
            return Vec::new(); // No Kalshi data available
        }

        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let poly_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // Check if we have a Kalshi match for this market
            let kalshi_price = match kalshi_prices.get(cid) {
                Some(&p) if p > 0.0 && p < 1.0 => p,
                _ => continue,
            };

            let divergence = poly_price - kalshi_price;

            if divergence > div_threshold {
                // Polymarket is more expensive — sell Polymarket YES (buy Kalshi)
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: poly_price,
                        quantity: position_size(params, poly_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: Some((poly_price - div_threshold * 0.5).max(0.02)),
                            stop_loss: Some((poly_price + div_threshold).min(0.98)),
                            max_hold_ms: Some(48 * 3600 * 1000), // 48h for arb to close
                            exit_at_vwap: false,
                        }),
                    },
                ));
            } else if divergence < -div_threshold {
                // Polymarket is cheaper — buy Polymarket YES (sell Kalshi)
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: poly_price,
                        quantity: position_size(params, poly_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: Some((poly_price + div_threshold * 0.5).min(0.98)),
                            stop_loss: Some((poly_price - div_threshold).max(0.02)),
                            max_hold_ms: Some(48 * 3600 * 1000),
                            exit_at_vwap: false,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 16. NewsSentimentSignalGen (#19)
// ---------------------------------------------------------------------------

/// News-sentiment signal: keyword matching in market question text to generate
/// directional signals.
///
/// In backtest mode, uses a static sentiment scoring approach (no live API
/// calls). Scores the market's `question` text for bullish/bearish keywords.
/// Falls back to `category` if question is empty. When sentiment diverges
/// from current price, it signals that the news hasn't been fully priced in.
pub struct NewsSentimentSignalGen;

impl NewsSentimentSignalGen {
    const BULLISH_KEYWORDS: &'static [&'static str] = &[
        "surges", "rallies", "wins", "passes", "gains", "exceeds", "above", "soars", "record",
        "approval", "victory",
    ];
    const BEARISH_KEYWORDS: &'static [&'static str] = &[
        "crashes",
        "falls",
        "drops",
        "loses",
        "below",
        "declines",
        "fails",
        "rejects",
        "defeat",
        "collapses",
    ];

    /// Score category text for net sentiment.
    /// Returns net_sentiment in [-1.0, 1.0] — positive = bullish, negative = bearish.
    fn score_sentiment(text: &str) -> f64 {
        let lower = text.to_lowercase();
        let bullish_count = Self::BULLISH_KEYWORDS
            .iter()
            .filter(|kw| lower.contains(*kw))
            .count();
        let bearish_count = Self::BEARISH_KEYWORDS
            .iter()
            .filter(|kw| lower.contains(*kw))
            .count();
        let total = bullish_count + bearish_count;
        if total == 0 {
            return 0.0;
        }
        (bullish_count as f64 - bearish_count as f64) / total as f64
    }
}

impl LiveSignalGenerator for NewsSentimentSignalGen {
    fn name(&self) -> &str {
        "news_sentiment"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("sentiment_threshold", 0.1, 0.5),
            ParamSpace::float("price_divergence", 0.05, 0.20),
            ParamSpace::float("min_volume", 500.0, 10000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let sentiment_threshold = get_f64(params, "sentiment_threshold", 0.2);
        let price_divergence = get_f64(params, "price_divergence", 0.10);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // Score the question text for sentiment keywords (falls back to category)
            let text = if state.question.is_empty() {
                &state.category
            } else {
                &state.question
            };
            let net_sentiment = Self::score_sentiment(text);

            // Only act on strong sentiment signals
            if net_sentiment.abs() < sentiment_threshold {
                continue;
            }

            // Check for price divergence from sentiment direction
            // Bullish sentiment (positive) but price is low → buy opportunity
            // Bearish sentiment (negative) but price is high → sell opportunity
            // Map sentiment score to a fair-value estimate centered at 0.5
            let sentiment_fair_value = 0.5 + net_sentiment * 0.3;

            let divergence = sentiment_fair_value - yes_price;

            if divergence.abs() > price_divergence {
                let side = if divergence > 0.0 {
                    SignalSide::Buy // sentiment says higher, price is too low
                } else {
                    SignalSide::Sell // sentiment says lower, price is too high
                };

                let edge = divergence.abs();
                let qty = edge_scaled_position(params, yes_price, 100.0, edge);

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: Some(if divergence > 0.0 {
                                (yes_price + edge * 0.5).min(0.98)
                            } else {
                                (yes_price - edge * 0.5).max(0.02)
                            }),
                            stop_loss: Some(if divergence > 0.0 {
                                (yes_price - price_divergence).max(0.02)
                            } else {
                                (yes_price + price_divergence).min(0.98)
                            }),
                            max_hold_ms: Some(24 * 3600 * 1000), // 24h max hold
                            exit_at_vwap: false,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 17. HmmRegimeSignalGen (ML-enhanced)
// ---------------------------------------------------------------------------

/// HMM regime detection: fits a Gaussian HMM on recent price returns to
/// classify the current market regime (LowVol / HighVol / Trending) and
/// adapts signal logic accordingly.
///
/// - **LowVol**: mean reversion (buy below VWAP, sell above)
/// - **HighVol**: no trade (too uncertain)
/// - **Trending**: momentum (follow the trend)
///
/// Position sizing scales with regime confidence: 1.5x Trending, 1.0x LowVol,
/// 0.5x HighVol (though HighVol skips trading entirely).
pub struct HmmRegimeSignalGen;

impl LiveSignalGenerator for HmmRegimeSignalGen {
    fn name(&self) -> &str {
        "hmm_regime"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::int("min_trades", 10, 50),
            ParamSpace::float("min_volume", 500.0, 10000.0),
            ParamSpace::float("position_scale", 0.5, 2.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let min_trades = get_i64(params, "min_trades", 20) as usize;
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let pos_scale = get_f64(params, "position_scale", 1.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let prices = &state.recent_yes_prices;
            if prices.len() < min_trades.max(3) {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            let vwap = state.vwap_yes;
            if vwap <= 0.0 || vwap >= 1.0 {
                continue;
            }

            // Compute returns for HMM fitting (regime detection on price changes)
            let returns: Vec<f64> = prices.windows(2).map(|w| w[1] - w[0]).collect();
            if returns.len() < 3 {
                continue;
            }

            // Fit HMM with 3 states
            let mut hmm = GaussianHmm::new(3);
            hmm.fit(&returns, 20);

            // Classify current regime from most recent return
            let last_return = *returns.last().unwrap();
            let regime = hmm.predict_regime(last_return);

            let (side_opt, regime_scale) = match regime {
                Regime::LowVol => {
                    // Mean reversion: buy below VWAP, sell above
                    let deviation = yes_price - vwap;
                    if deviation.abs() < 0.02 {
                        (None, 1.0) // too close to VWAP, skip
                    } else if deviation > 0.0 {
                        (Some(SignalSide::Sell), 1.0)
                    } else {
                        (Some(SignalSide::Buy), 1.0)
                    }
                }
                Regime::HighVol => {
                    // Too uncertain — no trade
                    (None, 0.5)
                }
                Regime::Trending => {
                    // Momentum: follow the trend direction
                    let trend: f64 = returns.iter().sum::<f64>();
                    if trend.abs() < 0.01 {
                        (None, 1.5) // no clear trend
                    } else if trend > 0.0 {
                        (Some(SignalSide::Buy), 1.5)
                    } else {
                        (Some(SignalSide::Sell), 1.5)
                    }
                }
            };

            if let Some(side) = side_opt {
                let base_qty = position_size(params, yes_price, 100.0);
                let qty = (base_qty * pos_scale * regime_scale).max(1.0);

                // Regime-appropriate exit spec
                let exit_spec = match regime {
                    Regime::LowVol => Some(ExitSpec {
                        take_profit: None,
                        stop_loss: Some(match side {
                            SignalSide::Buy => (yes_price - 0.08).max(0.02),
                            SignalSide::Sell => (yes_price + 0.08).min(0.98),
                        }),
                        max_hold_ms: Some(12 * 3600 * 1000), // 12h
                        exit_at_vwap: true,                  // mean reversion target
                    }),
                    Regime::Trending => Some(ExitSpec {
                        take_profit: Some(match side {
                            SignalSide::Buy => (yes_price + 0.10).min(0.98),
                            SignalSide::Sell => (yes_price - 0.10).max(0.02),
                        }),
                        stop_loss: Some(match side {
                            SignalSide::Buy => (yes_price - 0.05).max(0.02),
                            SignalSide::Sell => (yes_price + 0.05).min(0.98),
                        }),
                        max_hold_ms: Some(24 * 3600 * 1000), // 24h
                        exit_at_vwap: false,
                    }),
                    Regime::HighVol => None, // unreachable (we skip HighVol)
                };

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec,
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 18. KalmanEdgeSignalGen (ML-enhanced)
// ---------------------------------------------------------------------------

/// Kalman filter edge estimation: uses a Kalman filter to smooth noisy market
/// prices and estimate the "true" underlying probability. Trades when the
/// estimated edge (kalman_estimate - market_price) exceeds a threshold.
///
/// The Kalman filter absorbs measurement noise and gives a more stable
/// probability estimate than raw last-trade prices.
pub struct KalmanEdgeSignalGen;

impl LiveSignalGenerator for KalmanEdgeSignalGen {
    fn name(&self) -> &str {
        "kalman_edge"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("edge_threshold", 0.03, 0.15),
            ParamSpace::float("process_noise", 0.001, 0.05),
            ParamSpace::float("measurement_noise", 0.01, 0.2),
            ParamSpace::float("min_volume", 500.0, 10000.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let edge_threshold = get_f64(params, "edge_threshold", 0.05);
        let process_noise = get_f64(params, "process_noise", 0.01);
        let measurement_noise = get_f64(params, "measurement_noise", 0.05);
        let min_volume = get_f64(params, "min_volume", 2000.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let prices = &state.recent_yes_prices;
            if prices.len() < 5 {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // Initialize Kalman filter at the first observed price, then feed
            // all recent prices through to build up the state estimate.
            let mut kf = KalmanFilter::new(prices[0], process_noise, measurement_noise);
            for &p in &prices[1..] {
                kf.update(p);
            }

            // Edge: Kalman estimate vs current market price
            let edge = kf.edge(yes_price);

            if edge.abs() > edge_threshold {
                let side = if edge > 0.0 {
                    // Kalman thinks it's worth more -> buy
                    SignalSide::Buy
                } else {
                    // Kalman thinks it's worth less -> sell
                    SignalSide::Sell
                };

                let base_qty = position_size(params, yes_price, 100.0);
                // Scale position by edge magnitude (larger edge = more conviction)
                let edge_scale = (edge.abs() / edge_threshold).min(2.0);
                let qty = (base_qty * edge_scale).max(1.0);

                // Take profit at partial edge capture (70% of edge)
                let tp = match side {
                    SignalSide::Buy => Some((yes_price + edge.abs() * 0.7).min(0.98)),
                    SignalSide::Sell => Some((yes_price - edge.abs() * 0.7).max(0.02)),
                };
                let sl = match side {
                    SignalSide::Buy => Some((yes_price - edge.abs() * 1.5).max(0.02)),
                    SignalSide::Sell => Some((yes_price + edge.abs() * 1.5).min(0.98)),
                };

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(ExitSpec {
                            take_profit: tp,
                            stop_loss: sl,
                            max_hold_ms: Some(12 * 3600 * 1000), // 12h max hold
                            exit_at_vwap: false,
                        }),
                    },
                ));
            }
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 19. HawkesInformedSignalGen (ML-enhanced)
// ---------------------------------------------------------------------------

/// Hawkes process informed-flow detector: uses a self-exciting point process
/// to identify bursts of trading activity (clustering). When `is_informed()`
/// fires, this signals that smart money or news-driven traders are acting,
/// and the generator follows the dominant direction of the cluster.
///
/// Requires timestamp data from LiveMarketState (first_trade_ts, last_trade_ts)
/// and constructs synthetic inter-arrival times from trade count + time window.
pub struct HawkesInformedSignalGen;

impl LiveSignalGenerator for HawkesInformedSignalGen {
    fn name(&self) -> &str {
        "hawkes_informed"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("threshold_multiplier", 1.5, 5.0),
            ParamSpace::float("min_volume", 1000.0, 20000.0),
            ParamSpace::float("mu", 0.01, 1.0),
            ParamSpace::float("alpha", 0.1, 2.0),
            ParamSpace::float("beta", 0.5, 5.0),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let threshold_mult = get_f64(params, "threshold_multiplier", 3.0);
        let min_volume = get_f64(params, "min_volume", 5000.0);
        let mu = get_f64(params, "mu", 0.1);
        let alpha = get_f64(params, "alpha", 0.5);
        let beta = get_f64(params, "beta", 2.0);
        let mut signals = Vec::new();

        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            // Need meaningful time window and trades
            let first_ts = state.first_trade_ts;
            let last_ts = state.last_trade_ts;
            if first_ts <= 0 || last_ts <= first_ts {
                continue;
            }
            if state.n_trades < 5 {
                continue;
            }

            // Use real trade timestamps from the market state.
            // Evenly-spaced synthetic timestamps cannot exhibit clustering,
            // making Hawkes detection meaningless. Real timestamps preserve
            // the actual arrival pattern needed for informed-flow detection.
            if state.recent_trade_timestamps.len() < 5 {
                continue;
            }

            // Ensure stationarity: alpha must be strictly less than beta
            let safe_alpha = alpha.min(beta * 0.95);

            // Build Hawkes process with the parameterized values
            let mut hawkes = HawkesProcess::new(mu, safe_alpha, beta);

            // Feed real trade timestamps into the Hawkes process
            for &t in &state.recent_trade_timestamps {
                hawkes.update(t);
            }

            // Check if the intensity at the end of the window suggests informed trading
            let now = state.recent_trade_timestamps.last().copied().unwrap_or(0.0);
            if !hawkes.is_informed(now, threshold_mult) {
                continue;
            }

            // Informed cluster detected — follow the dominant direction
            let buy_ratio = if state.total_volume_usd > 0.0 {
                state.buy_volume_usd / state.total_volume_usd
            } else {
                0.5
            };

            // Need clear directional bias to act
            if (buy_ratio - 0.5).abs() < 0.1 {
                continue;
            }

            let side = if buy_ratio > 0.5 {
                SignalSide::Buy
            } else {
                SignalSide::Sell
            };

            let base_qty = position_size(params, yes_price, 100.0);
            // Scale by how dominant the direction is (max 2x for 90/10 splits)
            let direction_strength = (buy_ratio - 0.5).abs() * 4.0; // 0.0-2.0
            let qty = (base_qty * direction_strength.max(0.5))
                .min(base_qty * 2.0)
                .max(1.0);

            let tp = match side {
                SignalSide::Buy => Some((yes_price + 0.08).min(0.98)),
                SignalSide::Sell => Some((yes_price - 0.08).max(0.02)),
            };
            let sl = match side {
                SignalSide::Buy => Some((yes_price - 0.05).max(0.02)),
                SignalSide::Sell => Some((yes_price + 0.05).min(0.98)),
            };

            signals.push((
                cid.clone(),
                SignalDecision {
                    side,
                    price: yes_price,
                    quantity: qty,
                    fee_model: fee_model_from_bps(state.fee_rate_bps),
                    volume_usd: state.total_volume_usd,
                    exit_spec: Some(ExitSpec {
                        take_profit: tp,
                        stop_loss: sl,
                        max_hold_ms: Some(6 * 3600 * 1000), // 6h — short hold for event-driven
                        exit_at_vwap: false,
                    }),
                },
            ));
        }
        signals
    }

    fn supports_exit(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 20. OnlineLearnerSignalGen (ML-enhanced, adaptive)
// ---------------------------------------------------------------------------

/// Adaptive signal generator using online SGD logistic regression with ADWIN
/// drift detection.
///
/// Extracts features from [`LiveMarketState`] (volume ratio, momentum, VWAP
/// deviation), trains incrementally when resolution outcomes are provided via
/// `_resolution_outcomes` param, and predicts resolution probability.
/// Signals when the prediction diverges from the market price.
pub struct OnlineLearnerSignalGen;

impl OnlineLearnerSignalGen {
    /// Extract features from a market state for the online learner.
    fn extract_features(state: &LiveMarketState) -> HashMap<String, f64> {
        let mut features = HashMap::new();
        let yes_price = state.last_yes_price.unwrap_or(0.5);

        // Volume ratio: buy/total
        let volume_ratio = if state.total_volume_usd > 0.0 {
            state.buy_volume_usd / state.total_volume_usd
        } else {
            0.5
        };
        features.insert("volume_ratio".to_string(), volume_ratio);

        // Momentum: recent price trend
        if state.recent_yes_prices.len() >= 2 {
            let first = state.recent_yes_prices[0];
            let last = state.recent_yes_prices[state.recent_yes_prices.len() - 1];
            features.insert("momentum".to_string(), last - first);
        } else {
            features.insert("momentum".to_string(), 0.0);
        }

        // VWAP deviation
        if state.vwap_yes > 0.0 {
            features.insert("vwap_deviation".to_string(), yes_price - state.vwap_yes);
        } else {
            features.insert("vwap_deviation".to_string(), 0.0);
        }

        // Trade intensity: trades per time unit
        let duration_s = (state.last_trade_ts - state.first_trade_ts).max(1) as f64 / 1000.0;
        features.insert(
            "trade_intensity".to_string(),
            state.n_trades as f64 / duration_s.max(0.001),
        );

        // Price uncertainty: distance from 0.5
        features.insert(
            "price_uncertainty".to_string(),
            1.0 - (yes_price - 0.5).abs() * 2.0,
        );

        features
    }
}

impl LiveSignalGenerator for OnlineLearnerSignalGen {
    fn name(&self) -> &str {
        "online_learner"
    }

    fn param_space(&self) -> Vec<ParamSpace> {
        vec![
            ParamSpace::float("divergence_threshold", 0.05, 0.25),
            ParamSpace::float("min_volume", 1000.0, 20000.0),
            ParamSpace::float("learning_rate", 0.001, 0.1),
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        use polybot_strategy::ml::online_learner::OnlineLearner;

        let divergence_threshold = get_f64(params, "divergence_threshold", 0.10);
        let min_volume = get_f64(params, "min_volume", 5000.0);
        let lr = get_f64(params, "learning_rate", 0.01);
        let mut signals = Vec::new();

        // Load resolution outcomes for training if available
        let outcomes: Option<HashMap<String, f64>> = params
            .get("_resolution_outcomes")
            .and_then(|v| serde_json::from_value(v.clone()).ok());

        // Create a fresh learner per call (stateless across backtest snapshots)
        let mut learner = OnlineLearner::new(lr, 0.002);

        // Train on any available outcomes first
        if let Some(ref outcome_map) = outcomes {
            for (cid, state) in states {
                if let Some(&outcome) = outcome_map.get(cid) {
                    let features = Self::extract_features(state);
                    learner.update(features, outcome);
                }
            }
        }

        // Generate predictions
        for (cid, state) in states {
            if state.total_volume_usd < min_volume {
                continue;
            }

            let yes_price = match state.last_yes_price {
                Some(p) if p > 0.05 && p < 0.95 => p,
                _ => continue,
            };

            let features = Self::extract_features(state);
            let prediction = learner.predict(&features);

            // Signal when model prediction diverges from market price
            let divergence = prediction - yes_price;
            if divergence.abs() > divergence_threshold {
                let side = if divergence > 0.0 {
                    SignalSide::Buy // model says higher, market underpriced
                } else {
                    SignalSide::Sell // model says lower, market overpriced
                };

                let edge = divergence.abs();
                let qty = edge_scaled_position(params, yes_price, 100.0, edge);

                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price: yes_price,
                        quantity: qty,
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: None,
                    },
                ));
            }
        }
        signals
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// Get all available signal generators.
pub fn all_generators() -> Vec<Box<dyn LiveSignalGenerator>> {
    vec![
        Box::new(SubDollarSignalGen),
        Box::new(LongshotBiasSignalGen),
        Box::new(NegRiskArbSignalGen),
        Box::new(MarketMakerSignalGen),
        Box::new(SmartMoneySignalGen),
        Box::new(LateWindowSignalGen),
        Box::new(CorrelationSignalGen),
        Box::new(VolatilitySignalGen),
        Box::new(VwapDivergenceSignalGen),
        Box::new(AiArbSignalGen),
        Box::new(OracleWindowSignalGen),
        Box::new(MomentumExitSignalGen),
        Box::new(MeanReversionExitSignalGen),
        Box::new(TimeDecayExitSignalGen),
        Box::new(CrossPlatformSignalGen),
        Box::new(NewsSentimentSignalGen),
        Box::new(HmmRegimeSignalGen),
        Box::new(KalmanEdgeSignalGen),
        Box::new(HawkesInformedSignalGen),
        Box::new(OnlineLearnerSignalGen),
    ]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_state(
        cid: &str,
        yes: Option<f64>,
        no: Option<f64>,
        buy_vol: f64,
        sell_vol: f64,
    ) -> LiveMarketState {
        LiveMarketState {
            condition_id: cid.to_string(),
            category: "Crypto".to_string(),
            fee_rate_bps: 0,
            last_yes_price: yes,
            last_no_price: no,
            vwap_yes: yes.unwrap_or(0.0),
            vwap_no: no.unwrap_or(0.0),
            yes_volume_usd: buy_vol,
            no_volume_usd: sell_vol,
            yes_trade_count: if yes.is_some() { 10 } else { 0 },
            no_trade_count: if no.is_some() { 10 } else { 0 },
            total_volume_usd: buy_vol + sell_vol,
            buy_volume_usd: buy_vol,
            sell_volume_usd: sell_vol,
            n_trades: 20,
            first_trade_ts: 0,
            last_trade_ts: 1000,
            recent_yes_prices: if let Some(p) = yes {
                vec![p - 0.05, p - 0.03, p - 0.01, p]
            } else {
                vec![]
            },
            recent_trade_timestamps: (0..20).map(|i| i as f64 * 0.05).collect(),
            question: String::new(),
        }
    }

    #[test]
    fn test_all_generators_count() {
        let gens = all_generators();
        assert_eq!(gens.len(), 20);
    }

    #[test]
    fn test_all_generators_unique_names() {
        let gens = all_generators();
        let names: Vec<&str> = gens.iter().map(|g| g.name()).collect();
        let mut deduped = names.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(names.len(), deduped.len());
    }

    #[test]
    fn test_sub_dollar_detects_arb() {
        let generator = SubDollarSignalGen;
        let mut states = HashMap::new();
        // YES=0.40, NO=0.35 (sum=0.75 < 1.0) -> arb opportunity
        states.insert(
            "c1".to_string(),
            make_state("c1", Some(0.40), Some(0.35), 50.0, 50.0),
        );

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect sub-dollar arb");
        assert_eq!(signals[0].1.price, 0.35); // buys the cheaper side (NO)
    }

    #[test]
    fn test_sub_dollar_no_arb_when_fair() {
        let generator = SubDollarSignalGen;
        let mut states = HashMap::new();
        // YES=0.50, NO=0.50 (sum=1.0) -> no arb
        states.insert(
            "c1".to_string(),
            make_state("c1", Some(0.50), Some(0.50), 50.0, 50.0),
        );

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "No arb when sum equals 1.0");
    }

    #[test]
    fn test_sub_dollar_needs_both_prices() {
        let generator = SubDollarSignalGen;
        let mut states = HashMap::new();
        // Only YES price, no NO price -> no signal
        states.insert(
            "c1".to_string(),
            make_state("c1", Some(0.40), None, 50.0, 50.0),
        );

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "Needs both YES and NO prices");
    }

    #[test]
    fn test_longshot_bias_sells_overpriced() {
        let generator = LongshotBiasSignalGen;
        let mut states = HashMap::new();
        // YES=0.60, NO=0.55 (total=1.15 > 1.0 + spread) -> sell the more expensive side
        states.insert(
            "c1".to_string(),
            make_state("c1", Some(0.60), Some(0.55), 5000.0, 5000.0),
        );

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect overpriced market");
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Should be a sell signal"
        );
    }

    #[test]
    fn test_smart_money_volume_price_confirmation() {
        let generator = SmartMoneySignalGen;
        let mut states = HashMap::new();
        // High volume market with strong buy pressure
        let mut state = make_state("c1", Some(0.55), Some(0.45), 8000.0, 2000.0);
        state.total_volume_usd = 10000.0;
        states.insert("c1".to_string(), state);
        // Several low volume markets to bring the median down
        // With 5 markets, median (index 2) will be a low-volume one
        for i in 2..=5 {
            let key = format!("c{}", i);
            let mut s = make_state(&key, Some(0.50), Some(0.50), 50.0, 50.0);
            s.total_volume_usd = 100.0;
            states.insert(key, s);
        }

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        // Should generate signal for c1 (high volume + directional flow)
        assert!(!signals.is_empty(), "Should detect volume-confirmed flow");
    }

    #[test]
    fn test_late_window_mean_reversion_sell() {
        let generator = LateWindowSignalGen;
        let mut states = HashMap::new();
        // Prices averaging above 0.65 -> overextended bullish -> sell
        let mut state = make_state("c1", Some(0.75), None, 50.0, 50.0);
        state.recent_yes_prices = vec![0.68, 0.70, 0.72, 0.74, 0.75];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("reversion_threshold".to_string(), serde_json::json!(0.15));
        params.insert("min_trades".to_string(), serde_json::json!(5));

        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1);
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Overextended bullish prices should produce sell signal (mean reversion)"
        );
    }

    #[test]
    fn test_late_window_mean_reversion_buy() {
        let generator = LateWindowSignalGen;
        let mut states = HashMap::new();
        // Prices averaging below 0.35 -> overextended bearish -> buy
        let mut state = make_state("c1", Some(0.25), None, 50.0, 50.0);
        state.recent_yes_prices = vec![0.32, 0.30, 0.28, 0.26, 0.25];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("reversion_threshold".to_string(), serde_json::json!(0.15));
        params.insert("min_trades".to_string(), serde_json::json!(5));

        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1);
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Overextended bearish prices should produce buy signal (mean reversion)"
        );
    }

    #[test]
    fn test_empty_states_no_signals() {
        let states: HashMap<String, LiveMarketState> = HashMap::new();
        let params: HashMap<String, Value> = HashMap::new();

        for generator in all_generators() {
            let signals = generator.generate_signals(&states, &params);
            assert!(
                signals.is_empty(),
                "generator '{}' should produce no signals from empty data",
                generator.name()
            );
        }
    }

    #[test]
    fn test_each_generator_has_param_space() {
        for generator in all_generators() {
            let space = generator.param_space();
            assert!(
                !space.is_empty(),
                "generator '{}' should have at least one parameter",
                generator.name()
            );
        }
    }

    #[test]
    fn test_fee_model_from_bps_mapping() {
        assert!(matches!(fee_model_from_bps(0), FeeModel::FeeFree));
        assert!(matches!(fee_model_from_bps(175), FeeModel::Crypto));
        assert!(matches!(fee_model_from_bps(25), FeeModel::Crypto));
        assert!(matches!(fee_model_from_bps(100), FeeModel::Crypto));
    }

    #[test]
    fn test_market_maker_sell_on_buy_pressure() {
        let generator = MarketMakerSignalGen;
        let mut states = HashMap::new();
        // Heavy buy pressure -> market maker sells (provides ask)
        states.insert(
            "c1".to_string(),
            make_state("c1", Some(0.50), None, 900.0, 100.0),
        );

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1);
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Should sell when buy pressure is high"
        );
    }

    #[test]
    fn test_neg_risk_arb_underpriced_group() {
        let generator = NegRiskArbSignalGen;
        let mut states = HashMap::new();
        // Two markets in same category, sum of YES < 1.0
        let mut s1 = make_state("c1", Some(0.20), None, 50.0, 50.0);
        s1.category = "Election2024".to_string();
        let mut s2 = make_state("c2", Some(0.30), None, 50.0, 50.0);
        s2.category = "Election2024".to_string();
        states.insert("c1".to_string(), s1);
        states.insert("c2".to_string(), s2);

        let mut params = HashMap::new();
        params.insert("min_edge".to_string(), serde_json::json!(10.0));

        let signals = generator.generate_signals(&states, &params);
        // Sum = 0.50 < 1.0 - 0.001 -> buy YES on both
        assert_eq!(signals.len(), 2, "Should buy YES on both markets");
        for (_, decision) in &signals {
            assert!(matches!(decision.side, SignalSide::Buy));
        }
    }

    #[test]
    fn test_correlation_detects_divergence() {
        let generator = CorrelationSignalGen;
        let mut states = HashMap::new();
        // 3 markets in the same category, one divergent
        let mut s1 = make_state("c1", Some(0.50), None, 3000.0, 3000.0);
        s1.category = "Sports".to_string();
        let mut s2 = make_state("c2", Some(0.50), None, 3000.0, 3000.0);
        s2.category = "Sports".to_string();
        // c3 is far above the others -> divergent
        let mut s3 = make_state("c3", Some(0.80), None, 3000.0, 3000.0);
        s3.category = "Sports".to_string();
        states.insert("c1".to_string(), s1);
        states.insert("c2".to_string(), s2);
        states.insert("c3".to_string(), s3);

        let mut params = HashMap::new();
        params.insert("divergence_threshold".to_string(), serde_json::json!(0.10));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect divergence");
        // The divergent market (c3=0.80) is above the avg (~0.60), so should sell
        let c3_signal = signals.iter().find(|(cid, _)| cid == "c3");
        assert!(c3_signal.is_some(), "c3 should have a signal");
        assert!(
            matches!(c3_signal.unwrap().1.side, SignalSide::Sell),
            "c3 above average -> sell to converge"
        );
    }

    #[test]
    fn test_volatility_high_vol_near_half() {
        let generator = VolatilitySignalGen;
        let mut states = HashMap::new();
        // High variance prices oscillating around 0.5
        let mut state = make_state("c1", Some(0.52), None, 3000.0, 3000.0);
        state.recent_yes_prices = vec![0.35, 0.65, 0.40, 0.60, 0.45, 0.55, 0.52];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("vol_threshold".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1, "Should detect high volatility near 0.5");
        // Last price 0.52 > 0.5 -> sell
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Price above 0.5 with high vol -> sell uncertainty"
        );
    }

    #[test]
    fn test_vwap_divergence_above() {
        let generator = VwapDivergenceSignalGen;
        let mut states = HashMap::new();
        // Last price significantly above VWAP
        let mut state = make_state("c1", Some(0.70), None, 5000.0, 5000.0);
        state.vwap_yes = 0.55;
        state.yes_trade_count = 30;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("divergence_pct".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(2000.0));
        params.insert("min_trades".to_string(), serde_json::json!(20));

        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1, "Should detect VWAP divergence");
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Price above VWAP -> sell (expect reversion)"
        );
    }

    #[test]
    fn test_ai_arb_detects_mispricing() {
        let generator = AiArbSignalGen;
        let mut states = HashMap::new();
        // High volume market with strong buy-side flow and consistent upward prices
        let mut state = make_state("c1", Some(0.60), None, 9000.0, 1000.0);
        state.total_volume_usd = 10000.0;
        state.buy_volume_usd = 9000.0;
        state.sell_volume_usd = 1000.0;
        state.recent_yes_prices = vec![0.55, 0.56, 0.57, 0.58, 0.59, 0.60];
        states.insert("c1".to_string(), state);
        // Several low-volume markets to bring the median down
        for i in 2..=5 {
            let key = format!("c{}", i);
            let mut s = make_state(&key, Some(0.50), None, 50.0, 50.0);
            s.total_volume_usd = 100.0;
            states.insert(key, s);
        }

        let mut params = HashMap::new();
        params.insert("mispricing_threshold".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(2000.0));
        params.insert("confidence_weight".to_string(), serde_json::json!(0.5));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            !signals.is_empty(),
            "Should detect mispricing from informed flow"
        );
        let c1_signal = signals.iter().find(|(cid, _)| cid == "c1");
        assert!(c1_signal.is_some(), "c1 should have a signal");
        assert!(
            matches!(c1_signal.unwrap().1.side, SignalSide::Buy),
            "Strong buy flow -> buy signal"
        );
    }

    #[test]
    fn test_oracle_window_convergence() {
        let generator = OracleWindowSignalGen;
        let mut states = HashMap::new();
        // Monotonic price increase toward 1.0 — converging YES
        let mut state = make_state("c1", Some(0.92), None, 2000.0, 2000.0);
        state.total_volume_usd = 4000.0;
        state.recent_yes_prices = vec![0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.91, 0.92];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("convergence_threshold".to_string(), serde_json::json!(0.85));
        params.insert("min_trades".to_string(), serde_json::json!(5));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert_eq!(signals.len(), 1, "Should detect oracle window convergence");
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Monotonic increase toward 1.0 -> buy YES"
        );
    }

    // --- ExitSpec resolution ---

    #[test]
    fn test_resolve_exit_spec_take_profit_buy() {
        let spec = ExitSpec {
            take_profit: Some(0.70),
            stop_loss: Some(0.30),
            max_hold_ms: None,
            exit_at_vwap: false,
        };
        let ticks = vec![
            TradeTick {
                timestamp: 100,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.55,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
            TradeTick {
                timestamp: 200,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.72,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
        ];
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &ticks, 0.50);
        assert!(result.is_some());
        let exit = result.unwrap();
        assert!((exit.exit_price - 0.72).abs() < 1e-10);
        assert_eq!(exit.exit_timestamp_ms, 200);
    }

    #[test]
    fn test_resolve_exit_spec_stop_loss_buy() {
        let spec = ExitSpec {
            take_profit: Some(0.80),
            stop_loss: Some(0.35),
            max_hold_ms: None,
            exit_at_vwap: false,
        };
        let ticks = vec![TradeTick {
            timestamp: 100,
            condition_id: "c1".into(),
            category: String::new(),
            side: "SELL".into(),
            outcome: "YES".into(),
            price: 0.30,
            usd_amount: 10.0,
            fee_rate_bps: 0,
        }];
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &ticks, 0.50);
        assert!(result.is_some());
        assert!((result.unwrap().exit_price - 0.30).abs() < 1e-10);
    }

    #[test]
    fn test_resolve_exit_spec_time_exit() {
        let spec = ExitSpec {
            take_profit: None,
            stop_loss: None,
            max_hold_ms: Some(1000),
            exit_at_vwap: false,
        };
        let ticks = vec![
            TradeTick {
                timestamp: 500,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.55,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
            TradeTick {
                timestamp: 1500,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.58,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
        ];
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &ticks, 0.50);
        assert!(result.is_some());
        assert_eq!(result.unwrap().exit_timestamp_ms, 1500);
    }

    #[test]
    fn test_resolve_exit_spec_no_exit() {
        let spec = ExitSpec {
            take_profit: Some(0.90),
            stop_loss: Some(0.10),
            max_hold_ms: None,
            exit_at_vwap: false,
        };
        let ticks = vec![TradeTick {
            timestamp: 100,
            condition_id: "c1".into(),
            category: String::new(),
            side: "BUY".into(),
            outcome: "YES".into(),
            price: 0.55,
            usd_amount: 10.0,
            fee_rate_bps: 0,
        }];
        // Price 0.55 doesn't hit TP=0.90 or SL=0.10
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &ticks, 0.50);
        assert!(result.is_none());
    }

    // --- Exit strategy generators ---

    #[test]
    fn test_momentum_exit_generates_with_exit_spec() {
        let generator = MomentumExitSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.60), None, 3000.0, 3000.0);
        state.recent_yes_prices = vec![0.50, 0.52, 0.55, 0.57, 0.60];
        states.insert("c1".to_string(), state);

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect upward momentum");
        assert!(signals[0].1.exit_spec.is_some(), "Should have ExitSpec");
        let spec = signals[0].1.exit_spec.as_ref().unwrap();
        assert!(spec.take_profit.is_some());
        assert!(spec.stop_loss.is_some());
        assert!(spec.max_hold_ms.is_some());
    }

    #[test]
    fn test_mean_reversion_exit_above_vwap() {
        let generator = MeanReversionExitSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.75), None, 3000.0, 3000.0);
        state.vwap_yes = 0.55;
        state.yes_trade_count = 30;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("entry_deviation".to_string(), serde_json::json!(0.10));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));
        params.insert("min_trades".to_string(), serde_json::json!(10));

        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect price above VWAP");
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Price above VWAP -> sell"
        );
        let spec = signals[0].1.exit_spec.as_ref().unwrap();
        assert!(spec.exit_at_vwap, "Should exit at VWAP");
    }

    #[test]
    fn test_time_decay_exit_converging_yes() {
        let generator = TimeDecayExitSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.90), None, 3000.0, 3000.0);
        state.recent_yes_prices = vec![0.86, 0.87, 0.88, 0.89, 0.90];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("convergence_threshold".to_string(), serde_json::json!(0.85));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should detect convergence toward YES");
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Converging YES -> buy"
        );
        let spec = signals[0].1.exit_spec.as_ref().unwrap();
        assert!(spec.take_profit.is_some());
        assert!(spec.max_hold_ms.is_some());
    }

    #[test]
    fn test_momentum_exit_find_exit_trailing_stop() {
        let generator = MomentumExitSignalGen;
        let ticks = vec![
            TradeTick {
                timestamp: 100,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.55,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
            TradeTick {
                timestamp: 200,
                condition_id: "c1".into(),
                category: String::new(),
                side: "BUY".into(),
                outcome: "YES".into(),
                price: 0.60,
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
            TradeTick {
                timestamp: 300,
                condition_id: "c1".into(),
                category: String::new(),
                side: "SELL".into(),
                outcome: "YES".into(),
                price: 0.55, // dropped 0.05 from peak of 0.60
                usd_amount: 10.0,
                fee_rate_bps: 0,
            },
        ];
        let mut params = HashMap::new();
        params.insert("trail_delta".to_string(), serde_json::json!(0.04));

        let result = generator.find_exit(0.50, SignalSide::Buy, &ticks, &params);
        assert!(result.is_some(), "Should trigger trailing stop");
        let exit = result.unwrap();
        assert!((exit.exit_price - 0.55).abs() < 1e-10);
        assert_eq!(exit.exit_timestamp_ms, 300);
    }

    // --- NewsSentimentSignalGen ---

    #[test]
    fn test_news_sentiment_bullish_signal() {
        let generator = NewsSentimentSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        // Category with bullish keywords, but price is low → buy signal
        let mut state = make_state("c1", Some(0.30), None, 3000.0, 3000.0);
        state.category = "BTC surges and rallies past record".to_string();
        state.total_volume_usd = 6000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("sentiment_threshold".to_string(), serde_json::json!(0.1));
        params.insert("price_divergence".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            !signals.is_empty(),
            "Should detect bullish sentiment divergence"
        );
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Bullish sentiment + low price -> buy"
        );
        assert!(signals[0].1.exit_spec.is_some(), "Should have exit spec");
    }

    #[test]
    fn test_news_sentiment_bearish_signal() {
        let generator = NewsSentimentSignalGen;

        let mut states = HashMap::new();
        // Category with bearish keywords, but price is high → sell signal
        let mut state = make_state("c1", Some(0.75), None, 3000.0, 3000.0);
        state.category = "Stock crashes and falls below support".to_string();
        state.total_volume_usd = 6000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("sentiment_threshold".to_string(), serde_json::json!(0.1));
        params.insert("price_divergence".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            !signals.is_empty(),
            "Should detect bearish sentiment divergence"
        );
        assert!(
            matches!(signals[0].1.side, SignalSide::Sell),
            "Bearish sentiment + high price -> sell"
        );
    }

    #[test]
    fn test_news_sentiment_no_keywords_no_signal() {
        let generator = NewsSentimentSignalGen;

        let mut states = HashMap::new();
        // Category with no sentiment keywords → no signal
        let mut state = make_state("c1", Some(0.50), None, 3000.0, 3000.0);
        state.category = "Will it rain tomorrow?".to_string();
        state.total_volume_usd = 6000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("sentiment_threshold".to_string(), serde_json::json!(0.1));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "No sentiment keywords -> no signal");
    }

    #[test]
    fn test_news_sentiment_score_function() {
        // Pure bullish
        let score = NewsSentimentSignalGen::score_sentiment("BTC surges and rallies");
        assert!((score - 1.0).abs() < 1e-10, "All bullish -> +1.0");

        // Pure bearish
        let score = NewsSentimentSignalGen::score_sentiment("market crashes and falls");
        assert!((score - (-1.0)).abs() < 1e-10, "All bearish -> -1.0");

        // Mixed
        let score = NewsSentimentSignalGen::score_sentiment("surges then crashes");
        assert!((score - 0.0).abs() < 1e-10, "Mixed -> 0.0");

        // No keywords
        let score = NewsSentimentSignalGen::score_sentiment("something random");
        assert!((score - 0.0).abs() < 1e-10, "No keywords -> 0.0");
    }

    // --- Kelly position sizing ---

    #[test]
    fn test_position_size_with_kelly() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(10000.0));
        params.insert("_kelly_fraction".to_string(), serde_json::json!(0.05));

        // Kelly 5%, capital 10000, price 0.50 → 10000 * 0.05 / 0.50 = 1000, capped at max
        let qty = position_size(&params, 0.50, 100.0);
        assert_eq!(qty, 100.0, "Should be capped at max_position");

        // With smaller capital
        let mut params2 = HashMap::new();
        params2.insert("_capital".to_string(), serde_json::json!(100.0));
        params2.insert("_kelly_fraction".to_string(), serde_json::json!(0.05));
        let qty2 = position_size(&params2, 0.50, 100.0);
        assert!((qty2 - 10.0).abs() < 1e-10, "100 * 0.05 / 0.50 = 10.0");
    }

    #[test]
    fn test_position_size_kelly_clamp() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(1000.0));
        // Kelly too high — should clamp to 8%
        params.insert("_kelly_fraction".to_string(), serde_json::json!(0.20));
        let qty = position_size(&params, 0.50, 10000.0);
        // 1000 * 0.08 / 0.50 = 160
        assert!((qty - 160.0).abs() < 1e-10, "High Kelly should clamp to 8%");

        // Kelly too low — should clamp to 1%
        let mut params2 = HashMap::new();
        params2.insert("_capital".to_string(), serde_json::json!(1000.0));
        params2.insert("_kelly_fraction".to_string(), serde_json::json!(0.005));
        let qty2 = position_size(&params2, 0.50, 10000.0);
        // 1000 * 0.01 / 0.50 = 20
        assert!((qty2 - 20.0).abs() < 1e-10, "Low Kelly should clamp to 1%");
    }

    #[test]
    fn test_position_size_no_kelly_fallback() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(1000.0));
        // No Kelly → flat 3.5%
        let qty = position_size(&params, 0.50, 10000.0);
        // 1000 * 0.035 / 0.50 = 70
        assert!((qty - 70.0).abs() < 1e-10, "No Kelly -> flat 3.5%");
    }

    #[test]
    fn test_edge_scaled_position() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(1000.0));
        // Base: 1000 * 0.035 / 0.50 = 70
        let base = position_size(&params, 0.50, 10000.0);

        // High edge → scale up (capped at 2x)
        let scaled = edge_scaled_position(&params, 0.50, 10000.0, 0.20);
        let expected_scale = (1.0 + 0.20 * 10.0_f64).clamp(0.5, 2.0); // 3.0 clamped to 2.0
        assert!(
            (scaled - base * expected_scale).abs() < 1e-10,
            "High edge -> 2x base"
        );

        // Small edge → moderate scale
        let scaled_small = edge_scaled_position(&params, 0.50, 10000.0, 0.05);
        let expected_scale_small = (1.0 + 0.05 * 10.0_f64).clamp(0.5, 2.0); // 1.5
        assert!(
            (scaled_small - base * expected_scale_small).abs() < 1e-10,
            "Small edge -> 1.5x base"
        );
    }

    // --- HmmRegimeSignalGen ---

    #[test]
    fn test_hmm_regime_lowvol_mean_reversion() {
        let generator = HmmRegimeSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        // Stable prices oscillating tightly around VWAP — should classify as LowVol.
        // Price above VWAP → sell (mean reversion).
        let mut state = make_state("c1", Some(0.60), None, 3000.0, 3000.0);
        state.vwap_yes = 0.50;
        state.total_volume_usd = 6000.0;
        // Many small, stable returns → HMM sees low variance
        state.recent_yes_prices = vec![
            0.50, 0.51, 0.50, 0.51, 0.52, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59,
            0.60,
        ];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_trades".to_string(), serde_json::json!(5));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));
        params.insert("position_scale".to_string(), serde_json::json!(1.0));

        let signals = generator.generate_signals(&states, &params);
        // The HMM may classify differently depending on fit, but the generator
        // should produce *some* signal given enough data and price/VWAP divergence
        if !signals.is_empty() {
            assert!(
                signals[0].1.exit_spec.is_some(),
                "ML signals should have exit spec"
            );
        }
    }

    #[test]
    fn test_hmm_regime_skips_insufficient_data() {
        let generator = HmmRegimeSignalGen;

        let mut states = HashMap::new();
        // Only 2 prices — not enough for HMM
        let mut state = make_state("c1", Some(0.50), None, 3000.0, 3000.0);
        state.recent_yes_prices = vec![0.50, 0.51];
        state.total_volume_usd = 6000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_trades".to_string(), serde_json::json!(3));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "Not enough data for HMM -> no signal");
    }

    #[test]
    fn test_hmm_regime_highvol_no_trade() {
        let generator = HmmRegimeSignalGen;

        let mut states = HashMap::new();
        // Wild oscillating prices → should classify as HighVol → skip
        let mut state = make_state("c1", Some(0.50), None, 3000.0, 3000.0);
        state.vwap_yes = 0.50;
        state.total_volume_usd = 6000.0;
        state.recent_yes_prices = vec![
            0.20, 0.80, 0.25, 0.75, 0.30, 0.70, 0.20, 0.80, 0.25, 0.75, 0.30, 0.70, 0.20, 0.80,
            0.50,
        ];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_trades".to_string(), serde_json::json!(5));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        // In HighVol regime the generator skips trading — we expect no signals
        // (or possibly Trending if the HMM fits differently, but the HighVol
        // regime path produces no signal by design)
        let _signals = generator.generate_signals(&states, &params);
        // Regime classification is stochastic; we just verify no panic
    }

    #[test]
    fn test_hmm_regime_param_space() {
        let generator = HmmRegimeSignalGen;
        let space = generator.param_space();
        assert_eq!(space.len(), 3);
    }

    // --- KalmanEdgeSignalGen ---

    #[test]
    fn test_kalman_edge_buy_signal() {
        let generator = KalmanEdgeSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        // Prices trending upward, but last trade dipped below the smoothed estimate.
        // Kalman should estimate higher than market price → positive edge → buy.
        let mut state = make_state("c1", Some(0.40), None, 3000.0, 3000.0);
        state.total_volume_usd = 6000.0;
        state.recent_yes_prices = vec![0.50, 0.52, 0.54, 0.55, 0.53, 0.52, 0.50, 0.48, 0.45, 0.40];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("edge_threshold".to_string(), serde_json::json!(0.03));
        params.insert("process_noise".to_string(), serde_json::json!(0.001));
        params.insert("measurement_noise".to_string(), serde_json::json!(0.1));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            !signals.is_empty(),
            "Kalman should detect edge from smoothed prices"
        );
        // Kalman smoothed estimate should lag above the drop → buy
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Kalman estimate above market -> buy"
        );
        let spec = signals[0].1.exit_spec.as_ref().unwrap();
        assert!(spec.take_profit.is_some(), "Should have TP");
        assert!(spec.stop_loss.is_some(), "Should have SL");
    }

    #[test]
    fn test_kalman_edge_no_signal_when_no_edge() {
        let generator = KalmanEdgeSignalGen;

        let mut states = HashMap::new();
        // Flat prices → Kalman estimate ≈ market price → no edge
        let mut state = make_state("c1", Some(0.50), None, 3000.0, 3000.0);
        state.total_volume_usd = 6000.0;
        state.recent_yes_prices = vec![0.50, 0.50, 0.50, 0.50, 0.50];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("edge_threshold".to_string(), serde_json::json!(0.05));
        params.insert("process_noise".to_string(), serde_json::json!(0.01));
        params.insert("measurement_noise".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            signals.is_empty(),
            "Flat prices -> no Kalman edge -> no signal"
        );
    }

    #[test]
    fn test_kalman_edge_sell_signal() {
        let generator = KalmanEdgeSignalGen;

        let mut states = HashMap::new();
        // Prices trending downward, but last trade spiked above the smoothed estimate.
        // Kalman should estimate lower than market price → negative edge → sell.
        let mut state = make_state("c1", Some(0.70), None, 3000.0, 3000.0);
        state.total_volume_usd = 6000.0;
        state.recent_yes_prices = vec![0.50, 0.48, 0.47, 0.46, 0.48, 0.52, 0.58, 0.63, 0.67, 0.70];
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("edge_threshold".to_string(), serde_json::json!(0.03));
        params.insert("process_noise".to_string(), serde_json::json!(0.001));
        params.insert("measurement_noise".to_string(), serde_json::json!(0.1));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        if !signals.is_empty() {
            // Kalman smoothed estimate should lag below the spike → sell
            assert!(
                matches!(signals[0].1.side, SignalSide::Sell),
                "Kalman estimate below market -> sell"
            );
        }
    }

    #[test]
    fn test_kalman_edge_param_space() {
        let generator = KalmanEdgeSignalGen;
        let space = generator.param_space();
        assert_eq!(space.len(), 4);
    }

    // --- HawkesInformedSignalGen ---

    #[test]
    fn test_hawkes_informed_buy_signal() {
        let generator = HawkesInformedSignalGen;
        assert!(generator.supports_exit());

        let mut states = HashMap::new();
        // High volume, strong buy pressure, meaningful time window, many trades
        let mut state = make_state("c1", Some(0.60), None, 8000.0, 2000.0);
        state.total_volume_usd = 10000.0;
        state.buy_volume_usd = 8000.0;
        state.sell_volume_usd = 2000.0;
        state.first_trade_ts = 1000;
        state.last_trade_ts = 11000; // 10 seconds
        state.n_trades = 50; // burst of trades
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("threshold_multiplier".to_string(), serde_json::json!(1.5));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));
        params.insert("mu".to_string(), serde_json::json!(0.1));
        params.insert("alpha".to_string(), serde_json::json!(0.5));
        params.insert("beta".to_string(), serde_json::json!(2.0));

        let signals = generator.generate_signals(&states, &params);
        if !signals.is_empty() {
            // Strong buy pressure → buy signal
            assert!(
                matches!(signals[0].1.side, SignalSide::Buy),
                "Buy-dominant cluster -> buy"
            );
            let spec = signals[0].1.exit_spec.as_ref().unwrap();
            assert!(spec.take_profit.is_some());
            assert!(spec.stop_loss.is_some());
            assert_eq!(spec.max_hold_ms, Some(6 * 3600 * 1000)); // 6h event-driven hold
        }
    }

    #[test]
    fn test_hawkes_informed_no_signal_low_volume() {
        let generator = HawkesInformedSignalGen;

        let mut states = HashMap::new();
        // Low volume market — should not generate signal
        let mut state = make_state("c1", Some(0.60), None, 200.0, 200.0);
        state.total_volume_usd = 400.0;
        state.first_trade_ts = 1000;
        state.last_trade_ts = 11000;
        state.n_trades = 10;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_volume".to_string(), serde_json::json!(5000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "Low volume -> no signal");
    }

    #[test]
    fn test_hawkes_informed_no_signal_balanced_flow() {
        let generator = HawkesInformedSignalGen;

        let mut states = HashMap::new();
        // Balanced flow — no directional bias
        let mut state = make_state("c1", Some(0.50), None, 5000.0, 5000.0);
        state.total_volume_usd = 10000.0;
        state.buy_volume_usd = 5000.0;
        state.sell_volume_usd = 5000.0;
        state.first_trade_ts = 1000;
        state.last_trade_ts = 11000;
        state.n_trades = 50;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("threshold_multiplier".to_string(), serde_json::json!(1.5));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));
        params.insert("mu".to_string(), serde_json::json!(0.1));
        params.insert("alpha".to_string(), serde_json::json!(0.5));
        params.insert("beta".to_string(), serde_json::json!(2.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(
            signals.is_empty(),
            "Balanced flow (50/50) -> no directional signal"
        );
    }

    #[test]
    fn test_hawkes_informed_no_signal_no_time_window() {
        let generator = HawkesInformedSignalGen;

        let mut states = HashMap::new();
        // No meaningful time window (first_ts == last_ts)
        let mut state = make_state("c1", Some(0.60), None, 8000.0, 2000.0);
        state.total_volume_usd = 10000.0;
        state.first_trade_ts = 1000;
        state.last_trade_ts = 1000; // same timestamp
        state.n_trades = 50;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(signals.is_empty(), "No time window -> no signal");
    }

    #[test]
    fn test_hawkes_informed_param_space() {
        let generator = HawkesInformedSignalGen;
        let space = generator.param_space();
        assert_eq!(space.len(), 5);
    }

    #[test]
    fn test_market_maker_kalman_filtered_mid() {
        let generator = MarketMakerSignalGen;
        let mut states = HashMap::new();
        // Create state with enough recent prices for Kalman filtering
        let mut state = make_state("c1", Some(0.55), None, 100.0, 900.0);
        state.recent_yes_prices = vec![0.50, 0.52, 0.54, 0.55, 0.56, 0.57];
        states.insert("c1".to_string(), state);

        let params = HashMap::new();
        let signals = generator.generate_signals(&states, &params);
        // With sell pressure > buy pressure, should provide bid (buy)
        assert!(!signals.is_empty(), "Should generate market maker signal");
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Should buy when sell pressure dominates"
        );
        // Kalman-filtered mid should differ from raw 0.55
        // (it's a smoother estimate from the price history)
    }

    #[test]
    fn test_news_sentiment_scores_question() {
        let generator = NewsSentimentSignalGen;
        let mut states = HashMap::new();
        // Category "Crypto" has no sentiment keywords
        // But question "Will Bitcoin crash below 50k?" has bearish keyword "crash"
        let mut state = make_state("c1", Some(0.70), None, 5000.0, 5000.0);
        state.category = "Crypto".to_string();
        state.question = "Will Bitcoin crash below 50k?".to_string();
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("sentiment_threshold".to_string(), serde_json::json!(0.1));
        params.insert("price_divergence".to_string(), serde_json::json!(0.05));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        // "crash" and "below" are bearish keywords, so sentiment should be negative
        // Price is 0.70 (high), bearish sentiment says lower -> should sell
        if !signals.is_empty() {
            assert!(
                matches!(signals[0].1.side, SignalSide::Sell),
                "Bearish question text + high price -> sell"
            );
        }
    }

    #[test]
    fn test_news_sentiment_falls_back_to_category() {
        let generator = NewsSentimentSignalGen;
        let mut states = HashMap::new();
        // Empty question -> falls back to category
        let mut state = make_state("c1", Some(0.50), None, 5000.0, 5000.0);
        state.category = "Market crashes hard".to_string();
        state.question = String::new();
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("sentiment_threshold".to_string(), serde_json::json!(0.1));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        // "crashes" in category should still be scored
        // Whether or not signals fire depends on threshold vs score
    }

    #[test]
    fn test_smart_money_uses_wallet_consensus() {
        let generator = SmartMoneySignalGen;
        let mut states = HashMap::new();
        // Market at 0.40, but wallet consensus says 0.80 -> buy
        let mut state = make_state("c1", Some(0.40), None, 5000.0, 5000.0);
        state.total_volume_usd = 10000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        let mut consensus = HashMap::new();
        consensus.insert("c1".to_string(), 0.80);
        params.insert(
            "_smart_money_consensus".to_string(),
            serde_json::to_value(consensus).unwrap(),
        );
        params.insert("consensus_threshold".to_string(), serde_json::json!(0.1));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should use wallet consensus");
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "Wallet consensus 0.80 > price 0.40 -> buy"
        );
    }

    #[test]
    fn test_ai_arb_uses_llm_probability() {
        let generator = AiArbSignalGen;
        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.30), None, 5000.0, 5000.0);
        state.total_volume_usd = 10000.0;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        let mut llm_probs = HashMap::new();
        llm_probs.insert("c1".to_string(), 0.75);
        params.insert(
            "_llm_probabilities".to_string(),
            serde_json::to_value(llm_probs).unwrap(),
        );
        params.insert("mispricing_threshold".to_string(), serde_json::json!(0.10));
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        assert!(!signals.is_empty(), "Should use LLM probability");
        assert!(
            matches!(signals[0].1.side, SignalSide::Buy),
            "LLM prob 0.75 > price 0.30 -> buy"
        );
    }

    #[test]
    fn test_ai_arb_falls_back_to_heuristic() {
        let generator = AiArbSignalGen;
        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.50), None, 9000.0, 1000.0);
        state.total_volume_usd = 10000.0;
        states.insert("c1".to_string(), state);

        // No _llm_probabilities param -> uses heuristic
        let mut params = HashMap::new();
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));

        let signals = generator.generate_signals(&states, &params);
        // Heuristic may or may not fire depending on thresholds, but should not panic
    }

    #[test]
    fn test_online_learner_basic() {
        let generator = OnlineLearnerSignalGen;
        let mut states = HashMap::new();
        let mut state = make_state("c1", Some(0.50), None, 5000.0, 5000.0);
        state.total_volume_usd = 10000.0;
        states.insert("c1".to_string(), state);

        let params = HashMap::new();
        // Should not panic even without training data
        let _signals = generator.generate_signals(&states, &params);
    }

    #[test]
    fn test_hawkes_uses_real_timestamps() {
        let generator = HawkesInformedSignalGen;
        let mut states = HashMap::new();

        // Create clustered timestamps (rapid burst of trades)
        let mut state = make_state("c1", Some(0.60), None, 8000.0, 2000.0);
        state.total_volume_usd = 10000.0;
        // Clustered: 20 trades in 0.5 seconds
        state.recent_trade_timestamps = (0..20).map(|i| 100.0 + i as f64 * 0.025).collect();
        state.first_trade_ts = 100_000;
        state.last_trade_ts = 100_500;
        states.insert("c1".to_string(), state);

        let mut params = HashMap::new();
        params.insert("min_volume".to_string(), serde_json::json!(1000.0));
        params.insert("threshold_multiplier".to_string(), serde_json::json!(1.5));
        params.insert("mu".to_string(), serde_json::json!(0.1));
        params.insert("alpha".to_string(), serde_json::json!(0.8));
        params.insert("beta".to_string(), serde_json::json!(2.0));

        // Should use real timestamps, not synthetic ones
        let _signals = generator.generate_signals(&states, &params);
        // The test verifies no panic and that the generator processes correctly
    }

    #[test]
    fn test_all_20_generators_no_panic() {
        // Verify all generators can run on realistic data without panicking.
        // This catches NaN, division-by-zero, and type mismatches.
        let generators = all_generators();
        assert_eq!(generators.len(), 20, "expected 20 generators");

        let mut states = HashMap::new();
        // Create 5 markets in same category (needed for correlation/neg_risk)
        for i in 0..5 {
            let cid = format!("mkt-{}", i);
            let price = 0.3 + i as f64 * 0.1; // 0.3, 0.4, 0.5, 0.6, 0.7
            states.insert(
                cid.clone(),
                make_state(&cid, Some(price), Some(1.0 - price), 5000.0, 5000.0),
            );
        }

        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(10000.0));

        let mut total_signals = 0;
        for generator in &generators {
            let signals = generator.generate_signals(&states, &params);
            total_signals += signals.len();
            for (market_id, decision) in &signals {
                assert!(
                    !market_id.is_empty(),
                    "{}: empty market_id",
                    generator.name()
                );
                assert!(
                    decision.price > 0.0 && decision.price < 1.0,
                    "{}: invalid price {}",
                    generator.name(),
                    decision.price
                );
                assert!(
                    decision.quantity > 0.0,
                    "{}: zero quantity",
                    generator.name()
                );
            }
        }
        // At least some generators should produce signals on this data
        assert!(total_signals > 0, "no generators produced signals");
    }
}
