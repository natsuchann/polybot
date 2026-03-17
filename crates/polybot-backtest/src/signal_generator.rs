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
            let entry_dist = (entry_price - vwap).abs();
            if entry_dist > 1e-12 {
                let dist = (price - vwap).abs();
                if dist < entry_dist * 0.3 {
                    return Some(make_exit(tick));
                }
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
    let v = params.get(key).and_then(|v| v.as_f64()).unwrap_or(default);
    if v.is_finite() { v } else { default }
}

/// Crypto fee per contract (quantity=1): fee = price * 0.25 * (p * (1 - p))^2
/// Returns 0.0 for prices outside the valid (0, 1) range.
fn crypto_fee_per_contract(price: f64) -> f64 {
    if price <= 0.0 || price >= 1.0 {
        return 0.0;
    }
    let p_comp = price * (1.0 - price);
    price * 0.25 * p_comp * p_comp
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
    if !qty.is_finite() {
        return 15.0; // fallback on NaN/Inf
    }
    qty.min(max_position).max(1.0)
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

            let (fee_yes, fee_no) = if state.fee_rate_bps == 0 {
                (0.0, 0.0)
            } else {
                (
                    crypto_fee_per_contract(yes_price),
                    crypto_fee_per_contract(no_price),
                )
            };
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

    fn supports_exit(&self) -> bool {
        true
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
        if !min_spread.is_finite() || min_spread <= 0.0 {
            return Vec::new();
        }

        let mut signals = Vec::new();

        for (cid, state) in states {
            if !state.total_volume_usd.is_finite() || state.total_volume_usd < min_volume {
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
                let excess = total - 1.0;
                let exit = ExitSpec {
                    // TP when the overpricing reverts ~60%
                    take_profit: Some(price - excess * 0.6),
                    // SL at 2x the expected edge (price moves further against us)
                    stop_loss: Some(price + excess),
                    max_hold_ms: Some(24 * 3600 * 1000), // 24h max hold
                    exit_at_vwap: false,
                };
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side,
                        price,
                        quantity: position_size(params, price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(exit),
                    },
                ));
            }
            // If one side is very extreme AND volume is concentrated, fade it
            else if yes_price > max_price && state.buy_volume_usd > state.sell_volume_usd * 2.0 {
                // Overextended buying -> sell YES
                let exit = ExitSpec {
                    take_profit: Some(yes_price - 0.05),
                    stop_loss: Some((yes_price + 0.08).min(0.99)),
                    max_hold_ms: Some(12 * 3600 * 1000), // 12h for momentum fade
                    exit_at_vwap: true,
                };
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Sell,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(exit),
                    },
                ));
            } else if yes_price < (1.0 - max_price)
                && state.sell_volume_usd > state.buy_volume_usd * 2.0
            {
                // Overextended selling -> buy YES
                let exit = ExitSpec {
                    take_profit: Some(yes_price + 0.05),
                    stop_loss: Some((yes_price - 0.08).max(0.01)),
                    max_hold_ms: Some(12 * 3600 * 1000),
                    exit_at_vwap: true,
                };
                signals.push((
                    cid.clone(),
                    SignalDecision {
                        side: SignalSide::Buy,
                        price: yes_price,
                        quantity: position_size(params, yes_price, 100.0),
                        fee_model: fee_model_from_bps(state.fee_rate_bps),
                        volume_usd: state.total_volume_usd,
                        exit_spec: Some(exit),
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
        if !min_edge.is_finite() || min_edge <= 0.0 {
            return Vec::new();
        }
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

            if items.is_empty() || !sum_yes.is_finite() {
                continue;
            }

            // Estimate total round-trip fees for the group.
            // For sum_below: buying YES on each outcome; estimate fees at avg price.
            // For sum_above: buying NO on cheapest; estimate fee at cheapest NO price.
            let avg_price = sum_yes / items.len().max(1) as f64;
            let fee_per_leg = crypto_fee_per_contract(avg_price);
            let total_fees_below = fee_per_leg * items.len() as f64;

            if sum_yes < 1.0 - min_edge && sum_yes > 0.0 {
                let net_edge = (1.0 - sum_yes) - total_fees_below;
                if net_edge <= 0.0 {
                    continue; // fees eat the edge
                }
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
                // For sum_above, we sell the most overpriced; fee on one leg
                let most_overpriced_price = items
                    .iter()
                    .map(|(_, yp, _)| *yp)
                    .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap_or(0.5);
                let sell_fee = crypto_fee_per_contract(most_overpriced_price);
                let net_edge_above = (sum_yes - 1.0) - sell_fee;
                if net_edge_above <= 0.0 {
                    continue; // fees eat the edge
                }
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
// 4. CorrelationSignalGen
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

            // Calculate mean and standard deviation for z-score based detection
            let valid_prices: Vec<f64> = markets
                .iter()
                .filter_map(|(_, s)| s.last_yes_price)
                .collect();
            if valid_prices.is_empty() {
                continue;
            }
            let n = valid_prices.len() as f64;
            let avg_yes: f64 = valid_prices.iter().sum::<f64>() / n;
            if !avg_yes.is_finite() || div_threshold <= 0.0 {
                continue;
            }

            // Standard deviation for z-score normalization
            let variance: f64 = valid_prices
                .iter()
                .map(|p| (p - avg_yes) * (p - avg_yes))
                .sum::<f64>()
                / n;
            let std_dev = variance.sqrt();
            // Skip groups with very low dispersion (all prices similar = no divergence to trade)
            if !std_dev.is_finite() || std_dev < 0.02 {
                continue;
            }

            // Regime adaptation: widen threshold in degraded regime
            let rolling_wr = get_f64(params, "_rolling_win_rate", 0.6);
            let regime_scale = if rolling_wr >= 0.55 {
                1.0
            } else if rolling_wr >= 0.40 {
                1.3
            } else {
                1.7
            };

            for (cid, state) in markets {
                let yes_price = match state.last_yes_price {
                    Some(p) if p.is_finite() => p,
                    _ => continue,
                };
                let divergence = yes_price - avg_yes;
                let z_score = divergence / std_dev;

                // Fee-aware threshold: divergence must exceed fees + min threshold
                let fee = crypto_fee_per_contract(yes_price);
                let fee_in_std = if std_dev > 1e-12 { fee / std_dev } else { 0.0 };
                // Use z-score threshold: default ~1.5 sigma, adjusted for regime
                let z_threshold = (div_threshold / std_dev.max(0.01)) * regime_scale + fee_in_std;
                let effective_z = z_threshold.max(1.0); // minimum 1 sigma

                // If this market has diverged significantly from category average
                if z_score.abs() > effective_z {
                    // Bet on convergence: if price is above average, sell; below, buy
                    let side = if divergence > 0.0 {
                        SignalSide::Sell
                    } else {
                        SignalSide::Buy
                    };
                    let base_qty = position_size(params, yes_price, 100.0);
                    // Scale quantity by how extreme the z-score is
                    let z_ratio = z_score.abs() / effective_z;
                    let raw_qty = base_qty * z_ratio;
                    let qty = if raw_qty.is_finite() {
                        raw_qty.min(base_qty * 2.0).max(1.0)
                    } else {
                        base_qty
                    };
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
// Registry
// ---------------------------------------------------------------------------

/// Get all available signal generators.
pub fn all_generators() -> Vec<Box<dyn LiveSignalGenerator>> {
    vec![
        Box::new(SubDollarSignalGen),
        Box::new(LongshotBiasSignalGen),
        Box::new(NegRiskArbSignalGen),
        Box::new(CorrelationSignalGen),
    ]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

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
                VecDeque::from(vec![p - 0.05, p - 0.03, p - 0.01, p])
            } else {
                VecDeque::new()
            },
            recent_trade_timestamps: (0..20).map(|i| i as f64 * 0.05).collect(),
            question: String::new(),
            best_bid: None,
            best_ask: None,
            bid_depth_usd: None,
            ask_depth_usd: None,
            token_yes: String::new(),
            token_no: String::new(),
        }
    }

    #[test]
    fn test_all_generators_count() {
        let gens = all_generators();
        assert_eq!(gens.len(), 4);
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

    // --- Kelly position sizing ---

    #[test]
    fn test_position_size_with_kelly() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(10000.0));
        params.insert("_kelly_fraction".to_string(), serde_json::json!(0.05));

        // Kelly 5%, capital 10000, price 0.50 -> 10000 * 0.05 / 0.50 = 1000, capped at max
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
        // No Kelly -> flat 3.5%
        let qty = position_size(&params, 0.50, 10000.0);
        // 1000 * 0.035 / 0.50 = 70
        assert!((qty - 70.0).abs() < 1e-10, "No Kelly -> flat 3.5%");
    }

    // --- Smoke test: all 4 generators ---

    #[test]
    fn test_all_4_generators_no_panic() {
        // Verify all generators can run on realistic data without panicking.
        // This catches NaN, division-by-zero, and type mismatches.
        let generators = all_generators();
        assert_eq!(generators.len(), 4, "expected 4 generators");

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

    // --- Edge case: NaN/Inf prices produce no signals ---

    #[test]
    fn test_nan_prices_no_panic() {
        let mut states = HashMap::new();
        let mut s = make_state("nan-mkt", Some(f64::NAN), Some(f64::NAN), 5000.0, 5000.0);
        s.category = "Crypto".to_string();
        states.insert("nan-mkt".to_string(), s);

        let params: HashMap<String, Value> = HashMap::new();
        for generator in all_generators() {
            let signals = generator.generate_signals(&states, &params);
            assert!(
                signals.is_empty(),
                "generator '{}' should produce no signals from NaN prices",
                generator.name()
            );
        }
    }

    #[test]
    fn test_inf_prices_no_panic() {
        let mut states = HashMap::new();
        let mut s = make_state(
            "inf-mkt",
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            5000.0,
            5000.0,
        );
        s.category = "Crypto".to_string();
        states.insert("inf-mkt".to_string(), s);

        let params: HashMap<String, Value> = HashMap::new();
        for generator in all_generators() {
            let signals = generator.generate_signals(&states, &params);
            assert!(
                signals.is_empty(),
                "generator '{}' should produce no signals from Inf prices",
                generator.name()
            );
        }
    }

    #[test]
    fn test_single_market_no_panic() {
        // Correlation and NegRisk need >= 2-3 markets in same category.
        // With a single market, they should gracefully produce nothing.
        let mut states = HashMap::new();
        let mut s = make_state("solo", Some(0.50), Some(0.50), 5000.0, 5000.0);
        s.category = "Solo".to_string();
        states.insert("solo".to_string(), s);

        let params: HashMap<String, Value> = HashMap::new();
        for generator in all_generators() {
            let signals = generator.generate_signals(&states, &params);
            // Should not panic; signals may or may not be empty depending on strategy
            for (_, decision) in &signals {
                assert!(decision.price > 0.0 && decision.price < 1.0);
                assert!(decision.quantity > 0.0);
            }
        }
    }

    #[test]
    fn test_zero_volume_no_panic() {
        let mut states = HashMap::new();
        let s = make_state("zero-vol", Some(0.50), Some(0.50), 0.0, 0.0);
        states.insert("zero-vol".to_string(), s);

        let params: HashMap<String, Value> = HashMap::new();
        for generator in all_generators() {
            let _ = generator.generate_signals(&states, &params);
            // Just verify no panic
        }
    }

    #[test]
    fn test_missing_both_prices_no_panic() {
        let mut states = HashMap::new();
        let mut s = make_state("no-prices", None, None, 5000.0, 5000.0);
        s.category = "Crypto".to_string();
        states.insert("no-prices".to_string(), s);

        let params: HashMap<String, Value> = HashMap::new();
        for generator in all_generators() {
            let signals = generator.generate_signals(&states, &params);
            assert!(
                signals.is_empty(),
                "generator '{}' should produce no signals without prices",
                generator.name()
            );
        }
    }

    #[test]
    fn test_resolve_exit_spec_empty_ticks() {
        let spec = ExitSpec {
            take_profit: Some(0.70),
            stop_loss: Some(0.30),
            max_hold_ms: Some(1000),
            exit_at_vwap: true,
        };
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &[], 0.50);
        assert!(result.is_none(), "empty ticks should return None");
    }

    #[test]
    fn test_resolve_exit_spec_vwap_equal_entry() {
        // entry_price == vwap: entry_dist = 0, should not trigger spurious exit
        let spec = ExitSpec {
            take_profit: None,
            stop_loss: None,
            max_hold_ms: None,
            exit_at_vwap: true,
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
        let result = resolve_exit_spec(&spec, 0.50, 0, SignalSide::Buy, &ticks, 0.50);
        assert!(
            result.is_none(),
            "VWAP exit should not fire when entry == vwap"
        );
    }

    #[test]
    fn test_position_size_zero_price_fallback() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(10000.0));
        let qty = position_size(&params, 0.0, 100.0);
        assert_eq!(qty, 15.0, "zero price should return legacy fallback");
    }

    #[test]
    fn test_position_size_nan_capital_fallback() {
        let mut params = HashMap::new();
        params.insert("_capital".to_string(), serde_json::json!(f64::NAN));
        // NaN capital is not finite, so get_f64 returns default 0.0, triggering fallback
        let qty = position_size(&params, 0.50, 100.0);
        assert_eq!(qty, 15.0, "NaN capital should return legacy fallback");
    }
}
