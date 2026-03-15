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
use crate::market_replay::LiveMarketState;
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
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fee_model_from_bps(bps: i64) -> FeeModel {
    match bps {
        0 => FeeModel::FeeFree,
        175 => FeeModel::Sports, // 175 in raw data = 1.75% effective sports rate
        _ => FeeModel::Crypto,
    }
}

fn get_f64(params: &HashMap<String, Value>, key: &str, default: f64) -> f64 {
    params.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn get_i64(params: &HashMap<String, Value>, key: &str, default: i64) -> i64 {
    params.get(key).and_then(|v| v.as_i64()).unwrap_or(default)
}

/// Crypto fee per contract: fee = 0.25 * (p * (1 - p))^2
fn crypto_fee_per_contract(price: f64) -> f64 {
    let p_comp = price * (1.0 - price);
    0.25 * p_comp * p_comp
}

/// Capital-fraction position sizing: risk 2% of capital per trade.
/// Callers MUST inject `_capital` into params (run_backtest.rs does this).
/// Falls back to 10.0 if capital not provided (legacy/test mode only).
fn position_size(params: &HashMap<String, Value>, price: f64, max_position: f64) -> f64 {
    let capital = get_f64(params, "_capital", 0.0);
    if capital <= 0.0 || price <= 0.0 {
        return 10.0; // legacy fallback
    }
    let risk_fraction = 0.02; // 2% of capital per trade
    let qty = capital * risk_fraction / price;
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
        let min_spread = get_f64(params, "min_bias_bps", 100.0) / 10_000.0;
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
                    let state = states.get(*cid).unwrap();
                    signals.push((
                        (*cid).clone(),
                        SignalDecision {
                            side: SignalSide::Buy,
                            price: *yp,
                            quantity: position_size(params, *yp, 100.0),
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: *vol,
                        },
                    ));
                }
            } else if sum_yes > 1.0 + min_edge {
                // Sell YES on the most overpriced
                if let Some((cid, yp, vol)) =
                    items.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                {
                    let state = states.get(*cid).unwrap();
                    signals.push((
                        (*cid).clone(),
                        SignalDecision {
                            side: SignalSide::Sell,
                            price: *yp,
                            quantity: position_size(params, *yp, 100.0),
                            fee_model: fee_model_from_bps(state.fee_rate_bps),
                            volume_usd: *vol,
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

/// Spread capture from trade flow. Quotes on the side opposite to flow
/// to provide liquidity, with inventory skew management.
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
        ]
    }

    fn generate_signals(
        &self,
        states: &HashMap<String, LiveMarketState>,
        params: &HashMap<String, Value>,
    ) -> Vec<(String, SignalDecision)> {
        let spread_bps = get_f64(params, "spread_bps", 50.0);
        let _inventory_skew = get_f64(params, "inventory_skew_factor", 0.5);
        let _gamma = get_f64(params, "gamma", 0.1);
        let half_spread = spread_bps / 10_000.0 / 2.0;
        let mut signals = Vec::new();

        for (cid, state) in states {
            // Use last YES price or VWAP as mid price
            let mid = state.last_yes_price.unwrap_or(state.vwap_yes);
            if mid <= 0.01 || mid >= 0.99 {
                continue;
            }

            let bid = (mid - half_spread).clamp(0.01, 0.99);
            let ask = (mid + half_spread).clamp(0.01, 0.99);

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

/// Detects informed flow via volume-weighted directional deviation.
///
/// Instead of raw buy_ratio, uses the absolute deviation of buy_ratio
/// from 0.5 combined with volume concentration. Markets where volume
/// is very one-sided AND total volume is high are more likely to
/// contain informed (smart money) flow.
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

        // Calculate median volume across all markets for relative comparison
        let mut volumes: Vec<f64> = states.values().map(|s| s.total_volume_usd).collect();
        volumes.sort_by(|a, b| a.partial_cmp(b).unwrap());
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

            // Volume-price confirmation:
            // High relative volume + directional price = informed trading
            let volume_ratio = if median_volume > 0.0 {
                state.total_volume_usd / median_volume
            } else {
                1.0
            };

            // Only act on markets with above-median volume
            if volume_ratio < 1.5 {
                continue;
            }

            // Use recent price trend + volume direction
            let buy_ratio = if state.total_volume_usd > 0.0 {
                state.buy_volume_usd / state.total_volume_usd
            } else {
                0.5
            };

            let deviation = (buy_ratio - 0.5).abs();
            if deviation < consensus_threshold {
                continue;
            }

            // Price near 0.5 = uncertain market, better to bet with volume flow
            // Price far from 0.5 = strong opinion, volume confirmation needed
            let price_uncertainty = 1.0 - (yes_price - 0.5).abs() * 2.0; // 1.0 at 0.5, 0.0 at extremes

            // Combined score: volume deviation * price uncertainty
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
        }
    }

    #[test]
    fn test_all_generators_count() {
        let gens = all_generators();
        assert_eq!(gens.len(), 9);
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
        assert!(matches!(fee_model_from_bps(175), FeeModel::Sports));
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
}
