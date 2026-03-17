//! Tick-level market state reconstruction from raw trade data.
//!
//! Processes individual trades chronologically to build per-market
//! [`LiveMarketState`] with separate YES/NO prices, volume, and momentum.
//! Contains ONLY data observable at the current point in time — no
//! resolution or future information — preventing lookahead bias by design.

use std::collections::{HashMap, VecDeque};

// ---------------------------------------------------------------------------
// Resolution map (unchanged — only used for P&L after signal generation)
// ---------------------------------------------------------------------------

/// Resolution info for a market (used ONLY for P&L calculation, never for signals).
#[derive(Debug, Clone)]
pub struct MarketResolution {
    pub resolved_price: f64,
    pub fee_rate_bps: i64,
    pub category: String,
    pub question: String,
}

/// Build a resolution map from resolution data tuples.
pub fn build_resolution_map(
    resolutions: &[(String, f64, i64, String, String)],
) -> HashMap<String, MarketResolution> {
    resolutions
        .iter()
        .map(|(cid, resolved_price, fee_rate_bps, category, question)| {
            (
                cid.clone(),
                MarketResolution {
                    resolved_price: *resolved_price,
                    fee_rate_bps: *fee_rate_bps,
                    category: category.clone(),
                    question: question.clone(),
                },
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Trade tick
// ---------------------------------------------------------------------------

/// A single trade from the historical data.
#[derive(Debug, Clone)]
pub struct TradeTick {
    pub timestamp: i64,
    pub condition_id: String,
    pub category: String,
    pub side: String,    // "BUY" or "SELL"
    pub outcome: String, // "YES" or "NO"
    pub price: f64,
    pub usd_amount: f64,
    pub fee_rate_bps: i64,
}

// ---------------------------------------------------------------------------
// Live market state (no future information)
// ---------------------------------------------------------------------------

/// Observable market state at a point in time.
///
/// Contains ONLY data that would be visible to a live trading system:
/// current prices, volume, trade flow. NO resolution data.
#[derive(Debug, Clone)]
pub struct LiveMarketState {
    pub condition_id: String,
    pub category: String,
    pub fee_rate_bps: i64,

    // Separate YES and NO token prices (critical for sub-dollar arb)
    pub last_yes_price: Option<f64>,
    pub last_no_price: Option<f64>,
    pub vwap_yes: f64,
    pub vwap_no: f64,
    pub yes_volume_usd: f64,
    pub no_volume_usd: f64,
    pub yes_trade_count: usize,
    pub no_trade_count: usize,

    // Aggregate flow
    pub total_volume_usd: f64,
    pub buy_volume_usd: f64,
    pub sell_volume_usd: f64,
    pub n_trades: usize,

    // Time
    pub first_trade_ts: i64,
    pub last_trade_ts: i64,

    // Recent price history for momentum detection (last 20 YES trades)
    pub recent_yes_prices: VecDeque<f64>,

    // Recent trade timestamps in seconds for Hawkes process (capped at 100)
    pub recent_trade_timestamps: VecDeque<f64>,

    // Market question text for sentiment analysis
    pub question: String,

    // Orderbook depth from WebSocket feed (None when unavailable)
    pub best_bid: Option<f64>,
    pub best_ask: Option<f64>,
    pub bid_depth_usd: Option<f64>,
    pub ask_depth_usd: Option<f64>,

    // Token IDs for WebSocket orderbook matching
    pub token_yes: String,
    pub token_no: String,
}

// ---------------------------------------------------------------------------
// State builder
// ---------------------------------------------------------------------------

/// Build per-market [`LiveMarketState`] from trade ticks.
///
/// Processes ticks in order (assumed chronologically sorted), maintaining
/// separate YES/NO token prices and rolling VWAP. The resulting state
/// represents what a live system would see after processing all trades.
///
/// When `yes_normalized` is true (HF quant.parquet), derives NO prices
/// as the complement: `no_price = 1.0 - yes_price`.
pub fn build_live_market_states(ticks: &[TradeTick]) -> HashMap<String, LiveMarketState> {
    build_live_market_states_inner(ticks, false)
}

/// Build market states with explicit YES-normalized flag.
/// Use this when loading HF quant.parquet data where all trades are YES-normalized.
pub fn build_live_market_states_yes_normalized(
    ticks: &[TradeTick],
) -> HashMap<String, LiveMarketState> {
    build_live_market_states_inner(ticks, true)
}

/// Incremental builder for streaming large datasets through in chunks.
///
/// Call [`process_ticks`] repeatedly with each batch, then [`finish`] to
/// retrieve the final market states. This avoids holding all raw ticks
/// in memory at once — only the aggregated per-market states are retained.
pub struct LiveMarketStateBuilder {
    pub states: HashMap<String, LiveMarketState>,
    yes_normalized: bool,
}

impl LiveMarketStateBuilder {
    pub fn new(yes_normalized: bool) -> Self {
        Self {
            states: HashMap::new(),
            yes_normalized,
        }
    }

    /// Process a batch of ticks, updating internal market states.
    pub fn process_ticks(&mut self, ticks: &[TradeTick]) {
        process_ticks_into(&mut self.states, ticks, self.yes_normalized);
    }

    /// Return the total number of markets seen so far.
    pub fn market_count(&self) -> usize {
        self.states.len()
    }

    /// Consume the builder and return the final market states.
    pub fn finish(self) -> HashMap<String, LiveMarketState> {
        self.states
    }
}

fn build_live_market_states_inner(
    ticks: &[TradeTick],
    yes_normalized: bool,
) -> HashMap<String, LiveMarketState> {
    let mut states: HashMap<String, LiveMarketState> = HashMap::new();
    process_ticks_into(&mut states, ticks, yes_normalized);
    states
}

const MAX_RECENT: usize = 20;
const MAX_RECENT_TS: usize = 100;

/// Core tick processing logic shared by batch and streaming builders.
fn process_ticks_into(
    states: &mut HashMap<String, LiveMarketState>,
    ticks: &[TradeTick],
    yes_normalized: bool,
) {
    let yes_only = yes_normalized;

    for tick in ticks {
        let state = states
            .entry(tick.condition_id.clone())
            .or_insert_with(|| LiveMarketState {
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
            });

        state.n_trades += 1;
        state.total_volume_usd += tick.usd_amount;
        state.last_trade_ts = tick.timestamp;

        // Recent trade timestamps ring buffer (capped at 100) for Hawkes process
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
                // Incremental VWAP update
                let old_vol = state.yes_volume_usd;
                state.yes_volume_usd += tick.usd_amount;
                if state.yes_volume_usd > 0.0 {
                    state.vwap_yes = (state.vwap_yes * old_vol + tick.price * tick.usd_amount)
                        / state.yes_volume_usd;
                }
                state.yes_trade_count += 1;
                // Recent prices ring buffer
                if state.recent_yes_prices.len() >= MAX_RECENT {
                    state.recent_yes_prices.pop_front();
                }
                state.recent_yes_prices.push_back(tick.price);

                // For YES-normalized data, derive NO price as complement
                if yes_only && tick.price > 0.0 && tick.price < 1.0 {
                    let no_price = 1.0 - tick.price;
                    state.last_no_price = Some(no_price);
                    // Update NO VWAP with derived price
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
    fn test_separate_yes_no_prices() {
        let ticks = vec![
            tick(100, "c1", "BUY", "YES", 0.60, 100.0),
            tick(101, "c1", "BUY", "NO", 0.35, 100.0),
        ];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.last_yes_price, Some(0.60));
        assert_eq!(s.last_no_price, Some(0.35));
        // yes + no < 1.0 → sub-dollar opportunity
        assert!(s.last_yes_price.unwrap() + s.last_no_price.unwrap() < 1.0);
    }

    #[test]
    fn test_vwap_calculation() {
        let ticks = vec![
            tick(100, "c1", "BUY", "YES", 0.60, 100.0),
            tick(101, "c1", "BUY", "YES", 0.80, 300.0),
        ];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        // VWAP = (0.60*100 + 0.80*300) / 400 = 300/400 = 0.75
        assert!((s.vwap_yes - 0.75).abs() < 1e-10);
    }

    #[test]
    fn test_buy_sell_volume() {
        let ticks = vec![
            tick(100, "c1", "BUY", "YES", 0.5, 200.0),
            tick(101, "c1", "SELL", "YES", 0.5, 50.0),
            tick(102, "c1", "BUY", "NO", 0.5, 100.0),
        ];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert!((s.buy_volume_usd - 300.0).abs() < 1e-10);
        assert!((s.sell_volume_usd - 50.0).abs() < 1e-10);
        assert!((s.total_volume_usd - 350.0).abs() < 1e-10);
    }

    #[test]
    fn test_recent_prices_capped() {
        let ticks: Vec<TradeTick> = (0..30)
            .map(|i| tick(i as i64, "c1", "BUY", "YES", 0.5 + i as f64 * 0.01, 10.0))
            .collect();
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.recent_yes_prices.len(), 20); // capped at 20
        // Last price should be the most recent
        assert!((s.recent_yes_prices[19] - 0.79).abs() < 1e-10);
    }

    #[test]
    fn test_multiple_markets() {
        let ticks = vec![
            tick(100, "c1", "BUY", "YES", 0.60, 100.0),
            tick(101, "c2", "BUY", "YES", 0.30, 200.0),
            tick(102, "c1", "BUY", "NO", 0.40, 50.0),
        ];
        let states = build_live_market_states(&ticks);
        assert_eq!(states.len(), 2);
        assert_eq!(states["c1"].n_trades, 2);
        assert_eq!(states["c2"].n_trades, 1);
    }

    #[test]
    fn test_empty_ticks() {
        let ticks: Vec<TradeTick> = vec![];
        let states = build_live_market_states(&ticks);
        assert!(states.is_empty());
    }

    #[test]
    fn test_no_price_without_trades() {
        let ticks = vec![tick(100, "c1", "BUY", "YES", 0.60, 100.0)];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.last_yes_price, Some(0.60));
        assert_eq!(s.last_no_price, None); // No NO trades
    }

    #[test]
    fn test_timestamps() {
        let ticks = vec![
            tick(100, "c1", "BUY", "YES", 0.60, 100.0),
            tick(200, "c1", "BUY", "YES", 0.65, 100.0),
            tick(300, "c1", "BUY", "NO", 0.35, 100.0),
        ];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.first_trade_ts, 100);
        assert_eq!(s.last_trade_ts, 300);
    }

    #[test]
    fn test_build_resolution_map() {
        let resolutions = vec![
            (
                "c1".to_string(),
                1.0,
                0_i64,
                "Politics".to_string(),
                "Will X win?".to_string(),
            ),
            (
                "c2".to_string(),
                0.0,
                25_i64,
                "Crypto".to_string(),
                "BTC > 100k?".to_string(),
            ),
        ];
        let map = build_resolution_map(&resolutions);
        assert_eq!(map.len(), 2);
        assert!((map["c1"].resolved_price - 1.0).abs() < 1e-10);
        assert_eq!(map["c2"].fee_rate_bps, 25);
    }

    #[test]
    fn test_build_resolution_map_empty() {
        let resolutions: Vec<(String, f64, i64, String, String)> = vec![];
        let map = build_resolution_map(&resolutions);
        assert!(map.is_empty());
    }

    #[test]
    fn test_recent_trade_timestamps_populated() {
        let ticks = vec![
            tick(1000, "c1", "BUY", "YES", 0.60, 100.0),
            tick(2000, "c1", "BUY", "YES", 0.65, 100.0),
            tick(3000, "c1", "SELL", "NO", 0.35, 50.0),
        ];
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.recent_trade_timestamps.len(), 3);
        assert!((s.recent_trade_timestamps[0] - 1.0).abs() < 1e-10); // 1000ms -> 1.0s
        assert!((s.recent_trade_timestamps[1] - 2.0).abs() < 1e-10);
        assert!((s.recent_trade_timestamps[2] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_recent_trade_timestamps_capped_at_100() {
        let ticks: Vec<TradeTick> = (0..150)
            .map(|i| tick(i as i64 * 1000, "c1", "BUY", "YES", 0.5, 10.0))
            .collect();
        let states = build_live_market_states(&ticks);
        let s = &states["c1"];
        assert_eq!(s.recent_trade_timestamps.len(), 100);
        // Last timestamp should be the most recent (149s)
        assert!((s.recent_trade_timestamps[99] - 149.0).abs() < 1e-10);
    }

    #[test]
    fn test_question_defaults_empty() {
        let ticks = vec![tick(100, "c1", "BUY", "YES", 0.60, 100.0)];
        let states = build_live_market_states(&ticks);
        assert!(states["c1"].question.is_empty());
    }

    #[test]
    fn test_clustered_vs_uniform_timestamps() {
        // Clustered: many trades in short burst
        let clustered_ticks: Vec<TradeTick> = (0..20)
            .map(|i| tick(1000 + i * 10, "c1", "BUY", "YES", 0.5, 10.0)) // 10ms apart
            .collect();
        let states = build_live_market_states(&clustered_ticks);
        let clustered = &states["c1"];

        // Uniform: trades spread evenly over 20 seconds
        let uniform_ticks: Vec<TradeTick> = (0..20)
            .map(|i| tick(i as i64 * 1000, "c2", "BUY", "YES", 0.5, 10.0)) // 1s apart
            .collect();
        let states2 = build_live_market_states(&uniform_ticks);
        let uniform = &states2["c2"];

        // Clustered timestamps should have smaller spread than uniform
        let clustered_range = clustered.recent_trade_timestamps.back().unwrap()
            - clustered.recent_trade_timestamps.front().unwrap();
        let uniform_range = uniform.recent_trade_timestamps.back().unwrap()
            - uniform.recent_trade_timestamps.front().unwrap();
        assert!(clustered_range < uniform_range);
    }
}
