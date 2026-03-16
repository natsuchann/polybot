//! Adapter: converts live GammaMarket snapshots into LiveMarketState.
//!
//! This bridges the live bot's REST data (GammaMarket from Gamma API) with
//! the backtest signal generators (which operate on LiveMarketState). This
//! ensures backtest == live: the same 20 LiveSignalGenerator implementations
//! are used in both paths with zero code duplication.
//!
//! Uses a stateful [`LiveStateAccumulator`] that builds up rolling price
//! history and trade timestamps across multiple bot loop iterations, so
//! generators that require recent_yes_prices (≥5) and recent_trade_timestamps
//! (≥5) receive the same quality of data as in backtesting.

use std::collections::HashMap;

use polybot_backtest::market_replay::LiveMarketState;
use polybot_data::clients::gamma_api::GammaMarket;

const MAX_RECENT_PRICES: usize = 20;
const MAX_RECENT_TS: usize = 100;

/// Stateful accumulator that builds LiveMarketState history across bot loop
/// iterations. Each call to `update()` appends the latest snapshot prices
/// to rolling windows, ensuring generators see sufficient history.
pub struct LiveStateAccumulator {
    states: HashMap<String, LiveMarketState>,
}

impl LiveStateAccumulator {
    pub fn new() -> Self {
        Self {
            states: HashMap::new(),
        }
    }

    /// Update accumulated states with fresh GammaMarket snapshots.
    /// Returns a reference to the full states map for generator consumption.
    ///
    /// On first call for a market, initializes with the snapshot data.
    /// On subsequent calls, appends prices to rolling windows and updates
    /// volume/trade counts incrementally.
    pub fn update(&mut self, markets: &[GammaMarket]) -> &HashMap<String, LiveMarketState> {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let now_s = now_ms as f64 / 1000.0;

        for gm in markets {
            let yes_price = gm.yes_price;
            let no_price = gm.no_price;

            if let Some(state) = self.states.get_mut(&gm.market_id) {
                // --- Existing market: append to rolling windows ---
                state.last_yes_price = Some(yes_price);
                state.last_no_price = Some(no_price);
                state.last_trade_ts = now_ms;
                state.n_trades += 1;

                // Infer buy/sell pressure from price + volume changes.
                // If volume increased and price went up → buy pressure (and vice versa).
                let old_yes = state.last_yes_price.unwrap_or(yes_price);
                let vol_delta = (gm.volume - state.total_volume_usd).max(0.0);
                if yes_price > old_yes {
                    state.buy_volume_usd += vol_delta;
                } else if yes_price < old_yes {
                    state.sell_volume_usd += vol_delta;
                } else {
                    state.buy_volume_usd += vol_delta / 2.0;
                    state.sell_volume_usd += vol_delta / 2.0;
                }
                state.total_volume_usd = gm.volume;
                state.yes_volume_usd = state.buy_volume_usd;
                state.no_volume_usd = state.sell_volume_usd;

                // Update VWAP incrementally
                let n = state.n_trades as f64;
                state.vwap_yes = state.vwap_yes * ((n - 1.0) / n) + yes_price / n;
                state.vwap_no = state.vwap_no * ((n - 1.0) / n) + no_price / n;

                // Rolling price window (capped at 20)
                if state.recent_yes_prices.len() >= MAX_RECENT_PRICES {
                    state.recent_yes_prices.remove(0);
                }
                state.recent_yes_prices.push(yes_price);

                // Rolling timestamp window (capped at 100)
                if state.recent_trade_timestamps.len() >= MAX_RECENT_TS {
                    state.recent_trade_timestamps.remove(0);
                }
                state.recent_trade_timestamps.push(now_s);
            } else {
                // --- New market: initialize ---
                let half_vol = gm.volume / 2.0;
                let state = LiveMarketState {
                    condition_id: gm.market_id.clone(),
                    category: gm.category.clone(),
                    fee_rate_bps: gm.fee_rate_bps,
                    last_yes_price: Some(yes_price),
                    last_no_price: Some(no_price),
                    vwap_yes: yes_price,
                    vwap_no: no_price,
                    yes_volume_usd: half_vol,
                    no_volume_usd: half_vol,
                    yes_trade_count: 5,
                    no_trade_count: 5,
                    total_volume_usd: gm.volume,
                    buy_volume_usd: half_vol,
                    sell_volume_usd: half_vol,
                    n_trades: 1,
                    first_trade_ts: now_ms,
                    last_trade_ts: now_ms,
                    recent_yes_prices: vec![yes_price],
                    recent_trade_timestamps: vec![now_s],
                    question: gm.question.clone(),
                };
                self.states.insert(gm.market_id.clone(), state);
            }
        }

        &self.states
    }

    /// Number of markets tracked.
    pub fn market_count(&self) -> usize {
        self.states.len()
    }
}

impl Default for LiveStateAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gamma_market(price: f64) -> GammaMarket {
        GammaMarket {
            market_id: "0xabc".to_string(),
            question: "Will BTC hit $100k?".to_string(),
            yes_price: price,
            no_price: 1.0 - price,
            volume: 50000.0,
            liquidity: 10000.0,
            category: "Crypto".to_string(),
            platform: "polymarket".to_string(),
            slug: "btc-100k".to_string(),
            end_date: "2026-12-31".to_string(),
            description: "Test market".to_string(),
            tags: vec!["crypto".to_string()],
            fee_rate_bps: 200,
            token_ids: ["t1".to_string(), "t2".to_string()],
        }
    }

    #[test]
    fn test_accumulator_first_update() {
        let mut acc = LiveStateAccumulator::new();
        let markets = vec![sample_gamma_market(0.65)];
        let states = acc.update(&markets);

        assert_eq!(states.len(), 1);
        let state = states.get("0xabc").unwrap();
        assert_eq!(state.last_yes_price, Some(0.65));
        assert_eq!(state.last_no_price, Some(0.35));
        assert_eq!(state.n_trades, 1);
        assert_eq!(state.recent_yes_prices.len(), 1);
    }

    #[test]
    fn test_accumulator_builds_history() {
        let mut acc = LiveStateAccumulator::new();

        // Simulate 10 loop iterations with varying prices
        for i in 0..10 {
            let price = 0.60 + i as f64 * 0.01;
            let markets = vec![sample_gamma_market(price)];
            acc.update(&markets);
        }

        let states = acc.update(&[sample_gamma_market(0.70)]);
        let state = states.get("0xabc").unwrap();

        // Should have 11 prices in history (10 + 1 final)
        assert_eq!(state.recent_yes_prices.len(), 11);
        assert_eq!(state.n_trades, 11);
        // Recent timestamps should also have 11 entries
        assert_eq!(state.recent_trade_timestamps.len(), 11);
        // VWAP should be between first and last price
        assert!(state.vwap_yes > 0.60 && state.vwap_yes < 0.71);
    }

    #[test]
    fn test_accumulator_caps_at_max() {
        let mut acc = LiveStateAccumulator::new();

        // 25 iterations should cap recent_yes_prices at 20
        for i in 0..25 {
            let price = 0.50 + i as f64 * 0.01;
            acc.update(&[sample_gamma_market(price)]);
        }

        let states = acc.update(&[sample_gamma_market(0.75)]);
        let state = states.get("0xabc").unwrap();

        assert_eq!(state.recent_yes_prices.len(), MAX_RECENT_PRICES);
        // Most recent price should be last
        assert!((state.recent_yes_prices.last().unwrap() - 0.75).abs() < 1e-10);
    }

    #[test]
    fn test_empty_markets() {
        let mut acc = LiveStateAccumulator::new();
        let states = acc.update(&[]);
        assert!(states.is_empty());
    }
}
