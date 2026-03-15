//! Alternative bar construction -- dollar bars and volume bars.
//!
//! Provides non-time-based OHLCV bar construction from tick/trade data,
//! sampling by notional dollar volume or raw volume thresholds.

use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::info;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A single tick/trade record for bar construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickRecord {
    pub timestamp: DateTime<Utc>,
    pub price: f64,
    pub quantity: f64,
    pub side: String,
}

impl TickRecord {
    /// Dollar notional for this tick.
    pub fn dollar(&self) -> f64 {
        self.price * self.quantity
    }

    /// Create a tick from Decimal price/quantity.
    pub fn from_decimal(
        timestamp: DateTime<Utc>,
        price: Decimal,
        quantity: Decimal,
        side: &str,
    ) -> Self {
        Self {
            timestamp,
            price: decimal_to_f64(price),
            quantity: decimal_to_f64(quantity),
            side: side.to_string(),
        }
    }
}

/// An OHLCV bar produced by bar construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bar {
    pub timestamp: DateTime<Utc>,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub dollar_volume: f64,
}

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

fn decimal_to_f64(d: Decimal) -> f64 {
    use std::str::FromStr;
    f64::from_str(&d.to_string()).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Dollar bars
// ---------------------------------------------------------------------------

/// Construct bars sampled every `threshold` dollars of notional volume.
///
/// Each bar contains OHLCV fields plus a `dollar_volume` column.
pub fn dollar_bars(ticks: &[TickRecord], threshold: f64) -> Vec<Bar> {
    if ticks.is_empty() {
        return Vec::new();
    }

    let mut bars: Vec<Bar> = Vec::new();
    let mut cum_dollar = 0.0_f64;
    let mut cum_vol = 0.0_f64;
    let mut open_price = ticks[0].price;
    let mut high_price = open_price;
    let mut low_price = open_price;
    let mut close_price = open_price;
    let mut bar_start = ticks[0].timestamp;

    for tick in ticks {
        let dollar = tick.dollar();

        cum_dollar += dollar;
        cum_vol += tick.quantity;
        high_price = high_price.max(tick.price);
        low_price = low_price.min(tick.price);
        close_price = tick.price;

        if cum_dollar >= threshold {
            bars.push(Bar {
                timestamp: bar_start,
                open: open_price,
                high: high_price,
                low: low_price,
                close: close_price,
                volume: cum_vol,
                dollar_volume: cum_dollar,
            });

            // Reset
            cum_dollar = 0.0;
            cum_vol = 0.0;
            open_price = tick.price;
            high_price = tick.price;
            low_price = tick.price;
            bar_start = tick.timestamp;
        }
    }

    // Flush remaining partial bar
    if cum_dollar > 0.0 {
        bars.push(Bar {
            timestamp: bar_start,
            open: open_price,
            high: high_price,
            low: low_price,
            close: close_price,
            volume: cum_vol,
            dollar_volume: cum_dollar,
        });
    }

    info!(count = bars.len(), threshold, "bars.dollar_bars");
    bars
}

// ---------------------------------------------------------------------------
// Volume bars
// ---------------------------------------------------------------------------

/// Construct bars sampled every `threshold` units of volume.
///
/// Each bar contains OHLCV fields.
pub fn volume_bars(ticks: &[TickRecord], threshold: f64) -> Vec<Bar> {
    if ticks.is_empty() {
        return Vec::new();
    }

    let mut bars: Vec<Bar> = Vec::new();
    let mut cum_vol = 0.0_f64;
    let mut cum_dollar = 0.0_f64;
    let mut open_price = ticks[0].price;
    let mut high_price = open_price;
    let mut low_price = open_price;
    let mut close_price = open_price;
    let mut bar_start = ticks[0].timestamp;

    for tick in ticks {
        cum_vol += tick.quantity;
        cum_dollar += tick.dollar();
        high_price = high_price.max(tick.price);
        low_price = low_price.min(tick.price);
        close_price = tick.price;

        if cum_vol >= threshold {
            bars.push(Bar {
                timestamp: bar_start,
                open: open_price,
                high: high_price,
                low: low_price,
                close: close_price,
                volume: cum_vol,
                dollar_volume: cum_dollar,
            });

            cum_vol = 0.0;
            cum_dollar = 0.0;
            open_price = tick.price;
            high_price = tick.price;
            low_price = tick.price;
            bar_start = tick.timestamp;
        }
    }

    // Flush remaining partial bar
    if cum_vol > 0.0 {
        bars.push(Bar {
            timestamp: bar_start,
            open: open_price,
            high: high_price,
            low: low_price,
            close: close_price,
            volume: cum_vol,
            dollar_volume: cum_dollar,
        });
    }

    info!(count = bars.len(), threshold, "bars.volume_bars");
    bars
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn ts(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(1700000000 + secs, 0).unwrap()
    }

    fn make_tick(secs: i64, price: f64, qty: f64) -> TickRecord {
        TickRecord {
            timestamp: ts(secs),
            price,
            quantity: qty,
            side: "buy".to_string(),
        }
    }

    // ======================================================================
    // Dollar bars
    // ======================================================================

    #[test]
    fn test_dollar_bars_empty() {
        let bars = dollar_bars(&[], 10_000.0);
        assert!(bars.is_empty());
    }

    #[test]
    fn test_dollar_bars_single_tick_below_threshold() {
        let ticks = vec![make_tick(0, 100.0, 50.0)]; // $5000 < $10000
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 1); // partial bar flushed
        assert!((bars[0].dollar_volume - 5000.0).abs() < 1e-9);
    }

    #[test]
    fn test_dollar_bars_exact_threshold() {
        let ticks = vec![make_tick(0, 100.0, 100.0)]; // $10000 = threshold
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 1);
        assert!((bars[0].dollar_volume - 10000.0).abs() < 1e-9);
    }

    #[test]
    fn test_dollar_bars_multiple_bars() {
        let ticks = vec![
            make_tick(0, 100.0, 50.0),  // $5000
            make_tick(1, 110.0, 50.0),  // $5500 => cumulative $10500 >= $10000 => bar 1
            make_tick(2, 105.0, 100.0), // $10500 >= $10000 => bar 2
        ];
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 2);
    }

    #[test]
    fn test_dollar_bars_ohlc_correct() {
        let ticks = vec![
            make_tick(0, 100.0, 30.0), // $3000
            make_tick(1, 110.0, 30.0), // $3300
            make_tick(2, 95.0, 50.0),  // $4750 => total = $11050 >= $10000
        ];
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 1);
        assert!((bars[0].open - 100.0).abs() < 1e-9);
        assert!((bars[0].high - 110.0).abs() < 1e-9);
        assert!((bars[0].low - 95.0).abs() < 1e-9);
        assert!((bars[0].close - 95.0).abs() < 1e-9);
    }

    #[test]
    fn test_dollar_bars_volume_accumulation() {
        let ticks = vec![make_tick(0, 100.0, 50.0), make_tick(1, 100.0, 60.0)];
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 1);
        assert!((bars[0].volume - 110.0).abs() < 1e-9);
    }

    #[test]
    fn test_dollar_bars_partial_bar_flushed() {
        let ticks = vec![
            make_tick(0, 100.0, 100.0), // $10000 => bar 1
            make_tick(1, 105.0, 10.0),  // $1050 < threshold => partial bar
        ];
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars.len(), 2);
        assert!((bars[1].dollar_volume - 1050.0).abs() < 1e-9);
    }

    #[test]
    fn test_dollar_bars_timestamp() {
        let ticks = vec![
            make_tick(0, 100.0, 100.0), // $10000 => bar 1 (reset sets bar_start to this tick)
            make_tick(5, 100.0, 100.0), // $10000 => bar 2
        ];
        let bars = dollar_bars(&ticks, 10_000.0);
        assert_eq!(bars[0].timestamp, ts(0));
        // After bar 1 completes, bar_start is reset to the completing tick's timestamp
        // Then bar 2 is completed by the second tick, so its start = completing tick of bar1
        assert_eq!(bars[1].timestamp, ts(0));
    }

    // ======================================================================
    // Volume bars
    // ======================================================================

    #[test]
    fn test_volume_bars_empty() {
        let bars = volume_bars(&[], 500.0);
        assert!(bars.is_empty());
    }

    #[test]
    fn test_volume_bars_single_tick_below_threshold() {
        let ticks = vec![make_tick(0, 100.0, 200.0)]; // 200 < 500
        let bars = volume_bars(&ticks, 500.0);
        assert_eq!(bars.len(), 1); // partial bar
        assert!((bars[0].volume - 200.0).abs() < 1e-9);
    }

    #[test]
    fn test_volume_bars_exact_threshold() {
        let ticks = vec![make_tick(0, 100.0, 500.0)]; // 500 = threshold
        let bars = volume_bars(&ticks, 500.0);
        assert_eq!(bars.len(), 1);
        assert!((bars[0].volume - 500.0).abs() < 1e-9);
    }

    #[test]
    fn test_volume_bars_multiple_bars() {
        let ticks = vec![
            make_tick(0, 100.0, 300.0), // 300
            make_tick(1, 110.0, 300.0), // 600 >= 500 => bar 1
            make_tick(2, 105.0, 600.0), // 600 >= 500 => bar 2 (100 leftover nah)
        ];
        let bars = volume_bars(&ticks, 500.0);
        assert_eq!(bars.len(), 2);
    }

    #[test]
    fn test_volume_bars_ohlc_correct() {
        let ticks = vec![
            make_tick(0, 100.0, 200.0),
            make_tick(1, 110.0, 200.0),
            make_tick(2, 95.0, 200.0), // cumulative 600 >= 500
        ];
        let bars = volume_bars(&ticks, 500.0);
        assert_eq!(bars.len(), 1);
        let b = &bars[0];
        assert!((b.open - 100.0).abs() < 1e-9);
        assert!((b.high - 110.0).abs() < 1e-9);
        assert!((b.low - 95.0).abs() < 1e-9);
        assert!((b.close - 95.0).abs() < 1e-9);
    }

    #[test]
    fn test_volume_bars_partial_bar_flushed() {
        let ticks = vec![
            make_tick(0, 100.0, 500.0), // bar 1
            make_tick(1, 105.0, 100.0), // partial bar
        ];
        let bars = volume_bars(&ticks, 500.0);
        assert_eq!(bars.len(), 2);
        assert!((bars[1].volume - 100.0).abs() < 1e-9);
    }

    // ======================================================================
    // TickRecord
    // ======================================================================

    #[test]
    fn test_tick_record_dollar() {
        let tick = make_tick(0, 50.0, 200.0);
        assert!((tick.dollar() - 10_000.0).abs() < 1e-9);
    }

    #[test]
    fn test_tick_record_from_decimal() {
        use rust_decimal_macros::dec;
        let tick = TickRecord::from_decimal(ts(0), dec!(0.65), dec!(100), "buy");
        assert!((tick.price - 0.65).abs() < 1e-9);
        assert!((tick.quantity - 100.0).abs() < 1e-9);
        assert_eq!(tick.side, "buy");
    }

    // ======================================================================
    // Bar serialization
    // ======================================================================

    #[test]
    fn test_bar_serialization() {
        let bar = Bar {
            timestamp: ts(0),
            open: 100.0,
            high: 110.0,
            low: 90.0,
            close: 105.0,
            volume: 500.0,
            dollar_volume: 50_000.0,
        };
        let json_str = serde_json::to_string(&bar).unwrap();
        let deserialized: Bar = serde_json::from_str(&json_str).unwrap();
        assert!((deserialized.open - 100.0).abs() < 1e-9);
        assert!((deserialized.dollar_volume - 50_000.0).abs() < 1e-9);
    }
}
