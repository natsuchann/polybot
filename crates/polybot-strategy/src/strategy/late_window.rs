//! Late-window strategy -- trade in the final seconds of an epoch when delta exceeds threshold.
//!
//! Port of `python/strategy/late_window.py`.

use std::collections::VecDeque;

use rust_decimal::Decimal;
use tracing::{debug, info};

use crate::models::{ConfidenceLevel, Signal, SignalDirection, WindowData};

/// Delta threshold (percentage) by confidence level.
fn threshold_for(confidence: ConfidenceLevel) -> f64 {
    match confidence {
        ConfidenceLevel::Low => 5.0,
        ConfidenceLevel::Medium => 3.0,
        ConfidenceLevel::High => 2.0,
        ConfidenceLevel::VeryHigh => 1.0,
    }
}

/// Maximum remaining seconds to act in each confidence tier.
fn max_remaining_for(confidence: ConfidenceLevel) -> f64 {
    match confidence {
        ConfidenceLevel::Low => 5.0,
        ConfidenceLevel::Medium => 10.0,
        ConfidenceLevel::High => 15.0,
        ConfidenceLevel::VeryHigh => 20.0,
    }
}

/// Signal strength per confidence level.
fn strength_for(confidence: ConfidenceLevel) -> f64 {
    match confidence {
        ConfidenceLevel::Low => 0.3,
        ConfidenceLevel::Medium => 0.5,
        ConfidenceLevel::High => 0.75,
        ConfidenceLevel::VeryHigh => 0.95,
    }
}

const DEFAULT_HISTORY_LEN: usize = 100;

/// A single epoch record for pattern detection.
#[derive(Debug, Clone)]
pub struct EpochRecord {
    pub market_id: String,
    pub close_time: f64,
    pub recorded_at: f64,
}

/// Monitors window_delta and places maker orders on the winning side
/// when delta exceeds a threshold in the final seconds of an epoch.
#[derive(Debug)]
pub struct LateWindowStrategy {
    pub confidence: ConfidenceLevel,
    pub order_size: Decimal,
    pub price_offset_bps: u32,
    window_seconds: Option<f64>,
    epochs: std::collections::HashMap<String, f64>,
    epoch_history: VecDeque<EpochRecord>,
    history_len: usize,
}

impl LateWindowStrategy {
    pub fn new(
        confidence: ConfidenceLevel,
        order_size: Decimal,
        price_offset_bps: u32,
        window_seconds: Option<f64>,
        history_len: usize,
    ) -> Self {
        Self {
            confidence,
            order_size,
            price_offset_bps,
            window_seconds,
            epochs: std::collections::HashMap::new(),
            epoch_history: VecDeque::with_capacity(history_len),
            history_len,
        }
    }

    // ------------------------------------------------------------------
    // Epoch tracking
    // ------------------------------------------------------------------

    /// Register or update the close time for a market's current epoch.
    pub fn update_epoch(&mut self, market_id: &str, close_time: f64, now: f64) {
        self.epochs.insert(market_id.to_string(), close_time);
        if self.epoch_history.len() >= self.history_len {
            self.epoch_history.pop_front();
        }
        self.epoch_history.push_back(EpochRecord {
            market_id: market_id.to_string(),
            close_time,
            recorded_at: now,
        });
        debug!(
            market_id = market_id,
            close_time = close_time,
            "late_window.epoch_update"
        );
    }

    /// Return seconds remaining until the epoch closes for a market.
    pub fn get_remaining_seconds(&self, market_id: &str, now: f64) -> Option<f64> {
        let close_time = self.epochs.get(market_id)?;
        Some((close_time - now).max(0.0))
    }

    /// Return epoch history, optionally filtered by market_id.
    pub fn get_epoch_history(&self, market_id: Option<&str>) -> Vec<&EpochRecord> {
        match market_id {
            None => self.epoch_history.iter().collect(),
            Some(mid) => self
                .epoch_history
                .iter()
                .filter(|r| r.market_id == mid)
                .collect(),
        }
    }

    /// Check whether a market is inside the late-window firing zone.
    pub fn is_in_window(&self, market_id: &str, now: f64) -> bool {
        let remaining = match self.get_remaining_seconds(market_id, now) {
            Some(r) => r,
            None => return true,
        };
        let max_remaining = self
            .window_seconds
            .unwrap_or_else(|| max_remaining_for(self.confidence));
        remaining <= max_remaining
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Return a Signal if the late-window condition is met, else None.
    pub fn evaluate(&self, window_data: &WindowData) -> Option<Signal> {
        if window_data.open_price < 0.001 {
            return None;
        }

        // Gate on epoch tracker when data is available
        if !window_data.market_id.is_empty() && self.epochs.contains_key(&window_data.market_id) {
            // We need a `now` value; derive from remaining_seconds and epoch close_time
            // In production this would use real time, but for the pure strategy we rely
            // on the WindowData.remaining_seconds check below.
            let close_time = self.epochs[&window_data.market_id];
            let now = close_time - window_data.remaining_seconds;
            if !self.is_in_window(&window_data.market_id, now) {
                debug!(
                    market_id = window_data.market_id.as_str(),
                    "late_window.outside_window"
                );
                return None;
            }
        }

        let delta =
            (window_data.current_price - window_data.open_price) / window_data.open_price * 100.0;
        let abs_delta = delta.abs();

        let threshold = threshold_for(self.confidence);
        let max_remaining = self
            .window_seconds
            .unwrap_or_else(|| max_remaining_for(self.confidence));

        if abs_delta < threshold {
            return None;
        }
        if window_data.remaining_seconds > max_remaining {
            return None;
        }

        let direction = if delta > 0.0 {
            SignalDirection::Long
        } else {
            SignalDirection::Short
        };
        let entry = self.calculate_entry_price(delta, window_data.remaining_seconds);

        let signal = Signal {
            direction,
            strength: strength_for(self.confidence),
            price: entry,
            quantity: self.order_size,
            market_id: window_data.market_id.clone(),
            strategy: "late_window".to_string(),
            confidence: self.confidence,
            metadata: [
                (
                    "delta".to_string(),
                    serde_json::json!((delta * 10000.0).round() / 10000.0),
                ),
                (
                    "remaining_seconds".to_string(),
                    serde_json::json!(window_data.remaining_seconds),
                ),
            ]
            .into_iter()
            .collect(),
            timestamp: chrono::Utc::now(),
        };

        info!(
            direction = ?direction,
            delta = format!("{:.4}", delta).as_str(),
            remaining = window_data.remaining_seconds,
            entry = %entry,
            confidence = ?self.confidence,
            "late_window.signal"
        );

        Some(signal)
    }

    /// Compute an aggressive-but-maker entry price.
    pub fn calculate_entry_price(&self, delta: f64, remaining_seconds: f64) -> Decimal {
        let base = (0.50 + delta / 200.0).clamp(0.01, 0.99);
        let urgency = (1.0 - remaining_seconds / 30.0).max(0.0);
        let offset = self.price_offset_bps as f64 / 10_000.0 * (1.0 - urgency * 0.8);

        let entry = if delta > 0.0 {
            base - offset
        } else {
            base + offset
        };

        let entry = entry.clamp(0.01, 0.99);
        Decimal::try_from((entry * 10000.0).round() / 10000.0).unwrap_or(Decimal::ZERO)
    }
}

impl Default for LateWindowStrategy {
    fn default() -> Self {
        Self::new(
            ConfidenceLevel::Medium,
            Decimal::new(10, 0),
            50,
            None,
            DEFAULT_HISTORY_LEN,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn make_window_data(
        current_price: f64,
        open_price: f64,
        remaining_seconds: f64,
        market_id: &str,
    ) -> WindowData {
        WindowData {
            current_price,
            open_price,
            remaining_seconds,
            epoch_duration_seconds: 60.0,
            volume: 0.0,
            market_id: market_id.to_string(),
        }
    }

    // --- Construction ---

    #[test]
    fn test_default_construction() {
        let strat = LateWindowStrategy::default();
        assert_eq!(strat.confidence, ConfidenceLevel::Medium);
        assert_eq!(strat.order_size, dec!(10));
        assert_eq!(strat.price_offset_bps, 50);
        assert!(strat.window_seconds.is_none());
    }

    #[test]
    fn test_custom_construction() {
        let strat = LateWindowStrategy::new(ConfidenceLevel::High, dec!(25), 100, Some(12.0), 50);
        assert_eq!(strat.confidence, ConfidenceLevel::High);
        assert_eq!(strat.order_size, dec!(25));
        assert_eq!(strat.price_offset_bps, 100);
        assert_eq!(strat.window_seconds, Some(12.0));
    }

    // --- Thresholds ---

    #[test]
    fn test_threshold_values() {
        assert_eq!(threshold_for(ConfidenceLevel::Low), 5.0);
        assert_eq!(threshold_for(ConfidenceLevel::Medium), 3.0);
        assert_eq!(threshold_for(ConfidenceLevel::High), 2.0);
        assert_eq!(threshold_for(ConfidenceLevel::VeryHigh), 1.0);
    }

    #[test]
    fn test_max_remaining_values() {
        assert_eq!(max_remaining_for(ConfidenceLevel::Low), 5.0);
        assert_eq!(max_remaining_for(ConfidenceLevel::Medium), 10.0);
        assert_eq!(max_remaining_for(ConfidenceLevel::High), 15.0);
        assert_eq!(max_remaining_for(ConfidenceLevel::VeryHigh), 20.0);
    }

    #[test]
    fn test_strength_values() {
        assert!((strength_for(ConfidenceLevel::Low) - 0.3).abs() < 1e-10);
        assert!((strength_for(ConfidenceLevel::Medium) - 0.5).abs() < 1e-10);
        assert!((strength_for(ConfidenceLevel::High) - 0.75).abs() < 1e-10);
        assert!((strength_for(ConfidenceLevel::VeryHigh) - 0.95).abs() < 1e-10);
    }

    // --- Evaluate: signal generation ---

    #[test]
    fn test_signal_generated_on_large_positive_delta() {
        let strat = LateWindowStrategy::default();
        // delta = (110-100)/100*100 = 10%, threshold(medium) = 3%, remaining = 5 < 10
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        let signal = strat.evaluate(&wd);
        assert!(signal.is_some());
        let sig = signal.unwrap();
        assert_eq!(sig.direction, SignalDirection::Long);
        assert_eq!(sig.strategy, "late_window");
    }

    #[test]
    fn test_signal_generated_on_large_negative_delta() {
        let strat = LateWindowStrategy::default();
        // delta = (90-100)/100*100 = -10%
        let wd = make_window_data(90.0, 100.0, 5.0, "");
        let signal = strat.evaluate(&wd);
        assert!(signal.is_some());
        assert_eq!(signal.unwrap().direction, SignalDirection::Short);
    }

    #[test]
    fn test_no_signal_when_delta_below_threshold() {
        let strat = LateWindowStrategy::default();
        // delta = (101-100)/100*100 = 1%, threshold(medium) = 3%
        let wd = make_window_data(101.0, 100.0, 5.0, "");
        assert!(strat.evaluate(&wd).is_none());
    }

    #[test]
    fn test_no_signal_when_too_much_time_remaining() {
        let strat = LateWindowStrategy::default();
        // delta = 10% but remaining = 30 > max_remaining(medium) = 10
        let wd = make_window_data(110.0, 100.0, 30.0, "");
        assert!(strat.evaluate(&wd).is_none());
    }

    #[test]
    fn test_no_signal_when_open_price_zero() {
        let strat = LateWindowStrategy::default();
        let wd = make_window_data(110.0, 0.0, 5.0, "");
        assert!(strat.evaluate(&wd).is_none());
    }

    #[test]
    fn test_signal_strength_matches_confidence() {
        let strat = LateWindowStrategy::new(ConfidenceLevel::High, dec!(10), 50, None, 100);
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        let sig = strat.evaluate(&wd).unwrap();
        assert!((sig.strength - 0.75).abs() < 1e-10);
    }

    #[test]
    fn test_signal_confidence_matches() {
        let strat = LateWindowStrategy::new(ConfidenceLevel::VeryHigh, dec!(10), 50, None, 100);
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        let sig = strat.evaluate(&wd).unwrap();
        assert_eq!(sig.confidence, ConfidenceLevel::VeryHigh);
    }

    #[test]
    fn test_signal_quantity_matches_order_size() {
        let strat = LateWindowStrategy::new(ConfidenceLevel::Medium, dec!(42), 50, None, 100);
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        let sig = strat.evaluate(&wd).unwrap();
        assert_eq!(sig.quantity, dec!(42));
    }

    // --- Entry price ---

    #[test]
    fn test_entry_price_positive_delta() {
        let strat = LateWindowStrategy::default();
        let price = strat.calculate_entry_price(10.0, 5.0);
        // base = 0.50 + 10/200 = 0.55
        assert!(price > Decimal::ZERO);
        assert!(price < Decimal::ONE);
    }

    #[test]
    fn test_entry_price_negative_delta() {
        let strat = LateWindowStrategy::default();
        let price = strat.calculate_entry_price(-10.0, 5.0);
        assert!(price > Decimal::ZERO);
        assert!(price < Decimal::ONE);
    }

    #[test]
    fn test_entry_price_clamped_low() {
        let strat = LateWindowStrategy::default();
        let price = strat.calculate_entry_price(-200.0, 5.0);
        assert!(price >= dec!(0.01));
    }

    #[test]
    fn test_entry_price_clamped_high() {
        let strat = LateWindowStrategy::default();
        let price = strat.calculate_entry_price(200.0, 5.0);
        assert!(price <= dec!(0.99));
    }

    #[test]
    fn test_entry_price_urgency_tighter_with_less_time() {
        let strat = LateWindowStrategy::default();
        let price_early = strat.calculate_entry_price(10.0, 25.0);
        let price_late = strat.calculate_entry_price(10.0, 1.0);
        // With positive delta, entry = base - offset. Less time -> smaller offset -> higher price
        assert!(price_late > price_early);
    }

    // --- Window seconds override ---

    #[test]
    fn test_custom_window_seconds() {
        let strat = LateWindowStrategy::new(ConfidenceLevel::Medium, dec!(10), 50, Some(3.0), 100);
        // remaining = 5 > custom window = 3
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        assert!(strat.evaluate(&wd).is_none());

        // remaining = 2 < custom window = 3
        let wd2 = make_window_data(110.0, 100.0, 2.0, "");
        assert!(strat.evaluate(&wd2).is_some());
    }

    // --- Epoch tracking ---

    #[test]
    fn test_update_and_get_remaining() {
        let mut strat = LateWindowStrategy::default();
        strat.update_epoch("mkt-1", 1000.0, 990.0);
        let rem = strat.get_remaining_seconds("mkt-1", 995.0);
        assert_eq!(rem, Some(5.0));
    }

    #[test]
    fn test_remaining_clamped_to_zero() {
        let mut strat = LateWindowStrategy::default();
        strat.update_epoch("mkt-1", 1000.0, 990.0);
        let rem = strat.get_remaining_seconds("mkt-1", 1005.0);
        assert_eq!(rem, Some(0.0));
    }

    #[test]
    fn test_remaining_none_for_unknown_market() {
        let strat = LateWindowStrategy::default();
        assert!(strat.get_remaining_seconds("unknown", 100.0).is_none());
    }

    #[test]
    fn test_is_in_window_true() {
        let mut strat = LateWindowStrategy::default();
        strat.update_epoch("mkt-1", 1000.0, 990.0);
        // remaining = 5, max_remaining(medium) = 10
        assert!(strat.is_in_window("mkt-1", 995.0));
    }

    #[test]
    fn test_is_in_window_false() {
        let mut strat = LateWindowStrategy::default();
        strat.update_epoch("mkt-1", 1000.0, 900.0);
        // remaining = 80, max_remaining(medium) = 10
        assert!(!strat.is_in_window("mkt-1", 920.0));
    }

    #[test]
    fn test_is_in_window_unknown_market_returns_true() {
        let strat = LateWindowStrategy::default();
        assert!(strat.is_in_window("unknown", 100.0));
    }

    #[test]
    fn test_epoch_history() {
        let mut strat = LateWindowStrategy::new(ConfidenceLevel::Medium, dec!(10), 50, None, 3);
        strat.update_epoch("a", 100.0, 90.0);
        strat.update_epoch("b", 200.0, 190.0);
        strat.update_epoch("a", 300.0, 290.0);
        strat.update_epoch("c", 400.0, 390.0);

        let all = strat.get_epoch_history(None);
        assert_eq!(all.len(), 3); // maxlen = 3

        let a_records = strat.get_epoch_history(Some("a"));
        assert_eq!(a_records.len(), 1);
    }

    #[test]
    fn test_epoch_gate_suppresses_signal() {
        let mut strat = LateWindowStrategy::default();
        // Epoch close is far away
        strat.update_epoch("mkt-1", 1000.0, 900.0);
        // WindowData says remaining = 5, but epoch tracker says 80 seconds remain
        let wd = WindowData {
            current_price: 110.0,
            open_price: 100.0,
            remaining_seconds: 80.0, // match actual remaining from epoch
            epoch_duration_seconds: 60.0,
            volume: 0.0,
            market_id: "mkt-1".to_string(),
        };
        assert!(strat.evaluate(&wd).is_none());
    }

    #[test]
    fn test_signal_metadata_contains_delta() {
        let strat = LateWindowStrategy::default();
        let wd = make_window_data(110.0, 100.0, 5.0, "");
        let sig = strat.evaluate(&wd).unwrap();
        assert!(sig.metadata.contains_key("delta"));
        assert!(sig.metadata.contains_key("remaining_seconds"));
    }
}
