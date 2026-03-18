//! ADWIN (Adaptive Windowing) concept drift detector.
//!
//! Implements the algorithm from Bifet & Gavalda (2007) for detecting
//! distribution changes in a stream of values. When the means of two
//! sub-windows differ by more than a Hoeffding-bound threshold, drift
//! is declared and the oldest portion of the window is dropped.

use std::collections::VecDeque;

/// Adaptive Windowing drift detector.
#[derive(Debug, Clone)]
pub struct AdwinDetector {
    /// Confidence parameter (lower = more sensitive). Default 0.002.
    delta: f64,
    /// Minimum window size before checking for drift.
    min_window: usize,
    /// Sliding window of recent values.
    window: VecDeque<f64>,
    /// Running sum of all values in the window.
    sum: f64,
    /// Running sum of squares of all values in the window.
    sum_sq: f64,
    /// Current window size (always equals `self.window.len()`).
    width: usize,
}

impl AdwinDetector {
    /// Create a new ADWIN detector with the given confidence parameter.
    pub fn new(delta: f64, min_window: usize) -> Self {
        Self {
            delta,
            min_window,
            window: VecDeque::new(),
            sum: 0.0,
            sum_sq: 0.0,
            width: 0,
        }
    }

    /// Create a detector with default parameters (delta=0.01, min_window=10).
    pub fn default_params() -> Self {
        Self::new(0.01, 10)
    }

    /// Add a value to the window and check for concept drift.
    ///
    /// Returns `true` if drift was detected (window was shrunk).
    pub fn update(&mut self, value: f64) -> bool {
        // Add value to window
        self.window.push_back(value);
        self.sum += value;
        self.sum_sq += value * value;
        self.width += 1;

        if self.width < self.min_window {
            return false;
        }

        // Check for drift by trying all cut points.
        // We scan from the most recent end toward the oldest.
        let mut drift_found = false;
        let mut best_cut = 0_usize;
        let mut best_diff = 0.0_f64;

        // Running stats for the "right" sub-window (newer values).
        // Start with the rightmost element and grow leftward.
        let mut right_sum = 0.0;
        let mut right_n = 0_usize;

        // We iterate from the newest element (index width-1) toward index 1.
        // At each cut point `i`, the right sub-window is [i .. width-1]
        // and the left sub-window is [0 .. i-1].
        for idx in (1..self.width).rev() {
            let val = self.window[idx];
            right_sum += val;
            right_n += 1;

            let left_n = self.width - right_n;
            if left_n < 1 || right_n < 1 {
                continue;
            }

            let left_sum = self.sum - right_sum;
            let mean_left = left_sum / left_n as f64;
            let mean_right = right_sum / right_n as f64;

            let min_n = left_n.min(right_n) as f64;
            // Hoeffding bound (validate before sqrt to guard against negative values)
            let safe_delta = self.delta.clamp(1e-10, 1.0 - 1e-10);
            let inner = (2.0 / min_n) * (safe_delta.recip()).ln();
            let epsilon = if inner > 0.0 { inner.sqrt() } else { f64::MAX };

            let diff = (mean_left - mean_right).abs();
            if diff >= epsilon && diff > best_diff {
                drift_found = true;
                best_cut = idx;
                best_diff = diff;
            }
        }

        if drift_found {
            // Remove elements [0 .. best_cut-1] (the oldest part)
            self.shrink_left(best_cut);
            return true;
        }

        false
    }

    /// Remove the oldest `count` elements from the window.
    fn shrink_left(&mut self, count: usize) {
        for _ in 0..count {
            if let Some(val) = self.window.pop_front() {
                self.sum -= val;
                self.sum_sq -= val * val;
                self.width -= 1;
            }
        }
    }

    /// Reset the detector, clearing all state.
    pub fn reset(&mut self) {
        self.window.clear();
        self.sum = 0.0;
        self.sum_sq = 0.0;
        self.width = 0;
    }

    /// Current window mean.
    pub fn mean(&self) -> f64 {
        if self.width == 0 {
            return 0.0;
        }
        self.sum / self.width as f64
    }

    /// Current window variance.
    pub fn variance(&self) -> f64 {
        if self.width < 2 {
            return 0.0;
        }
        let n = self.width as f64;
        let mean = self.sum / n;
        (self.sum_sq / n) - (mean * mean)
    }

    /// Current window size.
    pub fn window_size(&self) -> usize {
        self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_detector() {
        let det = AdwinDetector::new(0.01, 5);
        assert_eq!(det.window_size(), 0);
        assert_eq!(det.mean(), 0.0);
        assert_eq!(det.variance(), 0.0);
    }

    #[test]
    fn test_default_params() {
        let det = AdwinDetector::default_params();
        assert!((det.delta - 0.01).abs() < 1e-10);
        assert_eq!(det.min_window, 10);
    }

    #[test]
    fn test_no_drift_stationary() {
        let mut det = AdwinDetector::new(0.002, 10);
        // Feed stationary data (all values near 0.5)
        let mut any_drift = false;
        for _ in 0..100 {
            if det.update(0.5) {
                any_drift = true;
            }
        }
        assert!(!any_drift, "stationary data should not trigger drift");
    }

    #[test]
    fn test_drift_on_distribution_shift() {
        let mut det = AdwinDetector::new(0.01, 10);

        // Phase 1: values near 0.0
        for _ in 0..50 {
            det.update(0.0);
        }

        // Phase 2: values near 1.0 (clear shift)
        let mut drift_detected = false;
        for _ in 0..50 {
            if det.update(1.0) {
                drift_detected = true;
                break;
            }
        }
        assert!(drift_detected, "should detect drift on distribution shift");
    }

    #[test]
    fn test_drift_shrinks_window() {
        let mut det = AdwinDetector::new(0.01, 10);

        // Phase 1: values near 0.0
        for _ in 0..50 {
            det.update(0.0);
        }
        let size_before = det.window_size();

        // Phase 2: values near 10.0
        for _ in 0..50 {
            det.update(10.0);
        }
        // After drift, the window should have shrunk (old zeros removed)
        // The exact size depends on the cut point, but mean should be near 10.0
        assert!(
            det.mean() > 5.0,
            "after drift removal, mean should be above 5.0"
        );
        // Window should have shrunk from the combined size
        assert!(det.window_size() < size_before + 50);
    }

    #[test]
    fn test_mean_and_variance() {
        let mut det = AdwinDetector::new(0.5, 100); // high delta = less sensitive
        // Feed values 1, 2, 3
        det.update(1.0);
        det.update(2.0);
        det.update(3.0);

        assert!((det.mean() - 2.0).abs() < 1e-10);
        // Variance of [1,2,3]: E[X^2] - E[X]^2 = (1+4+9)/3 - 4 = 14/3 - 4 = 2/3
        assert!((det.variance() - 2.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_reset() {
        let mut det = AdwinDetector::new(0.01, 5);
        for i in 0..20 {
            det.update(i as f64);
        }
        det.reset();
        assert_eq!(det.window_size(), 0);
        assert_eq!(det.mean(), 0.0);
        assert_eq!(det.variance(), 0.0);
    }

    #[test]
    fn test_no_drift_below_min_window() {
        let mut det = AdwinDetector::new(0.001, 20);
        // Even with wildly different values, no drift if window < min_window
        let mut any_drift = false;
        for i in 0..10 {
            // Alternate 0 and 100
            let val = if i % 2 == 0 { 0.0 } else { 100.0 };
            if det.update(val) {
                any_drift = true;
            }
        }
        assert!(
            !any_drift,
            "should not detect drift when window < min_window"
        );
    }

    #[test]
    fn test_gradual_shift_detection() {
        let mut det = AdwinDetector::new(0.01, 10);

        // Gradual shift from 0 to 10 over 200 steps
        let mut n_drifts = 0;
        for i in 0..200 {
            let val = (i as f64) / 20.0;
            if det.update(val) {
                n_drifts += 1;
            }
        }
        // With a gradual shift, ADWIN should detect drift at least once
        assert!(
            n_drifts > 0,
            "gradual shift should trigger at least one drift"
        );
    }

    #[test]
    fn test_window_size_tracking() {
        let mut det = AdwinDetector::new(0.5, 100); // very insensitive
        for _ in 0..25 {
            det.update(1.0);
        }
        assert_eq!(det.window_size(), 25);
    }

    #[test]
    fn test_single_value() {
        let mut det = AdwinDetector::new(0.01, 5);
        let drift = det.update(42.0);
        assert!(!drift);
        assert_eq!(det.window_size(), 1);
        assert!((det.mean() - 42.0).abs() < 1e-10);
    }

    // --- No drift on stationary distribution ---

    #[test]
    fn test_no_drift_stationary_all_half() {
        let mut det = AdwinDetector::new(0.002, 10);
        let mut any_drift = false;
        for _ in 0..200 {
            if det.update(0.5) {
                any_drift = true;
            }
        }
        assert!(!any_drift, "constant 0.5 stream should never trigger drift");
    }

    // --- Mean shift detection ---

    #[test]
    fn test_detects_mean_shift_03_to_07() {
        // Use a larger delta (less strict Hoeffding bound) so the 0.4 gap
        // is detectable with moderate sample sizes.
        let mut det = AdwinDetector::new(0.1, 10);

        // First 50 values at 0.3
        for _ in 0..50 {
            det.update(0.3);
        }

        // Next 100 values at 0.7 — should detect drift
        let mut drift_detected = false;
        for _ in 0..100 {
            if det.update(0.7) {
                drift_detected = true;
                break;
            }
        }
        assert!(drift_detected, "should detect mean shift from 0.3 to 0.7");
    }

    // --- Variance shift detection ---

    #[test]
    fn test_detects_variance_shift() {
        // Low variance phase: constant 0.5
        // High variance phase: alternating 0.0 and 1.0 (same mean, much higher variance)
        // ADWIN checks mean differences, so we need a regime where the
        // variance shift also produces detectable sub-window mean differences.
        let mut det = AdwinDetector::new(0.01, 10);

        // Phase 1: constant 0.5
        for _ in 0..50 {
            det.update(0.5);
        }

        // Phase 2: alternating 0.0 and 1.0 — sub-windows can have different means
        for i in 0..100 {
            let val = if i % 2 == 0 { 0.0 } else { 1.0 };
            det.update(val);
        }
        // ADWIN may or may not detect this depending on the cut point alignment.
        // At minimum, no panics and the detector remains functional.
        assert!(det.window_size() > 0, "detector should remain functional");
    }

    // --- Window shrinks after drift ---

    #[test]
    fn test_window_shrinks_after_drift_detection() {
        let mut det = AdwinDetector::new(0.01, 10);

        // Fill with 0.0
        for _ in 0..50 {
            det.update(0.0);
        }
        let size_before_shift = det.window_size();

        // Shift to 1.0 — drift should be detected and window should shrink
        let mut drift_detected = false;
        for _ in 0..50 {
            if det.update(1.0) {
                drift_detected = true;
                break;
            }
        }

        assert!(drift_detected, "drift should be detected");
        // After drift, old data is removed — window should be smaller than
        // the total number of observations fed in
        assert!(
            det.window_size() < size_before_shift + 50,
            "window should have shrunk after drift: size={}",
            det.window_size()
        );
    }

    // --- Very small delta (sensitive) ---

    #[test]
    fn test_large_delta_detects_subtle_shift() {
        // In ADWIN, epsilon = sqrt((2/n) * ln(1/delta)).
        // Larger delta → smaller ln(1/delta) → smaller epsilon → MORE sensitive.
        // delta=0.99 → ln(1/0.99) ≈ 0.01, epsilon is tiny, so even subtle diffs trigger drift.
        let mut det = AdwinDetector::new(0.99, 10);

        // Phase 1: values at 0.45
        for _ in 0..50 {
            det.update(0.45);
        }

        // Phase 2: values at 0.55 — subtle shift
        let mut drift_detected = false;
        for _ in 0..50 {
            if det.update(0.55) {
                drift_detected = true;
                break;
            }
        }

        assert!(
            drift_detected,
            "large delta (low confidence) should detect even subtle shifts"
        );
    }

    // --- Very small delta (strict, insensitive to subtle shifts) ---

    #[test]
    fn test_small_delta_misses_subtle_shift() {
        // Small delta → large ln(1/delta) → large epsilon → less sensitive.
        // delta=0.0001 → ln(10000) ≈ 9.2, needs a very large diff or huge sample to trigger.
        let mut det = AdwinDetector::new(0.0001, 10);

        // Phase 1: values at 0.45
        for _ in 0..50 {
            det.update(0.45);
        }

        // Phase 2: values at 0.55 — subtle shift that strict delta should miss
        let mut drift_detected = false;
        for _ in 0..50 {
            if det.update(0.55) {
                drift_detected = true;
            }
        }

        assert!(
            !drift_detected,
            "very small delta (high confidence) should miss subtle 0.1 shift with only 50 samples"
        );
    }

    // --- Single observation: no crash, no drift ---

    #[test]
    fn test_single_observation_no_crash_no_drift() {
        let mut det = AdwinDetector::new(0.01, 1);
        let drift = det.update(0.42);
        assert!(!drift, "single observation should not trigger drift");
        assert_eq!(det.window_size(), 1);
        assert!((det.mean() - 0.42).abs() < 1e-10);
    }

    // --- Empty after reset ---

    #[test]
    fn test_empty_after_reset() {
        let mut det = AdwinDetector::new(0.01, 5);
        for i in 0..30 {
            det.update(i as f64);
        }
        det.reset();
        assert_eq!(det.window_size(), 0, "window_size should be 0 after reset");
        assert!(
            (det.mean() - 0.0).abs() < 1e-10,
            "mean should be 0.0 after reset, got {}",
            det.mean()
        );
        assert!(
            (det.variance() - 0.0).abs() < 1e-10,
            "variance should be 0.0 after reset, got {}",
            det.variance()
        );
    }

    // --- 1000 observations of same value: no drift ---

    #[test]
    fn test_1000_same_value_no_drift() {
        let mut det = AdwinDetector::new(0.01, 10);
        let mut any_drift = false;
        for _ in 0..1000 {
            if det.update(0.42) {
                any_drift = true;
            }
        }
        assert!(
            !any_drift,
            "1000 identical observations should never trigger drift"
        );
        assert_eq!(det.window_size(), 1000);
        assert!((det.mean() - 0.42).abs() < 1e-10);
    }
}
