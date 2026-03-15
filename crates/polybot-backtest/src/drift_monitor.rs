//! Concept and data drift monitoring — PSI and ADWIN.
//!
//! - **PSI** (Population Stability Index) compares a reference distribution
//!   to a current distribution.
//! - **ADWIN** (Adaptive Windowing, Bifet & Gavalda 2007) detects concept
//!   drift in a streaming fashion.

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

// PSI thresholds
const PSI_GREEN: f64 = 0.10;
const PSI_YELLOW: f64 = 0.25;

// ---------------------------------------------------------------------------
// PSI level
// ---------------------------------------------------------------------------

/// PSI severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PsiLevel {
    /// PSI < 0.10 — no significant shift.
    Green,
    /// 0.10 <= PSI < 0.25 — moderate shift (investigate).
    Yellow,
    /// PSI >= 0.25 — significant shift (retrain).
    Red,
}

// ---------------------------------------------------------------------------
// Drift monitor (PSI)
// ---------------------------------------------------------------------------

/// Monitors data drift using the Population Stability Index.
#[derive(Debug, Clone)]
pub struct DriftMonitor {
    /// Number of bins for the PSI histogram.
    pub n_bins: usize,
}

impl DriftMonitor {
    pub fn new(n_bins: usize) -> Self {
        Self { n_bins }
    }

    /// Compute PSI between a reference distribution and a current distribution.
    ///
    /// Returns `(psi_value, severity_level)`.
    ///
    /// # Interpretation
    /// - PSI < 0.10: no significant shift
    /// - 0.10 <= PSI < 0.25: moderate shift (investigate)
    /// - PSI >= 0.25: significant shift (retrain)
    pub fn calculate_psi(&self, reference: &[f64], current: &[f64]) -> (f64, PsiLevel) {
        if reference.is_empty() || current.is_empty() {
            return (0.0, PsiLevel::Green);
        }

        // Build bin edges from reference distribution using percentiles
        let breakpoints = percentile_breakpoints(reference, self.n_bins);

        // Count observations in each bin
        let ref_counts = histogram_counts(reference, &breakpoints);
        let cur_counts = histogram_counts(current, &breakpoints);

        let ref_total: f64 = ref_counts.iter().sum();
        let cur_total: f64 = cur_counts.iter().sum();

        if ref_total == 0.0 || cur_total == 0.0 {
            return (0.0, PsiLevel::Green);
        }

        // Compute PSI with epsilon to avoid log(0)
        let eps = 1e-8;
        let mut psi = 0.0_f64;

        for i in 0..ref_counts.len() {
            let ref_prop = ref_counts[i] / ref_total + eps;
            let cur_prop = cur_counts[i] / cur_total + eps;
            psi += (cur_prop - ref_prop) * (cur_prop / ref_prop).ln();
        }

        psi = psi.max(0.0);

        let level = if psi >= PSI_YELLOW {
            PsiLevel::Red
        } else if psi >= PSI_GREEN {
            PsiLevel::Yellow
        } else {
            PsiLevel::Green
        };

        info!(
            psi = format!("{:.6}", psi),
            level = ?level,
            "drift.psi"
        );

        (psi, level)
    }
}

impl Default for DriftMonitor {
    fn default() -> Self {
        Self { n_bins: 10 }
    }
}

// ---------------------------------------------------------------------------
// ADWIN detector (Bifet & Gavalda 2007)
// ---------------------------------------------------------------------------

/// ADWIN (ADaptive WINdowing) drift detector.
///
/// Maintains a variable-length window of recent values. When adding a new
/// value, it checks all possible cuts of the window. If the difference in
/// means between the two sub-windows exceeds a threshold based on the
/// Hoeffding bound, the window is shrunk by dropping the older portion.
///
/// Reference: Bifet & Gavalda, "Learning from Time-Changing Data with
/// Adaptive Windowing", SDM 2007.
#[derive(Debug, Clone)]
pub struct AdwinDetector {
    /// Confidence parameter (lower = more sensitive).
    delta: f64,
    /// Minimum sub-window size before checking for drift.
    min_window_size: usize,
    /// The data window.
    window: Vec<f64>,
    /// Running sum of the full window.
    total_sum: f64,
    /// Running sum of squares of the full window.
    total_sum_sq: f64,
}

impl AdwinDetector {
    /// Create a new ADWIN detector.
    ///
    /// # Arguments
    /// * `delta` — confidence parameter (typical: 0.002). Lower values
    ///   make the detector less sensitive (fewer false alarms).
    /// * `min_window_size` — minimum number of observations in each
    ///   sub-window before drift can be detected.
    pub fn new(delta: f64, min_window_size: usize) -> Self {
        Self {
            delta,
            min_window_size: min_window_size.max(1),
            window: Vec::new(),
            total_sum: 0.0,
            total_sum_sq: 0.0,
        }
    }

    /// Add a new observation and check for drift.
    ///
    /// Returns `true` if drift was detected (and the window was shrunk).
    pub fn update(&mut self, value: f64) -> bool {
        self.window.push(value);
        self.total_sum += value;
        self.total_sum_sq += value * value;

        if self.window.len() < 2 * self.min_window_size {
            return false;
        }

        // Check all possible cuts of the window
        // We iterate from the oldest cut to find the best split point
        let n = self.window.len();
        let mut left_sum = 0.0;

        for cut in self.min_window_size..=(n - self.min_window_size) {
            left_sum += self.window[cut - 1];

            let n_left = cut as f64;
            let n_right = (n - cut) as f64;

            let mean_left = left_sum / n_left;
            let mean_right = (self.total_sum - left_sum) / n_right;

            let diff = (mean_left - mean_right).abs();

            // Hoeffding-style bound
            // epsilon = sqrt((1 / (2 * m)) * ln(4 * n / delta))
            // where m = harmonic mean of n_left and n_right
            let m = 2.0 * n_left * n_right / (n_left + n_right);
            let bound_arg = (4.0 * n as f64 / self.delta).ln() / (2.0 * m);
            if bound_arg <= 0.0 {
                continue;
            }
            let epsilon = bound_arg.sqrt();

            if diff >= epsilon {
                // Drift detected — shrink window by removing the left part
                self.window = self.window[cut..].to_vec();
                self.total_sum = self.window.iter().sum();
                self.total_sum_sq = self.window.iter().map(|x| x * x).sum();

                warn!(
                    cut,
                    diff = format!("{:.6}", diff),
                    epsilon = format!("{:.6}", epsilon),
                    new_window_size = self.window.len(),
                    "drift.adwin_detected"
                );

                return true;
            }
        }

        false
    }

    /// Reset the detector, clearing all accumulated data.
    pub fn reset(&mut self) {
        self.window.clear();
        self.total_sum = 0.0;
        self.total_sum_sq = 0.0;
    }

    /// Mean of the current window.
    pub fn mean(&self) -> f64 {
        if self.window.is_empty() {
            return 0.0;
        }
        self.total_sum / self.window.len() as f64
    }

    /// Variance of the current window (population variance).
    pub fn variance(&self) -> f64 {
        if self.window.len() < 2 {
            return 0.0;
        }
        let n = self.window.len() as f64;
        let mean = self.total_sum / n;
        self.total_sum_sq / n - mean * mean
    }

    /// Current window size.
    pub fn window_size(&self) -> usize {
        self.window.len()
    }
}

impl Default for AdwinDetector {
    fn default() -> Self {
        Self::new(0.002, 5)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Compute breakpoints using percentiles of the data.
fn percentile_breakpoints(data: &[f64], n_bins: usize) -> Vec<f64> {
    let mut sorted: Vec<f64> = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut breakpoints = Vec::with_capacity(n_bins + 1);
    breakpoints.push(f64::NEG_INFINITY);

    for i in 1..n_bins {
        let frac = i as f64 / n_bins as f64;
        let idx = (frac * (sorted.len() - 1) as f64).round() as usize;
        let idx = idx.min(sorted.len() - 1);
        breakpoints.push(sorted[idx]);
    }

    breakpoints.push(f64::INFINITY);
    breakpoints
}

/// Count observations falling into each bin defined by breakpoints.
fn histogram_counts(data: &[f64], breakpoints: &[f64]) -> Vec<f64> {
    let n_bins = breakpoints.len() - 1;
    let mut counts = vec![0.0_f64; n_bins];

    for &val in data {
        // Find which bin this value falls into
        let mut bin = n_bins - 1;
        for (i, bp) in breakpoints.iter().enumerate().skip(1) {
            if val < *bp {
                bin = i - 1;
                break;
            }
        }
        counts[bin] += 1.0;
    }

    counts
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- DriftMonitor (PSI) ---

    #[test]
    fn test_psi_identical_distributions() {
        let monitor = DriftMonitor::new(10);
        let data: Vec<f64> = (0..100).map(|i| i as f64 / 100.0).collect();
        let (psi, level) = monitor.calculate_psi(&data, &data);
        assert!(
            psi < 0.01,
            "Identical distributions should have PSI ~0: {psi}"
        );
        assert_eq!(level, PsiLevel::Green);
    }

    #[test]
    fn test_psi_similar_distributions() {
        let monitor = DriftMonitor::new(10);
        let ref_data: Vec<f64> = (0..200).map(|i| i as f64 / 200.0).collect();
        let cur_data: Vec<f64> = (0..200).map(|i| (i as f64 + 5.0) / 200.0).collect();
        let (psi, level) = monitor.calculate_psi(&ref_data, &cur_data);
        assert!(
            psi < PSI_YELLOW,
            "Similar distributions should have small PSI: {psi}"
        );
        assert!(level == PsiLevel::Green || level == PsiLevel::Yellow);
    }

    #[test]
    fn test_psi_shifted_distribution() {
        let monitor = DriftMonitor::new(10);
        let ref_data: Vec<f64> = (0..200).map(|i| i as f64 / 200.0).collect();
        let cur_data: Vec<f64> = (0..200).map(|i| (i as f64 / 200.0) + 2.0).collect();
        let (psi, _level) = monitor.calculate_psi(&ref_data, &cur_data);
        assert!(
            psi > PSI_GREEN,
            "Shifted distribution should have high PSI: {psi}"
        );
    }

    #[test]
    fn test_psi_empty_reference() {
        let monitor = DriftMonitor::default();
        let (psi, level) = monitor.calculate_psi(&[], &[1.0, 2.0, 3.0]);
        assert_eq!(psi, 0.0);
        assert_eq!(level, PsiLevel::Green);
    }

    #[test]
    fn test_psi_empty_current() {
        let monitor = DriftMonitor::default();
        let (psi, level) = monitor.calculate_psi(&[1.0, 2.0, 3.0], &[]);
        assert_eq!(psi, 0.0);
        assert_eq!(level, PsiLevel::Green);
    }

    #[test]
    fn test_psi_custom_bins() {
        let monitor = DriftMonitor::new(5);
        let data: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let (psi, _) = monitor.calculate_psi(&data, &data);
        assert!(psi < 0.01);
    }

    // --- AdwinDetector ---

    #[test]
    fn test_adwin_no_drift_stationary() {
        let mut detector = AdwinDetector::new(0.002, 5);
        let mut any_drift = false;
        // Stationary series — all values around 0.5
        for _ in 0..100 {
            if detector.update(0.5) {
                any_drift = true;
            }
        }
        assert!(!any_drift, "Stationary series should not trigger drift");
    }

    #[test]
    fn test_adwin_detects_mean_shift() {
        let mut detector = AdwinDetector::new(0.002, 5);
        let mut drift_detected = false;

        // Feed stationary values, then shift
        for _ in 0..50 {
            detector.update(0.0);
        }
        for _ in 0..50 {
            if detector.update(10.0) {
                drift_detected = true;
                break;
            }
        }
        assert!(drift_detected, "ADWIN should detect a large mean shift");
    }

    #[test]
    fn test_adwin_window_shrinks_on_drift() {
        let mut detector = AdwinDetector::new(0.002, 5);

        for _ in 0..30 {
            detector.update(0.0);
        }
        let size_before = detector.window_size();
        assert_eq!(size_before, 30);

        // Shift to trigger drift
        for _ in 0..20 {
            if detector.update(100.0) {
                break;
            }
        }
        assert!(
            detector.window_size() < size_before + 20,
            "Window should shrink after drift detection"
        );
    }

    #[test]
    fn test_adwin_reset() {
        let mut detector = AdwinDetector::new(0.002, 5);
        for _ in 0..20 {
            detector.update(1.0);
        }
        assert!(detector.window_size() > 0);
        detector.reset();
        assert_eq!(detector.window_size(), 0);
        assert_eq!(detector.mean(), 0.0);
    }

    #[test]
    fn test_adwin_mean() {
        let mut detector = AdwinDetector::new(0.002, 5);
        detector.update(2.0);
        detector.update(4.0);
        detector.update(6.0);
        assert!((detector.mean() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_adwin_variance() {
        let mut detector = AdwinDetector::new(0.002, 5);
        for v in &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            detector.update(*v);
        }
        // Population variance of [2,4,4,4,5,5,7,9] = 4.0
        let var = detector.variance();
        assert!(
            (var - 4.0).abs() < 0.1,
            "Variance should be ~4.0, got {var}"
        );
    }

    #[test]
    fn test_adwin_window_size() {
        let mut detector = AdwinDetector::new(0.002, 5);
        assert_eq!(detector.window_size(), 0);
        detector.update(1.0);
        assert_eq!(detector.window_size(), 1);
        detector.update(2.0);
        assert_eq!(detector.window_size(), 2);
    }

    #[test]
    fn test_adwin_min_window_respected() {
        let mut detector = AdwinDetector::new(0.002, 10);
        // Feed fewer than 2*min_window values — should never detect drift
        for _ in 0..15 {
            assert!(!detector.update(1.0));
        }
    }

    #[test]
    fn test_adwin_default() {
        let detector = AdwinDetector::default();
        assert_eq!(detector.window_size(), 0);
        assert!((detector.delta - 0.002).abs() < 1e-10);
        assert_eq!(detector.min_window_size, 5);
    }

    #[test]
    fn test_adwin_gradual_drift() {
        let mut detector = AdwinDetector::new(0.01, 5);
        let mut drift_count = 0;
        for i in 0..200 {
            // Gradual drift: mean increases over time
            let val = (i as f64) / 20.0;
            if detector.update(val) {
                drift_count += 1;
            }
        }
        assert!(
            drift_count > 0,
            "Gradual drift should eventually be detected"
        );
    }

    // --- Helper functions ---

    #[test]
    fn test_percentile_breakpoints() {
        let data = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let bp = percentile_breakpoints(&data, 5);
        assert_eq!(bp.len(), 6); // n_bins + 1
        assert_eq!(bp[0], f64::NEG_INFINITY);
        assert_eq!(*bp.last().unwrap(), f64::INFINITY);
    }

    #[test]
    fn test_histogram_counts() {
        let breakpoints = vec![f64::NEG_INFINITY, 0.0, 5.0, f64::INFINITY];
        let data = vec![-1.0, 0.5, 1.0, 2.0, 5.0, 6.0, 10.0];
        let counts = histogram_counts(&data, &breakpoints);
        assert_eq!(counts.len(), 3);
        assert_eq!(counts[0], 1.0); // [-inf, 0)
        assert_eq!(counts[1], 3.0); // [0, 5)
        assert_eq!(counts[2], 3.0); // [5, inf)
    }

    #[test]
    fn test_histogram_counts_empty() {
        let breakpoints = vec![f64::NEG_INFINITY, 0.0, f64::INFINITY];
        let counts = histogram_counts(&[], &breakpoints);
        assert_eq!(counts, vec![0.0, 0.0]);
    }
}
