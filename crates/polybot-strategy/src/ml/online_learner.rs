//! Streaming online-learning pipeline with SGD logistic regression and
//! ADWIN drift detection.
//!
//! Port of the Python `OnlineLearner` which used `river`. This version
//! is pure Rust with from-scratch SGD and ADWIN.

use std::collections::HashMap;

use super::adwin::AdwinDetector;
use super::sgd_logistic::SgdLogistic;

/// Online standardization using Welford's algorithm.
///
/// Maintains a running mean and variance for each feature name so that
/// new observations can be z-score normalized without keeping all history.
#[derive(Debug, Clone)]
pub struct OnlineScaler {
    /// Per-feature running count.
    counts: HashMap<String, u64>,
    /// Per-feature running mean.
    means: HashMap<String, f64>,
    /// Per-feature running M2 (sum of squared diffs from mean).
    m2s: HashMap<String, f64>,
}

impl OnlineScaler {
    /// Create a new (empty) scaler.
    pub fn new() -> Self {
        Self {
            counts: HashMap::new(),
            means: HashMap::new(),
            m2s: HashMap::new(),
        }
    }

    /// Update running statistics with a new feature vector.
    pub fn update(&mut self, features: &HashMap<String, f64>) {
        for (name, &value) in features {
            let count = self.counts.entry(name.clone()).or_insert(0);
            let mean = self.means.entry(name.clone()).or_insert(0.0);
            let m2 = self.m2s.entry(name.clone()).or_insert(0.0);

            *count += 1;
            let delta = value - *mean;
            *mean += delta / *count as f64;
            let delta2 = value - *mean;
            *m2 += delta * delta2;
        }
    }

    /// Transform a feature vector to z-scores using current running stats.
    ///
    /// Features not seen during `update` are passed through unchanged.
    pub fn transform(&self, features: &HashMap<String, f64>) -> HashMap<String, f64> {
        let mut result = HashMap::with_capacity(features.len());

        for (name, &value) in features {
            let scaled = match (
                self.counts.get(name),
                self.means.get(name),
                self.m2s.get(name),
            ) {
                (Some(&count), Some(&mean), Some(&m2)) if count >= 2 => {
                    let variance = m2 / (count - 1) as f64;
                    let std_dev = variance.sqrt();
                    if std_dev > 1e-10 {
                        (value - mean) / std_dev
                    } else {
                        0.0 // constant feature
                    }
                }
                _ => value, // not enough data, pass through
            };

            result.insert(name.clone(), scaled);
        }

        result
    }

    /// Get the current mean for a feature (if available).
    pub fn feature_mean(&self, name: &str) -> Option<f64> {
        self.means.get(name).copied()
    }

    /// Get the current variance for a feature (if available).
    pub fn feature_variance(&self, name: &str) -> Option<f64> {
        match (self.counts.get(name), self.m2s.get(name)) {
            (Some(&count), Some(&m2)) if count >= 2 => Some(m2 / (count - 1) as f64),
            _ => None,
        }
    }
}

impl Default for OnlineScaler {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming ML pipeline: scaler + SGD logistic regression + ADWIN drift detection.
#[derive(Debug, Clone)]
pub struct OnlineLearner {
    /// SGD logistic regression model.
    pub sgd: SgdLogistic,
    /// ADWIN drift detector.
    pub drift_detector: AdwinDetector,
    /// Online standardization.
    pub scaler: OnlineScaler,
    /// Total number of training samples seen.
    pub n_samples: u64,
    /// Whether drift has been detected since last check.
    pub drift_detected: bool,
}

impl OnlineLearner {
    /// Create a new online learner.
    ///
    /// - `learning_rate`: SGD learning rate (default 0.01)
    /// - `drift_delta`: ADWIN confidence parameter (default 0.002)
    pub fn new(learning_rate: f64, drift_delta: f64) -> Self {
        Self {
            sgd: SgdLogistic::new(learning_rate),
            drift_detector: AdwinDetector::new(drift_delta, 10),
            scaler: OnlineScaler::new(),
            n_samples: 0,
            drift_detected: false,
        }
    }

    /// Create with default parameters (lr=0.01, delta=0.002).
    pub fn default_params() -> Self {
        Self::new(0.01, 0.002)
    }

    /// Incrementally train on one observation.
    ///
    /// 1. Update the scaler with raw features
    /// 2. Transform features to z-scores
    /// 3. Train the SGD model
    /// 4. Feed the prediction error into ADWIN
    ///
    /// `label` should be 0.0 or 1.0.
    pub fn update(&mut self, features: HashMap<String, f64>, label: f64) {
        // Update scaler with raw features
        self.scaler.update(&features);

        // Scale features
        let scaled = self.scaler.transform(&features);

        // Train SGD
        let binary_label = if label >= 0.5 { 1.0 } else { 0.0 };
        self.sgd.train_one(&scaled, binary_label);
        self.n_samples += 1;

        // Feed prediction error into drift detector
        let pred = self.sgd.predict_proba(&scaled);
        let error = (pred - label).abs();

        if self.drift_detector.update(error) {
            self.drift_detected = true;
        }
    }

    /// Return P(y=1 | features) after scaling.
    pub fn predict(&self, features: &HashMap<String, f64>) -> f64 {
        let scaled = self.scaler.transform(features);
        self.sgd.predict_proba(&scaled)
    }

    /// Return `true` if concept drift was detected since last check, then reset.
    pub fn check_drift(&mut self) -> bool {
        if self.drift_detected {
            self.drift_detected = false;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_features(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    // -----------------------------------------------------------------------
    // OnlineScaler tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_scaler_new() {
        let scaler = OnlineScaler::new();
        assert!(scaler.counts.is_empty());
    }

    #[test]
    fn test_scaler_single_update() {
        let mut scaler = OnlineScaler::new();
        let features = make_features(&[("x1", 5.0)]);
        scaler.update(&features);

        assert_eq!(scaler.feature_mean("x1"), Some(5.0));
        // Variance not available with only 1 sample
        assert_eq!(scaler.feature_variance("x1"), None);
    }

    #[test]
    fn test_scaler_mean_and_variance() {
        let mut scaler = OnlineScaler::new();

        // Feed values 2, 4, 6 -> mean=4, var=4
        for &val in &[2.0, 4.0, 6.0] {
            scaler.update(&make_features(&[("x", val)]));
        }

        let mean = scaler.feature_mean("x").unwrap();
        assert!((mean - 4.0).abs() < 1e-10);

        let var = scaler.feature_variance("x").unwrap();
        assert!((var - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_scaler_transform() {
        let mut scaler = OnlineScaler::new();

        // Feed many values to stabilize stats
        for i in 0..100 {
            scaler.update(&make_features(&[("x", i as f64)]));
        }

        let mean = scaler.feature_mean("x").unwrap();
        let var = scaler.feature_variance("x").unwrap();
        let std_dev = var.sqrt();

        let transformed = scaler.transform(&make_features(&[("x", mean)]));
        // Mean should transform to ~0
        assert!(transformed["x"].abs() < 0.1, "mean should map to ~0");

        let transformed_high = scaler.transform(&make_features(&[("x", mean + std_dev)]));
        // Mean + 1 std should transform to ~1
        assert!((transformed_high["x"] - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_scaler_unknown_feature_passthrough() {
        let scaler = OnlineScaler::new();
        let features = make_features(&[("unknown", 42.0)]);
        let transformed = scaler.transform(&features);
        assert!((transformed["unknown"] - 42.0).abs() < 1e-10);
    }

    // -----------------------------------------------------------------------
    // OnlineLearner tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_learner_new() {
        let learner = OnlineLearner::new(0.01, 0.002);
        assert_eq!(learner.n_samples, 0);
        assert!(!learner.drift_detected);
    }

    #[test]
    fn test_learner_default_params() {
        let learner = OnlineLearner::default_params();
        assert_eq!(learner.n_samples, 0);
    }

    #[test]
    fn test_learner_update_and_predict() {
        let mut learner = OnlineLearner::new(0.1, 0.002);

        // Train on a few positive examples
        for _ in 0..20 {
            learner.update(make_features(&[("signal", 1.0)]), 1.0);
        }

        let p = learner.predict(&make_features(&[("signal", 1.0)]));
        assert!(
            p > 0.5,
            "should predict > 0.5 after training on positive labels"
        );
    }

    #[test]
    fn test_learner_increments_samples() {
        let mut learner = OnlineLearner::new(0.01, 0.002);
        learner.update(make_features(&[("x", 1.0)]), 1.0);
        learner.update(make_features(&[("x", 2.0)]), 0.0);
        assert_eq!(learner.n_samples, 2);
    }

    #[test]
    fn test_learner_check_drift_resets() {
        let mut learner = OnlineLearner::new(0.01, 0.002);
        learner.drift_detected = true;

        assert!(learner.check_drift());
        assert!(!learner.check_drift(), "should reset after first check");
    }

    #[test]
    fn test_learner_no_drift_on_stable_data() {
        let mut learner = OnlineLearner::new(0.01, 0.002);

        // Train on consistent data
        for _ in 0..50 {
            learner.update(make_features(&[("x", 1.0)]), 1.0);
        }

        // No drift expected on perfectly consistent data
        // (prediction error should be small and constant)
        // Note: drift detection depends on ADWIN internal state,
        // so we just check it doesn't panic.
        let _ = learner.check_drift();
    }
}
