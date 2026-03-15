//! SGD logistic regression from scratch.
//!
//! A streaming-friendly binary classifier that learns one sample at a time
//! via stochastic gradient descent on the logistic (cross-entropy) loss.

use std::collections::HashMap;

/// Stochastic gradient descent logistic regression.
///
/// Feature names are strings so the model gracefully handles sparse /
/// dynamically-appearing features (common in online learning).
#[derive(Debug, Clone)]
pub struct SgdLogistic {
    /// Feature name -> weight.
    pub weights: HashMap<String, f64>,
    /// Bias (intercept) term.
    pub bias: f64,
    /// Learning rate for SGD updates.
    pub learning_rate: f64,
}

/// Numerically stable sigmoid function.
#[inline]
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

impl SgdLogistic {
    /// Create a new SGD logistic regression model.
    pub fn new(learning_rate: f64) -> Self {
        Self {
            weights: HashMap::new(),
            bias: 0.0,
            learning_rate,
        }
    }

    /// Return P(y=1 | features) = sigmoid(w . x + b).
    pub fn predict_proba(&self, features: &HashMap<String, f64>) -> f64 {
        let z = self.raw_score(features);
        sigmoid(z)
    }

    /// Return the binary prediction (threshold 0.5).
    pub fn predict(&self, features: &HashMap<String, f64>) -> bool {
        self.predict_proba(features) >= 0.5
    }

    /// Perform a single SGD update step.
    ///
    /// `label` should be 0.0 or 1.0.
    pub fn train_one(&mut self, features: &HashMap<String, f64>, label: f64) {
        let pred = self.predict_proba(features);
        let error = pred - label;

        // Update each weight: w_i -= lr * error * x_i
        for (name, &value) in features {
            let w = self.weights.entry(name.clone()).or_insert(0.0);
            *w -= self.learning_rate * error * value;
        }

        // Update bias: b -= lr * error
        self.bias -= self.learning_rate * error;
    }

    /// Compute the raw linear score w . x + b (before sigmoid).
    fn raw_score(&self, features: &HashMap<String, f64>) -> f64 {
        let mut z = self.bias;
        for (name, &value) in features {
            if let Some(&w) = self.weights.get(name) {
                z += w * value;
            }
        }
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_features(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    #[test]
    fn test_sigmoid_zero() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_sigmoid_large_positive() {
        assert!((sigmoid(100.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sigmoid_large_negative() {
        assert!(sigmoid(-100.0).abs() < 1e-10);
    }

    #[test]
    fn test_sigmoid_symmetry() {
        for &z in &[-5.0, -1.0, 0.5, 2.0, 7.0] {
            let s = sigmoid(z);
            let s_neg = sigmoid(-z);
            assert!(
                (s + s_neg - 1.0).abs() < 1e-10,
                "sigmoid(z) + sigmoid(-z) should equal 1"
            );
        }
    }

    #[test]
    fn test_new_model_predicts_half() {
        let model = SgdLogistic::new(0.1);
        let features = make_features(&[("x1", 1.0), ("x2", 2.0)]);
        let p = model.predict_proba(&features);
        assert!(
            (p - 0.5).abs() < 1e-10,
            "untrained model should predict 0.5"
        );
    }

    #[test]
    fn test_train_one_moves_prediction() {
        let mut model = SgdLogistic::new(0.1);
        let features = make_features(&[("x1", 1.0)]);

        let p_before = model.predict_proba(&features);
        model.train_one(&features, 1.0);
        let p_after = model.predict_proba(&features);

        assert!(
            p_after > p_before,
            "training toward label=1 should increase prediction"
        );
    }

    #[test]
    fn test_train_toward_zero() {
        let mut model = SgdLogistic::new(0.1);
        let features = make_features(&[("x1", 1.0)]);

        model.train_one(&features, 0.0);
        let p = model.predict_proba(&features);
        assert!(
            p < 0.5,
            "training toward label=0 should decrease prediction below 0.5"
        );
    }

    #[test]
    fn test_predict_binary() {
        let mut model = SgdLogistic::new(0.5);
        let features = make_features(&[("x1", 1.0)]);

        // Train heavily toward 1
        for _ in 0..50 {
            model.train_one(&features, 1.0);
        }
        assert!(
            model.predict(&features),
            "should predict true after training toward 1"
        );
    }

    #[test]
    fn test_learns_xor_like_partially() {
        // Logistic regression cannot learn XOR perfectly, but it should still
        // converge to something reasonable and not panic.
        let mut model = SgdLogistic::new(0.1);
        let data = [
            (make_features(&[("x1", 0.0), ("x2", 0.0)]), 0.0),
            (make_features(&[("x1", 1.0), ("x2", 0.0)]), 1.0),
            (make_features(&[("x1", 0.0), ("x2", 1.0)]), 1.0),
            (make_features(&[("x1", 1.0), ("x2", 1.0)]), 0.0),
        ];

        for _ in 0..100 {
            for (feats, label) in &data {
                model.train_one(feats, *label);
            }
        }
        // Just check it runs without panicking; predictions will be ~0.5.
        let p = model.predict_proba(&data[0].0);
        assert!(p >= 0.0 && p <= 1.0);
    }

    #[test]
    fn test_learns_linearly_separable() {
        let mut model = SgdLogistic::new(0.5);

        // Positive examples: high x1
        let pos = make_features(&[("x1", 3.0)]);
        // Negative examples: low x1
        let neg = make_features(&[("x1", -3.0)]);

        for _ in 0..100 {
            model.train_one(&pos, 1.0);
            model.train_one(&neg, 0.0);
        }

        assert!(
            model.predict_proba(&pos) > 0.9,
            "should be confident positive"
        );
        assert!(
            model.predict_proba(&neg) < 0.1,
            "should be confident negative"
        );
    }

    #[test]
    fn test_empty_features() {
        let mut model = SgdLogistic::new(0.1);
        let features = HashMap::new();

        let p = model.predict_proba(&features);
        assert!((p - 0.5).abs() < 1e-10);

        model.train_one(&features, 1.0);
        // Only bias should change
        assert!(model.weights.is_empty());
        assert!(model.bias > 0.0);
    }
}
