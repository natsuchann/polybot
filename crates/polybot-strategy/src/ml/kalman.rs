//! 2x2 Kalman filter for true probability estimation.
//!
//! Uses a two-dimensional state vector `[probability, drift]` to track
//! a latent true probability from noisy market-price observations.
//! The drift component captures the rate of change, giving the filter
//! predictive capability between observations.

/// 2x2 state Kalman filter for estimating true market probability.
///
/// State vector: `[probability, drift]`
/// - `probability`: estimated true probability
/// - `drift`: rate of change of probability per time unit
///
/// The transition model is:
///   p(t+dt) = p(t) + drift * dt
///   drift(t+dt) = drift(t)
///
/// Observations are noisy 1-D price readings.
#[derive(Debug, Clone)]
pub struct KalmanFilter {
    /// State vector: [probability, drift].
    pub state: [f64; 2],
    /// 2x2 error covariance matrix P.
    pub covariance: [[f64; 2]; 2],
    /// Process noise matrix Q.
    pub process_noise: [[f64; 2]; 2],
    /// Measurement noise R (scalar — 1D observation).
    pub measurement_noise: f64,
    /// State transition matrix F: [[1, dt], [0, 1]].
    /// The `dt` component is set during each predict step.
    pub transition: [[f64; 2]; 2],
}

impl KalmanFilter {
    /// Create a new Kalman filter.
    ///
    /// - `initial_prob`: initial probability estimate
    /// - `process_noise_q`: diagonal value for the process noise matrix
    /// - `measurement_noise_r`: observation noise variance
    pub fn new(initial_prob: f64, process_noise_q: f64, measurement_noise_r: f64) -> Self {
        Self {
            state: [initial_prob, 0.0],
            covariance: [[1.0, 0.0], [0.0, 1.0]],
            process_noise: [[process_noise_q, 0.0], [0.0, process_noise_q]],
            measurement_noise: measurement_noise_r,
            transition: [[1.0, 0.0], [0.0, 1.0]],
        }
    }

    /// Time-update (prediction) step.
    ///
    /// Advances the state by `dt` time units:
    /// - state = F * state
    /// - P = F * P * F^T + Q
    pub fn predict(&mut self, dt: f64) {
        // Build F = [[1, dt], [0, 1]]
        let f = [[1.0, dt], [0.0, 1.0]];
        self.transition = f;

        // state = F * state
        let new_s0 = f[0][0] * self.state[0] + f[0][1] * self.state[1];
        let new_s1 = f[1][0] * self.state[0] + f[1][1] * self.state[1];
        self.state = [new_s0, new_s1];

        // P = F * P * F^T + Q
        let p = self.covariance;
        // FP = F * P
        let fp = mat2_mul(&f, &p);
        // FP * F^T
        let ft = mat2_transpose(&f);
        let fpft = mat2_mul(&fp, &ft);

        self.covariance = mat2_add(&fpft, &self.process_noise);
    }

    /// Measurement-update (correction) step.
    ///
    /// Incorporates a new observation and returns the filtered probability estimate.
    ///
    /// - H = [1, 0] (we observe probability directly, not drift)
    /// - innovation = observation - H * state
    /// - S = H * P * H^T + R
    /// - K = P * H^T / S
    /// - state = state + K * innovation
    /// - P = (I - K*H) * P
    pub fn update(&mut self, observation: f64) -> f64 {
        // H = [1, 0]
        let h = [1.0, 0.0];

        // innovation = observation - H * state
        let predicted = h[0] * self.state[0] + h[1] * self.state[1];
        let innovation = observation - predicted;

        // S = H * P * H^T + R (scalar since H is 1x2 and observation is 1D)
        let p = self.covariance;
        let s = h[0] * (p[0][0] * h[0] + p[0][1] * h[1])
            + h[1] * (p[1][0] * h[0] + p[1][1] * h[1])
            + self.measurement_noise;

        if s.abs() < 1e-15 {
            return self.state[0];
        }

        // K = P * H^T / S (2x1 vector)
        let k = [
            (p[0][0] * h[0] + p[0][1] * h[1]) / s,
            (p[1][0] * h[0] + p[1][1] * h[1]) / s,
        ];

        // state = state + K * innovation
        self.state[0] += k[0] * innovation;
        self.state[1] += k[1] * innovation;

        // P = (I - K*H) * P
        // K*H is a 2x2 matrix
        let kh = [[k[0] * h[0], k[0] * h[1]], [k[1] * h[0], k[1] * h[1]]];
        let i_minus_kh = [[1.0 - kh[0][0], -kh[0][1]], [-kh[1][0], 1.0 - kh[1][1]]];
        self.covariance = mat2_mul(&i_minus_kh, &p);

        self.state[0]
    }

    /// Current probability estimate.
    pub fn estimate(&self) -> f64 {
        self.state[0]
    }

    /// Current estimate uncertainty (standard deviation).
    pub fn uncertainty(&self) -> f64 {
        self.covariance[0][0].abs().sqrt()
    }

    /// Estimated edge: `estimate - market_price`.
    pub fn edge(&self, market_price: f64) -> f64 {
        self.estimate() - market_price
    }
}

// -----------------------------------------------------------------------
// 2x2 matrix helpers
// -----------------------------------------------------------------------

/// Multiply two 2x2 matrices.
#[inline]
fn mat2_mul(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Transpose a 2x2 matrix.
#[inline]
fn mat2_transpose(a: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

/// Add two 2x2 matrices element-wise.
#[inline]
fn mat2_add(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_filter() {
        let kf = KalmanFilter::new(0.5, 0.01, 0.1);
        assert!((kf.estimate() - 0.5).abs() < 1e-10);
        assert!((kf.state[1] - 0.0).abs() < 1e-10); // drift starts at 0
    }

    #[test]
    fn test_predict_no_drift() {
        let mut kf = KalmanFilter::new(0.5, 0.01, 0.1);
        kf.predict(1.0);
        // With drift = 0, prediction should stay at 0.5
        assert!((kf.estimate() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_predict_with_drift() {
        let mut kf = KalmanFilter::new(0.5, 0.01, 0.1);
        kf.state[1] = 0.1; // set drift = 0.1 per unit time
        kf.predict(1.0);
        // p(t+1) = 0.5 + 0.1*1.0 = 0.6
        assert!((kf.estimate() - 0.6).abs() < 1e-10);
    }

    #[test]
    fn test_update_moves_toward_observation() {
        let mut kf = KalmanFilter::new(0.5, 0.01, 0.1);
        let est = kf.update(0.7);
        // Should move toward 0.7 from 0.5
        assert!(est > 0.5, "estimate should increase toward observation");
        assert!(est < 0.7, "estimate should not overshoot observation");
    }

    #[test]
    fn test_converges_to_constant() {
        let mut kf = KalmanFilter::new(0.5, 0.001, 0.1);
        // Feed the same observation repeatedly
        for _ in 0..100 {
            kf.predict(1.0);
            kf.update(0.8);
        }
        // Should converge close to 0.8
        assert!(
            (kf.estimate() - 0.8).abs() < 0.05,
            "should converge to 0.8, got {}",
            kf.estimate()
        );
    }

    #[test]
    fn test_uncertainty_decreases_with_observations() {
        let mut kf = KalmanFilter::new(0.5, 0.001, 0.1);
        let unc_before = kf.uncertainty();

        for _ in 0..10 {
            kf.predict(1.0);
            kf.update(0.6);
        }

        let unc_after = kf.uncertainty();
        assert!(
            unc_after < unc_before,
            "uncertainty should decrease with observations"
        );
    }

    #[test]
    fn test_edge_calculation() {
        let kf = KalmanFilter::new(0.6, 0.01, 0.1);
        let edge = kf.edge(0.5);
        assert!((edge - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_edge_negative() {
        let kf = KalmanFilter::new(0.4, 0.01, 0.1);
        let edge = kf.edge(0.5);
        assert!((edge - (-0.1)).abs() < 1e-10);
    }

    #[test]
    fn test_predict_then_update_cycle() {
        let mut kf = KalmanFilter::new(0.5, 0.01, 0.1);

        // Simulate a drifting probability
        let observations = [0.52, 0.55, 0.58, 0.60, 0.63];
        for &obs in &observations {
            kf.predict(1.0);
            kf.update(obs);
        }

        // Estimate should be close to the latest observations
        assert!(kf.estimate() > 0.55, "should track upward drift");
        // Drift component should be positive
        assert!(
            kf.state[1] > 0.0,
            "drift should be positive for increasing observations"
        );
    }

    #[test]
    fn test_high_measurement_noise_slow_tracking() {
        let mut kf_low_noise = KalmanFilter::new(0.5, 0.01, 0.01);
        let mut kf_high_noise = KalmanFilter::new(0.5, 0.01, 10.0);

        kf_low_noise.update(0.8);
        kf_high_noise.update(0.8);

        // Low noise filter should jump closer to observation
        let low_est = kf_low_noise.estimate();
        let high_est = kf_high_noise.estimate();
        assert!(
            (low_est - 0.8).abs() < (high_est - 0.8).abs(),
            "low noise should track faster: low={}, high={}",
            low_est,
            high_est
        );
    }

    #[test]
    fn test_mat2_mul_identity() {
        let i = [[1.0, 0.0], [0.0, 1.0]];
        let a = [[2.0, 3.0], [4.0, 5.0]];
        let result = mat2_mul(&i, &a);
        assert!((result[0][0] - 2.0).abs() < 1e-10);
        assert!((result[0][1] - 3.0).abs() < 1e-10);
        assert!((result[1][0] - 4.0).abs() < 1e-10);
        assert!((result[1][1] - 5.0).abs() < 1e-10);
    }
}
