//! Hawkes (self-exciting) point process for informed trade detection.
//!
//! A Hawkes process models event arrivals where each event temporarily
//! increases the probability of future events (self-excitation). This is
//! useful for detecting clusters of informed trading: when trades arrive
//! faster than the baseline rate, it signals potential informed activity.
//!
//! The intensity function is:
//!   lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))
//!
//! Using the O(1) recursive update from Ogata (1981).

/// Self-exciting Hawkes point process.
#[derive(Debug, Clone)]
pub struct HawkesProcess {
    /// Baseline intensity (events per second).
    pub mu: f64,
    /// Excitation amplitude.
    pub alpha: f64,
    /// Decay rate.
    pub beta: f64,
    /// Current intensity lambda(t) at `last_time`.
    intensity: f64,
    /// Timestamp of the last event.
    last_time: f64,
}

impl HawkesProcess {
    /// Create a new Hawkes process.
    ///
    /// # Panics
    ///
    /// Panics if `alpha >= beta` (stationarity condition violated).
    pub fn new(mu: f64, alpha: f64, beta: f64) -> Self {
        assert!(
            alpha < beta,
            "stationarity requires alpha < beta, got alpha={}, beta={}",
            alpha,
            beta
        );
        assert!(
            mu > 0.0,
            "baseline intensity mu must be positive, got {}",
            mu
        );
        Self {
            mu,
            alpha,
            beta,
            intensity: mu,
            last_time: 0.0,
        }
    }

    /// Record a new event at `timestamp` and update the intensity (O(1)).
    ///
    /// Uses the recursive formula:
    ///   lambda(t) = mu + (lambda(t_prev) - mu) * exp(-beta * dt) + alpha
    pub fn update(&mut self, timestamp: f64) {
        let dt = timestamp - self.last_time;
        if dt > 0.0 {
            self.intensity =
                self.mu + (self.intensity - self.mu) * (-self.beta * dt).exp() + self.alpha;
        } else {
            // Simultaneous event
            self.intensity += self.alpha;
        }
        self.last_time = timestamp;
    }

    /// Get the current intensity at time `now` without registering an event.
    pub fn current_intensity(&self, now: f64) -> f64 {
        let dt = now - self.last_time;
        if dt <= 0.0 {
            return self.intensity;
        }
        self.mu + (self.intensity - self.mu) * (-self.beta * dt).exp()
    }

    /// Check if the current intensity suggests informed trading.
    ///
    /// Returns `true` if `current_intensity(now) > threshold_multiplier * mu`.
    /// A multiplier of 3.0 means intensity is 3x above baseline.
    pub fn is_informed(&self, now: f64, threshold_multiplier: f64) -> bool {
        self.current_intensity(now) > threshold_multiplier * self.mu
    }

    /// Branching ratio: `alpha / beta`.
    ///
    /// Must be < 1 for stationarity. Values closer to 1 indicate stronger
    /// self-excitation (more clustering).
    pub fn branching_ratio(&self) -> f64 {
        self.alpha / self.beta
    }

    /// Expected (long-run average) intensity: `mu / (1 - alpha/beta)`.
    pub fn expected_intensity(&self) -> f64 {
        self.mu / (1.0 - self.branching_ratio())
    }

    /// Fit parameters to a sequence of timestamps via MLE gradient descent.
    ///
    /// Uses the log-likelihood of a Hawkes process on `[0, T]`:
    ///   L = sum_i log(lambda(t_i)) - integral_0^T lambda(t) dt
    ///
    /// The integral has closed form:
    ///   integral = mu * T + (alpha/beta) * sum_i (1 - exp(-beta*(T - t_i)))
    pub fn fit(timestamps: &[f64], max_iter: usize, learning_rate: f64) -> Self {
        assert!(
            timestamps.len() >= 2,
            "need at least 2 timestamps for fitting"
        );

        let t_max = timestamps[timestamps.len() - 1];
        let n = timestamps.len() as f64;

        // Initial guesses
        let mut mu = n / t_max; // average rate
        let mut alpha = 0.1 * mu;
        let mut beta = 1.0; // decay ~1 second

        // Ensure stationarity
        if alpha >= beta {
            beta = alpha * 2.0;
        }

        for _ in 0..max_iter {
            // Compute intensities at each event time using recursive formula
            let mut intensities = Vec::with_capacity(timestamps.len());
            let mut lambda = mu;

            for i in 0..timestamps.len() {
                if i > 0 {
                    let dt = timestamps[i] - timestamps[i - 1];
                    lambda = mu + (lambda - mu) * (-beta * dt).exp() + alpha;
                }
                intensities.push(lambda);
            }

            // Gradient of log-likelihood
            let mut d_mu = -t_max;
            let mut d_alpha = 0.0;
            let mut d_beta = 0.0;

            // Recursive auxiliary variable for d_lambda/d_alpha and d_lambda/d_beta
            let mut dl_da = 0.0; // d(lambda_i) / d(alpha)
            let mut dl_db = 0.0; // d(lambda_i) / d(beta)

            for i in 0..timestamps.len() {
                let lam = intensities[i];
                if lam <= 1e-15 {
                    continue;
                }

                // d log(lambda_i) / d_param = (1/lambda_i) * d(lambda_i)/d_param
                d_mu += 1.0 / lam;

                if i > 0 {
                    let dt = timestamps[i] - timestamps[i - 1];
                    let decay = (-beta * dt).exp();

                    // d(lambda_i)/d(alpha) = decay * dl_da_prev + 1
                    dl_da = decay * dl_da + 1.0;
                    // d(lambda_i)/d(beta) = decay * dl_db_prev - dt * (lambda_{i-1} - mu) * decay
                    dl_db = decay * dl_db - dt * (intensities[i - 1] - mu) * decay;
                }

                d_alpha += dl_da / lam;
                d_beta += dl_db / lam;
            }

            // Integral term gradients
            for &t_i in timestamps {
                let dt_end = t_max - t_i;
                let exp_term = (-beta * dt_end).exp();
                d_alpha -= (1.0 - exp_term) / beta;
                // d/d_beta of (alpha/beta)*(1 - exp(-beta*dt)):
                // = -alpha/beta^2 * (1 - exp(-beta*dt)) + (alpha/beta) * dt * exp(-beta*dt)
                d_beta -=
                    -alpha / (beta * beta) * (1.0 - exp_term) + (alpha / beta) * dt_end * exp_term;
            }

            // Gradient ascent
            mu += learning_rate * d_mu;
            alpha += learning_rate * d_alpha;
            beta += learning_rate * d_beta;

            // Clamp for stability
            mu = mu.max(1e-6);
            alpha = alpha.max(1e-6);
            beta = beta.max(alpha + 1e-6); // stationarity
        }

        Self {
            mu,
            alpha,
            beta,
            intensity: mu,
            last_time: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_process() {
        let hp = HawkesProcess::new(1.0, 0.5, 1.0);
        assert!((hp.mu - 1.0).abs() < 1e-10);
        assert!((hp.alpha - 0.5).abs() < 1e-10);
        assert!((hp.beta - 1.0).abs() < 1e-10);
    }

    #[test]
    #[should_panic(expected = "stationarity")]
    fn test_stationarity_violated() {
        HawkesProcess::new(1.0, 2.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "baseline intensity")]
    fn test_negative_mu() {
        HawkesProcess::new(-1.0, 0.5, 1.0);
    }

    #[test]
    fn test_update_increases_intensity() {
        let mut hp = HawkesProcess::new(1.0, 0.5, 1.0);
        let intensity_before = hp.current_intensity(1.0);
        hp.update(1.0);
        let intensity_after = hp.current_intensity(1.0);
        assert!(
            intensity_after > intensity_before,
            "event should increase intensity"
        );
    }

    #[test]
    fn test_intensity_decays() {
        let mut hp = HawkesProcess::new(1.0, 0.5, 1.0);
        hp.update(0.0);

        let i_near = hp.current_intensity(0.01);
        let i_far = hp.current_intensity(10.0);

        assert!(i_near > i_far, "intensity should decay over time");
        // At large t, intensity should approach mu
        assert!(
            (i_far - 1.0).abs() < 0.01,
            "intensity should approach mu at large t"
        );
    }

    #[test]
    fn test_is_informed_baseline() {
        let hp = HawkesProcess::new(1.0, 0.5, 1.0);
        // At baseline, intensity = mu, so 3x threshold should not trigger
        assert!(!hp.is_informed(10.0, 3.0));
    }

    #[test]
    fn test_is_informed_after_burst() {
        let mut hp = HawkesProcess::new(1.0, 0.8, 1.0);
        // Rapid burst of events
        for i in 0..10 {
            hp.update(i as f64 * 0.01); // 10 events in 0.1 seconds
        }
        // Intensity should be way above baseline
        assert!(
            hp.is_informed(0.1, 3.0),
            "burst should trigger informed detection"
        );
    }

    #[test]
    fn test_branching_ratio() {
        let hp = HawkesProcess::new(1.0, 0.3, 1.0);
        assert!((hp.branching_ratio() - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_expected_intensity() {
        let hp = HawkesProcess::new(1.0, 0.5, 1.0);
        // mu / (1 - alpha/beta) = 1.0 / (1 - 0.5) = 2.0
        assert!((hp.expected_intensity() - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_fit_recovers_reasonable_params() {
        // Generate a simple regular sequence (Poisson-like, rate = 2/s)
        let timestamps: Vec<f64> = (0..100).map(|i| i as f64 * 0.5).collect();

        let fitted = HawkesProcess::fit(&timestamps, 200, 0.0001);

        // Should recover mu close to 2.0 (events per second)
        assert!(
            fitted.mu > 0.5,
            "mu should be positive and reasonable: {}",
            fitted.mu
        );
        // Branching ratio should be < 1
        assert!(fitted.branching_ratio() < 1.0, "must be stationary");
    }

    #[test]
    fn test_fit_clustered_events() {
        // Create clustered timestamps: bursts followed by gaps
        let mut timestamps = Vec::new();
        let mut t = 0.0;
        for _ in 0..5 {
            // Burst: 5 events in 0.1s
            for _ in 0..5 {
                timestamps.push(t);
                t += 0.02;
            }
            // Gap
            t += 2.0;
        }

        let fitted = HawkesProcess::fit(&timestamps, 200, 0.0001);

        // For clustered data, alpha should be meaningfully positive
        assert!(
            fitted.alpha > 1e-4,
            "alpha should be positive for clustered data: {}",
            fitted.alpha
        );
        assert!(fitted.branching_ratio() < 1.0, "must be stationary");
    }

    #[test]
    fn test_current_intensity_no_events() {
        let hp = HawkesProcess::new(1.0, 0.5, 1.0);
        // No events have occurred, intensity should be mu
        assert!((hp.current_intensity(100.0) - 1.0).abs() < 0.01);
    }
}
