//! Price forecast abstraction layer.
//!
//! Port of `python/strategy/price_forecast.py`. Provides a trait-based
//! forecast interface with a built-in SMA forecaster and a placeholder
//! for external ONNX/Chronos-based inference.

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::models::ForecastResult;

// ---------------------------------------------------------------------------
// Forecaster — concrete types
// ---------------------------------------------------------------------------

/// Simple moving average forecaster.
///
/// A naive built-in forecaster that uses the SMA of the last `window`
/// observations as the point forecast, and `k` standard deviations
/// for the prediction interval.
#[derive(Debug, Clone)]
pub struct SimpleMovingAverageForecaster {
    /// Number of observations for the moving average window.
    pub window: usize,
    /// Number of standard deviations for confidence bands.
    pub k: f64,
}

impl SimpleMovingAverageForecaster {
    /// Create a new SMA forecaster.
    pub fn new(window: usize, k: f64) -> Self {
        Self { window, k }
    }

    /// Generate a price forecast from historical data.
    ///
    /// The forecast is constant at the SMA value, with bands at +/- k * std.
    pub fn forecast(&self, prices: &[f64], prediction_length: usize) -> ForecastResult {
        if prices.is_empty() || prediction_length == 0 {
            return ForecastResult {
                median: vec![],
                low: vec![],
                high: vec![],
                prediction_length: 0,
            };
        }

        let n = prices.len().min(self.window);
        let tail = &prices[prices.len() - n..];

        let mean = tail.iter().sum::<f64>() / n as f64;
        let variance = tail.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        let std_dev = variance.sqrt();

        let low_val = mean - self.k * std_dev;
        let high_val = mean + self.k * std_dev;

        ForecastResult {
            median: vec![mean; prediction_length],
            low: vec![low_val; prediction_length],
            high: vec![high_val; prediction_length],
            prediction_length,
        }
    }
}

// ---------------------------------------------------------------------------
// External forecaster (HTTP-based)
// ---------------------------------------------------------------------------

/// Configuration for an external HTTP-based forecaster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalForecasterConfig {
    /// Base URL of the forecast service (e.g. "http://localhost:8000").
    pub endpoint_url: String,
    /// Default prediction length.
    pub prediction_length: usize,
}

/// Calls an external HTTP endpoint for ONNX/Chronos-based inference.
#[derive(Debug, Clone)]
pub struct ExternalForecaster {
    pub config: ExternalForecasterConfig,
    client: reqwest::Client,
}

/// Request body sent to the external forecast service.
#[derive(Serialize)]
struct ForecastRequest {
    prices: Vec<f64>,
    prediction_length: usize,
}

impl ExternalForecaster {
    /// Create a new external forecaster.
    pub fn new(config: ExternalForecasterConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
        }
    }

    /// Request a forecast from the external service.
    pub async fn forecast(&self, prices: &[f64]) -> ForecastResult {
        self.forecast_with_length(prices, self.config.prediction_length)
            .await
    }

    /// Request a forecast with a specific prediction length.
    pub async fn forecast_with_length(
        &self,
        prices: &[f64],
        prediction_length: usize,
    ) -> ForecastResult {
        let body = ForecastRequest {
            prices: prices.to_vec(),
            prediction_length,
        };

        let url = format!("{}/forecast", self.config.endpoint_url);
        let response = self.client.post(&url).json(&body).send().await;

        match response {
            Ok(resp) => {
                if !resp.status().is_success() {
                    warn!(
                        status = %resp.status(),
                        "external_forecaster.http_error"
                    );
                    return empty_forecast();
                }
                match resp.json::<ForecastResult>().await {
                    Ok(result) => result,
                    Err(e) => {
                        warn!(error = %e, "external_forecaster.parse_error");
                        empty_forecast()
                    }
                }
            }
            Err(e) => {
                warn!(error = %e, "external_forecaster.request_error");
                empty_forecast()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Compute directional confidence from a forecast.
///
/// Returns a value in [-1.0, 1.0]. Positive means likely up,
/// negative means likely down. Magnitude indicates confidence strength.
pub fn directional_confidence(forecast: &ForecastResult, current_price: f64) -> f64 {
    if forecast.median.is_empty() || current_price == 0.0 {
        return 0.0;
    }

    // Average predicted price
    let avg_predicted = forecast.median.iter().sum::<f64>() / forecast.median.len() as f64;

    // Direction and magnitude
    let pct_change = (avg_predicted - current_price) / current_price;

    // Confidence from prediction spread (narrower = more confident)
    let avg_spread = if forecast.high.len() == forecast.low.len() && !forecast.high.is_empty() {
        forecast
            .high
            .iter()
            .zip(forecast.low.iter())
            .map(|(hi, lo)| hi - lo)
            .sum::<f64>()
            / forecast.median.len() as f64
    } else {
        current_price // wide spread = low confidence
    };

    let spread_ratio = if current_price > 0.0 {
        avg_spread / current_price
    } else {
        1.0
    };
    let certainty = (1.0 - spread_ratio).max(0.0);

    // Combine direction with certainty, clamp to [-1, 1]
    (pct_change * 10.0 * certainty).clamp(-1.0, 1.0)
}

/// Return an empty forecast result (used as fallback).
fn empty_forecast() -> ForecastResult {
    ForecastResult {
        median: vec![],
        low: vec![],
        high: vec![],
        prediction_length: 0,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sma_forecast_basic() {
        let forecaster = SimpleMovingAverageForecaster::new(5, 2.0);
        let prices = vec![100.0, 101.0, 102.0, 103.0, 104.0];
        let result = forecaster.forecast(&prices, 3);

        assert_eq!(result.prediction_length, 3);
        assert_eq!(result.median.len(), 3);
        assert_eq!(result.low.len(), 3);
        assert_eq!(result.high.len(), 3);

        // SMA of 100..104 = 102.0
        assert!((result.median[0] - 102.0).abs() < 1e-10);
    }

    #[test]
    fn test_sma_forecast_bands() {
        let forecaster = SimpleMovingAverageForecaster::new(5, 2.0);
        let prices = vec![100.0, 101.0, 102.0, 103.0, 104.0];
        let result = forecaster.forecast(&prices, 3);

        // Low should be below median, high should be above
        for i in 0..3 {
            assert!(result.low[i] < result.median[i]);
            assert!(result.high[i] > result.median[i]);
        }
    }

    #[test]
    fn test_sma_forecast_constant_prices() {
        let forecaster = SimpleMovingAverageForecaster::new(5, 2.0);
        let prices = vec![50.0, 50.0, 50.0, 50.0, 50.0];
        let result = forecaster.forecast(&prices, 2);

        // With no variance, bands should equal the mean
        assert!((result.median[0] - 50.0).abs() < 1e-10);
        assert!((result.low[0] - 50.0).abs() < 1e-10);
        assert!((result.high[0] - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_sma_forecast_empty_prices() {
        let forecaster = SimpleMovingAverageForecaster::new(5, 2.0);
        let result = forecaster.forecast(&[], 3);
        assert_eq!(result.prediction_length, 0);
        assert!(result.median.is_empty());
    }

    #[test]
    fn test_sma_forecast_zero_prediction_length() {
        let forecaster = SimpleMovingAverageForecaster::new(5, 2.0);
        let result = forecaster.forecast(&[1.0, 2.0], 0);
        assert_eq!(result.prediction_length, 0);
    }

    #[test]
    fn test_sma_forecast_window_larger_than_data() {
        let forecaster = SimpleMovingAverageForecaster::new(100, 1.0);
        let prices = vec![10.0, 20.0, 30.0];
        let result = forecaster.forecast(&prices, 2);

        // Should use all 3 available prices
        assert!((result.median[0] - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_directional_confidence_upward() {
        let forecast = ForecastResult {
            median: vec![110.0, 115.0, 120.0],
            low: vec![105.0, 108.0, 110.0],
            high: vec![115.0, 122.0, 130.0],
            prediction_length: 3,
        };
        let conf = directional_confidence(&forecast, 100.0);
        assert!(
            conf > 0.0,
            "should be positive for upward forecast, got {}",
            conf
        );
    }

    #[test]
    fn test_directional_confidence_downward() {
        let forecast = ForecastResult {
            median: vec![90.0, 85.0, 80.0],
            low: vec![75.0, 70.0, 65.0],
            high: vec![95.0, 90.0, 85.0],
            prediction_length: 3,
        };
        let conf = directional_confidence(&forecast, 100.0);
        assert!(
            conf < 0.0,
            "should be negative for downward forecast, got {}",
            conf
        );
    }

    #[test]
    fn test_directional_confidence_empty_forecast() {
        let forecast = ForecastResult {
            median: vec![],
            low: vec![],
            high: vec![],
            prediction_length: 0,
        };
        let conf = directional_confidence(&forecast, 100.0);
        assert!((conf - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_directional_confidence_zero_price() {
        let forecast = ForecastResult {
            median: vec![100.0],
            low: vec![90.0],
            high: vec![110.0],
            prediction_length: 1,
        };
        let conf = directional_confidence(&forecast, 0.0);
        assert!((conf - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_directional_confidence_clamped() {
        // Very large upward move should be clamped to 1.0
        let forecast = ForecastResult {
            median: vec![10000.0],
            low: vec![9999.0],
            high: vec![10001.0],
            prediction_length: 1,
        };
        let conf = directional_confidence(&forecast, 100.0);
        assert!(
            (conf - 1.0).abs() < 1e-10,
            "should be clamped to 1.0, got {}",
            conf
        );
    }
}
