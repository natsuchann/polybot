//! FRED (Federal Reserve Economic Data) API client with in-memory caching.
//!
//! Provides typed access to economic indicator series such as GDP, CPI,
//! unemployment rate, and the federal funds rate.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

/// FRED API base URL.
const FRED_BASE: &str = "https://api.stlouisfed.org/fred";

/// Default cache TTL in seconds (1 hour).
const DEFAULT_CACHE_TTL_SECS: f64 = 3600.0;

// Well-known FRED series IDs
pub const SERIES_GDP: &str = "GDPC1";
pub const SERIES_CPI: &str = "CPIAUCSL";
pub const SERIES_UNEMPLOYMENT: &str = "UNRATE";
pub const SERIES_FED_FUNDS: &str = "FEDFUNDS";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A single observation (date + value) from a FRED series.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FREDObservation {
    pub date: String,
    pub value: Option<f64>,
}

/// A FRED series with its metadata and observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FREDSeries {
    pub series_id: String,
    pub title: String,
    pub observations: Vec<FREDObservation>,
}

// ---------------------------------------------------------------------------
// Internal cache entry
// ---------------------------------------------------------------------------

struct CacheEntry {
    data: FREDSeries,
    fetched_at: Instant,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Client for the FRED REST API with in-memory response caching.
pub struct FREDClient {
    api_key: String,
    cache_ttl_secs: f64,
    http: Client,
    cache: HashMap<String, CacheEntry>,
}

impl FREDClient {
    /// Create a new FRED client.
    pub fn new(api_key: &str) -> Self {
        Self::with_ttl(api_key, DEFAULT_CACHE_TTL_SECS)
    }

    /// Create a new FRED client with a custom cache TTL (in seconds).
    pub fn with_ttl(api_key: &str, cache_ttl_secs: f64) -> Self {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .expect("failed to build reqwest client");

        Self {
            api_key: api_key.to_string(),
            cache_ttl_secs,
            http,
            cache: HashMap::new(),
        }
    }

    // ------------------------------------------------------------------
    // Cache helpers
    // ------------------------------------------------------------------

    fn cache_key(
        &self,
        series_id: &str,
        observation_start: Option<&str>,
        observation_end: Option<&str>,
        limit: u32,
    ) -> String {
        format!(
            "{}|{}|{}|{}",
            series_id,
            observation_start.unwrap_or(""),
            observation_end.unwrap_or(""),
            limit,
        )
    }

    fn get_cached(&self, key: &str) -> Option<&FREDSeries> {
        let entry = self.cache.get(key)?;
        let elapsed = entry.fetched_at.elapsed().as_secs_f64();
        if elapsed >= self.cache_ttl_secs {
            return None;
        }
        debug!(key, "fred.cache_hit");
        Some(&entry.data)
    }

    fn set_cache(&mut self, key: String, data: FREDSeries) {
        self.cache.insert(
            key,
            CacheEntry {
                data,
                fetched_at: Instant::now(),
            },
        );
    }

    /// Evict expired entries from the cache.
    pub fn evict_expired(&mut self) {
        self.cache
            .retain(|_, entry| entry.fetched_at.elapsed().as_secs_f64() < self.cache_ttl_secs);
    }

    // ------------------------------------------------------------------
    // Generic series fetcher
    // ------------------------------------------------------------------

    /// Fetch a FRED series and its observations.
    ///
    /// Results are cached; repeated calls within the cache TTL return the
    /// cached result.
    pub async fn get_series(
        &mut self,
        series_id: &str,
        observation_start: Option<&str>,
        observation_end: Option<&str>,
        limit: u32,
    ) -> Result<FREDSeries> {
        let key = self.cache_key(series_id, observation_start, observation_end, limit);
        if let Some(cached) = self.get_cached(&key) {
            return Ok(cached.clone());
        }

        // Fetch series metadata
        let meta_resp = self
            .http
            .get(format!("{}/series", FRED_BASE))
            .query(&[
                ("series_id", series_id),
                ("api_key", &self.api_key),
                ("file_type", "json"),
            ])
            .send()
            .await
            .context("FRED series metadata request failed")?;
        meta_resp
            .error_for_status_ref()
            .context("FRED series metadata returned error status")?;

        let meta_json: serde_json::Value = meta_resp.json().await?;
        let title = meta_json
            .get("seriess")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|s| s.get("title"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        // Fetch observations
        let mut obs_params: Vec<(&str, String)> = vec![
            ("series_id", series_id.to_string()),
            ("api_key", self.api_key.clone()),
            ("file_type", "json".to_string()),
            ("limit", limit.to_string()),
            ("sort_order", "desc".to_string()),
        ];
        if let Some(start) = observation_start {
            obs_params.push(("observation_start", start.to_string()));
        }
        if let Some(end) = observation_end {
            obs_params.push(("observation_end", end.to_string()));
        }

        let obs_resp = self
            .http
            .get(format!("{}/series/observations", FRED_BASE))
            .query(&obs_params)
            .send()
            .await
            .context("FRED observations request failed")?;
        obs_resp
            .error_for_status_ref()
            .context("FRED observations returned error status")?;

        let obs_json: serde_json::Value = obs_resp.json().await?;
        let raw_obs = obs_json
            .get("observations")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut observations = Vec::new();
        for o in &raw_obs {
            let date = o
                .get("date")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let val_str = o.get("value").and_then(|v| v.as_str()).unwrap_or(".");
            let value = if val_str == "." {
                None
            } else {
                val_str.parse::<f64>().ok()
            };
            observations.push(FREDObservation { date, value });
        }

        let series = FREDSeries {
            series_id: series_id.to_string(),
            title,
            observations,
        };

        info!(
            series_id,
            count = series.observations.len(),
            "fred.get_series"
        );
        self.set_cache(key, series.clone());
        Ok(series)
    }

    // ------------------------------------------------------------------
    // Convenience helpers
    // ------------------------------------------------------------------

    /// Fetch an economic indicator by its FRED series ID.
    pub async fn get_indicator(&mut self, series_id: &str, limit: u32) -> Result<FREDSeries> {
        self.get_series(series_id, None, None, limit).await
    }

    /// Return the most recent non-null observation for a series.
    pub async fn get_latest(&mut self, series_id: &str) -> Result<Option<FREDObservation>> {
        let series = self.get_series(series_id, None, None, 5).await?;
        Ok(series.observations.into_iter().find(|o| o.value.is_some()))
    }

    /// Fetch CPI-U (CPIAUCSL).
    pub async fn get_cpi(&mut self, start: Option<&str>) -> Result<FREDSeries> {
        self.get_series(SERIES_CPI, start, None, 1000).await
    }

    /// Fetch Real GDP (GDPC1).
    pub async fn get_gdp(&mut self, start: Option<&str>) -> Result<FREDSeries> {
        self.get_series(SERIES_GDP, start, None, 1000).await
    }

    /// Fetch Unemployment Rate (UNRATE).
    pub async fn get_unemployment(&mut self, start: Option<&str>) -> Result<FREDSeries> {
        self.get_series(SERIES_UNEMPLOYMENT, start, None, 1000)
            .await
    }

    /// Fetch Fed Funds Rate (FEDFUNDS).
    pub async fn get_fed_funds_rate(&mut self, start: Option<&str>) -> Result<FREDSeries> {
        self.get_series(SERIES_FED_FUNDS, start, None, 1000).await
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fred_observation_with_value() {
        let obs = FREDObservation {
            date: "2024-01-01".to_string(),
            value: Some(3.5),
        };
        assert_eq!(obs.date, "2024-01-01");
        assert_eq!(obs.value, Some(3.5));
    }

    #[test]
    fn test_fred_observation_null_value() {
        let obs = FREDObservation {
            date: "2024-01-01".to_string(),
            value: None,
        };
        assert!(obs.value.is_none());
    }

    #[test]
    fn test_fred_series_empty() {
        let s = FREDSeries {
            series_id: "TEST".to_string(),
            title: "Test Series".to_string(),
            observations: vec![],
        };
        assert_eq!(s.series_id, "TEST");
        assert!(s.observations.is_empty());
    }

    #[test]
    fn test_fred_series_serialization() {
        let s = FREDSeries {
            series_id: "GDPC1".to_string(),
            title: "Real GDP".to_string(),
            observations: vec![
                FREDObservation {
                    date: "2024-01-01".to_string(),
                    value: Some(22000.5),
                },
                FREDObservation {
                    date: "2023-10-01".to_string(),
                    value: None,
                },
            ],
        };
        let json_str = serde_json::to_string(&s).unwrap();
        let deserialized: FREDSeries = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.series_id, "GDPC1");
        assert_eq!(deserialized.observations.len(), 2);
        assert_eq!(deserialized.observations[0].value, Some(22000.5));
        assert!(deserialized.observations[1].value.is_none());
    }

    #[test]
    fn test_cache_key_no_dates() {
        let client = FREDClient::new("test_key");
        let key = client.cache_key("GDPC1", None, None, 1000);
        assert_eq!(key, "GDPC1|||1000");
    }

    #[test]
    fn test_cache_key_with_dates() {
        let client = FREDClient::new("test_key");
        let key = client.cache_key("GDPC1", Some("2020-01-01"), Some("2024-12-31"), 500);
        assert_eq!(key, "GDPC1|2020-01-01|2024-12-31|500");
    }

    #[test]
    fn test_cache_hit_and_miss() {
        let mut client = FREDClient::with_ttl("test_key", 3600.0);

        // Initially empty
        assert!(client.get_cached("test_key").is_none());

        // Insert and retrieve
        let series = FREDSeries {
            series_id: "TEST".to_string(),
            title: "Test".to_string(),
            observations: vec![FREDObservation {
                date: "2024-01-01".to_string(),
                value: Some(1.0),
            }],
        };
        client.set_cache("test_key".to_string(), series);
        assert!(client.get_cached("test_key").is_some());
        assert_eq!(client.get_cached("test_key").unwrap().series_id, "TEST");
    }

    #[test]
    fn test_cache_expiry() {
        let mut client = FREDClient::with_ttl("test_key", 0.0); // 0 TTL = always expired

        let series = FREDSeries {
            series_id: "TEST".to_string(),
            title: "Test".to_string(),
            observations: vec![],
        };
        client.set_cache("test_key".to_string(), series);

        // With 0 TTL, cache should be expired immediately
        assert!(client.get_cached("test_key").is_none());
    }

    #[test]
    fn test_evict_expired() {
        let mut client = FREDClient::with_ttl("test_key", 0.0);
        let series = FREDSeries {
            series_id: "TEST".to_string(),
            title: "".to_string(),
            observations: vec![],
        };
        client.set_cache("k1".to_string(), series.clone());
        client.set_cache("k2".to_string(), series);
        assert_eq!(client.cache.len(), 2);
        client.evict_expired();
        assert_eq!(client.cache.len(), 0);
    }

    #[test]
    fn test_series_constants() {
        assert_eq!(SERIES_GDP, "GDPC1");
        assert_eq!(SERIES_CPI, "CPIAUCSL");
        assert_eq!(SERIES_UNEMPLOYMENT, "UNRATE");
        assert_eq!(SERIES_FED_FUNDS, "FEDFUNDS");
    }

    #[test]
    fn test_client_creation() {
        let client = FREDClient::new("my_api_key");
        assert_eq!(client.api_key, "my_api_key");
        assert!((client.cache_ttl_secs - 3600.0).abs() < 1e-9);
    }

    #[test]
    fn test_client_custom_ttl() {
        let client = FREDClient::with_ttl("key", 120.0);
        assert!((client.cache_ttl_secs - 120.0).abs() < 1e-9);
    }
}
