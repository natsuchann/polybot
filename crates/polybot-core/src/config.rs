use serde::{Deserialize, Serialize};
use std::path::Path;

/// Top-level configuration loaded from a TOML file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Trading mode: "paper" or "live".
    pub trading_mode: String,
    /// Maximum portfolio exposure in USD.
    pub max_exposure_usd: f64,
    /// Redis connection URL.
    pub redis_url: String,
    /// ClickHouse connection URL.
    pub clickhouse_url: String,
    /// List of enabled strategy identifiers.
    pub strategies: Vec<String>,
}

impl Config {
    /// Load configuration from a TOML file at the given path.
    pub fn from_file(path: impl AsRef<Path>) -> crate::error::Result<Self> {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| crate::error::Error::Config(format!("failed to read config file: {e}")))?;
        let config: Config = toml::from_str(&contents)
            .map_err(|e| crate::error::Error::Config(format!("failed to parse config: {e}")))?;
        Ok(config)
    }

    /// Load configuration from a TOML string.
    pub fn from_str(s: &str) -> crate::error::Result<Self> {
        let config: Config = toml::from_str(s)
            .map_err(|e| crate::error::Error::Config(format!("failed to parse config: {e}")))?;
        Ok(config)
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            trading_mode: "paper".to_string(),
            max_exposure_usd: 1000.0,
            redis_url: "redis://127.0.0.1:6379".to_string(),
            clickhouse_url: "http://127.0.0.1:8123".to_string(),
            strategies: vec![],
        }
    }
}
