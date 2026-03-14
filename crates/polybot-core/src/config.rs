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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.trading_mode, "paper");
        assert_eq!(config.max_exposure_usd, 1000.0);
        assert_eq!(config.redis_url, "redis://127.0.0.1:6379");
        assert_eq!(config.clickhouse_url, "http://127.0.0.1:8123");
        assert!(config.strategies.is_empty());
    }

    #[test]
    fn test_from_str_valid() {
        let toml = r#"
            trading_mode = "live"
            max_exposure_usd = 5000.0
            redis_url = "redis://redis:6379"
            clickhouse_url = "http://clickhouse:8123"
            strategies = ["sub_dollar", "market_maker"]
        "#;
        let config = Config::from_str(toml).unwrap();
        assert_eq!(config.trading_mode, "live");
        assert_eq!(config.max_exposure_usd, 5000.0);
        assert_eq!(config.strategies, vec!["sub_dollar", "market_maker"]);
    }

    #[test]
    fn test_from_str_invalid_toml() {
        let result = Config::from_str("not valid toml {{{{");
        assert!(result.is_err());
    }

    #[test]
    fn test_from_str_missing_fields() {
        let toml = r#"
            trading_mode = "paper"
        "#;
        let result = Config::from_str(toml);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_file_nonexistent() {
        let result = Config::from_file("/nonexistent/path.toml");
        assert!(result.is_err());
    }
}
