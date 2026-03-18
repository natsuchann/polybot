//! Extended bot configuration loaded from TOML files.
//!
//! Covers trading, risk, Redis, ClickHouse, monitoring, alerting, HTTP, and
//! per-strategy configuration. Field names match `config/base.toml` exactly.
//! All structs implement `Default` for easy testing.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Top-level bot configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BotConfig {
    #[serde(default)]
    pub trading: TradingConfig,
    #[serde(default)]
    pub risk: RiskConfig,
    #[serde(default)]
    pub redis: RedisConfig,
    #[serde(default)]
    pub clickhouse: ClickhouseConfig,
    #[serde(default)]
    pub monitoring: MonitoringConfig,
    #[serde(default)]
    pub alerting: AlertingConfig,
    #[serde(default)]
    pub http: HttpConfig,
    #[serde(default)]
    pub strategies: HashMap<String, StrategyParams>,
    #[serde(default)]
    pub ml: MlConfig,
    #[serde(default)]
    pub tournament: TournamentSectionConfig,
    #[serde(default)]
    pub market_selection: Option<toml::Value>,
}

impl BotConfig {
    /// Load configuration from a TOML file, merging with `base.toml` if present.
    ///
    /// If a `base.toml` exists in the same directory as `path`, it is loaded
    /// first as a foundation. The specified file is then deep-merged on top:
    /// override values replace base values, but base values are kept when not
    /// overridden. This ensures all strategies defined in `base.toml` are
    /// present even when an override file (e.g. `paper.toml`) only touches a
    /// subset of them.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();

        // Try to load base.toml from the same directory
        let base_path = path.parent().unwrap_or(Path::new(".")).join("base.toml");

        let mut base_value = if base_path.exists() && base_path != path {
            let base_contents = std::fs::read_to_string(&base_path)
                .with_context(|| format!("failed to read base config: {}", base_path.display()))?;
            toml::from_str::<toml::Value>(&base_contents).context("failed to parse base.toml")?
        } else {
            toml::Value::Table(toml::map::Map::new())
        };

        // Load the override file
        let override_contents = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config: {}", path.display()))?;
        let override_value: toml::Value =
            toml::from_str(&override_contents).context("failed to parse override config")?;

        // Deep merge: override on top of base
        deep_merge(&mut base_value, &override_value);

        // Deserialize merged config
        let mut config: BotConfig = base_value
            .try_into()
            .context("failed to deserialize merged config")?;
        config.trading.enabled_strategies = config.enabled_strategies();
        config.validate()?;
        Ok(config)
    }

    /// Load configuration from a TOML string.
    pub fn parse(s: &str) -> Result<Self> {
        let mut config: BotConfig = toml::from_str(s).context("failed to parse bot config TOML")?;
        config.trading.enabled_strategies = config.enabled_strategies();
        config.validate()?;
        Ok(config)
    }

    /// Validate config values are within acceptable ranges.
    fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.trading.mode == "paper" || self.trading.mode == "live",
            "trading.mode must be 'paper' or 'live', got '{}'",
            self.trading.mode
        );
        anyhow::ensure!(
            self.trading.max_exposure_usd > 0.0,
            "trading.max_exposure_usd must be > 0, got {}",
            self.trading.max_exposure_usd
        );
        anyhow::ensure!(
            self.trading.max_positions > 0,
            "trading.max_positions must be > 0"
        );
        anyhow::ensure!(
            self.ml.ml_gate_threshold > 0.0 && self.ml.ml_gate_threshold <= 1.0,
            "ml.ml_gate_threshold must be in (0, 1], got {}",
            self.ml.ml_gate_threshold
        );
        anyhow::ensure!(
            self.risk.circuit_breaker_daily_loss_pct > 0.0,
            "risk.circuit_breaker_daily_loss_pct must be > 0"
        );
        anyhow::ensure!(
            self.risk.circuit_breaker_weekly_loss_pct > 0.0,
            "risk.circuit_breaker_weekly_loss_pct must be > 0"
        );
        anyhow::ensure!(
            self.risk.circuit_breaker_consecutive_losses >= 1,
            "risk.circuit_breaker_consecutive_losses must be >= 1, got {}",
            self.risk.circuit_breaker_consecutive_losses
        );
        anyhow::ensure!(
            self.trading.loop_interval_ms >= 100,
            "trading.loop_interval_ms must be >= 100 to prevent CPU spin, got {}",
            self.trading.loop_interval_ms
        );
        // At least one strategy must be enabled (only if strategies are defined)
        if !self.strategies.is_empty() {
            anyhow::ensure!(
                self.strategies.values().any(|s| s.enabled),
                "at least one strategy must be enabled when strategies are defined"
            );
        }
        Ok(())
    }

    /// Derive the list of enabled strategy names from `[strategies.*]` sections.
    pub fn enabled_strategies(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .strategies
            .iter()
            .filter(|(_, params)| params.enabled)
            .map(|(name, _)| name.clone())
            .collect();
        names.sort(); // deterministic order
        names
    }
}

/// Deep merge two TOML values. Override values replace base values.
/// For tables, merge recursively. For other types, override wins.
fn deep_merge(base: &mut toml::Value, override_val: &toml::Value) {
    match (base, override_val) {
        (toml::Value::Table(base_table), toml::Value::Table(override_table)) => {
            for (key, override_v) in override_table {
                if let Some(base_v) = base_table.get_mut(key) {
                    deep_merge(base_v, override_v);
                } else {
                    base_table.insert(key.clone(), override_v.clone());
                }
            }
        }
        (base, override_val) => {
            *base = override_val.clone();
        }
    }
}

// ---------------------------------------------------------------------------
// Trading
// ---------------------------------------------------------------------------

/// Trading mode and limits.
///
/// Field names match `[trading]` in `config/base.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradingConfig {
    /// "paper" or "live".
    #[serde(default = "default_mode")]
    pub mode: String,

    /// Maximum total portfolio exposure in USD.
    /// TOML key: `max_exposure_usd`.
    #[serde(default = "default_max_exposure")]
    pub max_exposure_usd: f64,

    /// Maximum number of concurrent positions.
    #[serde(default = "default_max_positions")]
    pub max_positions: u32,

    /// Maximum position size as a percentage of portfolio.
    #[serde(default = "default_max_position_pct")]
    pub max_position_pct: f64,

    /// Main loop interval in milliseconds (not in base.toml, runtime default).
    #[serde(default = "default_loop_interval_ms")]
    pub loop_interval_ms: u64,

    /// Path to the persistent trade history JSONL file.
    #[serde(default = "default_trade_history_path")]
    pub trade_history_path: String,

    /// Derived list of enabled strategy names (populated by `BotConfig::from_file`/`parse`).
    #[serde(default)]
    pub enabled_strategies: Vec<String>,
}

/// Convenience alias so code that used `max_exposure` keeps compiling.
impl TradingConfig {
    pub fn max_exposure(&self) -> f64 {
        self.max_exposure_usd
    }
}

fn default_mode() -> String {
    "paper".to_string()
}

fn default_max_exposure() -> f64 {
    100.0
}

fn default_max_positions() -> u32 {
    15
}

fn default_max_position_pct() -> f64 {
    5.0
}

fn default_loop_interval_ms() -> u64 {
    1000
}

fn default_trade_history_path() -> String {
    "data/trades.jsonl".to_string()
}

impl Default for TradingConfig {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            max_exposure_usd: default_max_exposure(),
            max_positions: default_max_positions(),
            max_position_pct: default_max_position_pct(),
            loop_interval_ms: default_loop_interval_ms(),
            trade_history_path: default_trade_history_path(),
            enabled_strategies: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Risk
// ---------------------------------------------------------------------------

/// Risk management thresholds.
///
/// Field names match `[risk]` in `config/base.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskConfig {
    /// Number of consecutive losses before circuit breaker triggers.
    #[serde(default = "default_cb_consecutive_losses")]
    pub circuit_breaker_consecutive_losses: u32,

    /// Maximum daily loss percentage before circuit breaker halts.
    #[serde(default = "default_cb_daily_loss_pct")]
    pub circuit_breaker_daily_loss_pct: f64,

    /// Maximum weekly loss percentage before circuit breaker halts.
    #[serde(default = "default_cb_weekly_loss_pct")]
    pub circuit_breaker_weekly_loss_pct: f64,

    /// Window size for half-Kelly fraction calculation.
    #[serde(default = "default_half_kelly_window")]
    pub half_kelly_window: u32,

    /// Inventory limit as a percentage of portfolio.
    #[serde(default = "default_inventory_limit_pct")]
    pub inventory_limit_pct: f64,

    /// Inventory warning threshold as a percentage.
    #[serde(default = "default_inventory_warn_pct")]
    pub inventory_warn_pct: f64,

    /// Inventory force-reduce threshold as a percentage.
    #[serde(default = "default_inventory_force_reduce_pct")]
    pub inventory_force_reduce_pct: f64,
}

/// Convenience aliases so code that used old field names keeps compiling.
impl RiskConfig {
    pub fn max_consecutive_losses(&self) -> u32 {
        self.circuit_breaker_consecutive_losses
    }

    pub fn daily_loss_limit(&self, max_exposure_usd: f64) -> f64 {
        -(self.circuit_breaker_daily_loss_pct / 100.0 * max_exposure_usd)
    }

    pub fn weekly_loss_limit(&self, max_exposure_usd: f64) -> f64 {
        -(self.circuit_breaker_weekly_loss_pct / 100.0 * max_exposure_usd)
    }
}

fn default_cb_consecutive_losses() -> u32 {
    3
}

fn default_cb_daily_loss_pct() -> f64 {
    15.0
}

fn default_cb_weekly_loss_pct() -> f64 {
    25.0
}

fn default_half_kelly_window() -> u32 {
    100
}

fn default_inventory_limit_pct() -> f64 {
    30.0
}

fn default_inventory_warn_pct() -> f64 {
    25.0
}

fn default_inventory_force_reduce_pct() -> f64 {
    40.0
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            circuit_breaker_consecutive_losses: default_cb_consecutive_losses(),
            circuit_breaker_daily_loss_pct: default_cb_daily_loss_pct(),
            circuit_breaker_weekly_loss_pct: default_cb_weekly_loss_pct(),
            half_kelly_window: default_half_kelly_window(),
            inventory_limit_pct: default_inventory_limit_pct(),
            inventory_warn_pct: default_inventory_warn_pct(),
            inventory_force_reduce_pct: default_inventory_force_reduce_pct(),
        }
    }
}

// ---------------------------------------------------------------------------
// Redis
// ---------------------------------------------------------------------------

/// Redis connection configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedisConfig {
    /// Redis connection URL.
    #[serde(default = "default_redis_url")]
    pub url: String,
    /// List of channels to subscribe to.
    #[serde(default = "default_redis_channels")]
    pub channels: Vec<String>,
}

fn default_redis_url() -> String {
    "redis://127.0.0.1:6379".to_string()
}

fn default_redis_channels() -> Vec<String> {
    vec![
        "polymarket:orderbook".to_string(),
        "polymarket:trades".to_string(),
        "polymarket:prices".to_string(),
        "polymarket:fills".to_string(),
    ]
}

impl Default for RedisConfig {
    fn default() -> Self {
        Self {
            url: default_redis_url(),
            channels: default_redis_channels(),
        }
    }
}

// ---------------------------------------------------------------------------
// ClickHouse
// ---------------------------------------------------------------------------

/// ClickHouse connection configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickhouseConfig {
    /// ClickHouse HTTP URL.
    #[serde(default = "default_clickhouse_url")]
    pub url: String,
    /// Database name.
    #[serde(default = "default_clickhouse_database")]
    pub database: String,
}

fn default_clickhouse_url() -> String {
    "http://127.0.0.1:8123".to_string()
}

fn default_clickhouse_database() -> String {
    "polymarket".to_string()
}

impl Default for ClickhouseConfig {
    fn default() -> Self {
        Self {
            url: default_clickhouse_url(),
            database: default_clickhouse_database(),
        }
    }
}

// ---------------------------------------------------------------------------
// Monitoring
// ---------------------------------------------------------------------------

/// Monitoring / observability configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitoringConfig {
    /// Prometheus metrics port.
    #[serde(default = "default_prometheus_port")]
    pub prometheus_port: u16,
    /// Health check endpoint port.
    #[serde(default = "default_health_check_port")]
    pub health_check_port: u16,
}

fn default_prometheus_port() -> u16 {
    9090
}

fn default_health_check_port() -> u16 {
    8080
}

impl Default for MonitoringConfig {
    fn default() -> Self {
        Self {
            prometheus_port: default_prometheus_port(),
            health_check_port: default_health_check_port(),
        }
    }
}

// ---------------------------------------------------------------------------
// Alerting
// ---------------------------------------------------------------------------

/// Alerting configuration for Discord and Telegram.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AlertingConfig {
    /// Discord webhook URL (empty to disable).
    #[serde(default)]
    pub discord_webhook_url: String,
    /// Telegram bot token (empty to disable).
    #[serde(default)]
    pub telegram_bot_token: String,
    /// Telegram chat ID for sending messages.
    #[serde(default)]
    pub telegram_chat_id: String,
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

/// HTTP server configuration for health, metrics, and kill switch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpConfig {
    /// Bind address.
    #[serde(default = "default_bind")]
    pub bind: String,
    /// Port to listen on.
    #[serde(default = "default_port")]
    pub port: u16,
}

fn default_bind() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8080
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            port: default_port(),
        }
    }
}

// ---------------------------------------------------------------------------
// ML
// ---------------------------------------------------------------------------

/// ML pipeline configuration matching `[ml]` in base.toml.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlConfig {
    #[serde(default = "default_adwin_delta")]
    pub adwin_delta: f64,
    #[serde(default = "default_mab_discount_factor")]
    pub mab_discount_factor: f64,
    #[serde(default = "default_signal_combiner_lr")]
    pub signal_combiner_learning_rate: f64,
    /// Minimum combined probability for ML-gated signal execution (0.0-1.0).
    #[serde(default = "default_ml_gate_threshold")]
    pub ml_gate_threshold: f64,
}

fn default_adwin_delta() -> f64 {
    0.01
}
fn default_mab_discount_factor() -> f64 {
    0.97
}
fn default_ml_gate_threshold() -> f64 {
    0.52
}
fn default_signal_combiner_lr() -> f64 {
    0.01
}

impl Default for MlConfig {
    fn default() -> Self {
        Self {
            adwin_delta: default_adwin_delta(),
            mab_discount_factor: default_mab_discount_factor(),
            signal_combiner_learning_rate: default_signal_combiner_lr(),
            ml_gate_threshold: default_ml_gate_threshold(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tournament section
// ---------------------------------------------------------------------------

/// Tournament configuration matching `[tournament]` in base.toml.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TournamentSectionConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_eval_window")]
    pub evaluation_window: usize,
    #[serde(default = "default_promotion_threshold")]
    pub promotion_threshold: f64,
    #[serde(default = "default_initial_elo")]
    pub initial_elo: f64,
    #[serde(default = "default_k_factor")]
    pub k_factor: f64,
}

fn default_eval_window() -> usize {
    100
}
fn default_promotion_threshold() -> f64 {
    1600.0
}
fn default_initial_elo() -> f64 {
    1500.0
}
fn default_k_factor() -> f64 {
    32.0
}

impl Default for TournamentSectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            evaluation_window: default_eval_window(),
            promotion_threshold: default_promotion_threshold(),
            initial_elo: default_initial_elo(),
            k_factor: default_k_factor(),
        }
    }
}

// ---------------------------------------------------------------------------
// Per-strategy parameters
// ---------------------------------------------------------------------------

/// Per-strategy parameters.
///
/// The `enabled` field controls whether the strategy runs. All other keys
/// from the TOML section are captured via `#[serde(flatten)]` into `params`.
/// This means the TOML can contain flat keys like `spread_bps = 50` without
/// a nested `params = { ... }` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyParams {
    /// Whether the strategy is enabled.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// All other strategy-specific parameters captured from the TOML section.
    #[serde(flatten)]
    pub params: HashMap<String, toml::Value>,
}

fn default_enabled() -> bool {
    true
}

impl Default for StrategyParams {
    fn default() -> Self {
        Self {
            enabled: default_enabled(),
            params: HashMap::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_bot_config() {
        let config = BotConfig::default();
        assert_eq!(config.trading.mode, "paper");
        assert_eq!(config.trading.max_exposure_usd, 100.0);
        assert!(config.strategies.is_empty());
    }

    #[test]
    fn test_default_trading_config() {
        let tc = TradingConfig::default();
        assert_eq!(tc.mode, "paper");
        assert_eq!(tc.max_exposure_usd, 100.0);
        assert_eq!(tc.max_positions, 15);
        assert_eq!(tc.max_position_pct, 5.0);
        assert_eq!(tc.loop_interval_ms, 1000);
        assert!(tc.enabled_strategies.is_empty());
    }

    #[test]
    fn test_default_risk_config() {
        let rc = RiskConfig::default();
        assert_eq!(rc.circuit_breaker_consecutive_losses, 3);
        assert_eq!(rc.circuit_breaker_daily_loss_pct, 15.0);
        assert_eq!(rc.circuit_breaker_weekly_loss_pct, 25.0);
        assert_eq!(rc.half_kelly_window, 100);
        assert_eq!(rc.inventory_limit_pct, 30.0);
        assert_eq!(rc.inventory_warn_pct, 25.0);
        assert_eq!(rc.inventory_force_reduce_pct, 40.0);
    }

    #[test]
    fn test_loss_limit_uses_actual_exposure() {
        let rc = RiskConfig {
            circuit_breaker_daily_loss_pct: 10.0,
            circuit_breaker_weekly_loss_pct: 25.0,
            ..RiskConfig::default()
        };
        // With $500 exposure: daily limit = -(10/100 * 500) = -50
        assert_eq!(rc.daily_loss_limit(500.0), -50.0);
        // With $500 exposure: weekly limit = -(25/100 * 500) = -125
        assert_eq!(rc.weekly_loss_limit(500.0), -125.0);
        // With $1000 exposure: daily limit = -(10/100 * 1000) = -100
        assert_eq!(rc.daily_loss_limit(1000.0), -100.0);
    }

    #[test]
    fn test_default_redis_config() {
        let rc = RedisConfig::default();
        assert_eq!(rc.url, "redis://127.0.0.1:6379");
        assert_eq!(rc.channels.len(), 4);
        assert!(rc.channels.contains(&"polymarket:orderbook".to_string()));
    }

    #[test]
    fn test_default_clickhouse_config() {
        let cc = ClickhouseConfig::default();
        assert_eq!(cc.url, "http://127.0.0.1:8123");
        assert_eq!(cc.database, "polymarket");
    }

    #[test]
    fn test_default_monitoring_config() {
        let mc = MonitoringConfig::default();
        assert_eq!(mc.prometheus_port, 9090);
        assert_eq!(mc.health_check_port, 8080);
    }

    #[test]
    fn test_default_alerting_config() {
        let ac = AlertingConfig::default();
        assert!(ac.discord_webhook_url.is_empty());
        assert!(ac.telegram_bot_token.is_empty());
        assert!(ac.telegram_chat_id.is_empty());
    }

    #[test]
    fn test_default_http_config() {
        let hc = HttpConfig::default();
        assert_eq!(hc.bind, "127.0.0.1");
        assert_eq!(hc.port, 8080);
    }

    #[test]
    fn test_default_strategy_params() {
        let sp = StrategyParams::default();
        assert!(sp.enabled);
        assert!(sp.params.is_empty());
    }

    #[test]
    fn test_from_str_minimal() {
        let toml = r#"
            [trading]
            mode = "live"
            max_exposure_usd = 5000.0
        "#;
        let config = BotConfig::parse(toml).unwrap();
        assert_eq!(config.trading.mode, "live");
        assert_eq!(config.trading.max_exposure_usd, 5000.0);
        // Defaults for unspecified sections
        assert_eq!(config.risk.circuit_breaker_consecutive_losses, 3);
        assert_eq!(config.redis.url, "redis://127.0.0.1:6379");
    }

    #[test]
    fn test_from_str_full() {
        let toml = r#"
            [trading]
            mode = "paper"
            max_exposure_usd = 1000.0
            max_positions = 10
            max_position_pct = 3.0
            loop_interval_ms = 500

            [risk]
            circuit_breaker_consecutive_losses = 5
            circuit_breaker_daily_loss_pct = 20.0
            circuit_breaker_weekly_loss_pct = 30.0
            half_kelly_window = 200
            inventory_limit_pct = 35.0
            inventory_warn_pct = 28.0
            inventory_force_reduce_pct = 45.0

            [redis]
            url = "redis://redis:6379"
            channels = ["polymarket:prices"]

            [clickhouse]
            url = "http://clickhouse:8123"
            database = "test_db"

            [monitoring]
            prometheus_port = 9191
            health_check_port = 8181

            [alerting]
            discord_webhook_url = "https://discord.com/api/webhooks/test"
            telegram_bot_token = "123:ABC"
            telegram_chat_id = "-100123"

            [http]
            bind = "127.0.0.1"
            port = 9090

            [strategies.sub_dollar]
            enabled = true
            min_profit_bps = 10

            [strategies.longshot_bias]
            enabled = false
            min_bias_bps = 200
        "#;
        let config = BotConfig::parse(toml).unwrap();
        assert_eq!(config.trading.mode, "paper");
        assert_eq!(config.trading.max_exposure_usd, 1000.0);
        assert_eq!(config.trading.max_positions, 10);
        assert_eq!(config.trading.max_position_pct, 3.0);
        assert_eq!(config.risk.circuit_breaker_consecutive_losses, 5);
        assert_eq!(config.risk.circuit_breaker_daily_loss_pct, 20.0);
        assert_eq!(config.risk.circuit_breaker_weekly_loss_pct, 30.0);
        assert_eq!(config.risk.half_kelly_window, 200);
        assert_eq!(config.risk.inventory_limit_pct, 35.0);
        assert_eq!(config.redis.url, "redis://redis:6379");
        assert_eq!(config.redis.channels.len(), 1);
        assert_eq!(config.clickhouse.url, "http://clickhouse:8123");
        assert_eq!(config.clickhouse.database, "test_db");
        assert_eq!(config.monitoring.prometheus_port, 9191);
        assert_eq!(
            config.alerting.discord_webhook_url,
            "https://discord.com/api/webhooks/test"
        );
        assert_eq!(config.http.bind, "127.0.0.1");
        assert_eq!(config.http.port, 9090);
        assert_eq!(config.strategies.len(), 2);
        assert!(config.strategies["sub_dollar"].enabled);
        assert!(!config.strategies["longshot_bias"].enabled);
        // enabled_strategies derived from strategies map
        assert_eq!(config.trading.enabled_strategies, vec!["sub_dollar"]);
        // Flat params captured
        assert!(
            config.strategies["sub_dollar"]
                .params
                .contains_key("min_profit_bps")
        );
        assert!(
            config.strategies["longshot_bias"]
                .params
                .contains_key("min_bias_bps")
        );
    }

    #[test]
    fn test_from_str_invalid_toml() {
        let result = BotConfig::parse("not valid toml {{{{");
        assert!(result.is_err());
    }

    #[test]
    fn test_from_file_nonexistent() {
        let result = BotConfig::from_file("/nonexistent/path.toml");
        assert!(result.is_err());
    }

    #[test]
    fn test_serde_roundtrip() {
        let config = BotConfig::default();
        let toml_str = toml::to_string(&config).unwrap();
        let back = BotConfig::parse(&toml_str).unwrap();
        assert_eq!(back.trading.mode, config.trading.mode);
        assert_eq!(
            back.risk.circuit_breaker_consecutive_losses,
            config.risk.circuit_breaker_consecutive_losses
        );
        assert_eq!(back.http.port, config.http.port);
    }

    #[test]
    fn test_strategy_params_flat_keys() {
        let toml = r#"
            [strategies.test_strat]
            enabled = true
            threshold = 0.5
            window = 100
        "#;
        let config = BotConfig::parse(toml).unwrap();
        let params = &config.strategies["test_strat"];
        assert!(params.enabled);
        assert!(params.params.contains_key("threshold"));
        assert!(params.params.contains_key("window"));
    }

    #[test]
    fn test_mode_override() {
        let toml = r#"
            [trading]
            mode = "live"
        "#;
        let config = BotConfig::parse(toml).unwrap();
        assert_eq!(config.trading.mode, "live");
    }

    #[test]
    fn test_empty_toml() {
        let config = BotConfig::parse("").unwrap();
        assert_eq!(config.trading.mode, "paper");
        assert_eq!(config.risk.circuit_breaker_consecutive_losses, 3);
        assert!(config.strategies.is_empty());
    }

    #[test]
    fn test_enabled_strategies_derived() {
        let toml = r#"
            [strategies.sub_dollar]
            enabled = true
            [strategies.correlation]
            enabled = true
            [strategies.longshot_bias]
            enabled = false
        "#;
        let config = BotConfig::parse(toml).unwrap();
        let enabled = &config.trading.enabled_strategies;
        assert_eq!(enabled.len(), 2);
        assert!(enabled.contains(&"sub_dollar".to_string()));
        assert!(enabled.contains(&"correlation".to_string()));
        assert!(!enabled.contains(&"longshot_bias".to_string()));
    }

    #[test]
    fn test_load_base_toml() {
        // Load the actual config/base.toml from the workspace root.
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let workspace_root = std::path::Path::new(manifest_dir)
            .parent() // crates/
            .and_then(|p| p.parent()) // workspace root
            .expect("could not find workspace root");
        let config_path = workspace_root.join("config").join("base.toml");
        let config = BotConfig::from_file(&config_path)
            .unwrap_or_else(|e| panic!("failed to load {}: {}", config_path.display(), e));

        // [trading]
        assert_eq!(config.trading.mode, "paper");
        assert_eq!(config.trading.max_exposure_usd, 500.0);
        assert_eq!(config.trading.max_positions, 20);
        assert_eq!(config.trading.max_position_pct, 10.0);

        // [risk]
        assert_eq!(config.risk.circuit_breaker_consecutive_losses, 5);
        assert_eq!(config.risk.circuit_breaker_daily_loss_pct, 10.0);
        assert_eq!(config.risk.circuit_breaker_weekly_loss_pct, 35.0);
        assert_eq!(config.risk.half_kelly_window, 100);
        assert_eq!(config.risk.inventory_limit_pct, 40.0);
        assert_eq!(config.risk.inventory_warn_pct, 30.0);
        assert_eq!(config.risk.inventory_force_reduce_pct, 50.0);

        // [redis]
        assert_eq!(config.redis.url, "redis://localhost:6379");

        // [clickhouse]
        assert_eq!(config.clickhouse.url, "http://localhost:8123");
        assert_eq!(config.clickhouse.database, "polymarket");

        // [monitoring]
        assert_eq!(config.monitoring.prometheus_port, 9090);
        assert_eq!(config.monitoring.health_check_port, 8080);

        // [ml]
        assert_eq!(config.ml.adwin_delta, 0.03);
        assert_eq!(config.ml.mab_discount_factor, 0.985);

        // All 4 strategy names must be present
        let expected_strategies = ["correlation", "sub_dollar", "negrisk_arb", "longshot_bias"];
        assert_eq!(
            config.strategies.len(),
            4,
            "expected 4 strategies, got {}: {:?}",
            config.strategies.len(),
            config.strategies.keys().collect::<Vec<_>>()
        );
        for name in &expected_strategies {
            assert!(
                config.strategies.contains_key(*name),
                "missing strategy: {}",
                name
            );
        }

        // All 4 strategies enabled in base
        assert!(config.strategies["correlation"].enabled);
        assert!(config.strategies["sub_dollar"].enabled);
        assert!(config.strategies["negrisk_arb"].enabled);
        assert!(config.strategies["longshot_bias"].enabled);

        // enabled_strategies derived
        let enabled = &config.trading.enabled_strategies;
        assert_eq!(enabled.len(), 4);
        assert!(enabled.contains(&"sub_dollar".to_string()));
        assert!(enabled.contains(&"negrisk_arb".to_string()));
        assert!(enabled.contains(&"longshot_bias".to_string()));
        assert!(enabled.contains(&"correlation".to_string()));
    }

    #[test]
    fn test_ml_config_defaults() {
        let ml = MlConfig::default();
        assert_eq!(ml.adwin_delta, 0.01);
        assert_eq!(ml.mab_discount_factor, 0.97);
        assert_eq!(ml.signal_combiner_learning_rate, 0.01);
        assert_eq!(ml.ml_gate_threshold, 0.52);
    }

    #[test]
    fn test_tournament_section_defaults() {
        let t = TournamentSectionConfig::default();
        assert!(!t.enabled);
        assert_eq!(t.evaluation_window, 100);
        assert_eq!(t.initial_elo, 1500.0);
    }

    #[test]
    fn test_deep_merge_tables() {
        let mut base: toml::Value = toml::from_str(
            r#"
            [trading]
            mode = "paper"
            max_exposure_usd = 100

            [strategies.sub_dollar]
            enabled = true
            min_profit_bps = 10

            [strategies.longshot_bias]
            enabled = true
            min_bias_bps = 200
            "#,
        )
        .unwrap();

        let override_val: toml::Value = toml::from_str(
            r#"
            [trading]
            mode = "live"

            [strategies.longshot_bias]
            min_bias_bps = 326
            "#,
        )
        .unwrap();

        deep_merge(&mut base, &override_val);

        let table = base.as_table().unwrap();

        // trading.mode overridden
        assert_eq!(table["trading"]["mode"].as_str().unwrap(), "live");
        // trading.max_exposure_usd preserved from base
        assert_eq!(
            table["trading"]["max_exposure_usd"].as_integer().unwrap(),
            100
        );
        // sub_dollar preserved from base (not in override)
        assert!(
            table["strategies"]["sub_dollar"]["enabled"]
                .as_bool()
                .unwrap()
        );
        assert_eq!(
            table["strategies"]["sub_dollar"]["min_profit_bps"]
                .as_integer()
                .unwrap(),
            10
        );
        // longshot_bias.min_bias_bps overridden
        assert_eq!(
            table["strategies"]["longshot_bias"]["min_bias_bps"]
                .as_integer()
                .unwrap(),
            326
        );
        // longshot_bias.enabled preserved from base (not overridden in this test fixture)
        assert!(
            table["strategies"]["longshot_bias"]["enabled"]
                .as_bool()
                .unwrap()
        );
    }

    #[test]
    fn test_deep_merge_override_adds_new_keys() {
        let mut base: toml::Value = toml::from_str(
            r#"[a]
x = 1"#,
        )
        .unwrap();
        let override_val: toml::Value = toml::from_str(
            r#"[a]
y = 2
[b]
z = 3"#,
        )
        .unwrap();
        deep_merge(&mut base, &override_val);
        let table = base.as_table().unwrap();
        // x preserved, y added in [a]
        assert_eq!(table["a"]["x"].as_integer().unwrap(), 1);
        assert_eq!(table["a"]["y"].as_integer().unwrap(), 2);
        // [b] added entirely
        assert_eq!(table["b"]["z"].as_integer().unwrap(), 3);
    }

    #[test]
    fn test_deep_merge_scalar_override() {
        let mut base = toml::Value::Integer(1);
        let override_val = toml::Value::Integer(2);
        deep_merge(&mut base, &override_val);
        assert_eq!(base.as_integer().unwrap(), 2);
    }

    #[test]
    fn test_config_merging() {
        // Create temp directory with base.toml and override.toml
        let dir = tempfile::tempdir().unwrap();

        let base_toml = r#"
[trading]
mode = "paper"
max_exposure_usd = 100

[strategies.alpha]
enabled = true
threshold = 0.5

[strategies.beta]
enabled = false
window = 10

[strategies.gamma]
enabled = true
spread = 20
"#;

        let override_toml = r#"
[trading]
max_exposure_usd = 500

[strategies.beta]
enabled = true

[strategies.gamma]
spread = 30
"#;

        std::fs::write(dir.path().join("base.toml"), base_toml).unwrap();
        std::fs::write(dir.path().join("override.toml"), override_toml).unwrap();

        let config = BotConfig::from_file(dir.path().join("override.toml")).unwrap();

        // trading.mode preserved from base (not overridden)
        assert_eq!(config.trading.mode, "paper");
        // trading.max_exposure_usd overridden
        assert_eq!(config.trading.max_exposure_usd, 500.0);

        // All 3 strategies present
        assert_eq!(config.strategies.len(), 3);

        // alpha: fully from base, not touched by override
        assert!(config.strategies.contains_key("alpha"));
        assert!(config.strategies["alpha"].enabled);
        assert!(config.strategies["alpha"].params.contains_key("threshold"));

        // beta: enabled overridden to true, window preserved from base
        assert!(config.strategies["beta"].enabled);
        assert!(config.strategies["beta"].params.contains_key("window"));

        // gamma: enabled preserved from base (true), spread overridden
        assert!(config.strategies["gamma"].enabled);
        let spread = config.strategies["gamma"].params["spread"]
            .as_integer()
            .unwrap();
        assert_eq!(spread, 30);

        // enabled_strategies should include alpha, beta, gamma (all enabled)
        let enabled = &config.trading.enabled_strategies;
        assert_eq!(enabled.len(), 3);
        assert!(enabled.contains(&"alpha".to_string()));
        assert!(enabled.contains(&"beta".to_string()));
        assert!(enabled.contains(&"gamma".to_string()));
    }

    #[test]
    fn test_config_merging_no_base() {
        // When there is no base.toml, from_file should work as before
        let dir = tempfile::tempdir().unwrap();

        let standalone = r#"
[trading]
mode = "live"

[strategies.solo]
enabled = true
"#;
        std::fs::write(dir.path().join("standalone.toml"), standalone).unwrap();

        let config = BotConfig::from_file(dir.path().join("standalone.toml")).unwrap();
        assert_eq!(config.trading.mode, "live");
        assert_eq!(config.strategies.len(), 1);
        assert!(config.strategies["solo"].enabled);
    }

    #[test]
    fn test_config_merging_loading_base_directly() {
        // When loading base.toml itself, it should not try to merge with itself
        let dir = tempfile::tempdir().unwrap();

        let base_toml = r#"
[trading]
mode = "paper"

[strategies.only_one]
enabled = true
"#;
        std::fs::write(dir.path().join("base.toml"), base_toml).unwrap();

        let config = BotConfig::from_file(dir.path().join("base.toml")).unwrap();
        assert_eq!(config.trading.mode, "paper");
        assert_eq!(config.strategies.len(), 1);
        assert!(config.strategies["only_one"].enabled);
    }

    // --- Phase 5B: Config validation tests ---

    #[test]
    fn test_validate_ml_gate_zero_rejected() {
        let result = BotConfig::parse(
            r#"
            [ml]
            ml_gate_threshold = 0.0
            "#,
        );
        assert!(result.is_err(), "ml_gate_threshold=0.0 should be rejected");
    }

    #[test]
    fn test_validate_ml_gate_negative_rejected() {
        let result = BotConfig::parse(
            r#"
            [ml]
            ml_gate_threshold = -0.1
            "#,
        );
        assert!(
            result.is_err(),
            "Negative ml_gate_threshold should be rejected"
        );
    }

    #[test]
    fn test_validate_circuit_breaker_consecutive_losses_zero() {
        let result = BotConfig::parse(
            r#"
            [risk]
            circuit_breaker_consecutive_losses = 0
            "#,
        );
        assert!(
            result.is_err(),
            "circuit_breaker_consecutive_losses=0 should be rejected"
        );
    }

    #[test]
    fn test_validate_loop_interval_too_low() {
        let result = BotConfig::parse(
            r#"
            [trading]
            loop_interval_ms = 50
            "#,
        );
        assert!(
            result.is_err(),
            "loop_interval_ms < 100 should be rejected"
        );
    }

    #[test]
    fn test_validate_no_enabled_strategies() {
        let result = BotConfig::parse(
            r#"
            [strategies.sub_dollar]
            enabled = false
            [strategies.correlation]
            enabled = false
            "#,
        );
        assert!(
            result.is_err(),
            "All strategies disabled should be rejected"
        );
    }

    #[test]
    fn test_validate_valid_config_passes() {
        let result = BotConfig::parse(
            r#"
            [trading]
            mode = "paper"
            loop_interval_ms = 1000

            [ml]
            ml_gate_threshold = 0.55

            [risk]
            circuit_breaker_consecutive_losses = 5

            [strategies.sub_dollar]
            enabled = true
            "#,
        );
        assert!(result.is_ok(), "Valid config should pass validation");
    }
}
