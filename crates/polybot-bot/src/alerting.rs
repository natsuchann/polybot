//! Discord and Telegram notification system.
//!
//! Ported from `python/alerting.py`. Sends alerts for trade executions,
//! circuit breaker events, kill switch activations, and daily P&L summaries.

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::bot::DailySummary;
use crate::config::AlertingConfig;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Types of alerts the bot can send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertType {
    TradeExecuted,
    CircuitBreakerTriggered,
    KillSwitch,
    DailyPnl,
    Error,
}

impl AlertType {
    /// Human-readable title for the alert type.
    fn title(&self) -> &str {
        match self {
            AlertType::TradeExecuted => "Trade Executed",
            AlertType::CircuitBreakerTriggered => "Circuit Breaker Triggered",
            AlertType::KillSwitch => "Kill Switch",
            AlertType::DailyPnl => "Daily P&L",
            AlertType::Error => "Error",
        }
    }

    /// Discord embed color as decimal RGB.
    fn color(&self) -> u32 {
        match self {
            AlertType::TradeExecuted => 0x2ECC71,           // green
            AlertType::CircuitBreakerTriggered => 0xE74C3C, // red
            AlertType::KillSwitch => 0xE74C3C,              // red
            AlertType::DailyPnl => 0x3498DB,                // blue
            AlertType::Error => 0xE67E22,                   // orange
        }
    }
}

/// Discord embed payload for rich messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscordEmbed {
    pub title: String,
    pub description: String,
    pub color: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Trade alert details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeAlert {
    pub market_id: String,
    pub side: String,
    pub price: String,
    pub quantity: String,
    pub pnl: Option<String>,
    pub strategy: String,
}

// ---------------------------------------------------------------------------
// AlertManager
// ---------------------------------------------------------------------------

/// Sends notifications to Discord and Telegram channels.
///
/// Mirrors the Python `AlertManager` from `alerting.py`. All sends are
/// best-effort — network failures are logged but do not propagate errors
/// to the caller (matching the Python behavior).
pub struct AlertManager {
    discord_webhook: Option<String>,
    telegram_token: Option<String>,
    telegram_chat_id: Option<String>,
    client: reqwest::Client,
}

impl AlertManager {
    /// Create a new alert manager from alerting configuration.
    pub fn new(config: &AlertingConfig) -> Self {
        Self {
            discord_webhook: if config.discord_webhook_url.is_empty() {
                None
            } else {
                Some(config.discord_webhook_url.clone())
            },
            telegram_token: if config.telegram_bot_token.is_empty() {
                None
            } else {
                Some(config.telegram_bot_token.clone())
            },
            telegram_chat_id: if config.telegram_chat_id.is_empty() {
                None
            } else {
                Some(config.telegram_chat_id.clone())
            },
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_else(|e| {
                    tracing::warn!(error = %e, "alerting.http_client_fallback");
                    reqwest::Client::new()
                }),
        }
    }

    /// Send an alert to all configured channels.
    pub async fn send(&self, alert_type: AlertType, message: &str) -> Result<()> {
        let embed = DiscordEmbed {
            title: format!("Polybot - {}", alert_type.title()),
            description: message.to_string(),
            color: alert_type.color(),
            timestamp: Some(Utc::now().to_rfc3339()),
        };

        if self.discord_webhook.is_some() {
            self.send_discord(&embed).await?;
        }

        if self.telegram_token.is_some() && self.telegram_chat_id.is_some() {
            let prefix = format!("*[{}]*\n", alert_type.title().to_uppercase());
            self.send_telegram(&format!("{}{}", prefix, message))
                .await?;
        }

        Ok(())
    }

    /// Send a trade execution notification.
    pub async fn notify_trade(&self, trade: &TradeAlert) -> Result<()> {
        let pnl_str = trade
            .pnl
            .as_deref()
            .map(|p| format!(" | P&L: {}", p))
            .unwrap_or_default();

        let message = format!(
            "Trade: {} {} {}@{}{}\nStrategy: {}",
            trade.strategy, trade.side, trade.quantity, trade.price, pnl_str, trade.strategy,
        );

        self.send(AlertType::TradeExecuted, &message).await
    }

    /// Send a circuit breaker state change notification.
    pub async fn notify_circuit_breaker(&self, reason: &str) -> Result<()> {
        let message = format!("Circuit breaker triggered\nReason: {}", reason);
        self.send(AlertType::CircuitBreakerTriggered, &message)
            .await
    }

    /// Send a kill switch activation notification.
    pub async fn notify_kill_switch(&self) -> Result<()> {
        let message = "KILL SWITCH ACTIVATED\nAll orders cancelled, bot shutting down.";
        self.send(AlertType::KillSwitch, message).await
    }

    /// Send a daily P&L summary notification.
    pub async fn notify_daily_pnl(&self, summary: &DailySummary) -> Result<()> {
        let message = format!(
            "Daily P&L Summary\nTotal P&L: ${:.2}\nTrades: {}\nWin Rate: {:.1}%\nBest: ${:.2}\nWorst: ${:.2}",
            summary.total_pnl,
            summary.num_trades,
            summary.win_rate * 100.0,
            summary.best_trade,
            summary.worst_trade,
        );
        self.send(AlertType::DailyPnl, &message).await
    }

    /// POST a Discord embed to the configured webhook URL.
    pub async fn send_discord(&self, content: &DiscordEmbed) -> Result<()> {
        let webhook_url = match &self.discord_webhook {
            Some(url) => url,
            None => return Ok(()),
        };

        let payload = serde_json::json!({
            "embeds": [content]
        });

        match self.client.post(webhook_url).json(&payload).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    info!("alerting.discord_sent");
                } else {
                    warn!(
                        status = %resp.status(),
                        "alerting.discord_http_error"
                    );
                }
            }
            Err(e) => {
                warn!(error = %e, "alerting.discord_error");
            }
        }

        Ok(())
    }

    /// Send a message via the Telegram Bot API.
    pub async fn send_telegram(&self, text: &str) -> Result<()> {
        let (token, chat_id) = match (&self.telegram_token, &self.telegram_chat_id) {
            (Some(t), Some(c)) => (t, c),
            _ => return Ok(()),
        };

        let url = format!("https://api.telegram.org/bot{}/sendMessage", token);
        let payload = serde_json::json!({
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
        });

        match self.client.post(&url).json(&payload).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    info!("alerting.telegram_sent");
                } else {
                    warn!(
                        status = %resp.status(),
                        "alerting.telegram_http_error"
                    );
                }
            }
            Err(e) => {
                warn!(error = %e, "alerting.telegram_error");
            }
        }

        Ok(())
    }

    /// Returns true if Discord alerting is configured.
    pub fn has_discord(&self) -> bool {
        self.discord_webhook.is_some()
    }

    /// Returns true if Telegram alerting is configured.
    pub fn has_telegram(&self) -> bool {
        self.telegram_token.is_some() && self.telegram_chat_id.is_some()
    }

    /// Returns true if any alerting channel is configured.
    pub fn is_configured(&self) -> bool {
        self.has_discord() || self.has_telegram()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AlertingConfig;

    fn empty_config() -> AlertingConfig {
        AlertingConfig::default()
    }

    fn discord_config() -> AlertingConfig {
        AlertingConfig {
            discord_webhook_url: "https://discord.com/api/webhooks/test/test".to_string(),
            ..AlertingConfig::default()
        }
    }

    fn telegram_config() -> AlertingConfig {
        AlertingConfig {
            telegram_bot_token: "123:ABC".to_string(),
            telegram_chat_id: "-100123".to_string(),
            ..AlertingConfig::default()
        }
    }

    fn full_config() -> AlertingConfig {
        AlertingConfig {
            discord_webhook_url: "https://discord.com/api/webhooks/test/test".to_string(),
            telegram_bot_token: "123:ABC".to_string(),
            telegram_chat_id: "-100123".to_string(),
        }
    }

    #[test]
    fn test_alert_manager_empty_config() {
        let mgr = AlertManager::new(&empty_config());
        assert!(!mgr.has_discord());
        assert!(!mgr.has_telegram());
        assert!(!mgr.is_configured());
    }

    #[test]
    fn test_alert_manager_discord_only() {
        let mgr = AlertManager::new(&discord_config());
        assert!(mgr.has_discord());
        assert!(!mgr.has_telegram());
        assert!(mgr.is_configured());
    }

    #[test]
    fn test_alert_manager_telegram_only() {
        let mgr = AlertManager::new(&telegram_config());
        assert!(!mgr.has_discord());
        assert!(mgr.has_telegram());
        assert!(mgr.is_configured());
    }

    #[test]
    fn test_alert_manager_full_config() {
        let mgr = AlertManager::new(&full_config());
        assert!(mgr.has_discord());
        assert!(mgr.has_telegram());
        assert!(mgr.is_configured());
    }

    #[test]
    fn test_alert_type_title() {
        assert_eq!(AlertType::TradeExecuted.title(), "Trade Executed");
        assert_eq!(
            AlertType::CircuitBreakerTriggered.title(),
            "Circuit Breaker Triggered"
        );
        assert_eq!(AlertType::KillSwitch.title(), "Kill Switch");
        assert_eq!(AlertType::DailyPnl.title(), "Daily P&L");
        assert_eq!(AlertType::Error.title(), "Error");
    }

    #[test]
    fn test_alert_type_color() {
        assert_eq!(AlertType::TradeExecuted.color(), 0x2ECC71);
        assert_eq!(AlertType::CircuitBreakerTriggered.color(), 0xE74C3C);
        assert_eq!(AlertType::KillSwitch.color(), 0xE74C3C);
        assert_eq!(AlertType::DailyPnl.color(), 0x3498DB);
        assert_eq!(AlertType::Error.color(), 0xE67E22);
    }

    #[test]
    fn test_discord_embed_serialization() {
        let embed = DiscordEmbed {
            title: "Test".to_string(),
            description: "Hello".to_string(),
            color: 0x2ECC71,
            timestamp: Some("2025-01-01T00:00:00Z".to_string()),
        };
        let json = serde_json::to_value(&embed).unwrap();
        assert_eq!(json["title"], "Test");
        assert_eq!(json["description"], "Hello");
        assert_eq!(json["color"], 0x2ECC71);
    }

    #[test]
    fn test_trade_alert_serialization() {
        let alert = TradeAlert {
            market_id: "mkt-1".to_string(),
            side: "buy".to_string(),
            price: "0.50".to_string(),
            quantity: "10".to_string(),
            pnl: Some("5.00".to_string()),
            strategy: "sub_dollar".to_string(),
        };
        let json = serde_json::to_value(&alert).unwrap();
        assert_eq!(json["market_id"], "mkt-1");
        assert_eq!(json["strategy"], "sub_dollar");
        assert_eq!(json["pnl"], "5.00");
    }

    #[test]
    fn test_alert_type_serde_roundtrip() {
        for alert_type in [
            AlertType::TradeExecuted,
            AlertType::CircuitBreakerTriggered,
            AlertType::KillSwitch,
            AlertType::DailyPnl,
            AlertType::Error,
        ] {
            let json = serde_json::to_string(&alert_type).unwrap();
            let back: AlertType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, alert_type);
        }
    }

    #[tokio::test]
    async fn test_send_no_channels_configured() {
        let mgr = AlertManager::new(&empty_config());
        // Should succeed without sending anything
        let result = mgr.send(AlertType::Error, "test message").await;
        assert!(result.is_ok());
    }
}
