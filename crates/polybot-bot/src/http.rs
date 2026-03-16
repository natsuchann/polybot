//! HTTP server for health checks, Prometheus metrics, positions, and kill switch.
//!
//! Uses `axum` with `Arc<Bot>` shared state for all handlers.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{ConnectInfo, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use prometheus::TextEncoder;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

use crate::bot::{Bot, BotStatus};

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

/// Health check response.
#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub uptime_secs: u64,
    pub mode: String,
    pub active_positions: usize,
}

/// Bot status response with operational metrics.
#[derive(Debug, Serialize, Deserialize)]
pub struct StatusResponse {
    pub status: String,
    pub mode: String,
    pub uptime_secs: u64,
    pub active_positions: usize,
    pub kill_switch: bool,
    pub total_trades: usize,
    pub daily_pnl: f64,
    pub weekly_pnl: f64,
    pub circuit_breaker_halted: bool,
    pub consecutive_losses: u32,
    pub strategy_breakdown: Vec<StrategyBreakdown>,
}

/// Per-strategy trade breakdown for the status endpoint.
#[derive(Debug, Serialize, Deserialize)]
pub struct StrategyBreakdown {
    pub strategy: String,
    pub trades: usize,
    pub pnl: f64,
    pub wins: usize,
}

/// Kill switch response.
#[derive(Debug, Serialize, Deserialize)]
pub struct KillResponse {
    pub status: String,
    pub message: String,
}

/// Position entry for the positions endpoint.
#[derive(Debug, Serialize, Deserialize)]
pub struct PositionResponse {
    pub key: String,
    pub market_id: String,
    pub strategy: String,
    pub side: String,
    pub quantity: String,
    pub avg_entry_price: String,
    pub unrealized_pnl: f64,
    pub realized_pnl: f64,
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /health` — returns 200 with uptime and status.
async fn health_handler(State(bot): State<Arc<Bot>>) -> impl IntoResponse {
    let response = HealthResponse {
        status: "healthy".to_string(),
        uptime_secs: bot.uptime_secs(),
        mode: bot.config.trading.mode.clone(),
        active_positions: bot.positions.len(),
    };
    (StatusCode::OK, Json(response))
}

/// `GET /metrics` — returns Prometheus metrics in text format.
async fn metrics_handler() -> impl IntoResponse {
    let encoder = TextEncoder::new();
    let metric_families = prometheus::gather();
    match encoder.encode_to_string(&metric_families) {
        Ok(output) => (
            StatusCode::OK,
            [("content-type", "text/plain; charset=utf-8")],
            output,
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            [("content-type", "text/plain; charset=utf-8")],
            format!("error encoding metrics: {}", e),
        ),
    }
}

/// `POST /kill` — trigger the kill switch (requires authentication).
///
/// Authentication is checked in this order:
/// 1. If `POLYBOT_KILL_TOKEN` env var is set, the request must include an
///    `X-Kill-Token` header with a matching value.
/// 2. If the env var is NOT set, only requests from localhost (127.0.0.1 / ::1)
///    are accepted.
async fn kill_handler(
    State(bot): State<Arc<Bot>>,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    headers: HeaderMap,
) -> impl IntoResponse {
    // --- auth check ---
    match std::env::var("POLYBOT_KILL_TOKEN").ok() {
        Some(expected_token) => {
            let provided = headers
                .get("X-Kill-Token")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if provided != expected_token {
                warn!(remote = %addr, "http.kill_unauthorized — bad or missing X-Kill-Token");
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(KillResponse {
                        status: "unauthorized".to_string(),
                        message: "Invalid or missing X-Kill-Token header.".to_string(),
                    }),
                );
            }
        }
        None => {
            let ip = addr.ip();
            if !ip.is_loopback() {
                warn!(remote = %addr, "http.kill_unauthorized — remote caller, no POLYBOT_KILL_TOKEN set");
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(KillResponse {
                        status: "unauthorized".to_string(),
                        message: "Kill endpoint restricted to localhost when POLYBOT_KILL_TOKEN is not set.".to_string(),
                    }),
                );
            }
        }
    }

    // --- auth passed ---
    error!("http.kill_switch_triggered");
    bot.kill().await;

    (
        StatusCode::OK,
        Json(KillResponse {
            status: "kill_switch_activated".to_string(),
            message: "All orders cancelled, bot shutting down.".to_string(),
        }),
    )
}

/// `GET /positions` — return current positions as JSON.
async fn positions_handler(State(bot): State<Arc<Bot>>) -> impl IntoResponse {
    let positions: Vec<PositionResponse> = bot
        .positions
        .iter()
        .map(|entry| {
            let key = entry.key().clone();
            let pos = entry.value();
            PositionResponse {
                key,
                market_id: pos.market_id.clone(),
                strategy: pos.strategy.clone(),
                side: pos.side.clone(),
                quantity: pos.quantity.to_string(),
                avg_entry_price: pos.avg_entry_price.to_string(),
                unrealized_pnl: pos.unrealized_pnl,
                realized_pnl: pos.realized_pnl,
            }
        })
        .collect();

    (StatusCode::OK, Json(positions))
}

/// `GET /status` — return bot status with operational metrics.
async fn status_handler(State(bot): State<Arc<Bot>>) -> impl IntoResponse {
    let bot_status = bot.status();
    let status_str = match bot_status {
        BotStatus::Running => "running",
        BotStatus::Halted => "halted",
        BotStatus::Killed => "killed",
    };

    let (daily_pnl, weekly_pnl, halted, consecutive_losses) = {
        let cb = bot.circuit_breaker.read().await;
        (
            cb.daily_pnl,
            cb.weekly_pnl,
            cb.halted,
            cb.consecutive_losses,
        )
    };
    let (total_trades, strategy_breakdown) = {
        let trades = bot.trades.read().await;
        let mut by_strat: std::collections::HashMap<String, (usize, f64, usize)> =
            std::collections::HashMap::new();
        for t in trades.iter() {
            let entry = by_strat.entry(t.strategy.clone()).or_default();
            entry.0 += 1;
            entry.1 += t.pnl;
            if t.pnl > 0.0 {
                entry.2 += 1;
            }
        }
        let mut breakdown: Vec<StrategyBreakdown> = by_strat
            .into_iter()
            .map(|(strategy, (trades, pnl, wins))| StrategyBreakdown {
                strategy,
                trades,
                pnl,
                wins,
            })
            .collect();
        breakdown.sort_by(|a, b| {
            b.pnl
                .partial_cmp(&a.pnl)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        (trades.len(), breakdown)
    };

    let response = StatusResponse {
        status: status_str.to_string(),
        mode: bot.config.trading.mode.clone(),
        uptime_secs: bot.uptime_secs(),
        active_positions: bot.positions.len(),
        kill_switch: bot_status == BotStatus::Killed,
        total_trades,
        daily_pnl,
        weekly_pnl,
        circuit_breaker_halted: halted,
        consecutive_losses,
        strategy_breakdown,
    };

    (StatusCode::OK, Json(response))
}

/// `GET /trades` — return recent trades (last 100).
async fn trades_handler(State(bot): State<Arc<Bot>>) -> impl IntoResponse {
    let trades = bot.trades.read().await;
    let recent: Vec<_> = trades.iter().rev().take(100).cloned().collect();
    (StatusCode::OK, Json(recent))
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

/// HTTP server wrapping an axum Router.
pub struct HttpServer;

impl HttpServer {
    /// Build the axum Router with all routes.
    pub fn router(bot: Arc<Bot>) -> Router {
        Router::new()
            .route("/health", get(health_handler))
            .route("/metrics", get(metrics_handler))
            .route("/kill", post(kill_handler))
            .route("/positions", get(positions_handler))
            .route("/trades", get(trades_handler))
            .route("/status", get(status_handler))
            .with_state(bot)
    }
}

/// Start the HTTP server on the given bind address.
///
/// This function spawns the server and runs until the listener is dropped.
pub async fn start(bind_addr: &str, bot: Arc<Bot>) -> Result<()> {
    let app = HttpServer::router(bot);
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;

    info!(bind = bind_addr, "http.server_started");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await
    .map_err(|e| anyhow::anyhow!("HTTP server error: {}", e))?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::{Bot, BotTrade};
    use crate::config::BotConfig;
    use axum::body::Body;
    use axum::http::Request;
    use rust_decimal_macros::dec;
    use std::net::SocketAddr;
    use tower::ServiceExt;

    fn test_bot() -> Arc<Bot> {
        Arc::new(Bot::new(BotConfig::default()))
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let bot = test_bot();
        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let health: HealthResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(health.status, "healthy");
        assert_eq!(health.mode, "paper");
    }

    #[tokio::test]
    async fn test_metrics_endpoint() {
        let bot = test_bot();
        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_status_endpoint() {
        let bot = test_bot();
        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let status: StatusResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(status.status, "running");
        assert!(!status.kill_switch);
        assert_eq!(status.total_trades, 0);
        assert!((status.daily_pnl - 0.0).abs() < 1e-10);
        assert!(!status.circuit_breaker_halted);
        assert!(status.strategy_breakdown.is_empty());
    }

    /// All kill-auth scenarios in one test to avoid env-var race conditions
    /// between parallel test threads.
    #[tokio::test]
    async fn test_kill_endpoint() {
        // SAFETY: env var mutation is confined to this single test function;
        // no other test reads POLYBOT_KILL_TOKEN.
        unsafe { std::env::remove_var("POLYBOT_KILL_TOKEN") };

        // ---- Scenario 1: localhost allowed when no token env var ----
        {
            let bot = test_bot();
            let app = HttpServer::router(bot.clone());

            let localhost: SocketAddr = "127.0.0.1:9999".parse().unwrap();
            let mut req = Request::builder()
                .method("POST")
                .uri("/kill")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(localhost));

            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);

            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let kill: KillResponse = serde_json::from_slice(&body).unwrap();
            assert_eq!(kill.status, "kill_switch_activated");
            assert_eq!(bot.status(), BotStatus::Killed);
        }

        // ---- Scenario 2: remote rejected when no token env var ----
        {
            let bot = test_bot();
            let app = HttpServer::router(bot.clone());

            let remote: SocketAddr = "203.0.113.1:12345".parse().unwrap();
            let mut req = Request::builder()
                .method("POST")
                .uri("/kill")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(remote));

            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let kill: KillResponse = serde_json::from_slice(&body).unwrap();
            assert_eq!(kill.status, "unauthorized");
        }

        // ---- Scenario 3: valid token from remote IP ----
        unsafe { std::env::set_var("POLYBOT_KILL_TOKEN", "secret-test-token") };
        {
            let bot = test_bot();
            let app = HttpServer::router(bot.clone());

            let remote: SocketAddr = "203.0.113.1:12345".parse().unwrap();
            let mut req = Request::builder()
                .method("POST")
                .uri("/kill")
                .header("X-Kill-Token", "secret-test-token")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(remote));

            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);

            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let kill: KillResponse = serde_json::from_slice(&body).unwrap();
            assert_eq!(kill.status, "kill_switch_activated");
        }

        // ---- Scenario 4: wrong token rejected even from localhost ----
        unsafe { std::env::set_var("POLYBOT_KILL_TOKEN", "real-secret") };
        {
            let bot = test_bot();
            let app = HttpServer::router(bot.clone());

            let localhost: SocketAddr = "127.0.0.1:9999".parse().unwrap();
            let mut req = Request::builder()
                .method("POST")
                .uri("/kill")
                .header("X-Kill-Token", "wrong-secret")
                .body(Body::empty())
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(localhost));

            let response = app.oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        }

        // Clean up
        unsafe { std::env::remove_var("POLYBOT_KILL_TOKEN") };
    }

    #[tokio::test]
    async fn test_positions_endpoint_empty() {
        let bot = test_bot();
        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/positions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let positions: Vec<PositionResponse> = serde_json::from_slice(&body).unwrap();
        assert!(positions.is_empty());
    }

    #[tokio::test]
    async fn test_positions_endpoint_with_positions() {
        let bot = test_bot();

        // Add a position
        let trade = BotTrade {
            market_id: "mkt-1".to_string(),
            strategy: "test".to_string(),
            side: "buy".to_string(),
            price: dec!(0.50),
            quantity: dec!(10),
            fee: dec!(0),
            pnl: 0.0,
            timestamp: chrono::Utc::now(),
        };
        bot.update_position(&trade);

        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/positions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let positions: Vec<PositionResponse> = serde_json::from_slice(&body).unwrap();
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].market_id, "mkt-1");
    }

    #[tokio::test]
    async fn test_status_after_kill() {
        let bot = test_bot();
        bot.kill().await;

        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let status: StatusResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(status.status, "killed");
        assert!(status.kill_switch);
    }

    #[tokio::test]
    async fn test_health_response_fields() {
        let response = HealthResponse {
            status: "healthy".to_string(),
            uptime_secs: 42,
            mode: "paper".to_string(),
            active_positions: 3,
        };
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["status"], "healthy");
        assert_eq!(json["uptime_secs"], 42);
        assert_eq!(json["active_positions"], 3);
    }

    #[tokio::test]
    async fn test_kill_response_serialization() {
        let response = KillResponse {
            status: "kill_switch_activated".to_string(),
            message: "test".to_string(),
        };
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["status"], "kill_switch_activated");
    }
}
