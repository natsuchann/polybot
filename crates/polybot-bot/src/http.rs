//! HTTP server for health checks, Prometheus metrics, positions, and kill switch.
//!
//! Uses `axum` with `Arc<Bot>` shared state for all handlers.

use std::convert::Infallible;
use std::sync::Arc;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{ConnectInfo, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    response::sse::{Event, KeepAlive, Sse},
    routing::{get, post},
};
use prometheus::TextEncoder;
use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;
use tower_http::services::{ServeDir, ServeFile};
use tracing::{error, info, warn};

use crate::bot::{Bot, BotStatus, BotTrade, EquityPoint, ScannerOpportunity};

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
    pub total_pnl: f64,
    pub total_exposure: f64,
    pub max_exposure_usd: f64,
    pub win_rate: f64,
    pub timestamp: i64,
}

/// Per-strategy trade breakdown for the status endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub question: String,
    pub url: String,
}

/// Paginated trades response.
#[derive(Debug, Serialize, Deserialize)]
pub struct TradesPageResponse {
    pub trades: Vec<BotTrade>,
    pub total: usize,
    pub page: usize,
    pub per_page: usize,
}

/// Bot configuration summary for the dashboard.
#[derive(Debug, Serialize, Deserialize)]
pub struct ConfigResponse {
    pub mode: String,
    pub max_exposure_usd: f64,
    pub max_positions: u32,
    pub max_position_pct: f64,
    pub loop_interval_ms: u64,
    pub enabled_strategies: Vec<String>,
    pub risk: RiskSummary,
    pub flb_params: FlbParamsSummary,
}

/// Risk configuration summary.
#[derive(Debug, Serialize, Deserialize)]
pub struct RiskSummary {
    pub circuit_breaker_consecutive_losses: u32,
    pub daily_loss_limit_pct: f64,
    pub weekly_loss_limit_pct: f64,
}

/// FLB strategy parameter summary.
#[derive(Debug, Serialize, Deserialize)]
pub struct FlbParamsSummary {
    pub min_bias_bps: f64,
    pub max_no_price: f64,
    pub min_volume: f64,
}

/// Trades query parameters for filtering/pagination.
#[derive(Debug, Deserialize)]
struct TradesQuery {
    page: Option<usize>,
    per_page: Option<usize>,
    strategy: Option<String>,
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
            let url = if pos.slug.is_empty() {
                String::new()
            } else {
                format!("https://polymarket.com/event/{}", pos.slug)
            };
            PositionResponse {
                key,
                market_id: pos.market_id.clone(),
                strategy: pos.strategy.clone(),
                side: pos.side.clone(),
                quantity: pos.quantity.to_string(),
                avg_entry_price: pos.avg_entry_price.to_string(),
                unrealized_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pos.unrealized_pnl).unwrap_or(0.0),
                realized_pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pos.realized_pnl).unwrap_or(0.0),
                question: pos.question.clone(),
                url,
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
            rust_decimal::prelude::ToPrimitive::to_f64(&cb.daily_pnl).unwrap_or(0.0),
            rust_decimal::prelude::ToPrimitive::to_f64(&cb.weekly_pnl).unwrap_or(0.0),
            cb.halted,
            cb.consecutive_losses,
        )
    };
    let (total_trades, strategy_breakdown) = {
        let trades = bot.trades.read().await;
        let mut by_strat: std::collections::HashMap<String, (usize, rust_decimal::Decimal, usize)> =
            std::collections::HashMap::new();
        for t in trades.iter() {
            let entry = by_strat.entry(t.strategy.clone()).or_default();
            entry.0 += 1;
            entry.1 += t.pnl;
            if t.pnl > rust_decimal::Decimal::ZERO {
                entry.2 += 1;
            }
        }
        let mut breakdown: Vec<StrategyBreakdown> = by_strat
            .into_iter()
            .map(|(strategy, (trades, pnl, wins))| StrategyBreakdown {
                strategy,
                trades,
                pnl: rust_decimal::prelude::ToPrimitive::to_f64(&pnl).unwrap_or(0.0),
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

    let total_pnl = bot.calculate_total_pnl();
    let total_exposure = bot.calculate_total_exposure();
    let win_rate = bot.calculate_win_rate().await;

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
        total_pnl,
        total_exposure,
        max_exposure_usd: bot.config.trading.max_exposure_usd,
        win_rate,
        timestamp: chrono::Utc::now().timestamp_millis(),
    };

    (StatusCode::OK, Json(response))
}

/// `GET /api/trades` — return trades with pagination and optional strategy filter.
async fn trades_page_handler(
    State(bot): State<Arc<Bot>>,
    Query(q): Query<TradesQuery>,
) -> Json<TradesPageResponse> {
    let trades = bot.trades.read().await;
    let filtered: Vec<_> = trades
        .iter()
        .filter(|t| q.strategy.as_ref().is_none_or(|s| &t.strategy == s))
        .cloned()
        .collect();
    let total = filtered.len();
    let page = q.page.unwrap_or(1).max(1);
    let per_page = q.per_page.unwrap_or(50).min(200);
    let start = (page - 1) * per_page;
    let page_trades: Vec<_> = filtered
        .into_iter()
        .rev()
        .skip(start)
        .take(per_page)
        .collect();
    Json(TradesPageResponse {
        trades: page_trades,
        total,
        page,
        per_page,
    })
}

/// `GET /api/equity` — return equity curve data points.
async fn equity_handler(State(bot): State<Arc<Bot>>) -> Json<Vec<EquityPoint>> {
    let curve = bot.equity_curve.read().await;
    Json(curve.iter().cloned().collect())
}

/// `GET /api/scanner` — return FLB scanner opportunities.
async fn scanner_handler(State(bot): State<Arc<Bot>>) -> Json<Vec<ScannerOpportunity>> {
    Json(bot.cached_scanner.read().await.clone())
}

/// `GET /api/config` — return bot configuration summary.
async fn config_handler(State(bot): State<Arc<Bot>>) -> Json<ConfigResponse> {
    let config = &bot.config;

    let enabled_strategies = config.enabled_strategies();

    let flb_params = {
        // Look for longshot_bias strategy params in config
        let flb_config = config.strategies.get("longshot_bias");
        if let Some(sp) = flb_config {
            FlbParamsSummary {
                min_bias_bps: sp
                    .params
                    .get("min_bias_bps")
                    .and_then(|v| v.as_integer())
                    .unwrap_or(100) as f64,
                max_no_price: sp
                    .params
                    .get("max_no_price")
                    .and_then(|v| v.as_float())
                    .unwrap_or(0.85),
                min_volume: sp
                    .params
                    .get("min_volume")
                    .and_then(|v| v.as_float())
                    .unwrap_or(5000.0),
            }
        } else {
            FlbParamsSummary {
                min_bias_bps: 100.0,
                max_no_price: 0.85,
                min_volume: 5000.0,
            }
        }
    };

    Json(ConfigResponse {
        mode: config.trading.mode.clone(),
        max_exposure_usd: config.trading.max_exposure_usd,
        max_positions: config.trading.max_positions,
        max_position_pct: config.trading.max_position_pct,
        loop_interval_ms: config.trading.loop_interval_ms,
        enabled_strategies,
        risk: RiskSummary {
            circuit_breaker_consecutive_losses: config.risk.circuit_breaker_consecutive_losses,
            daily_loss_limit_pct: config.risk.circuit_breaker_daily_loss_pct,
            weekly_loss_limit_pct: config.risk.circuit_breaker_weekly_loss_pct,
        },
        flb_params,
    })
}

/// `GET /api/events` — SSE stream of bot events.
async fn events_handler(
    State(bot): State<Arc<Bot>>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let rx = bot.event_tx.subscribe();
    let stream = BroadcastStream::new(rx)
        .filter_map(|r| r.ok())
        .map(|event| {
            Ok(Event::default()
                .json_data(&event)
                .unwrap_or_else(|_| Event::default().data("error")))
        });
    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(15))
            .text("ping"),
    )
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

/// HTTP server wrapping an axum Router.
pub struct HttpServer;

impl HttpServer {
    /// Build the axum Router with all routes.
    pub fn router(bot: Arc<Bot>) -> Router {
        let api = Router::new()
            .route("/health", get(health_handler))
            .route("/status", get(status_handler))
            .route("/metrics", get(metrics_handler))
            .route("/positions", get(positions_handler))
            .route("/trades", get(trades_page_handler))
            .route("/equity", get(equity_handler))
            .route("/scanner", get(scanner_handler))
            .route("/config", get(config_handler))
            .route("/events", get(events_handler))
            .route("/kill", post(kill_handler))
            .with_state(bot);

        Router::new().nest("/api", api).fallback_service(
            ServeDir::new("frontend/build")
                .not_found_service(ServeFile::new("frontend/build/index.html")),
        )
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
        let tmp = tempfile::NamedTempFile::new().expect("failed to create temp file");
        let path = tmp.into_temp_path().to_path_buf();
        let _ = std::fs::remove_file(&path);
        let mut config = BotConfig::default();
        config.trading.trade_history_path = path.to_string_lossy().to_string();
        Arc::new(Bot::new(config))
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let bot = test_bot();
        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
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
                    .uri("/api/metrics")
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
                    .uri("/api/status")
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
                .uri("/api/kill")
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
                .uri("/api/kill")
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
                .uri("/api/kill")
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
                .uri("/api/kill")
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
                    .uri("/api/positions")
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
            pnl: dec!(0),
            predicted_probability: 0.5,
            timestamp: chrono::Utc::now(),
        };
        bot.update_position(&trade);

        let app = HttpServer::router(bot);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/positions")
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
                    .uri("/api/status")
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
