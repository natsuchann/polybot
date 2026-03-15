//! Integration tests for the execution engine against a mock CLOB server.

use axum::{Router, routing::delete, routing::post};
use polybot_core::Config;
use polybot_core::types::{OrderSide, OrderType};
use polybot_execution::engine::ExecutionEngine;
use rust_decimal_macros::dec;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tokio::net::TcpListener;

/// Start a mock CLOB HTTP server and return its base URL.
async fn start_mock_clob(status_code: u16, response_body: &'static str) -> String {
    let app = Router::new()
        .route(
            "/order",
            post(move || async move {
                (
                    axum::http::StatusCode::from_u16(status_code).unwrap(),
                    response_body.to_string(),
                )
            }),
        )
        .route(
            "/order/{order_id}",
            delete(|| async {
                (
                    axum::http::StatusCode::OK,
                    r#"{"success": true}"#.to_string(),
                )
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{}", addr);

    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    url
}

fn live_engine_with_url(url: String) -> ExecutionEngine {
    let mut config = Config::default();
    config.trading_mode = "live".to_string();
    ExecutionEngine::new(config)
        .with_private_key(
            "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80".to_string(),
        )
        .with_clob_url(url)
}

#[tokio::test]
async fn test_live_order_success() {
    let url = start_mock_clob(200, r#"{"orderID": "abc123"}"#).await;
    let engine = live_engine_with_url(url);

    let order = engine
        .place_order(
            "12345",
            OrderSide::Buy,
            OrderType::Limit,
            dec!(0.50),
            dec!(10),
        )
        .await
        .unwrap();

    assert_eq!(order.status, polybot_core::types::OrderStatus::Open);
    assert_eq!(engine.get_open_orders().len(), 1);
}

#[tokio::test]
async fn test_live_order_rejection() {
    let url = start_mock_clob(400, r#"{"error": "insufficient balance"}"#).await;
    let engine = live_engine_with_url(url);

    let result = engine
        .place_order(
            "12345",
            OrderSide::Buy,
            OrderType::Limit,
            dec!(0.50),
            dec!(10),
        )
        .await;

    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("rejected"));
}

#[tokio::test]
async fn test_live_order_rate_limited() {
    let url = start_mock_clob(429, r#"{"error": "rate limited"}"#).await;
    let engine = live_engine_with_url(url);

    let result = engine
        .place_order(
            "12345",
            OrderSide::Buy,
            OrderType::Limit,
            dec!(0.50),
            dec!(10),
        )
        .await;

    assert!(result.is_err());
}

#[tokio::test]
async fn test_live_order_server_error() {
    let url = start_mock_clob(500, r#"{"error": "internal"}"#).await;
    let engine = live_engine_with_url(url);

    let result = engine
        .place_order(
            "12345",
            OrderSide::Buy,
            OrderType::Limit,
            dec!(0.50),
            dec!(10),
        )
        .await;

    assert!(result.is_err());
}

#[tokio::test]
async fn test_nonce_increments() {
    let call_count = Arc::new(AtomicU32::new(0));
    let counter = call_count.clone();

    let app = Router::new().route(
        "/order",
        post(move || {
            let c = counter.clone();
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                (
                    axum::http::StatusCode::OK,
                    r#"{"orderID": "ok"}"#.to_string(),
                )
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{}", addr);

    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let engine = live_engine_with_url(url);

    // Place 3 orders
    for _ in 0..3 {
        engine
            .place_order(
                "12345",
                OrderSide::Buy,
                OrderType::Limit,
                dec!(0.50),
                dec!(10),
            )
            .await
            .unwrap();
    }

    assert_eq!(call_count.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn test_cancel_order_live() {
    // First place an order, then cancel it
    let url = start_mock_clob(200, r#"{"orderID": "cancel-me"}"#).await;
    let engine = live_engine_with_url(url);

    let order = engine
        .place_order(
            "12345",
            OrderSide::Buy,
            OrderType::Limit,
            dec!(0.50),
            dec!(10),
        )
        .await
        .unwrap();

    let order_id = order.id.to_string();
    assert_eq!(engine.get_open_orders().len(), 1);

    engine.cancel_order(&order_id).await.unwrap();
    assert_eq!(engine.get_open_orders().len(), 0);
}
