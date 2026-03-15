use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    routing::{get, post},
};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use polybot_core::types::{OrderSide, OrderType};
use polybot_execution::engine::ExecutionEngine;

/// Shared application state.
pub type AppState = Arc<ExecutionEngine>;

/// Request payload for the MCP tool invocation endpoint.
#[derive(Debug, Deserialize)]
pub struct ToolRequest {
    pub name: String,
    pub arguments: serde_json::Value,
}

/// Response payload returned from tool invocations.
#[derive(Debug, Serialize)]
pub struct ToolResponse {
    pub content: Vec<ContentBlock>,
}

/// A single content block in the MCP response.
#[derive(Debug, Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub content_type: String,
    pub text: String,
}

impl ToolResponse {
    fn text(s: String) -> Self {
        Self {
            content: vec![ContentBlock {
                content_type: "text".to_string(),
                text: s,
            }],
        }
    }

    fn error(msg: String) -> Self {
        Self::text(format!("{{\"error\": \"{}\"}}", msg.replace('"', "\\\"")))
    }
}

/// Build the Axum router with MCP-compatible endpoints.
pub fn build_router(engine: ExecutionEngine) -> Router {
    let state: AppState = Arc::new(engine);

    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_endpoint))
        .route("/tools/list", get(list_tools))
        .route("/tools/call", post(call_tool))
        .with_state(state)
}

/// Prometheus metrics endpoint.
async fn metrics_endpoint() -> String {
    polybot_execution::metrics::encode_metrics()
}

/// Health check endpoint.
async fn health(State(engine): State<AppState>) -> Json<serde_json::Value> {
    let positions = engine.get_positions();
    let orders = engine.get_open_orders();
    Json(serde_json::json!({
        "status": "ok",
        "mode": if engine.is_paper() { "paper" } else { "live" },
        "open_positions": positions.len(),
        "open_orders": orders.len(),
    }))
}

/// List available MCP tools.
async fn list_tools() -> Json<serde_json::Value> {
    let tools = serde_json::json!({
        "tools": [
            {
                "name": "get_positions",
                "description": "Get all current trading positions with P&L",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "get_open_orders",
                "description": "Get all currently open orders",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "place_order",
                "description": "Place a new order on a Polymarket market",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "market_id": { "type": "string", "description": "Token ID of the market" },
                        "side": { "type": "string", "enum": ["Buy", "Sell"] },
                        "price": { "type": "string", "description": "Limit price (0.01 - 0.99)" },
                        "quantity": { "type": "string", "description": "Number of shares" }
                    },
                    "required": ["market_id", "side", "price", "quantity"]
                }
            },
            {
                "name": "cancel_order",
                "description": "Cancel an open order by ID",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "order_id": { "type": "string" }
                    },
                    "required": ["order_id"]
                }
            },
            {
                "name": "cancel_all",
                "description": "Cancel all open orders (kill switch)",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        ]
    });
    Json(tools)
}

/// Handle an MCP tool call.
async fn call_tool(
    State(engine): State<AppState>,
    Json(request): Json<ToolRequest>,
) -> Json<ToolResponse> {
    info!(tool = %request.name, "MCP tool call");

    let response = match request.name.as_str() {
        "get_positions" => handle_get_positions(&engine),
        "get_open_orders" => handle_get_open_orders(&engine),
        "place_order" => handle_place_order(&engine, &request.arguments).await,
        "cancel_order" => handle_cancel_order(&engine, &request.arguments).await,
        "cancel_all" => handle_cancel_all(&engine).await,
        _ => {
            warn!(tool = %request.name, "unknown tool");
            ToolResponse::error(format!("unknown tool: {}", request.name))
        }
    };

    Json(response)
}

fn handle_get_positions(engine: &ExecutionEngine) -> ToolResponse {
    let positions = engine.get_positions();
    let json = serde_json::to_string_pretty(&positions).unwrap_or_else(|_| "[]".to_string());
    ToolResponse::text(json)
}

fn handle_get_open_orders(engine: &ExecutionEngine) -> ToolResponse {
    let orders = engine.get_open_orders();
    let json = serde_json::to_string_pretty(&orders).unwrap_or_else(|_| "[]".to_string());
    ToolResponse::text(json)
}

async fn handle_place_order(engine: &ExecutionEngine, args: &serde_json::Value) -> ToolResponse {
    let market_id = match args.get("market_id").and_then(|v| v.as_str()) {
        Some(id) => id,
        None => return ToolResponse::error("missing market_id".to_string()),
    };

    let side = match args.get("side").and_then(|v| v.as_str()) {
        Some("Buy") => OrderSide::Buy,
        Some("Sell") => OrderSide::Sell,
        _ => return ToolResponse::error("invalid side: must be 'Buy' or 'Sell'".to_string()),
    };

    let price: Decimal = match args
        .get("price")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse().ok())
    {
        Some(p) => p,
        None => return ToolResponse::error("invalid price".to_string()),
    };

    let quantity: Decimal = match args
        .get("quantity")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse().ok())
    {
        Some(q) => q,
        None => return ToolResponse::error("invalid quantity".to_string()),
    };

    match engine
        .place_order(market_id, side, OrderType::Limit, price, quantity)
        .await
    {
        Ok(order) => {
            let json = serde_json::to_string_pretty(&order).unwrap_or_else(|_| "{}".to_string());
            ToolResponse::text(json)
        }
        Err(e) => ToolResponse::error(format!("order failed: {e}")),
    }
}

async fn handle_cancel_order(engine: &ExecutionEngine, args: &serde_json::Value) -> ToolResponse {
    let order_id = match args.get("order_id").and_then(|v| v.as_str()) {
        Some(id) => id,
        None => return ToolResponse::error("missing order_id".to_string()),
    };

    match engine.cancel_order(order_id).await {
        Ok(()) => ToolResponse::text(format!("{{\"cancelled\": \"{order_id}\"}}")),
        Err(e) => ToolResponse::error(format!("cancel failed: {e}")),
    }
}

async fn handle_cancel_all(engine: &ExecutionEngine) -> ToolResponse {
    match engine.cancel_all().await {
        Ok(count) => ToolResponse::text(format!("{{\"cancelled_count\": {count}}}")),
        Err(e) => ToolResponse::error(format!("cancel_all failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use polybot_core::Config;
    use tower::ServiceExt;

    fn test_router() -> Router {
        let engine = ExecutionEngine::new(Config::default());
        build_router(engine)
    }

    #[tokio::test]
    async fn test_health_returns_ok() {
        let app = test_router();
        let resp = app
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ok");
        assert_eq!(json["mode"], "paper");
    }

    #[tokio::test]
    async fn test_list_tools_returns_5_tools() {
        let app = test_router();
        let resp = app
            .oneshot(Request::get("/tools/list").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let tools = json["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 5);
    }

    #[tokio::test]
    async fn test_call_get_positions_empty() {
        let app = test_router();
        let payload = serde_json::json!({
            "name": "get_positions",
            "arguments": {}
        });

        let resp = app
            .oneshot(
                Request::post("/tools/call")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["content"][0]["text"], "[]");
    }

    #[tokio::test]
    async fn test_call_place_order_paper() {
        let app = test_router();
        let payload = serde_json::json!({
            "name": "place_order",
            "arguments": {
                "market_id": "token-123",
                "side": "Buy",
                "price": "0.50",
                "quantity": "10"
            }
        });

        let resp = app
            .oneshot(
                Request::post("/tools/call")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let order_text = json["content"][0]["text"].as_str().unwrap();
        let order: serde_json::Value = serde_json::from_str(order_text).unwrap();
        assert_eq!(order["status"], "Filled");
        assert_eq!(order["market_id"], "token-123");
    }

    #[tokio::test]
    async fn test_call_unknown_tool() {
        let app = test_router();
        let payload = serde_json::json!({
            "name": "nonexistent_tool",
            "arguments": {}
        });

        let resp = app
            .oneshot(
                Request::post("/tools/call")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let text = json["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("unknown tool"));
    }

    #[tokio::test]
    async fn test_place_order_missing_params() {
        let app = test_router();
        let payload = serde_json::json!({
            "name": "place_order",
            "arguments": {
                "market_id": "token-123"
            }
        });

        let resp = app
            .oneshot(
                Request::post("/tools/call")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let text = json["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("error"));
    }
}
