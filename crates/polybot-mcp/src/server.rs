use axum::{Json, Router, routing::get, routing::post};
use serde::{Deserialize, Serialize};
use tracing::info;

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

/// Build the Axum router with MCP-compatible endpoints.
pub fn build_router() -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/tools/list", get(list_tools))
        .route("/tools/call", post(call_tool))
}

/// Health check endpoint.
async fn health() -> &'static str {
    "ok"
}

/// List available MCP tools.
async fn list_tools() -> Json<serde_json::Value> {
    let tools = serde_json::json!({
        "tools": [
            {
                "name": "get_positions",
                "description": "Get all current trading positions",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "get_markets",
                "description": "List active Polymarket markets",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query for markets"
                        }
                    },
                    "required": []
                }
            },
            {
                "name": "place_order",
                "description": "Place a new order on a market",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "market_id": { "type": "string" },
                        "side": { "type": "string", "enum": ["Buy", "Sell"] },
                        "price": { "type": "string" },
                        "quantity": { "type": "string" }
                    },
                    "required": ["market_id", "side", "price", "quantity"]
                }
            }
        ]
    });
    Json(tools)
}

/// Handle an MCP tool call.
async fn call_tool(Json(request): Json<ToolRequest>) -> Json<ToolResponse> {
    info!(tool = %request.name, "MCP tool call received");

    let text = match request.name.as_str() {
        "get_positions" => {
            // TODO: wire up to ExecutionEngine
            "[]".to_string()
        }
        "get_markets" => {
            // TODO: wire up to market data
            "[]".to_string()
        }
        "place_order" => {
            // TODO: wire up to ExecutionEngine
            r#"{"status": "not_implemented"}"#.to_string()
        }
        _ => {
            format!("unknown tool: {}", request.name)
        }
    };

    Json(ToolResponse {
        content: vec![ContentBlock {
            content_type: "text".to_string(),
            text,
        }],
    })
}
