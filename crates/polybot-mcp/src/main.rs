use anyhow::Result;
use tracing::info;
use tracing_subscriber::EnvFilter;

use polybot_core::Config;
use polybot_execution::engine::ExecutionEngine;
use polybot_mcp::server;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    // Load config — defaults to paper mode
    let config = Config::default();
    let engine = ExecutionEngine::new(config);

    let app = server::build_router(engine);

    let addr = "0.0.0.0:3001";
    info!(addr = %addr, "starting polybot MCP server");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
