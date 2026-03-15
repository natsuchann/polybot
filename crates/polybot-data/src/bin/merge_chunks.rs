//! Merge existing trade chunks into a single trades.parquet.
//! Usage: cargo run --release --bin merge-chunks

use anyhow::Result;
use polybot_data::prepare::merge_trade_chunks;
use std::path::PathBuf;
use tracing::info;

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter("info").init();

    let chunks_dir = PathBuf::from("data/backtest/chunks");
    let output_path = PathBuf::from("data/backtest/trades_full.parquet");

    // Collect chunk files sorted by name
    let mut chunk_paths: Vec<PathBuf> = std::fs::read_dir(&chunks_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "parquet").unwrap_or(false))
        .collect();
    chunk_paths.sort();

    info!(n_chunks = chunk_paths.len(), "found chunks to merge");

    merge_trade_chunks(&chunk_paths, &output_path)?;

    info!("merge complete");
    Ok(())
}
