//! Data preparation binary for processing raw Polymarket on-chain trades
//! into backtest-ready Parquet files.
//!
//! Usage:
//!   cargo run --release --bin prepare-data
//!   cargo run --release --bin prepare-data -- --limit 1000000
//!   cargo run --release --bin prepare-data -- --markets data/parquet/markets_latest.parquet

use std::path::PathBuf;

use anyhow::Result;
use tracing_subscriber::EnvFilter;

use polybot_data::prepare::{PrepareConfig, run_pipeline};

fn main() -> Result<()> {
    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    // Parse simple CLI args
    let args: Vec<String> = std::env::args().collect();
    let mut config = PrepareConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--limit" => {
                i += 1;
                if i < args.len() {
                    config.limit = Some(args[i].parse().expect("--limit must be a number"));
                }
            }
            "--markets" => {
                i += 1;
                if i < args.len() {
                    config.markets_parquet = PathBuf::from(&args[i]);
                }
            }
            "--fills" => {
                i += 1;
                if i < args.len() {
                    config.order_fills_xz = PathBuf::from(&args[i]);
                }
            }
            "--output" => {
                i += 1;
                if i < args.len() {
                    config.output_dir = PathBuf::from(&args[i]);
                }
            }
            "--proxy" => {
                i += 1;
                if i < args.len() {
                    config.proxy = Some(args[i].clone());
                }
            }
            "--help" | "-h" => {
                println!("prepare-data: Process raw Polymarket trades into backtest Parquet files");
                println!();
                println!("Usage: prepare-data [OPTIONS]");
                println!();
                println!("Options:");
                println!(
                    "  --markets <PATH>   Markets parquet (default: data/parquet/markets_latest.parquet)"
                );
                println!(
                    "  --fills <PATH>     Order fills xz (default: data/poly_data/orderFilled_complete.csv.xz)"
                );
                println!("  --output <PATH>    Output dir (default: data/backtest)");
                println!("  --limit <N>        Max trades to process (default: all)");
                println!(
                    "  --proxy <URL>      HTTP proxy for Gamma API (or set POLYMARKET_PROXY env)"
                );
                println!("  --help             Show this help");
                return Ok(());
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    run_pipeline(&config)
}
