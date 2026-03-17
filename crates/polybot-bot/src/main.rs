//! Polybot — autonomous trading bot CLI entry point.
//!
//! Loads configuration from a TOML file, initializes the bot orchestrator,
//! and runs until Ctrl+C triggers graceful shutdown.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tracing::{error, info};

use polybot_bot::bot::Bot;
use polybot_bot::config::BotConfig;
use polybot_bot::http;
use polybot_bot::tournament::TournamentConfig;

/// Polybot — autonomous Polymarket trading bot.
#[derive(Parser, Debug)]
#[command(name = "polybot", about = "Autonomous Polymarket trading bot")]
struct Cli {
    /// Path to the TOML configuration file.
    #[arg(short, long)]
    config: String,

    /// Override the trading mode (paper or live).
    #[arg(short, long, value_parser = ["paper", "live"])]
    mode: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize tracing with JSON formatting
    tracing_subscriber::fmt()
        .json()
        .with_target(true)
        .with_thread_ids(true)
        .with_level(true)
        .init();

    let cli = Cli::parse();

    info!(config = %cli.config, "loading configuration");

    // Load config from TOML file
    let mut config = BotConfig::from_file(&cli.config)
        .with_context(|| format!("failed to load config from {}", cli.config))?;

    // Override mode if specified
    if let Some(mode) = &cli.mode {
        info!(mode = %mode, "overriding trading mode from CLI");
        config.trading.mode = mode.clone();
    }

    info!(
        version = env!("CARGO_PKG_VERSION"),
        mode = %config.trading.mode,
        strategies = ?config.trading.enabled_strategies,
        max_exposure_usd = config.trading.max_exposure_usd,
        "polybot starting"
    );

    // Pre-flight checks
    if config.trading.mode == "live" {
        if std::env::var("POLYMARKET_PRIVATE_KEY").is_err() {
            anyhow::bail!("POLYMARKET_PRIVATE_KEY not set — required for live trading");
        }
        info!("pre-flight: POLYMARKET_PRIVATE_KEY set");
    }
    if config.trading.enabled_strategies.is_empty() {
        anyhow::bail!("no strategies enabled — check config [strategies.*.enabled]");
    }
    if config.trading.max_exposure_usd <= 0.0 {
        anyhow::bail!("max_exposure_usd must be > 0");
    }
    info!(
        n_enabled = config.trading.enabled_strategies.len(),
        "pre-flight checks passed"
    );

    // Create the bot
    let bot = if config.tournament.enabled {
        Arc::new(Bot::with_tournament_and_drift(
            config.clone(),
            TournamentConfig {
                evaluation_window: config.tournament.evaluation_window,
                promotion_threshold: config.tournament.promotion_threshold,
                initial_elo: config.tournament.initial_elo,
                k_factor: config.tournament.k_factor,
            },
            config.ml.adwin_delta,
        ))
    } else {
        Arc::new(Bot::new(config.clone()))
    };

    // Spawn HTTP server
    let http_bot = bot.clone();
    let bind_addr = format!("{}:{}", config.http.bind, config.http.port);
    let http_handle = tokio::spawn(async move {
        if let Err(e) = http::start(&bind_addr, http_bot).await {
            error!(error = %e, "HTTP server error");
        }
    });

    // Handle Ctrl+C for graceful shutdown
    let shutdown_bot = bot.clone();
    let ctrl_c_handle = tokio::spawn(async move {
        match tokio::signal::ctrl_c().await {
            Ok(()) => {
                info!("received Ctrl+C, initiating graceful shutdown");
                shutdown_bot.kill().await;
            }
            Err(e) => {
                error!(error = %e, "failed to listen for Ctrl+C");
            }
        }
    });

    // Run the main bot loop
    let run_result = bot.run().await;

    // On shutdown: log final state
    let summary = bot.daily_summary().await;
    info!(
        total_pnl = summary.total_pnl,
        num_trades = summary.num_trades,
        win_rate = summary.win_rate,
        "polybot shutdown complete"
    );

    // Cancel background tasks
    http_handle.abort();
    ctrl_c_handle.abort();

    run_result
}
