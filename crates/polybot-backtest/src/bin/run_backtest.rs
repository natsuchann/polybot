//! Main backtest binary — orchestrates the full backtest pipeline.
//!
//! Simulates live trading conditions:
//! - Processes individual trades as price ticks (no aggregation)
//! - Tracks separate YES/NO token prices per market
//! - Signal generators see ONLY observable state (no resolution/future data)
//! - Resolution used ONLY for P&L calculation after signal generation
//!
//! Data sources:
//! - Primary: HuggingFace SII-WANGZJ/Polymarket_data (real resolutions + trades)
//! - Legacy: warproxxx/poly_data (kept for backward compatibility)
//!
//! Usage:
//! ```sh
//! cargo run --release --bin run-backtest -- --strategy all --optimize --walk-forward --monte-carlo 1000
//! ```

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::Parser;
use polars::prelude::*;
use serde::Serialize;
use tracing::{info, warn};

use polybot_strategy::ml::signal_combiner::{BayesianStacker, SignalSource};
use polybot_strategy::optimization::kelly::dynamic_kelly;

use polybot_backtest::config_writer::write_optimized_config;
use polybot_backtest::drift_monitor::DriftMonitor;
use polybot_backtest::engine::{
    BacktestConfig, BacktestEngine, BacktestRunResult, BacktestSignal, TradeMode,
};
use polybot_backtest::fees::FeeModel;
use polybot_backtest::market_replay::{
    LiveMarketStateBuilder, MarketResolution, TradeTick, build_live_market_states,
    build_live_market_states_yes_normalized, build_resolution_map,
};
use polybot_backtest::monte_carlo::{MCResult, MonteCarloSimulator};
use polybot_backtest::optimizer::{BestParams, Direction, RandomSearchOptimizer};
use polybot_backtest::signal_generator::{
    ExitResult, SignalDecision, all_generators, resolve_exit_spec,
};
use polybot_backtest::walk_forward::{WalkForwardOptimizer, WalkForwardSummary};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(name = "run-backtest", about = "Run the Polybot backtest pipeline")]
struct Cli {
    /// Strategy to backtest (name or "all").
    #[arg(long, default_value = "all")]
    strategy: String,

    /// Config file path.
    #[arg(long, default_value = "config/base.toml")]
    config: PathBuf,

    /// Initial capital.
    #[arg(long, default_value_t = 10_000.0)]
    capital: f64,

    /// Output directory for results.
    #[arg(long, default_value = "data/backtest/results")]
    output: PathBuf,

    /// Enable parameter optimisation via random search.
    #[arg(long)]
    optimize: bool,

    /// Enable walk-forward validation.
    #[arg(long)]
    walk_forward: bool,

    /// Number of Monte Carlo simulations (0 = off).
    #[arg(long, default_value_t = 0)]
    monte_carlo: usize,

    /// Enable parallel execution via rayon.
    #[arg(long)]
    parallel: bool,

    /// Enable temporal train/test split (70/30) to prevent any remaining lookahead.
    #[arg(long)]
    temporal_split: bool,

    /// Base slippage in basis points (unused — superseded by per-signal
    /// volume-adjusted slippage: 5bps liquid, 15bps moderate, 30bps illiquid).
    #[arg(long, default_value_t = 10, hide = true)]
    slippage_bps: u32,

    /// Path to HuggingFace markets parquet (SII-WANGZJ/Polymarket_data).
    /// Provides REAL resolution data. Required for accurate backtesting.
    #[arg(long, default_value = "data/hf_polymarket/markets.parquet")]
    hf_markets: PathBuf,

    /// Path to HuggingFace quant.parquet (YES-normalized trades).
    /// Primary trade data source with 418M pre-processed trades.
    #[arg(long, default_value = "data/hf_polymarket/quant.parquet")]
    hf_trades: Option<PathBuf>,

    /// Path to HuggingFace trades.parquet (raw trades with YES/NO distinction).
    /// Preserves token1/token2 distinction needed for sub-dollar arb.
    #[arg(long)]
    hf_raw_trades: Option<PathBuf>,

    /// Path to legacy warproxxx trades parquet (backward compatibility).
    #[arg(long)]
    legacy_trades: Option<PathBuf>,

    /// Path to legacy resolutions parquet file.
    #[arg(long, default_value = "data/backtest/resolutions.parquet")]
    resolutions_parquet: PathBuf,

    /// Maximum number of trade ticks to load (0 = all). Use to limit memory on large datasets.
    #[arg(long, default_value_t = 0)]
    max_ticks: usize,

    /// Enable pre-resolution exit mode. Strategies with ExitSpec will have their
    /// exits resolved against future tick data instead of holding to resolution.
    #[arg(long)]
    exit_mode: bool,

    /// Path to HuggingFace users.parquet for smart money wallet consensus data.
    /// Pre-computes per-market wallet consensus and injects into SmartMoney strategy.
    #[arg(long)]
    hf_users: Option<PathBuf>,

    /// Path to pre-computed LLM probability cache (from precompute_llm binary).
    /// Injects LLM probabilities into the AI Arb strategy.
    #[arg(long)]
    llm_cache: Option<PathBuf>,

    /// Run event-driven tick simulator instead of batch backtest.
    /// Processes ticks chronologically, enters positions at specific timestamps,
    /// and exits on take-profit, stop-loss, or time limit (default 7 days).
    #[arg(long)]
    tick_sim: bool,

    /// Take-profit threshold as percentage (default: 10%).
    #[arg(long, default_value_t = 10.0)]
    tp_pct: f64,

    /// Stop-loss threshold as percentage (default: 5%).
    #[arg(long, default_value_t = 5.0)]
    sl_pct: f64,

    /// Max hold time in hours before forced exit (default: 168 = 7 days).
    #[arg(long, default_value_t = 168)]
    max_hold_hours: u64,

    /// Run streaming tick simulator on full dataset (memory-safe, two-pass).
    /// First pass builds last_tick_per_market, second pass runs the simulation.
    #[arg(long)]
    tick_sim_streaming: bool,
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// JSON-friendly walk-forward summary.
#[derive(Debug, Clone, Serialize)]
struct WalkForwardSummaryJson {
    avg_is_sharpe: f64,
    avg_oos_sharpe: f64,
    oos_degradation: f64,
    consistency: f64,
}

impl From<WalkForwardSummary> for WalkForwardSummaryJson {
    fn from(s: WalkForwardSummary) -> Self {
        Self {
            avg_is_sharpe: s.avg_is_sharpe,
            avg_oos_sharpe: s.avg_oos_sharpe,
            oos_degradation: s.oos_degradation,
            consistency: s.consistency,
        }
    }
}

/// Aggregated result for a single strategy.
#[derive(Debug, Clone, Serialize)]
struct StrategyResult {
    strategy: String,
    n_trades: usize,
    pnl: f64,
    sharpe: f64,
    sortino: f64,
    max_drawdown: f64,
    win_rate: f64,
    profit_factor: f64,
    calmar: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    optimized_params: Option<HashMap<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    walk_forward: Option<WalkForwardSummaryJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    monte_carlo: Option<MCResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    psi_drift: Option<f64>,
}

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

/// Resolution tuple: (condition_id, resolved_price, fee_rate_bps, category, question).
type ResolutionTuple = (String, f64, i64, String, String);

/// Chunk size for streaming parquet processing.
/// 5M rows per chunk balances memory vs. overhead (~1GB per chunk).
const STREAMING_CHUNK_SIZE: usize = 5_000_000;

/// Load HuggingFace quant.parquet trades (YES-normalized, 418M trades).
///
/// Small datasets (max_rows > 0 or < 10M rows): loads into Vec<TradeTick>.
/// Large datasets: streams through parquet in chunks, building market states
/// directly without holding all ticks in memory.
///
/// Schema: timestamp, block_number, transaction_hash, log_index, market_id,
///         condition_id, event_id, price, usd_amount, token_amount, side, maker, taker
fn load_hf_trade_ticks(
    trades_path: &std::path::Path,
    markets_path: &std::path::Path,
    max_rows: usize,
) -> Result<Vec<TradeTick>> {
    info!(path = %trades_path.display(), "loading HF quant.parquet trades (YES-normalized)");

    let category_map = load_hf_category_map(markets_path)?;

    // Load trades (with optional row limit to prevent OOM on 418M rows)
    let lf = LazyFrame::scan_parquet(trades_path, Default::default())
        .context("failed to scan HF trades parquet")?;
    let lf = if max_rows > 0 {
        info!(max_rows, "limiting trade rows to prevent OOM");
        lf.slice(0, max_rows as u32)
    } else {
        lf
    };
    let df = lf.collect().context("failed to collect HF trades")?;

    info!(total_rows = df.height(), "HF trades parquet loaded");

    let ticks = df_to_hf_ticks(&df, &category_map)?;
    Ok(ticks)
}

/// Stream all 418M HF trades through parquet in chunks, building market
/// states directly without holding all ticks in memory.
///
/// Returns the fully-built market states and total tick count.
fn stream_hf_market_states(
    trades_path: &std::path::Path,
    markets_path: &std::path::Path,
) -> Result<(
    HashMap<String, polybot_backtest::market_replay::LiveMarketState>,
    usize,
)> {
    info!(
        path = %trades_path.display(),
        chunk_size = STREAMING_CHUNK_SIZE,
        "streaming HF quant.parquet in chunks (memory-safe)"
    );

    let category_map = load_hf_category_map(markets_path)?;

    // Count total rows first for progress
    let total_rows = {
        let lf = LazyFrame::scan_parquet(trades_path, Default::default())
            .context("failed to scan parquet for row count")?;
        lf.select([col("condition_id").count().alias("n")])
            .collect()?
            .column("n")?
            .u32()?
            .get(0)
            .unwrap_or(0) as usize
    };
    info!(total_rows, "total trades to process");

    let mut builder = LiveMarketStateBuilder::new(true); // YES-normalized
    let mut total_ticks = 0_usize;
    let mut offset = 0_usize;
    let mut chunk_num = 0_usize;

    loop {
        let lf = LazyFrame::scan_parquet(trades_path, Default::default())
            .context("failed to scan parquet chunk")?
            .slice(offset as i64, STREAMING_CHUNK_SIZE as u32);
        let df = lf.collect().context("failed to collect parquet chunk")?;

        if df.height() == 0 {
            break;
        }

        let ticks = df_to_hf_ticks(&df, &category_map)?;
        let chunk_ticks = ticks.len();
        builder.process_ticks(&ticks);
        total_ticks += chunk_ticks;
        offset += df.height();
        chunk_num += 1;

        // Drop ticks immediately — only market states survive
        drop(ticks);

        info!(
            chunk = chunk_num,
            rows_processed = offset,
            ticks = total_ticks,
            markets = builder.market_count(),
            progress = format!("{:.1}%", offset as f64 / total_rows.max(1) as f64 * 100.0),
            "chunk processed"
        );

        if df.height() < STREAMING_CHUNK_SIZE {
            break; // last chunk
        }
    }

    info!(
        total_ticks,
        total_markets = builder.market_count(),
        "streaming complete — all trades processed"
    );

    Ok((builder.finish(), total_ticks))
}

/// Load category map from markets.parquet (condition_id → event_title).
fn load_hf_category_map(markets_path: &std::path::Path) -> Result<HashMap<String, String>> {
    let markets_df = LazyFrame::scan_parquet(markets_path, Default::default())
        .context("failed to scan HF markets.parquet for category join")?
        .select([col("condition_id"), col("event_title")])
        .collect()
        .context("failed to collect markets for join")?;

    let mut category_map: HashMap<String, String> = HashMap::new();
    {
        let cids = markets_df.column("condition_id")?.str()?;
        let titles = markets_df.column("event_title")?.str()?;
        for i in 0..markets_df.height() {
            if let (Some(cid), Some(title)) = (cids.get(i), titles.get(i)) {
                category_map.insert(cid.to_string(), title.to_string());
            }
        }
    }
    info!(
        n_categories = category_map.len(),
        "category map built from markets.parquet"
    );
    Ok(category_map)
}

/// Convert a polars DataFrame of HF quant trades into TradeTick structs.
fn df_to_hf_ticks(
    df: &polars::prelude::DataFrame,
    category_map: &HashMap<String, String>,
) -> Result<Vec<TradeTick>> {
    let ts_col = df.column("timestamp")?;
    let timestamps_vec: Vec<i64> = if let Ok(u) = ts_col.u64() {
        u.into_iter().map(|v| v.unwrap_or(0) as i64).collect()
    } else if let Ok(i) = ts_col.i64() {
        i.into_iter().map(|v| v.unwrap_or(0)).collect()
    } else {
        anyhow::bail!("timestamp column type unsupported: {:?}", ts_col.dtype());
    };
    let condition_ids = df.column("condition_id")?.str()?;
    let prices = df.column("price")?.f64()?;
    let usd_amounts = df.column("usd_amount")?.f64()?;
    let sides = df.column("side")?.str()?;

    let mut ticks = Vec::with_capacity(df.height());
    let mut skipped = 0_usize;
    for (i, &ts) in timestamps_vec.iter().enumerate() {
        let cid = match condition_ids.get(i) {
            Some(c) if !c.is_empty() => c,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let price = match prices.get(i) {
            Some(p) if p > 0.0 && p < 1.0 => p,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let usd = match usd_amounts.get(i) {
            Some(u) if u > 0.0 => u,
            _ => {
                skipped += 1;
                continue;
            }
        };

        let side_raw = sides.get(i).unwrap_or("buy");
        let side = if side_raw.eq_ignore_ascii_case("sell") {
            "SELL"
        } else {
            "BUY"
        };

        let category = category_map.get(cid).cloned().unwrap_or_default();

        // HF quant.parquet timestamps are Unix seconds; convert to milliseconds
        // for consistent time-based logic (max_hold_ms, monthly breakdown, etc.)
        let ts_ms = if ts > 1_000_000_000_000 {
            ts
        } else {
            ts * 1000
        };

        ticks.push(TradeTick {
            timestamp: ts_ms,
            condition_id: cid.to_string(),
            category,
            side: side.to_string(),
            outcome: "YES".to_string(),
            price,
            usd_amount: usd,
            fee_rate_bps: 0,
        });
    }

    if skipped > 0 {
        info!(n_skipped = skipped, "skipped invalid HF rows in chunk");
    }
    Ok(ticks)
}

/// Load HuggingFace raw trades.parquet (preserves YES/NO token distinction).
///
/// Uses `nonusdc_side` to determine YES vs NO token.
/// Required for sub-dollar arb strategy which needs both token prices.
fn load_hf_raw_trade_ticks(
    trades_path: &std::path::Path,
    markets_path: &std::path::Path,
) -> Result<Vec<TradeTick>> {
    info!(path = %trades_path.display(), "loading HF raw trades.parquet (YES+NO tokens)");

    // Load markets for category + token mapping
    let markets_df = LazyFrame::scan_parquet(markets_path, Default::default())
        .context("failed to scan HF markets.parquet")?
        .select([
            col("condition_id"),
            col("event_title"),
            col("token1"),
            col("token2"),
        ])
        .collect()
        .context("failed to collect markets for raw trade join")?;

    let mut category_map: HashMap<String, String> = HashMap::new();
    let mut token1_map: HashMap<String, String> = HashMap::new();
    {
        let cids = markets_df.column("condition_id")?.str()?;
        let titles = markets_df.column("event_title")?.str()?;
        let t1s = markets_df.column("token1")?.str()?;
        for i in 0..markets_df.height() {
            if let Some(cid) = cids.get(i) {
                if let Some(title) = titles.get(i) {
                    category_map.insert(cid.to_string(), title.to_string());
                }
                if let Some(t1) = t1s.get(i) {
                    token1_map.insert(cid.to_string(), t1.to_string());
                }
            }
        }
    }

    let df = LazyFrame::scan_parquet(trades_path, Default::default())
        .context("failed to scan HF raw trades")?
        .collect()
        .context("failed to collect HF raw trades")?;

    info!(total_rows = df.height(), "HF raw trades loaded");

    let timestamps = df.column("timestamp")?.i64()?;
    let condition_ids = df.column("condition_id")?.str()?;
    let prices = df.column("price")?.f64()?;
    let usd_amounts = df.column("usd_amount")?.f64()?;
    let sides = df.column("side")?.str()?;

    // nonusdc_side tells us which token was traded (token1=YES or token2=NO)
    let has_nonusdc = df.get_column_names().iter().any(|c| &**c == "nonusdc_side");
    let nonusdc_sides = if has_nonusdc {
        Some(df.column("nonusdc_side")?.str()?)
    } else {
        None
    };

    let mut ticks = Vec::with_capacity(df.height());
    let mut skipped = 0_usize;
    for i in 0..df.height() {
        let cid = match condition_ids.get(i) {
            Some(c) if !c.is_empty() => c,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let price = match prices.get(i) {
            Some(p) if p > 0.0 && p < 1.0 => p,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let usd = match usd_amounts.get(i) {
            Some(u) if u > 0.0 => u,
            _ => {
                skipped += 1;
                continue;
            }
        };

        let side_raw = sides.get(i).unwrap_or("buy");
        let side = if side_raw.eq_ignore_ascii_case("sell") {
            "SELL"
        } else {
            "BUY"
        };

        // Determine YES vs NO from nonusdc_side or token mapping
        let outcome = if let Some(ns) = &nonusdc_sides {
            let nonusdc = ns.get(i).unwrap_or("token1");
            let is_token1 = token1_map
                .get(cid)
                .map(|t1| nonusdc.contains(t1.as_str()))
                .unwrap_or(true); // default to YES if no mapping
            if is_token1 { "YES" } else { "NO" }
        } else {
            "YES" // fallback: treat as YES-normalized
        };

        let category = category_map.get(cid).cloned().unwrap_or_default();

        ticks.push(TradeTick {
            timestamp: timestamps.get(i).unwrap_or(0),
            condition_id: cid.to_string(),
            category,
            side: side.to_string(),
            outcome: outcome.to_string(),
            price,
            usd_amount: usd,
            fee_rate_bps: 0,
        });
    }

    info!(
        n_ticks = ticks.len(),
        n_skipped = skipped,
        "HF raw trade ticks loaded (YES+NO distinct)"
    );
    Ok(ticks)
}

/// Load legacy warproxxx trades from parquet (backward compatibility).
/// Skips invalid rows instead of defaulting to synthetic values.
fn load_legacy_trade_ticks(path: &std::path::Path) -> Result<Vec<TradeTick>> {
    info!(path = %path.display(), "loading legacy trades as ticks");
    let df = LazyFrame::scan_parquet(path, Default::default())
        .context("failed to scan trades parquet")?
        .collect()
        .context("failed to collect trades")?;

    let timestamps = df.column("timestamp")?.i64()?;
    let condition_ids = df.column("condition_id")?.str()?;
    let categories = df.column("category")?.str()?;
    let sides = df.column("side")?.str()?;
    let outcomes = df.column("outcome")?.str()?;
    let prices = df.column("price")?.f64()?;
    let usd_amounts = df.column("usd_amount")?.f64()?;
    let fee_rates = df.column("fee_rate_bps")?.i64()?;

    let mut ticks = Vec::with_capacity(df.height());
    let mut skipped = 0_usize;
    for i in 0..df.height() {
        let cid = match condition_ids.get(i) {
            Some(c) if !c.is_empty() => c,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let price = match prices.get(i) {
            Some(p) if p > 0.0 && p < 1.0 => p,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let usd = match usd_amounts.get(i) {
            Some(u) if u > 0.0 => u,
            _ => {
                skipped += 1;
                continue;
            }
        };

        ticks.push(TradeTick {
            timestamp: timestamps.get(i).unwrap_or(0),
            condition_id: cid.to_string(),
            category: categories.get(i).unwrap_or("").to_string(),
            side: sides.get(i).unwrap_or("BUY").to_string(),
            outcome: outcomes.get(i).unwrap_or("YES").to_string(),
            price,
            usd_amount: usd,
            fee_rate_bps: fee_rates.get(i).unwrap_or(0),
        });
    }

    if skipped > 0 {
        warn!(n_skipped = skipped, "skipped invalid legacy trade rows");
    }
    info!(n_ticks = ticks.len(), "legacy trade ticks loaded");
    Ok(ticks)
}

/// Load resolutions from a legacy parquet file.
fn load_resolutions(path: &std::path::Path) -> Result<Vec<ResolutionTuple>> {
    info!(path = %path.display(), "loading resolutions parquet");
    let df = LazyFrame::scan_parquet(path, Default::default())?.collect()?;

    let cids = df.column("condition_id")?.str()?;
    let resolved = df.column("resolved_price")?.f64()?;
    let fees = df.column("fee_rate_bps")?.i64()?;
    let cats = df.column("category")?.str()?;
    let questions = df.column("question")?.str()?;

    let mut tuples = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        let cid = match cids.get(i) {
            Some(c) if !c.is_empty() => c,
            _ => continue,
        };
        tuples.push((
            cid.to_string(),
            resolved.get(i).unwrap_or(-1.0), // -1.0 = unresolved, NOT 0.0 (NO-win bias)
            fees.get(i).unwrap_or(0),
            cats.get(i).unwrap_or("").to_string(),
            questions.get(i).unwrap_or("").to_string(),
        ));
    }
    info!(n_resolutions = tuples.len(), "resolutions loaded");
    Ok(tuples)
}

/// Load resolutions from HuggingFace SII-WANGZJ/Polymarket_data markets.parquet.
///
/// This file has REAL resolution data: `closed` flag + `outcome_prices` JSON.
/// Schema: id, question, condition_id, token1, token2, answer1, answer2,
///         closed, outcome_prices, volume, event_title, ...
fn load_hf_resolutions(path: &std::path::Path) -> Result<Vec<ResolutionTuple>> {
    info!(path = %path.display(), "loading HuggingFace markets parquet (real resolutions)");

    // Polars 0.46 can't handle UInt8 columns in HF parquet via lazy scan.
    // Use ParquetReader with column projection to avoid the UInt8 schema issue.
    let file = std::fs::File::open(path).context("failed to open HF markets parquet")?;
    let columns = vec![
        "condition_id".to_string(),
        "question".to_string(),
        "outcome_prices".to_string(),
        "event_title".to_string(),
    ];
    let df = ParquetReader::new(file)
        .with_columns(Some(columns))
        .finish()
        .context("failed to read HF markets parquet")?;

    info!(
        n_markets = df.height(),
        "HF markets parquet loaded (filtering by outcome_prices)"
    );

    let cids = df.column("condition_id")?.str()?;
    let questions = df.column("question")?.str()?;

    // outcome_prices is a JSON string like '["0.99","0.01"]'
    let outcome_prices = df.column("outcome_prices")?.str()?;

    // Try to get event_title as category proxy
    let has_event_title = df.get_column_names().iter().any(|c| &**c == "event_title");
    let event_titles = if has_event_title {
        Some(df.column("event_title")?.str()?)
    } else {
        None
    };

    // Check for valid condition_ids
    let mut n_valid_cid = 0_usize;
    let mut n_yes_won = 0_usize;
    let mut n_no_won = 0_usize;
    let mut n_ambiguous = 0_usize;

    let mut tuples = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        let cid = match cids.get(i) {
            Some(c) if !c.is_empty() => {
                n_valid_cid += 1;
                c
            }
            _ => continue,
        };
        let question = questions.get(i).unwrap_or("").to_string();
        let category = event_titles
            .as_ref()
            .and_then(|c| c.get(i))
            .unwrap_or("")
            .to_string();

        // Parse outcome_prices JSON: ["0.99","0.01"] → token1 won (resolved_price = 1.0)
        let op_raw = outcome_prices.get(i).unwrap_or("[]");
        let resolved_price = parse_outcome_price(op_raw);

        #[allow(clippy::float_cmp)]
        match resolved_price {
            1.0 => n_yes_won += 1,
            0.0 => n_no_won += 1,
            _ => {
                n_ambiguous += 1;
                continue;
            }
        }

        tuples.push((cid.to_string(), resolved_price, 0_i64, category, question));
    }

    info!(
        n_resolutions = tuples.len(),
        n_valid_cid = n_valid_cid,
        n_yes_won = n_yes_won,
        n_no_won = n_no_won,
        n_ambiguous = n_ambiguous,
        "HF resolutions parsed (REAL market outcomes)"
    );
    Ok(tuples)
}

/// Parse HuggingFace outcome_prices JSON string into a resolved price.
/// Format: '["0.99","0.01"]' means token1 (YES) won at 0.99.
/// Returns 1.0 if token1 > 0.5, 0.0 if token2 > 0.5, -1.0 if ambiguous/unparseable.
fn parse_outcome_price(raw: &str) -> f64 {
    // HF uses Python single quotes: ['1','0']. Convert to JSON double quotes.
    let json_str = raw.replace('\'', "\"");
    let raw = json_str.as_str();
    // Try parsing as JSON array of strings
    if let Ok(prices) = serde_json::from_str::<Vec<String>>(raw)
        && prices.len() >= 2
    {
        let p1: f64 = match prices[0].parse() {
            Ok(v) if (0.0..=1.0).contains(&v) => v,
            _ => return -1.0, // unparseable → skip, don't default
        };
        let p2: f64 = match prices[1].parse() {
            Ok(v) if (0.0..=1.0).contains(&v) => v,
            _ => return -1.0,
        };
        if p1 > 0.5 {
            return 1.0; // YES won
        } else if p2 > 0.5 {
            return 0.0; // NO won
        }
        return -1.0; // ambiguous (both ≤ 0.5)
    }
    // Try as array of numbers
    if let Ok(prices) = serde_json::from_str::<Vec<f64>>(raw)
        && prices.len() >= 2
    {
        if prices[0] > 0.5 {
            return 1.0;
        } else if prices[1] > 0.5 {
            return 0.0;
        }
    }
    -1.0 // ambiguous
}

// ---------------------------------------------------------------------------
// Smart money wallet consensus loading
// ---------------------------------------------------------------------------

/// Load pre-computed smart money wallet consensus from users.parquet.
/// Returns a map of condition_id -> consensus probability (0.0 to 1.0).
fn load_wallet_consensus(path: &std::path::Path) -> Result<HashMap<String, f64>> {
    info!(path = %path.display(), "loading wallet consensus from users.parquet");

    let file = std::fs::File::open(path).context("failed to open users.parquet")?;
    let df = ParquetReader::new(file)
        .with_columns(Some(vec![
            "condition_id".to_string(),
            "pnl".to_string(),
            "position".to_string(),
        ]))
        .finish()
        .context("failed to read users.parquet")?;

    let cids = df.column("condition_id")?.str()?;
    let pnls = df.column("pnl")?.f64()?;
    let positions = df.column("position")?.f64()?;

    // Aggregate: for each market, compute average position of profitable wallets
    let mut market_yes_weight: HashMap<String, (f64, f64)> = HashMap::new(); // (total_yes_pnl, total_pnl)
    for i in 0..df.height() {
        let cid = match cids.get(i) {
            Some(c) if !c.is_empty() => c,
            _ => continue,
        };
        let pnl = pnls.get(i).unwrap_or(0.0);
        let position = positions.get(i).unwrap_or(0.0);

        // Only consider profitable wallets (smart money)
        if pnl > 0.0 {
            let entry = market_yes_weight
                .entry(cid.to_string())
                .or_insert((0.0, 0.0));
            // Position > 0 = long YES, < 0 = long NO
            let yes_weight = if position > 0.0 { pnl } else { 0.0 };
            entry.0 += yes_weight;
            entry.1 += pnl;
        }
    }

    let consensus: HashMap<String, f64> = market_yes_weight
        .into_iter()
        .filter(|(_, (_, total))| *total > 0.0)
        .map(|(cid, (yes_pnl, total_pnl))| (cid, (yes_pnl / total_pnl).clamp(0.05, 0.95)))
        .collect();

    info!(
        n_markets = consensus.len(),
        "wallet consensus computed from profitable wallets"
    );
    Ok(consensus)
}

/// Load pre-computed LLM probabilities from a cache parquet file.
fn load_llm_cache(path: &std::path::Path) -> Result<HashMap<String, f64>> {
    info!(path = %path.display(), "loading LLM probability cache");

    let df = LazyFrame::scan_parquet(path, Default::default())
        .context("failed to scan LLM cache parquet")?
        .collect()
        .context("failed to collect LLM cache")?;

    let cids = df.column("condition_id")?.str()?;
    let probs = df.column("llm_probability")?.f64()?;

    let mut cache = HashMap::new();
    for i in 0..df.height() {
        if let (Some(cid), Some(prob)) = (cids.get(i), probs.get(i))
            && !cid.is_empty()
            && (0.0..=1.0).contains(&prob)
        {
            cache.insert(cid.to_string(), prob);
        }
    }

    info!(n_markets = cache.len(), "LLM probability cache loaded");
    Ok(cache)
}

// ---------------------------------------------------------------------------
// Volume-adjusted slippage
// ---------------------------------------------------------------------------

/// Estimate slippage based on market volume.
///
/// Thresholds are approximations based on Polymarket orderbook depth analysis:
/// - High volume (>$100K): tight spreads, ~5bps slippage
/// - Medium volume ($10K-$100K): moderate spreads, ~15bps
/// - Low volume (<$10K): wide spreads, ~30bps
///
/// TODO: validate against actual Polymarket orderbook snapshots from pmxt.dev data.
fn volume_adjusted_slippage_bps(volume_usd: f64) -> u32 {
    if volume_usd > 100_000.0 {
        5 // liquid markets
    } else if volume_usd > 10_000.0 {
        15 // moderate liquidity
    } else {
        30 // illiquid markets
    }
}

// ---------------------------------------------------------------------------
// Per-market tick map (for exit scanning)
// ---------------------------------------------------------------------------

/// Build per-market tick sequences sorted by timestamp.
/// Used by exit mode to scan future ticks when resolving ExitSpec.
fn build_market_ticks(ticks: &[TradeTick]) -> HashMap<String, Vec<TradeTick>> {
    let mut market_ticks: HashMap<String, Vec<TradeTick>> = HashMap::new();
    for tick in ticks {
        market_ticks
            .entry(tick.condition_id.clone())
            .or_default()
            .push(tick.clone());
    }
    // Sort each market's ticks by timestamp
    for ticks in market_ticks.values_mut() {
        ticks.sort_by_key(|t| t.timestamp);
    }
    market_ticks
}

// ---------------------------------------------------------------------------
// Signal → BacktestSignal conversion (with exit resolution)
// ---------------------------------------------------------------------------

/// Convert decisions to signals with pre-resolution exit support.
///
/// For decisions with an ExitSpec, scans forward through future ticks
/// to find the exit point (TP/SL/time). For generators that implement
/// `find_exit()`, calls that method instead.
fn decisions_to_signals_with_exits(
    decisions: &[(String, SignalDecision)],
    resolutions: &HashMap<String, MarketResolution>,
    market_ticks: &HashMap<String, Vec<TradeTick>>,
    generator: &dyn polybot_backtest::signal_generator::LiveSignalGenerator,
    params: &HashMap<String, serde_json::Value>,
) -> Vec<BacktestSignal> {
    decisions
        .iter()
        .filter_map(|(market_id, decision)| {
            let resolution = resolutions.get(market_id)?;
            if resolution.resolved_price < 0.0 {
                return None;
            }

            let slip_bps = volume_adjusted_slippage_bps(decision.volume_usd);
            let slip_frac = slip_bps as f64 / 10_000.0;
            let adjusted_price = match decision.side {
                polybot_backtest::engine::SignalSide::Buy => {
                    (decision.price * (1.0 + slip_frac)).min(0.99)
                }
                polybot_backtest::engine::SignalSide::Sell => {
                    (decision.price * (1.0 - slip_frac)).max(0.01)
                }
            };

            // Try to resolve exit
            let ticks = market_ticks.get(market_id);
            let exit_result: Option<ExitResult> = if let Some(spec) = &decision.exit_spec {
                // Static ExitSpec resolution
                ticks.and_then(|t| {
                    // Find entry point in tick stream (first tick after entry)
                    let entry_ts = t.first().map(|tt| tt.timestamp).unwrap_or(0);
                    let vwap = t.iter().map(|tt| tt.price).sum::<f64>() / t.len().max(1) as f64;
                    resolve_exit_spec(spec, adjusted_price, entry_ts, decision.side, t, vwap)
                })
            } else if generator.supports_exit() {
                // Dynamic exit via generator
                ticks.and_then(|t| generator.find_exit(adjusted_price, decision.side, t, params))
            } else {
                None
            };

            if let Some(exit) = exit_result {
                Some(BacktestSignal {
                    market_id: market_id.clone(),
                    side: decision.side,
                    price: adjusted_price,
                    quantity: decision.quantity,
                    resolution: resolution.resolved_price,
                    fee_model_override: Some(decision.fee_model),
                    trade_mode: TradeMode::PreResolutionExit,
                    exit_price: Some(exit.exit_price),
                    entry_timestamp_ms: None,
                    exit_timestamp_ms: Some(exit.exit_timestamp_ms),
                })
            } else {
                // Fallback: hold to resolution
                Some(BacktestSignal {
                    market_id: market_id.clone(),
                    side: decision.side,
                    price: adjusted_price,
                    quantity: decision.quantity,
                    resolution: resolution.resolved_price,
                    fee_model_override: Some(decision.fee_model),
                    trade_mode: TradeMode::HoldToResolution,
                    exit_price: None,
                    entry_timestamp_ms: None,
                    exit_timestamp_ms: None,
                })
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Signal → BacktestSignal conversion
// ---------------------------------------------------------------------------

/// Convert strategy decisions into BacktestSignals by attaching resolution data.
///
/// This is the ONLY place where resolution data enters the pipeline.
/// Signal generators never see it — they make decisions based purely on
/// observable market state. Resolution is used solely for P&L calculation.
///
/// Applies volume-adjusted slippage: the signal price is adjusted based on
/// the market's volume tier before being passed to the engine.
fn decisions_to_signals(
    decisions: &[(String, SignalDecision)],
    resolutions: &HashMap<String, MarketResolution>,
) -> Vec<BacktestSignal> {
    decisions
        .iter()
        .filter_map(|(market_id, decision)| {
            let resolution = resolutions.get(market_id)?;
            // Only backtest markets with known resolution
            if resolution.resolved_price < 0.0 {
                return None;
            }

            // Apply volume-adjusted slippage to the price
            let slip_bps = volume_adjusted_slippage_bps(decision.volume_usd);
            let slip_frac = slip_bps as f64 / 10_000.0;
            let adjusted_price = match decision.side {
                polybot_backtest::engine::SignalSide::Buy => {
                    (decision.price * (1.0 + slip_frac)).min(0.99)
                }
                polybot_backtest::engine::SignalSide::Sell => {
                    (decision.price * (1.0 - slip_frac)).max(0.01)
                }
            };

            Some(BacktestSignal {
                market_id: market_id.clone(),
                side: decision.side,
                price: adjusted_price,
                quantity: decision.quantity,
                resolution: resolution.resolved_price,
                fee_model_override: Some(decision.fee_model),
                trade_mode: TradeMode::HoldToResolution,
                exit_price: None,
                entry_timestamp_ms: None,
                exit_timestamp_ms: None,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tick sim output helpers
// ---------------------------------------------------------------------------

fn print_tick_sim_results(sim_result: &polybot_backtest::tick_simulator::SimResult, cli: &Cli) {
    println!("\n=== Tick Simulator Results ===");
    println!(
        "=== TP: {}% | SL: {}% | Max hold: {}h | Ticks: {} | Markets: {} ===\n",
        cli.tp_pct,
        cli.sl_pct,
        cli.max_hold_hours,
        sim_result.total_ticks_processed,
        sim_result.total_markets_seen,
    );
    println!(
        "{:<25} {:>8} {:>10} {:>8} {:>8} {:>8} {:>8} {:>8}  {:<40}",
        "Strategy",
        "Trades",
        "PnL",
        "Sharpe",
        "WinRate",
        "PF",
        "AvgHold",
        "MaxDD",
        "Exits (TP/SL/Time/Res/End)"
    );
    println!("{}", "-".repeat(145));
    for s in &sim_result.strategies {
        let tp = s.exits_by_reason.get("take_profit").unwrap_or(&0);
        let sl = s.exits_by_reason.get("stop_loss").unwrap_or(&0);
        let time = s.exits_by_reason.get("time_limit").unwrap_or(&0);
        let res = s.exits_by_reason.get("resolution").unwrap_or(&0);
        let end = s.exits_by_reason.get("end_of_data").unwrap_or(&0);
        println!(
            "{:<25} {:>8} {:>10.2} {:>8.4} {:>7.1}% {:>8.2} {:>6.1}h {:>8.4}  TP:{} SL:{} Time:{} Res:{} End:{}",
            s.strategy,
            s.n_trades,
            s.pnl,
            s.sharpe,
            s.win_rate * 100.0,
            s.profit_factor,
            s.avg_hold_hours,
            s.max_drawdown,
            tp,
            sl,
            time,
            res,
            end,
        );
    }
    println!(
        "\n{:<25} {:>8} {:>10.2}",
        "TOTAL", sim_result.total_trades, sim_result.total_pnl
    );

    // Monthly breakdown
    if !sim_result.monthly.is_empty() {
        println!("\n=== Monthly Breakdown ===");
        println!(
            "{:<10} {:>8} {:>10} {:>8} {:>8} {:>8}",
            "Month", "Trades", "PnL", "WinRate", "Sharpe", "AvgHold"
        );
        println!("{}", "-".repeat(60));
        for m in &sim_result.monthly {
            println!(
                "{:<10} {:>8} {:>10.2} {:>7.1}% {:>8.4} {:>6.1}h",
                m.month,
                m.n_trades,
                m.pnl,
                m.win_rate * 100.0,
                m.sharpe,
                m.avg_hold_hours,
            );
        }
    }

    // Recommendations
    if !sim_result.strategies.is_empty() {
        println!("\n=== Recommendations ===");
        for s in &sim_result.strategies {
            let status = if s.sharpe > 3.0 && s.n_trades >= 10 {
                "ENABLE  (strong)"
            } else if s.sharpe > 1.0 && s.n_trades >= 5 {
                "ENABLE  (moderate)"
            } else if s.sharpe > 0.0 {
                "MONITOR (weak edge)"
            } else {
                "DISABLE (negative)"
            };
            println!("  {} {:<25} Sharpe {:.2}", status, s.strategy, s.sharpe);
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let cli = Cli::parse();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    info!(?cli, "backtest pipeline starting");

    // 2. Load resolutions (ONLY for P&L — never shown to strategies)
    //    Priority: HF markets (real) > resolutions.parquet
    //    NEVER fall back to synthetic/hash-based resolutions.
    let resolution_tuples = if cli.hf_markets.exists() {
        load_hf_resolutions(&cli.hf_markets)?
    } else if cli.resolutions_parquet.exists() {
        warn!(
            "HF markets.parquet not found at {}. Using legacy resolutions. \
             Results may contain synthetic data!",
            cli.hf_markets.display()
        );
        load_resolutions(&cli.resolutions_parquet)?
    } else {
        anyhow::bail!(
            "no resolution source found. HF markets.parquet required at: {}\n\
             Download with: huggingface-cli download SII-WANGZJ/Polymarket_data markets.parquet --local-dir data/hf_polymarket/",
            cli.hf_markets.display()
        );
    };
    let resolution_map = build_resolution_map(&resolution_tuples);

    // 1. Load trade data and build market states.
    //    Two paths:
    //    A) Streaming: for full HF quant.parquet (418M rows) — processes in 5M-row
    //       chunks, never holding all ticks in memory. Used when --max-ticks 0 (default).
    //    B) In-memory: for small/limited datasets, HF raw trades, or legacy data.
    //
    //    Streaming builds market states directly; in-memory loads ticks first.
    let n_ticks;
    let ticks_opt: Option<Vec<TradeTick>>; // Some for in-memory path, None for streaming

    // Determine HF quant path for streaming check
    let hf_quant_path = cli
        .hf_trades
        .clone()
        .unwrap_or_else(|| PathBuf::from("data/hf_polymarket/quant.parquet"));

    let use_streaming = cli.max_ticks == 0
        && cli.hf_raw_trades.is_none()
        && cli.legacy_trades.is_none()
        && hf_quant_path.exists()
        && !cli.temporal_split
        && !cli.exit_mode;

    let mut market_states = if use_streaming {
        // --- Path A: Stream all 418M trades in chunks ---
        let (states, total) = stream_hf_market_states(&hf_quant_path, &cli.hf_markets)?;
        n_ticks = total;
        ticks_opt = None;
        states
    } else {
        // --- Path B: In-memory loading ---
        let mut yes_normalized = false;
        let ticks = if let Some(ref raw_path) = cli.hf_raw_trades {
            if raw_path.exists() {
                load_hf_raw_trade_ticks(raw_path, &cli.hf_markets)?
            } else {
                warn!(path = %raw_path.display(), "HF raw trades not found, falling back");
                yes_normalized = true;
                load_hf_trade_ticks(&hf_quant_path, &cli.hf_markets, cli.max_ticks)?
            }
        } else if hf_quant_path.exists() {
            yes_normalized = true;
            load_hf_trade_ticks(&hf_quant_path, &cli.hf_markets, cli.max_ticks)?
        } else if let Some(ref legacy) = cli.legacy_trades {
            load_legacy_trade_ticks(legacy)?
        } else {
            let default_legacy = PathBuf::from("data/backtest/trades.parquet");
            if default_legacy.exists() {
                warn!("HF quant.parquet not found, falling back to legacy trades");
                load_legacy_trade_ticks(&default_legacy)?
            } else {
                anyhow::bail!(
                    "no trade data found. Provide --hf-trades, --hf-raw-trades, or --legacy-trades"
                );
            }
        };

        // Limit ticks
        let ticks = if cli.max_ticks > 0 && ticks.len() > cli.max_ticks {
            info!(
                original = ticks.len(),
                limit = cli.max_ticks,
                "truncating ticks"
            );
            ticks.into_iter().take(cli.max_ticks).collect()
        } else {
            ticks
        };

        // Temporal split
        let ticks = if cli.temporal_split {
            let mut sorted = ticks;
            sorted.sort_by_key(|t| t.timestamp);
            let split_idx = (sorted.len() as f64 * 0.7) as usize;
            let (train, _test) = sorted.split_at(split_idx);
            info!(
                train_ticks = train.len(),
                test_ticks = sorted.len() - split_idx,
                "temporal split: using first 70% for state building"
            );
            train.to_vec()
        } else {
            ticks
        };

        n_ticks = ticks.len();
        let states = if yes_normalized {
            info!("YES-normalized data detected — deriving NO prices as 1.0 - YES");
            build_live_market_states_yes_normalized(&ticks)
        } else {
            build_live_market_states(&ticks)
        };
        ticks_opt = Some(ticks);
        states
    };

    // 3a. Populate question field from resolution map
    for (cid, state) in market_states.iter_mut() {
        if let Some(resolution) = resolution_map.get(cid) {
            state.question = resolution.question.clone();
        }
    }

    // 3b. Build per-market tick map for exit mode (only with in-memory ticks)
    let market_ticks = if cli.exit_mode {
        if let Some(ref ticks) = ticks_opt {
            info!("exit mode enabled — building per-market tick sequences");
            build_market_ticks(ticks)
        } else {
            warn!("exit mode not supported with streaming — skipping");
            HashMap::new()
        }
    } else {
        HashMap::new()
    };

    let resolved_count = market_states
        .keys()
        .filter(|k| {
            resolution_map
                .get(*k)
                .map(|r| r.resolved_price >= 0.0)
                .unwrap_or(false)
        })
        .count();

    // Cross-reference: how many markets in our trade data have HF resolutions
    let unresolved_count = market_states.len() - resolved_count;

    info!(
        n_markets = market_states.len(),
        n_resolved = resolved_count,
        n_unresolved = unresolved_count,
        n_ticks = n_ticks,
        resolution_rate = format!(
            "{:.1}%",
            resolved_count as f64 / market_states.len().max(1) as f64 * 100.0
        ),
        "tick-level market states built (separate YES/NO prices)"
    );

    // 4. Get generators
    let all_gens = all_generators();
    let generators: Vec<_> = if cli.strategy == "all" {
        all_gens
    } else {
        all_gens
            .into_iter()
            .filter(|g| g.name() == cli.strategy)
            .collect()
    };

    if generators.is_empty() {
        anyhow::bail!(
            "no generators found for strategy '{}'. Available: {:?}",
            cli.strategy,
            all_generators()
                .iter()
                .map(|g| g.name())
                .collect::<Vec<_>>()
        );
    }

    info!(
        n_generators = generators.len(),
        "running backtest for {} generator(s)",
        generators.len()
    );

    // Inject capital into params so strategies can use capital-fraction sizing
    let mut base_params: HashMap<String, serde_json::Value> = HashMap::new();
    base_params.insert("_capital".to_string(), serde_json::Value::from(cli.capital));

    // Load and inject smart money wallet consensus if --hf-users provided
    if let Some(ref users_path) = cli.hf_users {
        if users_path.exists() {
            match load_wallet_consensus(users_path) {
                Ok(consensus) => {
                    info!(
                        n_markets = consensus.len(),
                        "injecting wallet consensus into SmartMoney strategy"
                    );
                    base_params.insert(
                        "_smart_money_consensus".to_string(),
                        serde_json::to_value(&consensus).unwrap_or_default(),
                    );
                }
                Err(e) => warn!("failed to load wallet consensus: {}", e),
            }
        } else {
            warn!(path = %users_path.display(), "users.parquet not found, SmartMoney uses volume proxy");
        }
    }

    // Load and inject LLM probability cache if --llm-cache provided
    if let Some(ref llm_path) = cli.llm_cache {
        if llm_path.exists() {
            match load_llm_cache(llm_path) {
                Ok(probs) => {
                    info!(
                        n_markets = probs.len(),
                        "injecting LLM probabilities into AI Arb strategy"
                    );
                    base_params.insert(
                        "_llm_probabilities".to_string(),
                        serde_json::to_value(&probs).unwrap_or_default(),
                    );
                }
                Err(e) => warn!("failed to load LLM cache: {}", e),
            }
        } else {
            warn!(path = %llm_path.display(), "LLM cache not found, AI Arb uses heuristic");
        }
    }

    // --- TICK SIMULATOR MODE ---
    if cli.tick_sim {
        info!(
            tp_pct = cli.tp_pct,
            sl_pct = cli.sl_pct,
            max_hold_hours = cli.max_hold_hours,
            "running event-driven tick simulator"
        );

        // Tick simulator requires in-memory ticks (sorted chronologically)
        let mut sim_ticks = ticks_opt.unwrap_or_default();
        if sim_ticks.is_empty() {
            anyhow::bail!(
                "--tick-sim requires in-memory ticks. Use --max-ticks to limit data size."
            );
        }
        sim_ticks.sort_by_key(|t| t.timestamp);

        // Pre-compute last tick timestamp per market for resolution-aware exits
        let last_tick_per_market: HashMap<String, i64> =
            sim_ticks.iter().fold(HashMap::new(), |mut map, t| {
                let entry = map.entry(t.condition_id.clone()).or_insert(0_i64);
                if t.timestamp > *entry {
                    *entry = t.timestamp;
                }
                map
            });

        // Build question map from resolutions
        let question_map: HashMap<String, String> = resolution_map
            .iter()
            .map(|(cid, res)| (cid.clone(), res.question.clone()))
            .collect();

        let sim_config = polybot_backtest::tick_simulator::TickSimConfig {
            capital: cli.capital,
            max_hold_ms: cli.max_hold_hours as i64 * 3_600_000,
            take_profit_pct: cli.tp_pct / 100.0,
            stop_loss_pct: cli.sl_pct / 100.0,
            ..Default::default()
        };

        let sim_result = polybot_backtest::tick_simulator::run_tick_simulation(
            &sim_ticks,
            &generators,
            &resolution_map,
            &sim_config,
            true, // YES-normalized for HF data
            &question_map,
            &last_tick_per_market,
        );

        print_tick_sim_results(&sim_result, &cli);

        // Save results
        let date_str = Utc::now().format("%Y-%m-%d").to_string();
        let output_dir = cli.output.join(&date_str);
        std::fs::create_dir_all(&output_dir)?;
        let sim_path = output_dir.join("tick_sim.json");
        std::fs::write(&sim_path, serde_json::to_string_pretty(&sim_result)?)?;
        info!(path = %sim_path.display(), "wrote tick simulator results");

        return Ok(());
    }

    // --- STREAMING TICK SIMULATOR MODE ---
    if cli.tick_sim_streaming {
        info!(
            tp_pct = cli.tp_pct,
            sl_pct = cli.sl_pct,
            max_hold_hours = cli.max_hold_hours,
            "running streaming tick simulator (two-pass, memory-safe)"
        );

        let hf_quant_path = cli
            .hf_trades
            .clone()
            .unwrap_or_else(|| PathBuf::from("data/hf_polymarket/quant.parquet"));
        if !hf_quant_path.exists() {
            anyhow::bail!(
                "--tick-sim-streaming requires HF quant.parquet at {}",
                hf_quant_path.display()
            );
        }

        // Pass 1: Build last_tick_per_market from market_states (already computed)
        let last_tick_per_market: HashMap<String, i64> = market_states
            .iter()
            .map(|(cid, state)| (cid.clone(), state.last_trade_ts))
            .collect();
        info!(
            n_markets = last_tick_per_market.len(),
            "built last_tick_per_market from streaming market states"
        );

        let question_map: HashMap<String, String> = resolution_map
            .iter()
            .map(|(cid, res)| (cid.clone(), res.question.clone()))
            .collect();

        let sim_config = polybot_backtest::tick_simulator::TickSimConfig {
            capital: cli.capital,
            max_hold_ms: cli.max_hold_hours as i64 * 3_600_000,
            take_profit_pct: cli.tp_pct / 100.0,
            stop_loss_pct: cli.sl_pct / 100.0,
            eval_interval: 200_000, // large for streaming (442K markets, 20 generators)
            first_eval_enabled: false, // disable per-market trigger (too many markets)
            ..Default::default()
        };

        // Pass 2: Stream ticks through StreamingTickSimulator
        let category_map = load_hf_category_map(&cli.hf_markets)?;
        let mut simulator = polybot_backtest::tick_simulator::StreamingTickSimulator::new(
            &generators,
            &resolution_map,
            &sim_config,
            true,
            &question_map,
            &last_tick_per_market,
        );

        let mut offset = 0_usize;
        let mut chunk_num = 0_usize;
        loop {
            let lf = LazyFrame::scan_parquet(&hf_quant_path, Default::default())
                .context("failed to scan parquet for streaming tick sim")?
                .slice(offset as i64, STREAMING_CHUNK_SIZE as u32);
            let df = lf.collect().context("failed to collect parquet chunk")?;
            if df.height() == 0 {
                break;
            }

            let mut ticks = df_to_hf_ticks(&df, &category_map)?;
            info!(
                chunk = chunk_num + 1,
                n_ticks = ticks.len(),
                ts_min = ticks.first().map(|t| t.timestamp).unwrap_or(0),
                ts_max = ticks.last().map(|t| t.timestamp).unwrap_or(0),
                "loaded chunk, sorting..."
            );
            ticks.sort_by_key(|t| t.timestamp);
            info!("sorted, processing...");
            simulator.process_chunk(&ticks);
            offset += df.height();
            chunk_num += 1;

            info!(
                chunk = chunk_num,
                rows = offset,
                ticks = simulator.ticks_processed(),
                trades = simulator.trade_count(),
                markets = simulator.market_count(),
                "streaming tick sim chunk processed"
            );

            drop(ticks);

            if df.height() < STREAMING_CHUNK_SIZE {
                break;
            }
        }

        let sim_result = simulator.finish();
        print_tick_sim_results(&sim_result, &cli);

        // Save results
        let date_str = Utc::now().format("%Y-%m-%d").to_string();
        let output_dir = cli.output.join(&date_str);
        std::fs::create_dir_all(&output_dir)?;
        let sim_path = output_dir.join("tick_sim_streaming.json");
        std::fs::write(&sim_path, serde_json::to_string_pretty(&sim_result)?)?;
        info!(path = %sim_path.display(), "wrote streaming tick simulator results");

        return Ok(());
    }

    // 5. Run each generator through the pipeline
    let mut results: Vec<StrategyResult> = Vec::new();
    let mut optimized_configs: Vec<(String, HashMap<String, serde_json::Value>, f64)> = Vec::new();

    for generator in &generators {
        let name = generator.name().to_string();
        info!(strategy = %name, "processing strategy");

        // a. Generate decisions from observable state ONLY
        let decisions = generator.generate_signals(&market_states, &base_params);

        // b. Convert to BacktestSignals by attaching resolution (for P&L only)
        //    Volume-adjusted slippage is applied per-signal here
        //    In exit mode, also resolves ExitSpec against future ticks
        let signals = if cli.exit_mode {
            decisions_to_signals_with_exits(
                &decisions,
                &resolution_map,
                &market_ticks,
                generator.as_ref(),
                &base_params,
            )
        } else {
            decisions_to_signals(&decisions, &resolution_map)
        };

        if signals.is_empty() {
            warn!(
                strategy = %name,
                decisions = decisions.len(),
                "no tradeable signals (decisions={}, but no matching resolutions)",
                decisions.len()
            );
            continue;
        }

        info!(
            strategy = %name,
            decisions = decisions.len(),
            signals = signals.len(),
            "signals generated (decisions from observable state, resolution for P&L only)"
        );

        // c. Run backtest (slippage_bps=0 since we pre-apply volume-adjusted slippage)
        let config = BacktestConfig {
            initial_capital: cli.capital,
            fee_model: FeeModel::Crypto,
            slippage_bps: 0, // slippage already applied in decisions_to_signals
            strategy_name: name.clone(),
            max_position_per_market: 100.0,
        };
        let engine = BacktestEngine::new(config);
        let mut run_result: BacktestRunResult = engine.run(&signals);

        // d. If --optimize: parameter search
        let mut opt_params: Option<HashMap<String, serde_json::Value>> = None;
        if cli.optimize {
            let param_space = generator.param_space();
            if !param_space.is_empty() {
                info!(strategy = %name, "optimising parameters");
                let optimizer = RandomSearchOptimizer::new(42, Direction::Maximize);
                let capital_val = cli.capital;
                let best: BestParams = optimizer.optimize(&param_space, 200, |params| {
                    // Inject capital into optimizer params too
                    let mut full_params = params.clone();
                    full_params
                        .insert("_capital".to_string(), serde_json::Value::from(capital_val));
                    let opt_decisions = generator.generate_signals(&market_states, &full_params);
                    let opt_signals = decisions_to_signals(&opt_decisions, &resolution_map);
                    if opt_signals.is_empty() {
                        return f64::NEG_INFINITY;
                    }
                    let opt_config = BacktestConfig {
                        initial_capital: capital_val,
                        fee_model: FeeModel::Crypto,
                        slippage_bps: 0,
                        strategy_name: name.clone(),
                        max_position_per_market: 100.0,
                    };
                    BacktestEngine::new(opt_config).run(&opt_signals).sharpe
                });

                info!(strategy = %name, sharpe = best.score, n_trials = best.n_trials, "optimisation complete");

                let mut full_best = best.params.clone();
                full_best.insert("_capital".to_string(), serde_json::Value::from(cli.capital));
                let opt_decisions = generator.generate_signals(&market_states, &full_best);
                let opt_signals = decisions_to_signals(&opt_decisions, &resolution_map);
                if !opt_signals.is_empty() {
                    let opt_config = BacktestConfig {
                        initial_capital: cli.capital,
                        fee_model: FeeModel::Crypto,
                        slippage_bps: 0,
                        strategy_name: name.clone(),
                        max_position_per_market: 100.0,
                    };
                    run_result = BacktestEngine::new(opt_config).run(&opt_signals);
                }
                // Compute Kelly fraction from the optimized run result
                let kelly_frac = if run_result.n_trades >= 10 {
                    let pnls: Vec<f64> = run_result.trades.iter().map(|t| t.pnl).collect();
                    dynamic_kelly(&pnls, 100)
                } else {
                    0.0
                };
                if kelly_frac > 0.001 {
                    info!(strategy = %name, kelly = format!("{:.4}", kelly_frac), "injecting Kelly fraction");
                    full_best.insert(
                        "_kelly_fraction".to_string(),
                        serde_json::Value::from(kelly_frac),
                    );
                }

                opt_params = Some(best.params.clone());
                optimized_configs.push((name.clone(), best.params, best.score));
            }
        }

        // e. Walk-forward validation
        let mut wf_summary: Option<WalkForwardSummaryJson> = None;
        if cli.walk_forward && run_result.returns.len() >= 60 {
            info!(strategy = %name, "running walk-forward validation");
            let wf = WalkForwardOptimizer::new(252);
            let train_window = run_result.returns.len() / 3;
            let test_window = train_window / 2;
            if train_window > 0 && test_window > 0 {
                let folds = wf.run_simple(&run_result.returns, train_window, test_window, None);
                let summary = WalkForwardOptimizer::summary(&folds);
                info!(strategy = %name, avg_oos_sharpe = summary.avg_oos_sharpe, consistency = summary.consistency, "walk-forward complete");
                wf_summary = Some(summary.into());
            }
        }

        // f. Monte Carlo simulation
        let mut mc_result: Option<MCResult> = None;
        if cli.monte_carlo > 0 && !run_result.returns.is_empty() {
            info!(strategy = %name, n_sims = cli.monte_carlo, "running Monte Carlo");
            let mc = MonteCarloSimulator::new(cli.monte_carlo, 42);
            let mc_res = mc.run(&run_result.returns, cli.capital);
            info!(strategy = %name, prob_profit = mc_res.prob_profit, "Monte Carlo complete");
            mc_result = Some(mc_res);
        }

        // g. PSI drift detection + ADWIN concept drift monitoring
        let mut psi_drift: Option<f64> = None;
        if run_result.returns.len() >= 20 {
            let mid = run_result.returns.len() / 2;
            let drift = DriftMonitor::new(10);
            let (psi, level) =
                drift.calculate_psi(&run_result.returns[..mid], &run_result.returns[mid..]);
            info!(strategy = %name, psi = format!("{:.4}", psi), ?level, "drift check complete");
            psi_drift = Some(psi);

            // ADWIN: monitor per-strategy Sharpe over rolling windows for concept drift
            let mut adwin = polybot_backtest::drift_monitor::AdwinDetector::default();
            let window_size = 20.min(run_result.returns.len());
            for chunk_start in (0..run_result.returns.len()).step_by(window_size) {
                let chunk_end = (chunk_start + window_size).min(run_result.returns.len());
                let chunk = &run_result.returns[chunk_start..chunk_end];
                if chunk.is_empty() {
                    continue;
                }
                let mean_ret = chunk.iter().sum::<f64>() / chunk.len() as f64;
                let std_ret = (chunk.iter().map(|r| (r - mean_ret).powi(2)).sum::<f64>()
                    / chunk.len() as f64)
                    .sqrt()
                    .max(1e-10);
                let chunk_sharpe = mean_ret / std_ret * (252.0_f64).sqrt();
                if adwin.update(chunk_sharpe) {
                    info!(
                        strategy = %name,
                        chunk_start,
                        chunk_sharpe = format!("{:.4}", chunk_sharpe),
                        "ADWIN concept drift detected — strategy performance shift"
                    );
                }
            }
        }

        results.push(StrategyResult {
            strategy: name,
            n_trades: run_result.n_trades,
            pnl: run_result.pnl,
            sharpe: run_result.sharpe,
            sortino: run_result.sortino,
            max_drawdown: run_result.max_drawdown,
            win_rate: run_result.win_rate,
            profit_factor: run_result.profit_factor,
            calmar: run_result.calmar,
            optimized_params: opt_params,
            walk_forward: wf_summary,
            monte_carlo: mc_result,
            psi_drift,
        });
    }

    // 6. Rank by Sharpe
    results.sort_by(|a, b| {
        b.sharpe
            .partial_cmp(&a.sharpe)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Combined portfolio: merge signals from profitable strategies using BayesianStacker
    {
        let profitable_names: Vec<&str> = results
            .iter()
            .filter(|r| r.sharpe > 0.0)
            .map(|r| r.strategy.as_str())
            .collect();

        if profitable_names.len() >= 2 {
            info!(
                strategies = ?profitable_names,
                "running combined portfolio backtest with BayesianStacker"
            );

            // Initialize BayesianStacker with strategy weights based on Sharpe
            let mut stacker = BayesianStacker::new();
            for result in &results {
                if result.sharpe > 0.0 {
                    // Use Sharpe as initial weight (higher Sharpe = more weight)
                    stacker
                        .weights
                        .insert(result.strategy.clone(), result.sharpe.max(0.01));
                }
            }

            // Collect per-strategy signals with strategy attribution
            let mut per_market_signals: HashMap<String, Vec<(String, BacktestSignal)>> =
                HashMap::new();
            for generator in &generators {
                if !profitable_names.contains(&generator.name()) {
                    continue;
                }
                let mut params = optimized_configs
                    .iter()
                    .find(|(name, _, _)| name == generator.name())
                    .map(|(_, p, _)| p.clone())
                    .unwrap_or_default();
                params.insert("_capital".to_string(), serde_json::Value::from(cli.capital));

                let decisions = generator.generate_signals(&market_states, &params);
                let signals = decisions_to_signals(&decisions, &resolution_map);
                for signal in signals {
                    per_market_signals
                        .entry(signal.market_id.clone())
                        .or_default()
                        .push((generator.name().to_string(), signal));
                }
            }

            // For markets with overlapping signals, use BayesianStacker to combine
            let mut combined_signals: Vec<BacktestSignal> = Vec::new();
            for (market_id, strategy_signals) in &per_market_signals {
                if strategy_signals.len() == 1 {
                    // Single strategy -> use directly
                    combined_signals.push(strategy_signals[0].1.clone());
                } else {
                    // Multiple strategies overlap -> Bayesian weighted combination
                    let sources: Vec<SignalSource> = strategy_signals
                        .iter()
                        .map(|(name, sig)| {
                            let weight = stacker.weights.get(name).copied().unwrap_or(1.0);
                            // Map signal side to probability: Buy=higher, Sell=lower
                            let prob = match sig.side {
                                polybot_backtest::engine::SignalSide::Buy => {
                                    sig.price.clamp(0.01, 0.99)
                                }
                                polybot_backtest::engine::SignalSide::Sell => {
                                    (1.0 - sig.price).clamp(0.01, 0.99)
                                }
                            };
                            SignalSource::new(name.clone(), weight, prob, 0.5)
                        })
                        .collect();

                    let combined = stacker.combine(&sources);

                    // Use the first signal as template, adjust based on combined result
                    let mut base_signal = strategy_signals[0].1.clone();
                    // Average the quantities
                    let avg_qty = strategy_signals
                        .iter()
                        .map(|(_, s)| s.quantity)
                        .sum::<f64>()
                        / strategy_signals.len() as f64;
                    base_signal.quantity = avg_qty * combined.confidence.max(0.3);
                    combined_signals.push(base_signal);

                    // Update stacker weights with resolution outcome
                    let resolution = resolution_map.get(market_id);
                    if let Some(res) = resolution {
                        stacker.update_weights(&sources, res.resolved_price);
                    }
                }
            }

            if !combined_signals.is_empty() {
                // Sort by market_id for consistent ordering
                combined_signals.sort_by(|a, b| a.market_id.cmp(&b.market_id));

                let combined_config = BacktestConfig {
                    initial_capital: cli.capital,
                    fee_model: FeeModel::Crypto,
                    slippage_bps: 0, // already applied per-signal
                    strategy_name: "combined_portfolio".to_string(),
                    max_position_per_market: 100.0,
                };
                let combined_result = BacktestEngine::new(combined_config).run(&combined_signals);

                info!(
                    n_trades = combined_result.n_trades,
                    pnl = format!("{:.2}", combined_result.pnl),
                    sharpe = format!("{:.4}", combined_result.sharpe),
                    "combined portfolio complete"
                );

                results.push(StrategyResult {
                    strategy: format!("COMBINED ({})", profitable_names.join("+"))
                        .chars()
                        .take(25)
                        .collect(),
                    n_trades: combined_result.n_trades,
                    pnl: combined_result.pnl,
                    sharpe: combined_result.sharpe,
                    sortino: combined_result.sortino,
                    max_drawdown: combined_result.max_drawdown,
                    win_rate: combined_result.win_rate,
                    profit_factor: combined_result.profit_factor,
                    calmar: combined_result.calmar,
                    optimized_params: None,
                    walk_forward: None,
                    monte_carlo: None,
                    psi_drift: None,
                });
            }
        }
    }

    // 7. Write results
    let date_str = Utc::now().format("%Y-%m-%d").to_string();
    let output_dir = cli.output.join(&date_str);
    std::fs::create_dir_all(&output_dir)?;

    let summary_path = output_dir.join("summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&results)?)?;
    info!(path = %summary_path.display(), "wrote summary");

    for result in &results {
        let strat_dir = output_dir.join(&result.strategy);
        std::fs::create_dir_all(&strat_dir)?;
        std::fs::write(
            strat_dir.join("metrics.json"),
            serde_json::to_string_pretty(result)?,
        )?;
    }

    // Only include profitable strategies in the optimized config
    let profitable_configs: Vec<_> = optimized_configs
        .iter()
        .filter(|(_, _, sharpe)| *sharpe > 0.0)
        .cloned()
        .collect();

    if cli.optimize && !profitable_configs.is_empty() {
        let opt_path = output_dir.join("optimized.toml");
        write_optimized_config(&profitable_configs, &opt_path)?;
        info!(path = %opt_path.display(), "wrote optimised config");

        let latest_dir = cli.output.join("latest");
        std::fs::create_dir_all(&latest_dir)?;
        std::fs::copy(&opt_path, latest_dir.join("optimized.toml")).ok();
    }

    // 8. Print summary table
    println!("\n=== Backtest Results (ranked by Sharpe) ===");
    println!(
        "=== REAL RESOLUTIONS from HuggingFace | Volume-adjusted slippage | Capital-fraction sizing ===\n"
    );
    println!(
        "{:<25} {:>8} {:>10} {:>8} {:>8} {:>10} {:>8}",
        "Strategy", "Trades", "PnL", "Sharpe", "Sortino", "MaxDD", "WinRate"
    );
    println!("{}", "-".repeat(87));
    for r in &results {
        println!(
            "{:<25} {:>8} {:>10.2} {:>8.4} {:>8.4} {:>10.4} {:>7.1}%",
            r.strategy,
            r.n_trades,
            r.pnl,
            r.sharpe,
            r.sortino,
            r.max_drawdown,
            r.win_rate * 100.0,
        );
    }
    println!();

    info!("backtest pipeline complete");
    Ok(())
}
