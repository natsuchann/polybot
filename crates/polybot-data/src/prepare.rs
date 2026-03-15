//! Data preparation pipeline for converting raw Polymarket on-chain trades
//! into backtest-ready Parquet files.
//!
//! # Data flow
//!
//! 1. Load `markets_latest.parquet` → build token_id → market mapping
//! 2. Stream-decompress `orderFilled_complete.csv.xz`
//! 3. For each trade: map token IDs → market, compute price & direction
//! 4. Write processed trades to `data/backtest/trades.parquet`
//! 5. Extract resolutions to `data/backtest/resolutions.parquet`

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use polars::prelude::*;
use tracing::{info, warn};

/// Gamma API base URL for fetching market metadata.
const GAMMA_BASE_URL: &str = "https://gamma-api.polymarket.com";

// ---------------------------------------------------------------------------
// Token mapping
// ---------------------------------------------------------------------------

/// Mapping from a token ID to its market and outcome.
#[derive(Debug, Clone)]
pub struct TokenInfo {
    pub condition_id: String,
    pub question: String,
    pub category: String,
    pub is_yes: bool,
    pub fee_rate_bps: i64,
    pub resolved_price: f64,
    pub closed: bool,
}

/// Parse token IDs from a string that may be a plain ID or a JSON array.
///
/// Examples:
/// - `"12345"` → `["12345"]`
/// - `'["12345", "67890"]'` → `["12345", "67890"]`
/// - `""` → `[]`
fn parse_token_ids(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return vec![];
    }

    // If it starts with '[', try parsing as JSON array
    if trimmed.starts_with('[') {
        if let Ok(ids) = serde_json::from_str::<Vec<String>>(trimmed) {
            return ids;
        }
        // Fallback: strip brackets and split by comma
        let inner = trimmed.trim_start_matches('[').trim_end_matches(']');
        return inner
            .split(',')
            .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }

    // Plain string token ID
    vec![trimmed.to_string()]
}

/// Build a HashMap<token_id, TokenInfo> from the markets parquet.
pub fn build_token_map(parquet_path: &Path) -> Result<HashMap<String, TokenInfo>> {
    info!(path = %parquet_path.display(), "loading market metadata");

    let df = LazyFrame::scan_parquet(parquet_path, Default::default())
        .context("failed to scan markets parquet")?
        .collect()
        .context("failed to collect markets parquet")?;

    let cols: Vec<String> = df
        .get_column_names()
        .into_iter()
        .map(|c| c.to_string())
        .collect();

    info!(rows = df.height(), columns = cols.len(), "markets loaded");

    let mut map = HashMap::new();

    // Find the right column names (collector uses these)
    let has_yes_token = cols.iter().any(|c| c == "yes_token_id");
    let has_no_token = cols.iter().any(|c| c == "no_token_id");
    let has_condition = cols.iter().any(|c| c == "condition_id");
    let has_category = cols.iter().any(|c| c == "category");
    let has_question = cols.iter().any(|c| c == "question");
    let has_fee_bps = cols.iter().any(|c| c == "fee_rate_bps");
    let has_resolved = cols.iter().any(|c| c == "resolved_price");
    let has_closed = cols.iter().any(|c| c == "closed");

    if !has_yes_token || !has_no_token || !has_condition {
        warn!(
            columns = ?cols,
            "markets parquet missing required columns (yes_token_id, no_token_id, condition_id)"
        );
        return Ok(map);
    }

    let yes_tokens = df.column("yes_token_id")?.str()?;
    let no_tokens = df.column("no_token_id")?.str()?;
    let conditions = df.column("condition_id")?.str()?;

    let questions = if has_question {
        Some(df.column("question")?.str()?)
    } else {
        None
    };
    let categories = if has_category {
        Some(df.column("category")?.str()?)
    } else {
        None
    };
    let fee_bps = if has_fee_bps {
        Some(df.column("fee_rate_bps")?.i64()?)
    } else {
        None
    };
    let resolved = if has_resolved {
        Some(df.column("resolved_price")?.f64()?)
    } else {
        None
    };
    let closed_col = if has_closed {
        Some(df.column("closed")?.bool()?)
    } else {
        None
    };

    for i in 0..df.height() {
        let condition_id = conditions.get(i).unwrap_or("").to_string();
        let question = questions
            .as_ref()
            .and_then(|q| q.get(i))
            .unwrap_or("")
            .to_string();
        let category = categories
            .as_ref()
            .and_then(|c| c.get(i))
            .unwrap_or("")
            .to_string();
        let fee_rate = fee_bps.as_ref().and_then(|f| f.get(i)).unwrap_or(0);
        let resolved_price = resolved.as_ref().and_then(|r| r.get(i)).unwrap_or(-1.0);
        let is_closed = closed_col.as_ref().and_then(|c| c.get(i)).unwrap_or(false);

        // Token IDs may be stored as JSON arrays like '["tok1", "tok2"]'
        // or as plain strings. Parse both cases.
        let yes_raw = yes_tokens.get(i).unwrap_or("");
        let no_raw = no_tokens.get(i).unwrap_or("");

        let yes_ids = parse_token_ids(yes_raw);
        let no_ids = parse_token_ids(no_raw);

        for yes_tok in &yes_ids {
            if !yes_tok.is_empty() {
                map.insert(
                    yes_tok.clone(),
                    TokenInfo {
                        condition_id: condition_id.clone(),
                        question: question.clone(),
                        category: category.clone(),
                        is_yes: true,
                        fee_rate_bps: fee_rate,
                        resolved_price,
                        closed: is_closed,
                    },
                );
            }
        }

        for no_tok in &no_ids {
            if !no_tok.is_empty() {
                map.insert(
                    no_tok.clone(),
                    TokenInfo {
                        condition_id: condition_id.clone(),
                        question: question.clone(),
                        category: category.clone(),
                        is_yes: false,
                        fee_rate_bps: fee_rate,
                        resolved_price,
                        closed: is_closed,
                    },
                );
            }
        }
    }

    info!(token_count = map.len(), "token map built");
    Ok(map)
}

// ---------------------------------------------------------------------------
// Trade processing
// ---------------------------------------------------------------------------

/// A single processed trade ready for backtesting.
#[derive(Debug, Clone)]
pub struct ProcessedTrade {
    pub timestamp: i64,
    pub condition_id: String,
    pub category: String,
    pub side: String,        // "BUY" or "SELL"
    pub outcome: String,     // "YES" or "NO"
    pub price: f64,          // USDC per outcome token
    pub usd_amount: f64,     // total USDC
    pub token_amount: f64,   // total outcome tokens
    pub fee_rate_bps: i64,   // fee rate for this market
    pub resolved_price: f64, // -1 if not yet resolved
    pub maker: String,
    pub taker: String,
}

/// Process the xz-compressed orderFilled CSV into a vector of ProcessedTrades.
///
/// Streams through the compressed file to avoid loading 36.8GB into memory.
/// Returns trades in batches, writing intermediate results.
pub fn process_order_fills(
    xz_path: &Path,
    token_map: &HashMap<String, TokenInfo>,
    limit: Option<usize>,
) -> Result<Vec<ProcessedTrade>> {
    info!(path = %xz_path.display(), "streaming order fills");

    let file = File::open(xz_path).context("failed to open xz file")?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, file); // 8MB buffer
    let decoder = xz2::read::XzDecoder::new(reader);
    let buf_decoder = BufReader::with_capacity(8 * 1024 * 1024, decoder);

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(buf_decoder);

    let mut trades = Vec::new();
    let mut processed = 0u64;
    let mut mapped = 0u64;
    let mut unmapped = 0u64;

    for result in csv_reader.records() {
        let record = match result {
            Ok(r) => r,
            Err(e) => {
                warn!(error = %e, "skipping malformed CSV row");
                continue;
            }
        };

        processed += 1;

        // CSV columns: timestamp, maker, makerAssetId, makerAmountFilled,
        //              taker, takerAssetId, takerAmountFilled, transactionHash
        if record.len() < 7 {
            continue;
        }

        let timestamp: i64 = record[0].parse().unwrap_or(0);
        let maker = &record[1];
        let maker_asset_id = &record[2];
        let maker_amount: f64 = record[3].parse().unwrap_or(0.0);
        let taker = &record[4];
        let taker_asset_id = &record[5];
        let taker_amount: f64 = record[6].parse().unwrap_or(0.0);

        // Identify which side is USDC (asset_id = "0") and which is outcome token
        let (usdc_amount, token_id, token_amount, taker_direction) = if maker_asset_id == "0" {
            // Maker pays USDC → taker is SELLING outcome tokens
            (maker_amount, taker_asset_id, taker_amount, "SELL")
        } else if taker_asset_id == "0" {
            // Taker pays USDC → taker is BUYING outcome tokens
            (taker_amount, maker_asset_id, maker_amount, "BUY")
        } else {
            // Neither side is USDC — skip (shouldn't happen)
            continue;
        };

        // Look up the outcome token in our map
        let info = match token_map.get(token_id) {
            Some(info) => info,
            None => {
                unmapped += 1;
                continue;
            }
        };

        // Normalize amounts (raw units are 10^6)
        let usdc_normalized = usdc_amount / 1_000_000.0;
        let token_normalized = token_amount / 1_000_000.0;

        // Price = USDC per outcome token
        let price = if token_normalized > 0.0 {
            usdc_normalized / token_normalized
        } else {
            continue;
        };

        // Skip obviously invalid prices
        if price <= 0.0 || price >= 10.0 {
            continue;
        }

        mapped += 1;

        trades.push(ProcessedTrade {
            timestamp,
            condition_id: info.condition_id.clone(),
            category: info.category.clone(),
            side: taker_direction.to_string(),
            outcome: if info.is_yes { "YES" } else { "NO" }.to_string(),
            price,
            usd_amount: usdc_normalized,
            token_amount: token_normalized,
            fee_rate_bps: info.fee_rate_bps,
            resolved_price: info.resolved_price,
            maker: maker.to_string(),
            taker: taker.to_string(),
        });

        if processed.is_multiple_of(5_000_000) {
            info!(processed, mapped, unmapped, "processing order fills");
        }

        if let Some(max) = limit
            && mapped as usize >= max
        {
            break;
        }
    }

    info!(
        total_rows = processed,
        mapped_trades = mapped,
        unmapped_tokens = unmapped,
        "order fill processing complete"
    );

    Ok(trades)
}

/// Process order fills in streaming chunks to avoid OOM on large datasets.
///
/// Instead of accumulating all trades into memory, flushes a Parquet chunk
/// every `chunk_size` mapped trades. Returns the list of chunk file paths.
pub fn process_order_fills_chunked(
    xz_path: &Path,
    token_map: &HashMap<String, TokenInfo>,
    output_dir: &Path,
    chunk_size: usize,
) -> Result<Vec<PathBuf>> {
    info!(
        path = %xz_path.display(),
        chunk_size,
        "streaming order fills (chunked mode)"
    );

    let chunks_dir = output_dir.join("chunks");
    std::fs::create_dir_all(&chunks_dir).context("failed to create chunks directory")?;

    let file = File::open(xz_path).context("failed to open xz file")?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, file); // 8MB buffer
    let decoder = xz2::read::XzDecoder::new(reader);
    let buf_decoder = BufReader::with_capacity(8 * 1024 * 1024, decoder);

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(buf_decoder);

    let mut chunk_buf: Vec<ProcessedTrade> = Vec::with_capacity(chunk_size);
    let mut chunk_paths: Vec<PathBuf> = Vec::new();
    let mut chunk_idx: usize = 0;
    let mut processed = 0u64;
    let mut mapped = 0u64;
    let mut unmapped = 0u64;

    for result in csv_reader.records() {
        let record = match result {
            Ok(r) => r,
            Err(e) => {
                warn!(error = %e, "skipping malformed CSV row");
                continue;
            }
        };

        processed += 1;

        // CSV columns: timestamp, maker, makerAssetId, makerAmountFilled,
        //              taker, takerAssetId, takerAmountFilled, transactionHash
        if record.len() < 7 {
            continue;
        }

        let timestamp: i64 = record[0].parse().unwrap_or(0);
        let maker = &record[1];
        let maker_asset_id = &record[2];
        let maker_amount: f64 = record[3].parse().unwrap_or(0.0);
        let taker = &record[4];
        let taker_asset_id = &record[5];
        let taker_amount: f64 = record[6].parse().unwrap_or(0.0);

        // Identify which side is USDC (asset_id = "0") and which is outcome token
        let (usdc_amount, token_id, token_amount, taker_direction) = if maker_asset_id == "0" {
            (maker_amount, taker_asset_id, taker_amount, "SELL")
        } else if taker_asset_id == "0" {
            (taker_amount, maker_asset_id, maker_amount, "BUY")
        } else {
            continue;
        };

        let info = match token_map.get(token_id) {
            Some(info) => info,
            None => {
                unmapped += 1;
                continue;
            }
        };

        let usdc_normalized = usdc_amount / 1_000_000.0;
        let token_normalized = token_amount / 1_000_000.0;

        let price = if token_normalized > 0.0 {
            usdc_normalized / token_normalized
        } else {
            continue;
        };

        if price <= 0.0 || price >= 10.0 {
            continue;
        }

        mapped += 1;

        chunk_buf.push(ProcessedTrade {
            timestamp,
            condition_id: info.condition_id.clone(),
            category: info.category.clone(),
            side: taker_direction.to_string(),
            outcome: if info.is_yes { "YES" } else { "NO" }.to_string(),
            price,
            usd_amount: usdc_normalized,
            token_amount: token_normalized,
            fee_rate_bps: info.fee_rate_bps,
            resolved_price: info.resolved_price,
            maker: maker.to_string(),
            taker: taker.to_string(),
        });

        // Flush chunk when buffer is full
        if chunk_buf.len() >= chunk_size {
            let chunk_path = chunks_dir.join(format!("trades_chunk_{:04}.parquet", chunk_idx));
            write_trades_parquet(&chunk_buf, &chunk_path)?;
            info!(
                chunk = chunk_idx,
                rows = chunk_buf.len(),
                total_mapped = mapped,
                total_processed = processed,
                "flushed chunk"
            );
            chunk_paths.push(chunk_path);
            chunk_buf.clear();
            chunk_idx += 1;
        }

        if processed.is_multiple_of(5_000_000) {
            info!(
                processed,
                mapped,
                unmapped,
                chunks = chunk_idx,
                "processing order fills (chunked)"
            );
        }
    }

    // Flush remaining trades
    if !chunk_buf.is_empty() {
        let chunk_path = chunks_dir.join(format!("trades_chunk_{:04}.parquet", chunk_idx));
        write_trades_parquet(&chunk_buf, &chunk_path)?;
        info!(
            chunk = chunk_idx,
            rows = chunk_buf.len(),
            "flushed final chunk"
        );
        chunk_paths.push(chunk_path);
    }

    info!(
        total_rows = processed,
        mapped_trades = mapped,
        unmapped_tokens = unmapped,
        total_chunks = chunk_paths.len(),
        "chunked order fill processing complete"
    );

    Ok(chunk_paths)
}

// ---------------------------------------------------------------------------
// Parquet output
// ---------------------------------------------------------------------------

/// Write processed trades to a Parquet file.
pub fn write_trades_parquet(trades: &[ProcessedTrade], output_path: &Path) -> Result<()> {
    if trades.is_empty() {
        warn!("no trades to write");
        return Ok(());
    }

    info!(
        count = trades.len(),
        path = %output_path.display(),
        "writing trades parquet"
    );

    // Create the output directory
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent).context("failed to create output directory")?;
    }

    let timestamps: Vec<i64> = trades.iter().map(|t| t.timestamp).collect();
    let condition_ids: Vec<&str> = trades.iter().map(|t| t.condition_id.as_str()).collect();
    let categories: Vec<&str> = trades.iter().map(|t| t.category.as_str()).collect();
    let sides: Vec<&str> = trades.iter().map(|t| t.side.as_str()).collect();
    let outcomes: Vec<&str> = trades.iter().map(|t| t.outcome.as_str()).collect();
    let prices: Vec<f64> = trades.iter().map(|t| t.price).collect();
    let usd_amounts: Vec<f64> = trades.iter().map(|t| t.usd_amount).collect();
    let token_amounts: Vec<f64> = trades.iter().map(|t| t.token_amount).collect();
    let fee_rates: Vec<i64> = trades.iter().map(|t| t.fee_rate_bps).collect();
    let resolved: Vec<f64> = trades.iter().map(|t| t.resolved_price).collect();
    let makers: Vec<&str> = trades.iter().map(|t| t.maker.as_str()).collect();
    let takers: Vec<&str> = trades.iter().map(|t| t.taker.as_str()).collect();

    let df = DataFrame::new(vec![
        Column::new("timestamp".into(), &timestamps),
        Column::new("condition_id".into(), &condition_ids),
        Column::new("category".into(), &categories),
        Column::new("side".into(), &sides),
        Column::new("outcome".into(), &outcomes),
        Column::new("price".into(), &prices),
        Column::new("usd_amount".into(), &usd_amounts),
        Column::new("token_amount".into(), &token_amounts),
        Column::new("fee_rate_bps".into(), &fee_rates),
        Column::new("resolved_price".into(), &resolved),
        Column::new("maker".into(), &makers),
        Column::new("taker".into(), &takers),
    ])
    .context("failed to create DataFrame")?;

    let file = File::create(output_path).context("failed to create output file")?;
    ParquetWriter::new(file)
        .finish(&mut df.clone())
        .context("failed to write parquet")?;

    info!(
        rows = df.height(),
        path = %output_path.display(),
        "trades parquet written"
    );

    Ok(())
}

/// Merge chunked trade Parquet files into a single `trades.parquet`.
///
/// Uses Polars lazy scan + concat to avoid loading all chunks into memory
/// at once. Each chunk is scanned lazily, concatenated, and then sunk to
/// the final output file.
pub fn merge_trade_chunks(chunk_paths: &[PathBuf], output_path: &Path) -> Result<()> {
    if chunk_paths.is_empty() {
        warn!("no trade chunks to merge");
        return Ok(());
    }

    info!(
        chunks = chunk_paths.len(),
        output = %output_path.display(),
        "merging trade chunks"
    );

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent).context("failed to create output directory")?;
    }

    // Build lazy frames from each chunk file
    let lazy_frames: Vec<LazyFrame> = chunk_paths
        .iter()
        .map(|p| {
            LazyFrame::scan_parquet(p, Default::default())
                .with_context(|| format!("failed to scan chunk: {}", p.display()))
        })
        .collect::<Result<Vec<_>>>()?;

    // Concat all lazy frames and sink to parquet
    let combined =
        concat(&lazy_frames, UnionArgs::default()).context("failed to concat lazy frames")?;

    combined
        .sink_parquet(&output_path, ParquetWriteOptions::default(), None)
        .context("failed to sink merged parquet")?;

    // Log final row count by scanning the result
    let final_df = LazyFrame::scan_parquet(output_path, Default::default())
        .context("failed to scan merged file")?;
    let row_count = final_df
        .select([col("timestamp").count().alias("count")])
        .collect()
        .context("failed to count merged rows")?;
    let total_rows = row_count
        .column("count")
        .ok()
        .and_then(|c| c.u32().ok())
        .and_then(|c| c.get(0))
        .unwrap_or(0);

    info!(
        rows = total_rows,
        path = %output_path.display(),
        "merged trades parquet written"
    );

    Ok(())
}

/// Extract resolution data and write to Parquet.
pub fn write_resolutions_parquet(
    token_map: &HashMap<String, TokenInfo>,
    output_path: &Path,
) -> Result<()> {
    // Deduplicate by condition_id (each market has 2 tokens)
    let mut seen = HashMap::new();
    for info in token_map.values() {
        if info.closed && info.resolved_price >= 0.0 {
            seen.entry(info.condition_id.clone())
                .or_insert_with(|| info.clone());
        }
    }

    if seen.is_empty() {
        warn!("no resolved markets found");
        return Ok(());
    }

    info!(count = seen.len(), "writing resolutions");

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut condition_ids = Vec::new();
    let mut questions = Vec::new();
    let mut categories = Vec::new();
    let mut resolved_prices = Vec::new();
    let mut fee_rates = Vec::new();

    for (cid, info) in &seen {
        condition_ids.push(cid.as_str());
        questions.push(info.question.as_str());
        categories.push(info.category.as_str());
        resolved_prices.push(info.resolved_price);
        fee_rates.push(info.fee_rate_bps);
    }

    let df = DataFrame::new(vec![
        Column::new("condition_id".into(), &condition_ids),
        Column::new("question".into(), &questions),
        Column::new("category".into(), &categories),
        Column::new("resolved_price".into(), &resolved_prices),
        Column::new("fee_rate_bps".into(), &fee_rates),
    ])?;

    let file = File::create(output_path)?;
    ParquetWriter::new(file).finish(&mut df.clone())?;

    info!(
        rows = df.height(),
        path = %output_path.display(),
        "resolutions parquet written"
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// High-level pipeline
// ---------------------------------------------------------------------------

/// Configuration for the data preparation pipeline.
pub struct PrepareConfig {
    /// Path to markets parquet (e.g. data/parquet/markets_latest.parquet).
    pub markets_parquet: PathBuf,
    /// Path to the xz-compressed orderFilled CSV.
    pub order_fills_xz: PathBuf,
    /// Output directory for processed data.
    pub output_dir: PathBuf,
    /// Maximum number of trades to process (None = all).
    pub limit: Option<usize>,
    /// HTTP proxy for Gamma API requests (for VPN/geo-blocked regions).
    pub proxy: Option<String>,
}

impl Default for PrepareConfig {
    fn default() -> Self {
        // Check env for proxy
        let proxy = std::env::var("POLYMARKET_PROXY").ok();
        Self {
            markets_parquet: PathBuf::from("data/parquet/markets_latest.parquet"),
            order_fills_xz: PathBuf::from("data/poly_data/orderFilled_complete.csv.xz"),
            output_dir: PathBuf::from("data/backtest"),
            limit: None,
            proxy,
        }
    }
}

// ---------------------------------------------------------------------------
// Gamma API fallback for token map
// ---------------------------------------------------------------------------

/// Fetch markets from Gamma API and build token map.
///
/// This is the fallback when the local parquet has corrupted token IDs.
/// The Gamma API is free, no auth required.
pub fn build_token_map_from_gamma(proxy: Option<&str>) -> Result<HashMap<String, TokenInfo>> {
    info!("fetching markets from Gamma API (fallback)");

    let client = {
        let mut builder =
            reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(30));
        if let Some(proxy_url) = proxy {
            builder = builder.proxy(reqwest::Proxy::all(proxy_url).context("invalid proxy URL")?);
        }
        builder.build().context("failed to build HTTP client")?
    };

    let mut map = HashMap::new();
    let limit = 500u32;
    let mut total_fetched = 0u64;

    // Fetch both active and closed markets
    for closed_filter in &["false", "true"] {
        let mut offset = 0u32;
        loop {
            let url = format!(
                "{GAMMA_BASE_URL}/markets?limit={limit}&offset={offset}&closed={closed_filter}"
            );

            let resp = match client.get(&url).send() {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, offset, "gamma API request failed, stopping pagination");
                    break;
                }
            };

            if !resp.status().is_success() {
                warn!(status = %resp.status(), offset, "gamma API non-200, stopping");
                break;
            }

            let markets: Vec<serde_json::Value> = match resp.json() {
                Ok(m) => m,
                Err(e) => {
                    warn!(error = %e, "failed to parse gamma response");
                    break;
                }
            };

            if markets.is_empty() {
                break;
            }

            for raw in &markets {
                let obj = match raw.as_object() {
                    Some(o) => o,
                    None => continue,
                };

                let condition_id = obj
                    .get("conditionId")
                    .or_else(|| obj.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();

                let question = obj
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();

                let category = obj
                    .get("groupItemTitle")
                    .or_else(|| obj.get("category"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();

                let closed = obj.get("closed").and_then(|v| v.as_bool()).unwrap_or(false);

                // Parse clobTokenIds (string-wrapped JSON array or actual array)
                let clob_ids: Vec<String> = obj
                    .get("clobTokenIds")
                    .and_then(|v| match v {
                        serde_json::Value::Array(_) => serde_json::from_value(v.clone()).ok(),
                        serde_json::Value::String(s) => serde_json::from_str(s).ok(),
                        _ => None,
                    })
                    .unwrap_or_default();

                // Parse resolution price
                let resolved_price = obj
                    .get("resolvedPrice")
                    .or_else(|| obj.get("resolved_price"))
                    .and_then(|v| {
                        v.as_f64()
                            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                    })
                    .unwrap_or(-1.0);

                // Fee rate
                let fee_rate_bps = obj
                    .get("feeRateBps")
                    .or_else(|| obj.get("fee_rate_bps"))
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);

                let info_base = TokenInfo {
                    condition_id: condition_id.clone(),
                    question: question.clone(),
                    category: category.clone(),
                    is_yes: true,
                    fee_rate_bps,
                    resolved_price,
                    closed,
                };

                if let Some(yes_tok) = clob_ids.first()
                    && !yes_tok.is_empty()
                {
                    map.insert(yes_tok.clone(), info_base.clone());
                }
                if let Some(no_tok) = clob_ids.get(1)
                    && !no_tok.is_empty()
                {
                    let mut no_info = info_base;
                    no_info.is_yes = false;
                    map.insert(no_tok.clone(), no_info);
                }
            }

            total_fetched += markets.len() as u64;
            offset += limit;

            if total_fetched.is_multiple_of(5000) {
                info!(
                    fetched = total_fetched,
                    tokens = map.len(),
                    "gamma fetch progress"
                );
            }

            // Small delay to be polite
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    info!(
        total_markets = total_fetched,
        total_tokens = map.len(),
        "gamma API fetch complete"
    );

    Ok(map)
}

/// Run the full data preparation pipeline.
pub fn run_pipeline(config: &PrepareConfig) -> Result<()> {
    info!("=== Data Preparation Pipeline ===");

    // Step 1: Build token map from market metadata
    let mut token_map = build_token_map(&config.markets_parquet)?;

    if token_map.len() < 100 {
        warn!(
            count = token_map.len(),
            "token map too small from parquet — falling back to Gamma API"
        );
        token_map = build_token_map_from_gamma(config.proxy.as_deref())?;

        if token_map.is_empty() {
            anyhow::bail!(
                "token map is empty even after Gamma API fetch — check network connectivity"
            );
        }
    }

    // Step 2: Write resolutions
    let resolutions_path = config.output_dir.join("resolutions.parquet");
    write_resolutions_parquet(&token_map, &resolutions_path)?;

    // Step 3: Process order fills
    if config.order_fills_xz.exists() {
        let trades_path = config.output_dir.join("trades.parquet");

        if config.limit.is_some() {
            // Limited mode: use original in-memory processing (quick tests)
            let trades = process_order_fills(&config.order_fills_xz, &token_map, config.limit)?;

            // Step 4: Write processed trades
            write_trades_parquet(&trades, &trades_path)?;

            // Step 5: Summary stats
            let mut category_counts: HashMap<String, usize> = HashMap::new();
            for trade in &trades {
                *category_counts.entry(trade.category.clone()).or_default() += 1;
            }

            info!("=== Per-Category Trade Counts ===");
            let mut sorted: Vec<_> = category_counts.iter().collect();
            sorted.sort_by(|a, b| b.1.cmp(a.1));
            for (cat, count) in sorted {
                info!(category = cat, count, "category");
            }
        } else {
            // Full dataset: use chunked streaming to avoid OOM
            const CHUNK_SIZE: usize = 5_000_000;
            info!(
                chunk_size = CHUNK_SIZE,
                "using chunked streaming mode for full dataset"
            );

            let chunk_paths = process_order_fills_chunked(
                &config.order_fills_xz,
                &token_map,
                &config.output_dir,
                CHUNK_SIZE,
            )?;

            // Step 4: Merge chunks into final trades.parquet
            merge_trade_chunks(&chunk_paths, &trades_path)?;
        }
    } else {
        warn!(
            path = %config.order_fills_xz.display(),
            "order fills xz file not found — skipping trade processing"
        );
    }

    info!("=== Pipeline Complete ===");
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_token_ids_plain() {
        assert_eq!(parse_token_ids("12345"), vec!["12345"]);
    }

    #[test]
    fn test_parse_token_ids_json_array() {
        let result = parse_token_ids(r#"["tok1", "tok2"]"#);
        assert_eq!(result, vec!["tok1", "tok2"]);
    }

    #[test]
    fn test_parse_token_ids_single_element_array() {
        let result = parse_token_ids(r#"["tok1"]"#);
        assert_eq!(result, vec!["tok1"]);
    }

    #[test]
    fn test_parse_token_ids_empty() {
        assert!(parse_token_ids("").is_empty());
        assert!(parse_token_ids("  ").is_empty());
    }

    #[test]
    fn test_parse_token_ids_long_numeric() {
        let long_id =
            "65818619657568813474341868652308942079804919287380422192892211131408793125422";
        let result = parse_token_ids(&format!(r#"["{long_id}"]"#));
        assert_eq!(result, vec![long_id]);
    }

    #[test]
    fn test_processed_trade_fields() {
        let trade = ProcessedTrade {
            timestamp: 1700000000,
            condition_id: "cond-1".to_string(),
            category: "Crypto".to_string(),
            side: "BUY".to_string(),
            outcome: "YES".to_string(),
            price: 0.65,
            usd_amount: 65.0,
            token_amount: 100.0,
            fee_rate_bps: 25,
            resolved_price: 1.0,
            maker: "0xmaker".to_string(),
            taker: "0xtaker".to_string(),
        };
        assert_eq!(trade.price, 0.65);
        assert_eq!(trade.side, "BUY");
    }

    #[test]
    fn test_prepare_config_default() {
        let config = PrepareConfig::default();
        assert!(
            config
                .markets_parquet
                .to_str()
                .unwrap()
                .contains("markets_latest")
        );
        assert!(
            config
                .order_fills_xz
                .to_str()
                .unwrap()
                .contains("orderFilled")
        );
        assert!(config.output_dir.to_str().unwrap().contains("backtest"));
        assert!(config.limit.is_none());
    }
}
