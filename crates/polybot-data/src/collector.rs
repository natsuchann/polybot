//! Streaming bulk data collector for ALL Polymarket markets.
//!
//! Uses concurrent async requests with streaming batch writes to avoid OOM.
//! Collects ALL active tokens -- no volume filtering.
//! Stores data in Parquet for fast backtesting.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::Utc;
use polars::prelude::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default Gamma API base URL.
const GAMMA_BASE_URL: &str = "https://gamma-api.polymarket.com";

/// Default CLOB API base URL.
const CLOB_BASE_URL: &str = "https://clob.polymarket.com";

/// Token IDs per bulk price request.
const BULK_PRICE_CHUNK: usize = 100;

/// Delay between request batches.
const REQUEST_DELAY: Duration = Duration::from_millis(50);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the bulk data collector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectorConfig {
    /// Base directory for data storage.
    pub data_dir: PathBuf,
    /// Number of items per batch write.
    pub batch_size: usize,
    /// Max concurrent HTTP requests.
    pub max_concurrent: usize,
    /// Max retries per request.
    pub retry_max: u32,
    /// Base retry delay (exponential backoff).
    pub retry_delay: Duration,
    /// Optional HTTP proxy for VPN.
    pub proxy: Option<String>,
    /// Gamma API base URL.
    pub gamma_base_url: String,
    /// CLOB API base URL.
    pub clob_base_url: String,
}

impl Default for CollectorConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("data"),
            batch_size: 500,
            max_concurrent: 10,
            retry_max: 3,
            retry_delay: Duration::from_secs(1),
            proxy: None,
            gamma_base_url: GAMMA_BASE_URL.to_string(),
            clob_base_url: CLOB_BASE_URL.to_string(),
        }
    }
}

impl CollectorConfig {
    /// Directory for Parquet output files.
    pub fn parquet_dir(&self) -> PathBuf {
        self.data_dir.join("parquet")
    }

    /// Directory for temporary batch files.
    pub fn batch_dir(&self) -> PathBuf {
        self.data_dir.join("_batches")
    }

    /// Directory for prices output.
    pub fn prices_dir(&self) -> PathBuf {
        self.parquet_dir().join("prices")
    }

    /// Directory for orderbooks output.
    pub fn orderbooks_dir(&self) -> PathBuf {
        self.parquet_dir().join("orderbooks")
    }

    /// Directory for trades output.
    pub fn trades_dir(&self) -> PathBuf {
        self.parquet_dir().join("trades")
    }

    /// Split a slice into batches of `batch_size`.
    pub fn split_batches<'a, T>(&self, items: &'a [T]) -> Vec<&'a [T]> {
        items.chunks(self.batch_size).collect()
    }
}

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// Market metadata from the Gamma API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketInfo {
    pub condition_id: String,
    pub question: String,
    pub category: String,
    pub yes_price: f64,
    pub no_price: f64,
    pub volume: f64,
    pub liquidity: f64,
    pub yes_token_id: String,
    pub no_token_id: String,
    pub active: bool,
    pub closed: bool,
    pub end_date: String,
    pub slug: String,
    pub fee_rate_bps: i64,
    pub description: String,
    pub tags: Vec<String>,
    pub outcome: String,
    pub resolved_price: f64,
}

/// A single price record from the bulk price endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceRecord {
    pub token_id: String,
    pub price: f64,
    pub timestamp: String,
}

// ---------------------------------------------------------------------------
// Collection statistics
// ---------------------------------------------------------------------------

/// Statistics for a collection run.
#[derive(Debug)]
pub struct CollectionStats {
    pub markets_fetched: AtomicU64,
    pub prices_fetched: AtomicU64,
    pub orderbooks_fetched: AtomicU64,
    pub trades_fetched: AtomicU64,
    pub errors: AtomicU64,
    pub bytes_written: AtomicU64,
    pub started_at: Instant,
}

impl CollectionStats {
    /// Create a new stats tracker.
    pub fn new() -> Self {
        Self {
            markets_fetched: AtomicU64::new(0),
            prices_fetched: AtomicU64::new(0),
            orderbooks_fetched: AtomicU64::new(0),
            trades_fetched: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            started_at: Instant::now(),
        }
    }

    /// Elapsed time since collection started.
    pub fn elapsed(&self) -> Duration {
        self.started_at.elapsed()
    }

    /// Get a snapshot of stats as simple u64 values.
    pub fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            markets_fetched: self.markets_fetched.load(Ordering::Relaxed),
            prices_fetched: self.prices_fetched.load(Ordering::Relaxed),
            orderbooks_fetched: self.orderbooks_fetched.load(Ordering::Relaxed),
            trades_fetched: self.trades_fetched.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            elapsed: self.elapsed(),
        }
    }
}

impl Default for CollectionStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable snapshot of collection statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsSnapshot {
    pub markets_fetched: u64,
    pub prices_fetched: u64,
    pub orderbooks_fetched: u64,
    pub trades_fetched: u64,
    pub errors: u64,
    pub bytes_written: u64,
    #[serde(skip)]
    pub elapsed: Duration,
}

// ---------------------------------------------------------------------------
// BulkCollector
// ---------------------------------------------------------------------------

/// Streaming bulk data collector for Polymarket.
///
/// Fetches ALL active and closed markets, then collects prices, orderbooks,
/// and trades in concurrent batches with streaming Parquet writes.
pub struct BulkCollector {
    config: CollectorConfig,
    client: Client,
    semaphore: Arc<Semaphore>,
    stats: Arc<CollectionStats>,
}

impl BulkCollector {
    /// Create a new collector with the given configuration.
    pub fn new(config: CollectorConfig) -> Result<Self> {
        let mut builder = Client::builder()
            .timeout(Duration::from_secs(30))
            .default_headers({
                let mut h = reqwest::header::HeaderMap::new();
                h.insert(
                    reqwest::header::ACCEPT,
                    reqwest::header::HeaderValue::from_static("application/json"),
                );
                h
            });

        if let Some(ref proxy_url) = config.proxy {
            let proxy = reqwest::Proxy::all(proxy_url).context("invalid proxy URL")?;
            builder = builder.proxy(proxy);
        }

        let client = builder.build().context("failed to build HTTP client")?;
        let semaphore = Arc::new(Semaphore::new(config.max_concurrent));

        Ok(Self {
            config,
            client,
            semaphore,
            stats: Arc::new(CollectionStats::new()),
        })
    }

    /// Return a reference to the current collection stats.
    pub fn stats(&self) -> &CollectionStats {
        &self.stats
    }

    /// Return a reference to the config.
    pub fn config(&self) -> &CollectorConfig {
        &self.config
    }

    // ------------------------------------------------------------------
    // Market discovery
    // ------------------------------------------------------------------

    /// Fetch all active + closed markets from the Gamma API.
    pub async fn collect_markets(&self) -> Result<Vec<MarketInfo>> {
        let mut all_markets: Vec<MarketInfo> = Vec::new();

        for (phase, filter_key) in &[("active", "active"), ("closed", "closed")] {
            let mut offset: u32 = 0;
            let page_size: u32 = 100;
            let mut empty_count = 0u32;

            loop {
                let params = vec![
                    ("limit", page_size.to_string()),
                    ("offset", offset.to_string()),
                    (filter_key, "true".to_string()),
                    ("order", "volume".to_string()),
                    ("ascending", "false".to_string()),
                ];

                let result = fetch_with_retry(
                    &self.client,
                    &format!("{}/markets", self.config.gamma_base_url),
                    &params,
                    self.config.retry_max,
                    self.config.retry_delay,
                )
                .await;

                let batch: Vec<serde_json::Value> = match result {
                    Ok(resp) => resp.json().await.unwrap_or_default(),
                    Err(e) => {
                        warn!(phase, offset, error = %e, "markets.fetch_error");
                        self.stats.errors.fetch_add(1, Ordering::Relaxed);
                        empty_count += 1;
                        if empty_count >= 2 {
                            break;
                        }
                        offset += page_size;
                        tokio::time::sleep(Duration::from_millis(500)).await;
                        continue;
                    }
                };

                if batch.is_empty() {
                    empty_count += 1;
                    if empty_count >= 2 {
                        break;
                    }
                    offset += page_size;
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    continue;
                }

                empty_count = 0;
                for raw in &batch {
                    if let Some(m) = parse_market_info(raw) {
                        all_markets.push(m);
                    }
                }

                offset += page_size;

                if offset.is_multiple_of(5000) {
                    info!(phase, offset, total = all_markets.len(), "markets.progress");
                }

                if (batch.len() as u32) < page_size {
                    break;
                }

                tokio::time::sleep(REQUEST_DELAY).await;
            }

            info!(phase, total = all_markets.len(), "markets.phase_done");
        }

        self.stats
            .markets_fetched
            .store(all_markets.len() as u64, Ordering::Relaxed);

        info!(total = all_markets.len(), "markets.fetched");

        // Save markets to Parquet
        let df = markets_to_dataframe(&all_markets)?;
        self.save_parquet(&df, "markets")?;

        Ok(all_markets)
    }

    // ------------------------------------------------------------------
    // Bulk prices
    // ------------------------------------------------------------------

    /// Fetch current prices for all tokens using the bulk `/prices` endpoint.
    ///
    /// Uses ~N/100 HTTP requests instead of N individual requests.
    pub async fn collect_prices_bulk(&self, token_ids: &[String]) -> Result<Vec<PriceRecord>> {
        info!(count = token_ids.len(), "bulk_prices.starting");
        let mut all_prices: Vec<PriceRecord> = Vec::new();
        let ts = Utc::now().to_rfc3339();

        for (chunk_idx, chunk) in token_ids.chunks(BULK_PRICE_CHUNK).enumerate() {
            let ids_param = chunk.join(",");
            let params = vec![("token_ids", ids_param)];

            let _permit = self.semaphore.acquire().await?;

            let result = fetch_with_retry(
                &self.client,
                &format!("{}/prices", self.config.clob_base_url),
                &params,
                self.config.retry_max,
                self.config.retry_delay,
            )
            .await;

            match result {
                Ok(resp) => {
                    let price_map: std::collections::HashMap<String, serde_json::Value> =
                        resp.json().await.unwrap_or_default();
                    for (tid, val) in price_map {
                        let price = match &val {
                            serde_json::Value::String(s) => s.parse::<f64>().unwrap_or(-1.0),
                            serde_json::Value::Number(n) => n.as_f64().unwrap_or(-1.0),
                            _ => -1.0,
                        };
                        if price >= 0.0 {
                            all_prices.push(PriceRecord {
                                token_id: tid,
                                price,
                                timestamp: ts.clone(),
                            });
                        }
                    }
                }
                Err(e) => {
                    warn!(chunk_idx, error = %e, "bulk_prices.error");
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                }
            }

            if chunk_idx > 0 && chunk_idx % 10 == 0 {
                info!(
                    done = chunk_idx * BULK_PRICE_CHUNK,
                    total = token_ids.len(),
                    "bulk_prices.progress"
                );
            }

            tokio::time::sleep(REQUEST_DELAY).await;
        }

        self.stats
            .prices_fetched
            .store(all_prices.len() as u64, Ordering::Relaxed);
        info!(count = all_prices.len(), "bulk_prices.complete");

        // Save to Parquet
        if !all_prices.is_empty() {
            let df = prices_to_dataframe(&all_prices)?;
            self.save_parquet(&df, "prices_current")?;
        }

        Ok(all_prices)
    }

    // ------------------------------------------------------------------
    // Orderbooks (streaming batched)
    // ------------------------------------------------------------------

    /// Fetch orderbooks for all tokens with streaming batch writes.
    pub async fn collect_orderbooks(&self, token_ids: &[String]) -> Result<()> {
        info!(count = token_ids.len(), "orderbooks.starting");
        let batch_dir = prepare_batch_dir(&self.config.batch_dir().join("ob"))?;
        let mut batch_files: Vec<PathBuf> = Vec::new();
        let mut total_rows: u64 = 0;

        for (batch_idx, batch_tokens) in token_ids.chunks(self.config.batch_size).enumerate() {
            let mut rows: Vec<OrderbookRow> = Vec::new();
            let ts = Utc::now().to_rfc3339();

            let mut handles = Vec::new();
            for tid in batch_tokens {
                let client = self.client.clone();
                let sem = self.semaphore.clone();
                let url = format!("{}/book", self.config.clob_base_url);
                let token_id = tid.clone();
                let retry_max = self.config.retry_max;
                let retry_delay = self.config.retry_delay;

                handles.push(tokio::spawn(async move {
                    let _permit = sem.acquire().await.ok()?;
                    let params = vec![("token_id", token_id.clone())];
                    let resp = fetch_with_retry(&client, &url, &params, retry_max, retry_delay)
                        .await
                        .ok()?;
                    let data: serde_json::Value = resp.json().await.ok()?;
                    Some((token_id, data))
                }));
            }

            for handle in handles {
                if let Ok(Some((token_id, data))) = handle.await {
                    if let Some(bids) = data.get("bids").and_then(|v| v.as_array()) {
                        for bid in bids {
                            rows.push(OrderbookRow {
                                token_id: token_id.clone(),
                                side: "bid".to_string(),
                                price: bid
                                    .get("price")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                size: bid
                                    .get("size")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                timestamp: ts.clone(),
                            });
                        }
                    }
                    if let Some(asks) = data.get("asks").and_then(|v| v.as_array()) {
                        for ask in asks {
                            rows.push(OrderbookRow {
                                token_id: token_id.clone(),
                                side: "ask".to_string(),
                                price: ask
                                    .get("price")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                size: ask
                                    .get("size")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                timestamp: ts.clone(),
                            });
                        }
                    }
                } else {
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                }
            }

            if !rows.is_empty() {
                let df = orderbook_rows_to_dataframe(&rows)?;
                let batch_path = batch_dir.join(format!("ob_{:06}.parquet", batch_idx));
                write_parquet(&df, &batch_path)?;
                let file_size = std::fs::metadata(&batch_path).map(|m| m.len()).unwrap_or(0);
                self.stats
                    .bytes_written
                    .fetch_add(file_size, Ordering::Relaxed);
                batch_files.push(batch_path);
                total_rows += rows.len() as u64;
            }

            let done = std::cmp::min((batch_idx + 1) * self.config.batch_size, token_ids.len());
            info!(
                done,
                total = token_ids.len(),
                rows = total_rows,
                "orderbooks.progress"
            );
            tokio::time::sleep(REQUEST_DELAY).await;
        }

        // Merge batch files into final Parquet
        if !batch_files.is_empty() {
            let merged = merge_batch_files(&batch_files)?;
            self.save_parquet(&merged, "orderbooks")?;
            cleanup_batch_files(&batch_files);
        }

        self.stats
            .orderbooks_fetched
            .store(total_rows, Ordering::Relaxed);
        info!(rows = total_rows, "orderbooks.complete");

        Ok(())
    }

    // ------------------------------------------------------------------
    // Trades (streaming batched)
    // ------------------------------------------------------------------

    /// Fetch trades for all tokens with streaming batch writes.
    pub async fn collect_trades(&self, token_ids: &[String]) -> Result<()> {
        info!(count = token_ids.len(), "trades.starting");
        let batch_dir = prepare_batch_dir(&self.config.batch_dir().join("tr"))?;
        let mut batch_files: Vec<PathBuf> = Vec::new();
        let mut total_rows: u64 = 0;

        // Use smaller batch size for trades (more data per token)
        let trade_batch_size = std::cmp::min(self.config.batch_size, 200);

        for (batch_idx, batch_tokens) in token_ids.chunks(trade_batch_size).enumerate() {
            let mut rows: Vec<TradeRow> = Vec::new();

            let mut handles = Vec::new();
            for tid in batch_tokens {
                let client = self.client.clone();
                let sem = self.semaphore.clone();
                let url = format!("{}/trades", self.config.clob_base_url);
                let token_id = tid.clone();
                let retry_max = self.config.retry_max;
                let retry_delay = self.config.retry_delay;

                handles.push(tokio::spawn(async move {
                    let _permit = sem.acquire().await.ok()?;
                    let params = vec![("token_id", token_id.clone()), ("limit", "500".to_string())];
                    let resp = fetch_with_retry(&client, &url, &params, retry_max, retry_delay)
                        .await
                        .ok()?;
                    let data: serde_json::Value = resp.json().await.ok()?;
                    Some((token_id, data))
                }));
            }

            for handle in handles {
                if let Ok(Some((token_id, data))) = handle.await {
                    if let Some(trades) = data.as_array() {
                        for t in trades {
                            rows.push(TradeRow {
                                token_id: token_id.clone(),
                                price: t
                                    .get("price")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                size: t
                                    .get("size")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                side: t
                                    .get("side")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("unknown")
                                    .to_string(),
                                timestamp: t
                                    .get("match_time")
                                    .or_else(|| t.get("timestamp"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                fee: t
                                    .get("fee")
                                    .and_then(|v| {
                                        v.as_str()
                                            .and_then(|s| s.parse().ok())
                                            .or_else(|| v.as_f64())
                                    })
                                    .unwrap_or(0.0),
                                maker: t
                                    .get("maker_address")
                                    .and_then(|v| v.as_str())
                                    .is_some_and(|s| !s.is_empty()),
                            });
                        }
                    }
                } else {
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                }
            }

            if !rows.is_empty() {
                let df = trade_rows_to_dataframe(&rows)?;
                let batch_path = batch_dir.join(format!("tr_{:06}.parquet", batch_idx));
                write_parquet(&df, &batch_path)?;
                let file_size = std::fs::metadata(&batch_path).map(|m| m.len()).unwrap_or(0);
                self.stats
                    .bytes_written
                    .fetch_add(file_size, Ordering::Relaxed);
                batch_files.push(batch_path);
                total_rows += rows.len() as u64;
            }

            let done = std::cmp::min((batch_idx + 1) * trade_batch_size, token_ids.len());
            info!(
                done,
                total = token_ids.len(),
                rows = total_rows,
                "trades.progress"
            );
            // Longer delay for trades to avoid rate limiting
            tokio::time::sleep(REQUEST_DELAY * 5).await;
        }

        // Merge batch files into final Parquet
        if !batch_files.is_empty() {
            let merged = merge_batch_files(&batch_files)?;
            self.save_parquet(&merged, "trades")?;
            cleanup_batch_files(&batch_files);
        }

        self.stats
            .trades_fetched
            .store(total_rows, Ordering::Relaxed);
        info!(total = total_rows, "trades.complete");

        Ok(())
    }

    // ------------------------------------------------------------------
    // Full pipeline
    // ------------------------------------------------------------------

    /// Orchestrate a full data collection pipeline.
    ///
    /// 1. Fetch all markets (active + closed)
    /// 2. Extract all token IDs
    /// 3. Collect prices (bulk)
    /// 4. Collect orderbooks (batched + concurrent)
    /// 5. Collect trades (batched + concurrent)
    /// 6. Return stats snapshot
    pub async fn run_full_collection(&self) -> Result<StatsSnapshot> {
        // Ensure output directories exist
        std::fs::create_dir_all(self.config.parquet_dir())
            .context("failed to create parquet directory")?;

        info!("collection.starting");

        // 1. Fetch ALL markets
        let markets = self.collect_markets().await?;

        // 2. Extract token IDs from active markets with volume
        let all_tokens: Vec<String> = markets
            .iter()
            .filter(|m| m.active && m.volume > 0.0)
            .flat_map(|m| {
                let mut ids = Vec::new();
                if !m.yes_token_id.is_empty() {
                    ids.push(m.yes_token_id.clone());
                }
                if !m.no_token_id.is_empty() {
                    ids.push(m.no_token_id.clone());
                }
                ids
            })
            .collect();

        info!(
            active_markets = markets.iter().filter(|m| m.active).count(),
            tokens = all_tokens.len(),
            "collection.tokens"
        );

        // 3. Bulk current prices
        let _prices = self.collect_prices_bulk(&all_tokens).await?;

        // 4. Orderbooks
        self.collect_orderbooks(&all_tokens).await?;

        // 5. Trades
        self.collect_trades(&all_tokens).await?;

        // 6. Cleanup batch directory
        let batch_dir = self.config.batch_dir();
        if batch_dir.exists() {
            let _ = std::fs::remove_dir_all(&batch_dir);
        }

        let snapshot = self.stats.snapshot();
        info!(
            elapsed_secs = snapshot.elapsed.as_secs_f64(),
            markets = snapshot.markets_fetched,
            prices = snapshot.prices_fetched,
            orderbooks = snapshot.orderbooks_fetched,
            trades = snapshot.trades_fetched,
            errors = snapshot.errors,
            "collection.complete"
        );

        Ok(snapshot)
    }

    // ------------------------------------------------------------------
    // Parquet save helpers
    // ------------------------------------------------------------------

    /// Save a DataFrame as both timestamped and "latest" Parquet files.
    fn save_parquet(&self, df: &DataFrame, name: &str) -> Result<()> {
        let dir = self.config.parquet_dir();
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create dir: {}", dir.display()))?;

        // Save latest
        let latest_path = dir.join(format!("{name}_latest.parquet"));
        write_parquet(df, &latest_path)?;
        info!(path = %latest_path.display(), rows = df.height(), "parquet.latest");

        // Save timestamped
        let ts = Utc::now().format("%Y%m%d_%H%M%S");
        let ts_path = dir.join(format!("{name}_{ts}.parquet"));
        write_parquet(df, &ts_path)?;

        let file_size = std::fs::metadata(&ts_path).map(|m| m.len()).unwrap_or(0);
        self.stats
            .bytes_written
            .fetch_add(file_size, Ordering::Relaxed);

        info!(
            path = %ts_path.display(),
            rows = df.height(),
            size_mb = file_size as f64 / 1e6,
            "parquet.saved"
        );

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Retry helper
// ---------------------------------------------------------------------------

/// Fetch a URL with exponential backoff retry.
async fn fetch_with_retry(
    client: &Client,
    url: &str,
    params: &[(&str, String)],
    max_retries: u32,
    base_delay: Duration,
) -> Result<reqwest::Response> {
    let mut last_err = None;

    for attempt in 0..max_retries {
        match client.get(url).query(params).send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    return Ok(resp);
                }
                // Retry on 429 or 5xx
                if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                    let body_preview = resp.text().await.unwrap_or_default();
                    let body_short: String = body_preview.chars().take(200).collect();
                    warn!(
                        %url, %status, body = %body_short,
                        attempt = attempt + 1,
                        "fetch.http_error_retryable"
                    );
                    let delay = base_delay * 2u32.pow(attempt + 1);
                    tokio::time::sleep(delay).await;
                    last_err = Some(anyhow::anyhow!(
                        "HTTP {} from {} (attempt {})",
                        status,
                        url,
                        attempt + 1
                    ));
                    continue;
                }
                // Non-retryable error
                return Err(anyhow::anyhow!("HTTP {} from {}", status, url));
            }
            Err(e) => {
                warn!(
                    %url, error = %e,
                    attempt = attempt + 1,
                    "fetch.network_error"
                );
                if attempt < max_retries - 1 {
                    let delay = base_delay * 2u32.pow(attempt + 1);
                    tokio::time::sleep(delay).await;
                }
                last_err = Some(e.into());
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("exhausted retries for {}", url)))
}

// ---------------------------------------------------------------------------
// Internal row types for DataFrame construction
// ---------------------------------------------------------------------------

struct OrderbookRow {
    token_id: String,
    side: String,
    price: f64,
    size: f64,
    timestamp: String,
}

struct TradeRow {
    token_id: String,
    price: f64,
    size: f64,
    side: String,
    timestamp: String,
    fee: f64,
    maker: bool,
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

/// Parse a raw JSON value into a [`MarketInfo`].
fn parse_market_info(raw: &serde_json::Value) -> Option<MarketInfo> {
    let obj = raw.as_object()?;

    // Parse outcome prices
    let (yes_price, no_price) = {
        let outcomes = obj.get("outcomePrices").and_then(|v| v.as_str());
        if let Some(prices_str) = outcomes {
            match serde_json::from_str::<Vec<String>>(prices_str) {
                Ok(prices) => {
                    let yes = prices
                        .first()
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.5);
                    let no = prices
                        .get(1)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(1.0 - yes);
                    (yes, no)
                }
                Err(_) => (0.5, 0.5),
            }
        } else {
            (0.5, 0.5)
        }
    };

    // Parse token IDs — Gamma API returns clobTokenIds as either:
    // - A JSON array: ["tok1", "tok2"]
    // - A string containing a JSON array: "[\"tok1\", \"tok2\"]"
    let clob_ids: Vec<String> = obj
        .get("clobTokenIds")
        .and_then(|v| match v {
            serde_json::Value::Array(_) => serde_json::from_value(v.clone()).ok(),
            serde_json::Value::String(s) => serde_json::from_str(s).ok(),
            _ => None,
        })
        .unwrap_or_default();
    let yes_token = clob_ids.first().cloned().unwrap_or_default();
    let no_token = clob_ids.get(1).cloned().unwrap_or_default();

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

    let volume = obj
        .get("volume")
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(0.0);

    let liquidity = obj
        .get("liquidity")
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(0.0);

    let active = obj.get("active").and_then(|v| v.as_bool()).unwrap_or(false);

    let closed = obj.get("closed").and_then(|v| v.as_bool()).unwrap_or(false);

    let end_date = obj
        .get("endDate")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let slug = obj
        .get("slug")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let fee_rate_bps = obj.get("feeRateBps").and_then(|v| v.as_i64()).unwrap_or(0);

    let description = obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .chars()
        .take(500)
        .collect::<String>();

    let tags: Vec<String> = obj
        .get("tags")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let outcome = obj
        .get("outcome")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let resolved_price = obj
        .get("resolvedPrice")
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
        .unwrap_or(-1.0);

    Some(MarketInfo {
        condition_id,
        question,
        category,
        yes_price,
        no_price,
        volume,
        liquidity,
        yes_token_id: yes_token,
        no_token_id: no_token,
        active,
        closed,
        end_date,
        slug,
        fee_rate_bps,
        description,
        tags,
        outcome,
        resolved_price,
    })
}

// ---------------------------------------------------------------------------
// DataFrame construction helpers
// ---------------------------------------------------------------------------

/// Convert a slice of `MarketInfo` into a Polars DataFrame.
fn markets_to_dataframe(markets: &[MarketInfo]) -> Result<DataFrame> {
    let condition_ids: Vec<&str> = markets.iter().map(|m| m.condition_id.as_str()).collect();
    let questions: Vec<&str> = markets.iter().map(|m| m.question.as_str()).collect();
    let categories: Vec<&str> = markets.iter().map(|m| m.category.as_str()).collect();
    let yes_prices: Vec<f64> = markets.iter().map(|m| m.yes_price).collect();
    let no_prices: Vec<f64> = markets.iter().map(|m| m.no_price).collect();
    let volumes: Vec<f64> = markets.iter().map(|m| m.volume).collect();
    let liquidities: Vec<f64> = markets.iter().map(|m| m.liquidity).collect();
    let yes_tokens: Vec<&str> = markets.iter().map(|m| m.yes_token_id.as_str()).collect();
    let no_tokens: Vec<&str> = markets.iter().map(|m| m.no_token_id.as_str()).collect();
    let actives: Vec<bool> = markets.iter().map(|m| m.active).collect();
    let closeds: Vec<bool> = markets.iter().map(|m| m.closed).collect();
    let end_dates: Vec<&str> = markets.iter().map(|m| m.end_date.as_str()).collect();
    let slugs: Vec<&str> = markets.iter().map(|m| m.slug.as_str()).collect();
    let fee_rates: Vec<i64> = markets.iter().map(|m| m.fee_rate_bps).collect();
    let descriptions: Vec<&str> = markets.iter().map(|m| m.description.as_str()).collect();
    let tags_json: Vec<String> = markets
        .iter()
        .map(|m| serde_json::to_string(&m.tags).unwrap_or_else(|_| "[]".to_string()))
        .collect();
    let outcomes: Vec<&str> = markets.iter().map(|m| m.outcome.as_str()).collect();
    let resolved_prices: Vec<f64> = markets.iter().map(|m| m.resolved_price).collect();

    let df = DataFrame::new(vec![
        Column::new("condition_id".into(), &condition_ids),
        Column::new("question".into(), &questions),
        Column::new("category".into(), &categories),
        Column::new("yes_price".into(), &yes_prices),
        Column::new("no_price".into(), &no_prices),
        Column::new("volume".into(), &volumes),
        Column::new("liquidity".into(), &liquidities),
        Column::new("yes_token_id".into(), &yes_tokens),
        Column::new("no_token_id".into(), &no_tokens),
        Column::new("active".into(), &actives),
        Column::new("closed".into(), &closeds),
        Column::new("end_date".into(), &end_dates),
        Column::new("slug".into(), &slugs),
        Column::new("fee_rate_bps".into(), &fee_rates),
        Column::new("description".into(), &descriptions),
        Column::new("tags".into(), &tags_json),
        Column::new("outcome".into(), &outcomes),
        Column::new("resolved_price".into(), &resolved_prices),
    ])
    .context("failed to create markets DataFrame")?;

    Ok(df)
}

/// Convert price records to a Polars DataFrame.
fn prices_to_dataframe(prices: &[PriceRecord]) -> Result<DataFrame> {
    let token_ids: Vec<&str> = prices.iter().map(|p| p.token_id.as_str()).collect();
    let price_vals: Vec<f64> = prices.iter().map(|p| p.price).collect();
    let timestamps: Vec<&str> = prices.iter().map(|p| p.timestamp.as_str()).collect();

    DataFrame::new(vec![
        Column::new("token_id".into(), &token_ids),
        Column::new("price".into(), &price_vals),
        Column::new("timestamp".into(), &timestamps),
    ])
    .context("failed to create prices DataFrame")
}

/// Convert orderbook rows to a Polars DataFrame.
fn orderbook_rows_to_dataframe(rows: &[OrderbookRow]) -> Result<DataFrame> {
    let token_ids: Vec<&str> = rows.iter().map(|r| r.token_id.as_str()).collect();
    let sides: Vec<&str> = rows.iter().map(|r| r.side.as_str()).collect();
    let prices: Vec<f64> = rows.iter().map(|r| r.price).collect();
    let sizes: Vec<f64> = rows.iter().map(|r| r.size).collect();
    let timestamps: Vec<&str> = rows.iter().map(|r| r.timestamp.as_str()).collect();

    DataFrame::new(vec![
        Column::new("token_id".into(), &token_ids),
        Column::new("side".into(), &sides),
        Column::new("price".into(), &prices),
        Column::new("size".into(), &sizes),
        Column::new("timestamp".into(), &timestamps),
    ])
    .context("failed to create orderbooks DataFrame")
}

/// Convert trade rows to a Polars DataFrame.
fn trade_rows_to_dataframe(rows: &[TradeRow]) -> Result<DataFrame> {
    let token_ids: Vec<&str> = rows.iter().map(|r| r.token_id.as_str()).collect();
    let prices: Vec<f64> = rows.iter().map(|r| r.price).collect();
    let sizes: Vec<f64> = rows.iter().map(|r| r.size).collect();
    let sides: Vec<&str> = rows.iter().map(|r| r.side.as_str()).collect();
    let timestamps: Vec<&str> = rows.iter().map(|r| r.timestamp.as_str()).collect();
    let fees: Vec<f64> = rows.iter().map(|r| r.fee).collect();
    let makers: Vec<bool> = rows.iter().map(|r| r.maker).collect();

    DataFrame::new(vec![
        Column::new("token_id".into(), &token_ids),
        Column::new("price".into(), &prices),
        Column::new("size".into(), &sizes),
        Column::new("side".into(), &sides),
        Column::new("timestamp".into(), &timestamps),
        Column::new("fee".into(), &fees),
        Column::new("maker".into(), &makers),
    ])
    .context("failed to create trades DataFrame")
}

// ---------------------------------------------------------------------------
// Filesystem helpers
// ---------------------------------------------------------------------------

/// Write a DataFrame to a Parquet file.
fn write_parquet(df: &DataFrame, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir: {}", parent.display()))?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create file: {}", path.display()))?;
    let writer = polars::io::parquet::write::ParquetWriter::new(file);
    let mut df_clone = df.clone();
    writer
        .finish(&mut df_clone)
        .with_context(|| format!("failed to write parquet: {}", path.display()))?;
    Ok(())
}

/// Prepare a clean batch directory.
fn prepare_batch_dir(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        let _ = std::fs::remove_dir_all(path);
    }
    std::fs::create_dir_all(path)
        .with_context(|| format!("failed to create batch dir: {}", path.display()))?;
    Ok(path.to_path_buf())
}

/// Merge multiple Parquet batch files into a single DataFrame.
fn merge_batch_files(batch_files: &[PathBuf]) -> Result<DataFrame> {
    if batch_files.is_empty() {
        return Err(anyhow::anyhow!("no batch files to merge"));
    }

    let mut dfs: Vec<DataFrame> = Vec::new();
    for f in batch_files {
        let lf = LazyFrame::scan_parquet(f, Default::default())
            .with_context(|| format!("failed to scan batch file: {}", f.display()))?;
        let df = lf
            .collect()
            .with_context(|| format!("failed to collect batch file: {}", f.display()))?;
        dfs.push(df);
    }

    // Vertical concat (same schema across batches)
    let mut combined = dfs[0].clone();
    for df in &dfs[1..] {
        combined = combined
            .vstack(df)
            .with_context(|| "failed to vstack batch DataFrames")?;
    }

    Ok(combined)
}

/// Remove batch files after merging.
fn cleanup_batch_files(batch_files: &[PathBuf]) {
    for f in batch_files {
        let _ = std::fs::remove_file(f);
    }
}

/// Extract all token IDs from a slice of markets.
pub fn extract_token_ids(markets: &[MarketInfo]) -> Vec<String> {
    markets
        .iter()
        .flat_map(|m| {
            let mut ids = Vec::new();
            if !m.yes_token_id.is_empty() {
                ids.push(m.yes_token_id.clone());
            }
            if !m.no_token_id.is_empty() {
                ids.push(m.no_token_id.clone());
            }
            ids
        })
        .collect()
}

/// Extract token IDs from only active markets with volume.
pub fn extract_active_token_ids(markets: &[MarketInfo]) -> Vec<String> {
    markets
        .iter()
        .filter(|m| m.active && m.volume > 0.0)
        .flat_map(|m| {
            let mut ids = Vec::new();
            if !m.yes_token_id.is_empty() {
                ids.push(m.yes_token_id.clone());
            }
            if !m.no_token_id.is_empty() {
                ids.push(m.no_token_id.clone());
            }
            ids
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // -- CollectorConfig tests --

    #[test]
    fn test_config_default() {
        let config = CollectorConfig::default();
        assert_eq!(config.batch_size, 500);
        assert_eq!(config.max_concurrent, 10);
        assert_eq!(config.retry_max, 3);
        assert_eq!(config.retry_delay, Duration::from_secs(1));
        assert!(config.proxy.is_none());
        assert_eq!(config.data_dir, PathBuf::from("data"));
    }

    #[test]
    fn test_config_parquet_dir() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/tmp/test_data"),
            ..Default::default()
        };
        assert_eq!(
            config.parquet_dir(),
            PathBuf::from("/tmp/test_data/parquet")
        );
    }

    #[test]
    fn test_config_batch_dir() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/tmp/test_data"),
            ..Default::default()
        };
        assert_eq!(config.batch_dir(), PathBuf::from("/tmp/test_data/_batches"));
    }

    #[test]
    fn test_config_prices_dir() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/my/data"),
            ..Default::default()
        };
        assert_eq!(
            config.prices_dir(),
            PathBuf::from("/my/data/parquet/prices")
        );
    }

    #[test]
    fn test_config_orderbooks_dir() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/my/data"),
            ..Default::default()
        };
        assert_eq!(
            config.orderbooks_dir(),
            PathBuf::from("/my/data/parquet/orderbooks")
        );
    }

    #[test]
    fn test_config_trades_dir() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/my/data"),
            ..Default::default()
        };
        assert_eq!(
            config.trades_dir(),
            PathBuf::from("/my/data/parquet/trades")
        );
    }

    // -- Batch splitting tests --

    #[test]
    fn test_split_batches_exact() {
        let config = CollectorConfig {
            batch_size: 3,
            ..Default::default()
        };
        let items = vec![1, 2, 3, 4, 5, 6];
        let batches = config.split_batches(&items);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], &[1, 2, 3]);
        assert_eq!(batches[1], &[4, 5, 6]);
    }

    #[test]
    fn test_split_batches_remainder() {
        let config = CollectorConfig {
            batch_size: 3,
            ..Default::default()
        };
        let items = vec![1, 2, 3, 4, 5];
        let batches = config.split_batches(&items);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], &[1, 2, 3]);
        assert_eq!(batches[1], &[4, 5]);
    }

    #[test]
    fn test_split_batches_empty() {
        let config = CollectorConfig {
            batch_size: 3,
            ..Default::default()
        };
        let items: Vec<i32> = vec![];
        let batches = config.split_batches(&items);
        assert!(batches.is_empty());
    }

    #[test]
    fn test_split_batches_single_item() {
        let config = CollectorConfig {
            batch_size: 500,
            ..Default::default()
        };
        let items = vec![42];
        let batches = config.split_batches(&items);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0], &[42]);
    }

    #[test]
    fn test_split_batches_size_one() {
        let config = CollectorConfig {
            batch_size: 1,
            ..Default::default()
        };
        let items = vec![10, 20, 30];
        let batches = config.split_batches(&items);
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0], &[10]);
        assert_eq!(batches[1], &[20]);
        assert_eq!(batches[2], &[30]);
    }

    // -- CollectionStats tests --

    #[test]
    fn test_stats_new() {
        let stats = CollectionStats::new();
        assert_eq!(stats.markets_fetched.load(Ordering::Relaxed), 0);
        assert_eq!(stats.prices_fetched.load(Ordering::Relaxed), 0);
        assert_eq!(stats.orderbooks_fetched.load(Ordering::Relaxed), 0);
        assert_eq!(stats.trades_fetched.load(Ordering::Relaxed), 0);
        assert_eq!(stats.errors.load(Ordering::Relaxed), 0);
        assert_eq!(stats.bytes_written.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_stats_snapshot() {
        let stats = CollectionStats::new();
        stats.markets_fetched.store(100, Ordering::Relaxed);
        stats.errors.store(5, Ordering::Relaxed);
        let snap = stats.snapshot();
        assert_eq!(snap.markets_fetched, 100);
        assert_eq!(snap.errors, 5);
        assert_eq!(snap.prices_fetched, 0);
    }

    #[test]
    fn test_stats_elapsed() {
        let stats = CollectionStats::new();
        // elapsed should be non-trivial (at least 0 but also verifies no panic)
        let _ = stats.elapsed();
    }

    #[test]
    fn test_stats_default() {
        let stats = CollectionStats::default();
        assert_eq!(stats.markets_fetched.load(Ordering::Relaxed), 0);
    }

    // -- MarketInfo parsing tests --

    #[test]
    fn test_parse_market_info_full() {
        let raw = json!({
            "conditionId": "0xabc123",
            "question": "Will BTC hit 100k?",
            "outcomePrices": "[\"0.65\", \"0.35\"]",
            "volume": 50000.0,
            "liquidity": 12000.0,
            "groupItemTitle": "Crypto",
            "slug": "btc-100k",
            "endDate": "2025-12-31",
            "description": "Whether BTC reaches 100k USD",
            "tags": ["crypto", "bitcoin"],
            "feeRateBps": 200,
            "clobTokenIds": ["token_yes_123", "token_no_456"],
            "active": true,
            "closed": false,
            "outcome": "",
            "resolvedPrice": -1.0,
        });

        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.condition_id, "0xabc123");
        assert_eq!(m.question, "Will BTC hit 100k?");
        assert!((m.yes_price - 0.65).abs() < 1e-9);
        assert!((m.no_price - 0.35).abs() < 1e-9);
        assert!((m.volume - 50000.0).abs() < 1e-9);
        assert!((m.liquidity - 12000.0).abs() < 1e-9);
        assert_eq!(m.category, "Crypto");
        assert_eq!(m.slug, "btc-100k");
        assert_eq!(m.end_date, "2025-12-31");
        assert!(m.description.contains("BTC reaches 100k"));
        assert_eq!(m.tags, vec!["crypto", "bitcoin"]);
        assert_eq!(m.fee_rate_bps, 200);
        assert_eq!(m.yes_token_id, "token_yes_123");
        assert_eq!(m.no_token_id, "token_no_456");
        assert!(m.active);
        assert!(!m.closed);
    }

    #[test]
    fn test_parse_market_info_id_fallback() {
        let raw = json!({
            "id": "fallback-id",
            "question": "Test?",
        });
        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.condition_id, "fallback-id");
    }

    #[test]
    fn test_parse_market_info_missing_prices_defaults() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
        });
        let m = parse_market_info(&raw).unwrap();
        assert!((m.yes_price - 0.5).abs() < 1e-9);
        assert!((m.no_price - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_info_single_price() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "outcomePrices": "[\"0.70\"]",
        });
        let m = parse_market_info(&raw).unwrap();
        assert!((m.yes_price - 0.70).abs() < 1e-9);
        assert!((m.no_price - 0.30).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_info_invalid_prices_json() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "outcomePrices": "not valid json",
        });
        let m = parse_market_info(&raw).unwrap();
        assert!((m.yes_price - 0.5).abs() < 1e-9);
        assert!((m.no_price - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_info_empty_token_ids() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
        });
        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.yes_token_id, "");
        assert_eq!(m.no_token_id, "");
    }

    #[test]
    fn test_parse_market_info_volume_as_string() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "volume": "12345.67",
        });
        let m = parse_market_info(&raw).unwrap();
        assert!((m.volume - 12345.67).abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_info_null_volume() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "volume": null,
        });
        let m = parse_market_info(&raw).unwrap();
        assert!(m.volume.abs() < 1e-9);
    }

    #[test]
    fn test_parse_market_info_category_fallback() {
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "category": "Politics",
        });
        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.category, "Politics");
    }

    #[test]
    fn test_parse_market_info_not_an_object() {
        let raw = json!("just a string");
        assert!(parse_market_info(&raw).is_none());
    }

    #[test]
    fn test_parse_market_info_defaults() {
        let raw = json!({});
        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.condition_id, "");
        assert_eq!(m.question, "");
        assert!(m.volume.abs() < 1e-9);
        assert!(!m.active);
        assert!(!m.closed);
    }

    #[test]
    fn test_parse_market_info_description_truncated() {
        let long_desc = "x".repeat(1000);
        let raw = json!({
            "conditionId": "0x1",
            "question": "Test?",
            "description": long_desc,
        });
        let m = parse_market_info(&raw).unwrap();
        assert_eq!(m.description.len(), 500);
    }

    // -- PriceRecord tests --

    #[test]
    fn test_price_record_serialization() {
        let pr = PriceRecord {
            token_id: "tok1".to_string(),
            price: 0.65,
            timestamp: "2025-01-01T00:00:00Z".to_string(),
        };
        let json_str = serde_json::to_string(&pr).unwrap();
        let deserialized: PriceRecord = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.token_id, "tok1");
        assert!((deserialized.price - 0.65).abs() < 1e-9);
    }

    // -- DataFrame construction tests --

    #[test]
    fn test_markets_to_dataframe() {
        let markets = vec![MarketInfo {
            condition_id: "0x1".to_string(),
            question: "Test?".to_string(),
            category: "crypto".to_string(),
            yes_price: 0.6,
            no_price: 0.4,
            volume: 1000.0,
            liquidity: 500.0,
            yes_token_id: "yes1".to_string(),
            no_token_id: "no1".to_string(),
            active: true,
            closed: false,
            end_date: "2025-01-01".to_string(),
            slug: "test-market".to_string(),
            fee_rate_bps: 200,
            description: "A test market".to_string(),
            tags: vec!["test".to_string()],
            outcome: "".to_string(),
            resolved_price: -1.0,
        }];
        let df = markets_to_dataframe(&markets).unwrap();
        assert_eq!(df.height(), 1);
        assert!(
            df.get_column_names()
                .contains(&&PlSmallStr::from("condition_id"))
        );
        assert!(df.get_column_names().contains(&&PlSmallStr::from("volume")));
    }

    #[test]
    fn test_markets_to_dataframe_empty() {
        let df = markets_to_dataframe(&[]).unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_prices_to_dataframe() {
        let prices = vec![
            PriceRecord {
                token_id: "tok1".to_string(),
                price: 0.65,
                timestamp: "2025-01-01".to_string(),
            },
            PriceRecord {
                token_id: "tok2".to_string(),
                price: 0.35,
                timestamp: "2025-01-01".to_string(),
            },
        ];
        let df = prices_to_dataframe(&prices).unwrap();
        assert_eq!(df.height(), 2);
        assert!(
            df.get_column_names()
                .contains(&&PlSmallStr::from("token_id"))
        );
        assert!(df.get_column_names().contains(&&PlSmallStr::from("price")));
    }

    // -- extract_token_ids tests --

    #[test]
    fn test_extract_token_ids() {
        let markets = vec![
            MarketInfo {
                condition_id: "c1".to_string(),
                question: "Q1".to_string(),
                category: "".to_string(),
                yes_price: 0.5,
                no_price: 0.5,
                volume: 1000.0,
                liquidity: 0.0,
                yes_token_id: "yes1".to_string(),
                no_token_id: "no1".to_string(),
                active: true,
                closed: false,
                end_date: "".to_string(),
                slug: "".to_string(),
                fee_rate_bps: 0,
                description: "".to_string(),
                tags: vec![],
                outcome: "".to_string(),
                resolved_price: -1.0,
            },
            MarketInfo {
                condition_id: "c2".to_string(),
                question: "Q2".to_string(),
                category: "".to_string(),
                yes_price: 0.5,
                no_price: 0.5,
                volume: 0.0,
                liquidity: 0.0,
                yes_token_id: "yes2".to_string(),
                no_token_id: "".to_string(),
                active: false,
                closed: true,
                end_date: "".to_string(),
                slug: "".to_string(),
                fee_rate_bps: 0,
                description: "".to_string(),
                tags: vec![],
                outcome: "".to_string(),
                resolved_price: 1.0,
            },
        ];
        let ids = extract_token_ids(&markets);
        assert_eq!(ids, vec!["yes1", "no1", "yes2"]);
    }

    #[test]
    fn test_extract_active_token_ids() {
        let markets = vec![
            MarketInfo {
                condition_id: "c1".to_string(),
                question: "Q1".to_string(),
                category: "".to_string(),
                yes_price: 0.5,
                no_price: 0.5,
                volume: 1000.0,
                liquidity: 0.0,
                yes_token_id: "yes1".to_string(),
                no_token_id: "no1".to_string(),
                active: true,
                closed: false,
                end_date: "".to_string(),
                slug: "".to_string(),
                fee_rate_bps: 0,
                description: "".to_string(),
                tags: vec![],
                outcome: "".to_string(),
                resolved_price: -1.0,
            },
            MarketInfo {
                condition_id: "c2".to_string(),
                question: "Q2".to_string(),
                category: "".to_string(),
                yes_price: 0.5,
                no_price: 0.5,
                volume: 0.0,
                liquidity: 0.0,
                yes_token_id: "yes2".to_string(),
                no_token_id: "no2".to_string(),
                active: false,
                closed: true,
                end_date: "".to_string(),
                slug: "".to_string(),
                fee_rate_bps: 0,
                description: "".to_string(),
                tags: vec![],
                outcome: "".to_string(),
                resolved_price: 1.0,
            },
        ];
        let ids = extract_active_token_ids(&markets);
        // Only c1 is active with volume > 0
        assert_eq!(ids, vec!["yes1", "no1"]);
    }

    #[test]
    fn test_extract_token_ids_empty_markets() {
        let ids = extract_token_ids(&[]);
        assert!(ids.is_empty());
    }

    // -- Parquet write/read roundtrip test --

    #[test]
    fn test_write_parquet_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.parquet");

        let df = DataFrame::new(vec![
            Column::new("a".into(), &[1i64, 2, 3]),
            Column::new("b".into(), &["x", "y", "z"]),
        ])
        .unwrap();

        write_parquet(&df, &path).unwrap();
        assert!(path.exists());

        let read_back = LazyFrame::scan_parquet(&path, Default::default())
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(read_back.height(), 3);
    }

    // -- prepare_batch_dir tests --

    #[test]
    fn test_prepare_batch_dir_creates_dir() {
        let dir = tempfile::tempdir().unwrap();
        let batch_path = dir.path().join("batches").join("ob");
        let result = prepare_batch_dir(&batch_path).unwrap();
        assert!(result.exists());
        assert!(result.is_dir());
    }

    #[test]
    fn test_prepare_batch_dir_cleans_existing() {
        let dir = tempfile::tempdir().unwrap();
        let batch_path = dir.path().join("batches");
        std::fs::create_dir_all(&batch_path).unwrap();
        // Create a file in the directory
        std::fs::File::create(batch_path.join("old_file.parquet")).unwrap();

        let result = prepare_batch_dir(&batch_path).unwrap();
        assert!(result.exists());
        // Old file should be gone
        assert!(!batch_path.join("old_file.parquet").exists());
    }

    // -- merge_batch_files tests --

    #[test]
    fn test_merge_batch_files_empty() {
        let result = merge_batch_files(&[]);
        assert!(result.is_err());
    }

    #[test]
    fn test_merge_batch_files_single() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("batch_0.parquet");

        let df = DataFrame::new(vec![Column::new("x".into(), &[1i64, 2])]).unwrap();
        write_parquet(&df, &path).unwrap();

        let merged = merge_batch_files(&[path]).unwrap();
        assert_eq!(merged.height(), 2);
    }

    #[test]
    fn test_merge_batch_files_multiple() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("b1.parquet");
        let p2 = dir.path().join("b2.parquet");

        let df1 = DataFrame::new(vec![Column::new("x".into(), &[1i64, 2])]).unwrap();
        let df2 = DataFrame::new(vec![Column::new("x".into(), &[3i64, 4])]).unwrap();
        write_parquet(&df1, &p1).unwrap();
        write_parquet(&df2, &p2).unwrap();

        let merged = merge_batch_files(&[p1, p2]).unwrap();
        assert_eq!(merged.height(), 4);
    }

    // -- BulkCollector construction test --

    #[test]
    fn test_bulk_collector_new() {
        let config = CollectorConfig::default();
        let collector = BulkCollector::new(config).unwrap();
        assert_eq!(collector.config().batch_size, 500);
        assert_eq!(collector.config().max_concurrent, 10);
    }

    #[test]
    fn test_bulk_collector_with_custom_config() {
        let config = CollectorConfig {
            data_dir: PathBuf::from("/custom/path"),
            batch_size: 100,
            max_concurrent: 5,
            retry_max: 5,
            retry_delay: Duration::from_secs(2),
            proxy: None,
            gamma_base_url: "https://custom.gamma.api".to_string(),
            clob_base_url: "https://custom.clob.api".to_string(),
        };
        let collector = BulkCollector::new(config).unwrap();
        assert_eq!(collector.config().batch_size, 100);
        assert_eq!(collector.config().max_concurrent, 5);
        assert_eq!(collector.config().retry_max, 5);
        assert_eq!(
            collector.config().gamma_base_url,
            "https://custom.gamma.api"
        );
    }

    // -- MarketInfo serialization test --

    #[test]
    fn test_market_info_serialization() {
        let m = MarketInfo {
            condition_id: "0x1".to_string(),
            question: "Test?".to_string(),
            category: "crypto".to_string(),
            yes_price: 0.6,
            no_price: 0.4,
            volume: 1000.0,
            liquidity: 500.0,
            yes_token_id: "yes1".to_string(),
            no_token_id: "no1".to_string(),
            active: true,
            closed: false,
            end_date: "2025-01-01".to_string(),
            slug: "test".to_string(),
            fee_rate_bps: 200,
            description: "A test".to_string(),
            tags: vec!["a".to_string()],
            outcome: "".to_string(),
            resolved_price: -1.0,
        };
        let json_str = serde_json::to_string(&m).unwrap();
        let deserialized: MarketInfo = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.condition_id, "0x1");
        assert!(deserialized.active);
    }

    // -- StatsSnapshot serialization test --

    #[test]
    fn test_stats_snapshot_serialization() {
        let snap = StatsSnapshot {
            markets_fetched: 100,
            prices_fetched: 200,
            orderbooks_fetched: 300,
            trades_fetched: 400,
            errors: 5,
            bytes_written: 1024,
            elapsed: Duration::from_secs(60),
        };
        let json_str = serde_json::to_string(&snap).unwrap();
        let deserialized: StatsSnapshot = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.markets_fetched, 100);
        assert_eq!(deserialized.errors, 5);
    }

    // -- Config serialization test --

    #[test]
    fn test_config_serialization() {
        let config = CollectorConfig::default();
        let json_str = serde_json::to_string(&config).unwrap();
        let deserialized: CollectorConfig = serde_json::from_str(&json_str).unwrap();
        assert_eq!(deserialized.batch_size, 500);
        assert_eq!(deserialized.max_concurrent, 10);
    }
}
