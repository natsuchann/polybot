//! Unified multi-source data loader for backtesting.
//!
//! Reads from any available source in priority order:
//! 1. Local Parquet files (from collector)
//! 2. Pre-downloaded datasets (poly_data, pmxt)
//! 3. Kaggle datasets
//!
//! Returns empty DataFrame if nothing is available.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Data source enum
// ---------------------------------------------------------------------------

/// Available data sources in priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataSource {
    /// Local Parquet files produced by the collector.
    LocalParquet,
    /// warproxxx/poly_data on-chain trades dataset.
    PolyData,
    /// pmxt.dev hourly orderbook snapshots.
    Pmxt,
    /// Kaggle prediction market datasets.
    Kaggle,
}

impl DataSource {
    /// Return all source variants in priority order.
    pub fn all() -> &'static [DataSource] {
        &[
            DataSource::LocalParquet,
            DataSource::PolyData,
            DataSource::Pmxt,
            DataSource::Kaggle,
        ]
    }

    /// Return a human-readable label.
    pub fn label(&self) -> &'static str {
        match self {
            DataSource::LocalParquet => "parquet",
            DataSource::PolyData => "poly_data",
            DataSource::Pmxt => "pmxt",
            DataSource::Kaggle => "kaggle",
        }
    }
}

impl std::fmt::Display for DataSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label())
    }
}

// ---------------------------------------------------------------------------
// Source info
// ---------------------------------------------------------------------------

/// Information about an available data source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInfo {
    /// Whether the source has data available.
    pub available: bool,
    /// Path to the source directory or file.
    pub path: PathBuf,
    /// Number of data files found.
    pub file_count: usize,
    /// Total size in bytes across all files.
    pub total_bytes: u64,
}

impl Default for SourceInfo {
    fn default() -> Self {
        Self {
            available: false,
            path: PathBuf::new(),
            file_count: 0,
            total_bytes: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the data loader.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoaderConfig {
    /// Base data directory.
    pub data_dir: PathBuf,
    /// Directory for local Parquet files (collector output).
    pub parquet_dir: PathBuf,
    /// Directory for poly_data dataset.
    pub poly_data_dir: PathBuf,
    /// Directory for pmxt.dev snapshots.
    pub pmxt_dir: PathBuf,
    /// Directory for Kaggle datasets.
    pub kaggle_dir: PathBuf,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        let data_dir = PathBuf::from("data");
        Self {
            parquet_dir: data_dir.join("parquet"),
            poly_data_dir: data_dir.join("poly_data"),
            pmxt_dir: data_dir.join("pmxt"),
            kaggle_dir: data_dir.join("kaggle"),
            data_dir,
        }
    }
}

impl LoaderConfig {
    /// Create a config from a base data directory.
    pub fn from_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        let data_dir = data_dir.into();
        Self {
            parquet_dir: data_dir.join("parquet"),
            poly_data_dir: data_dir.join("poly_data"),
            pmxt_dir: data_dir.join("pmxt"),
            kaggle_dir: data_dir.join("kaggle"),
            data_dir,
        }
    }
}

// ---------------------------------------------------------------------------
// DataLoader
// ---------------------------------------------------------------------------

/// Unified data loader for backtesting.
///
/// Tries multiple data sources in priority order and returns the first
/// successful result.
pub struct DataLoader {
    config: LoaderConfig,
}

impl DataLoader {
    /// Create a new loader with the given configuration.
    pub fn new(config: LoaderConfig) -> Self {
        Self { config }
    }

    /// Create a loader with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(LoaderConfig::default())
    }

    /// Create a loader from a base data directory.
    pub fn from_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        Self::new(LoaderConfig::from_data_dir(data_dir))
    }

    /// Return a reference to the loader config.
    pub fn config(&self) -> &LoaderConfig {
        &self.config
    }

    // ------------------------------------------------------------------
    // Market data
    // ------------------------------------------------------------------

    /// Load market metadata from the best available source.
    ///
    /// Priority: LocalParquet -> PolyData -> Kaggle
    pub fn load_markets(&self) -> Result<DataFrame> {
        // Try parquet first
        if let Ok(df) = self.load_parquet("markets")
            && df.height() > 0
        {
            info!(source = "parquet", rows = df.height(), "loader.markets");
            return Ok(df);
        }

        // Try poly_data
        if let Ok(df) = self.load_poly_data_markets()
            && df.height() > 0
        {
            info!(source = "poly_data", rows = df.height(), "loader.markets");
            return Ok(df);
        }

        // Try kaggle
        if let Ok(df) = self.load_kaggle_markets()
            && df.height() > 0
        {
            info!(source = "kaggle", rows = df.height(), "loader.markets");
            return Ok(df);
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Trade data
    // ------------------------------------------------------------------

    /// Load trade data, optionally filtered by market/token IDs.
    ///
    /// Priority: LocalParquet -> PolyData
    pub fn load_trades(&self, market_ids: Option<&[String]>) -> Result<DataFrame> {
        // Try parquet first
        if let Ok(df) = self.load_parquet("trades")
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "parquet",
                rows = filtered.height(),
                "loader.trades"
            );
            return Ok(filtered);
        }

        // Try poly_data
        if let Ok(df) = self.load_poly_data_trades()
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "poly_data",
                rows = filtered.height(),
                "loader.trades"
            );
            return Ok(filtered);
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Orderbook data
    // ------------------------------------------------------------------

    /// Load orderbook snapshots, optionally filtered by market/token IDs.
    ///
    /// Priority: LocalParquet -> Pmxt
    pub fn load_orderbooks(&self, market_ids: Option<&[String]>) -> Result<DataFrame> {
        // Try parquet first
        if let Ok(df) = self.load_parquet("orderbooks")
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "parquet",
                rows = filtered.height(),
                "loader.orderbooks"
            );
            return Ok(filtered);
        }

        // Try pmxt
        if let Ok(df) = self.load_pmxt_orderbooks()
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "pmxt",
                rows = filtered.height(),
                "loader.orderbooks"
            );
            return Ok(filtered);
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Price data
    // ------------------------------------------------------------------

    /// Load price history, optionally filtered by market/token IDs.
    ///
    /// Priority: LocalParquet (prices) -> LocalParquet (prices_current)
    pub fn load_prices(&self, market_ids: Option<&[String]>) -> Result<DataFrame> {
        // Try full price history
        if let Ok(df) = self.load_parquet("prices")
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "parquet",
                rows = filtered.height(),
                "loader.prices"
            );
            return Ok(filtered);
        }

        // Try current prices
        if let Ok(df) = self.load_parquet("prices_current")
            && df.height() > 0
        {
            let filtered = filter_by_token_id(df, market_ids);
            info!(
                source = "parquet_current",
                rows = filtered.height(),
                "loader.prices"
            );
            return Ok(filtered);
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Resolution data
    // ------------------------------------------------------------------

    /// Load resolution/settlement data.
    ///
    /// Tries dedicated resolutions file first, then falls back to extracting
    /// from the markets catalog.
    pub fn load_resolutions(&self) -> Result<DataFrame> {
        // Try dedicated resolutions file
        if let Ok(df) = self.load_parquet("resolutions")
            && df.height() > 0
        {
            return Ok(df);
        }

        // Fall back to extracting from markets
        let markets = self.load_markets()?;
        if markets.height() > 0 {
            let col_names: Vec<String> = markets
                .get_column_names()
                .into_iter()
                .map(|c| c.to_string())
                .collect();
            let has_resolved = col_names.iter().any(|c| c.as_str() == "resolved_price");
            let has_closed = col_names.iter().any(|c| c.as_str() == "closed");

            if has_resolved && has_closed {
                let resolved = markets
                    .lazy()
                    .filter(
                        col("closed")
                            .eq(lit(true))
                            .and(col("resolved_price").gt_eq(lit(0.0))),
                    )
                    .collect()
                    .context("failed to filter resolved markets")?;

                // Select only the columns that exist
                let mut select_cols = vec!["condition_id"];
                for desired in &[
                    "question",
                    "resolved_price",
                    "category",
                    "volume",
                    "yes_price",
                    "no_price",
                ] {
                    if col_names.iter().any(|c| c.as_str() == *desired) {
                        select_cols.push(desired);
                    }
                }

                let select_exprs: Vec<Expr> = select_cols.iter().map(|&c| col(c)).collect();
                let selected = resolved
                    .lazy()
                    .select(select_exprs)
                    .collect()
                    .context("failed to select resolution columns")?;

                if selected.height() > 0 {
                    info!(rows = selected.height(), "loader.resolutions.from_markets");
                    return Ok(selected);
                }
            }
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Source availability
    // ------------------------------------------------------------------

    /// Check what data sources are available and their sizes.
    pub fn available_sources(&self) -> HashMap<DataSource, SourceInfo> {
        let mut sources = HashMap::new();

        // Local Parquet
        sources.insert(
            DataSource::LocalParquet,
            scan_directory(&self.config.parquet_dir, "*.parquet"),
        );

        // PolyData
        sources.insert(
            DataSource::PolyData,
            scan_directory_recursive(&self.config.poly_data_dir, "*.parquet"),
        );

        // Pmxt
        sources.insert(
            DataSource::Pmxt,
            scan_directory(&self.config.pmxt_dir, "*.parquet"),
        );

        // Kaggle
        let mut kaggle_info = scan_directory_recursive(&self.config.kaggle_dir, "*.parquet");
        if !kaggle_info.available {
            // Also check for CSV files
            kaggle_info = scan_directory_recursive(&self.config.kaggle_dir, "*.csv");
        }
        sources.insert(DataSource::Kaggle, kaggle_info);

        sources
    }

    // ------------------------------------------------------------------
    // Private loaders
    // ------------------------------------------------------------------

    /// Load from local Parquet files (collector output).
    fn load_parquet(&self, name: &str) -> Result<DataFrame> {
        // Try "latest" file first
        let latest = self
            .config
            .parquet_dir
            .join(format!("{name}_latest.parquet"));
        if latest.exists() {
            match LazyFrame::scan_parquet(&latest, Default::default()) {
                Ok(lf) => match lf.collect() {
                    Ok(df) => return Ok(df),
                    Err(e) => {
                        warn!(
                            name,
                            error = %e,
                            path = %latest.display(),
                            "loader.parquet_collect_error"
                        );
                    }
                },
                Err(e) => {
                    warn!(
                        name,
                        error = %e,
                        path = %latest.display(),
                        "loader.parquet_scan_error"
                    );
                }
            }
        }

        // Fall back to most recent timestamped file
        if self.config.parquet_dir.exists() {
            let pattern = format!("{name}_");
            let mut files: Vec<PathBuf> = std::fs::read_dir(&self.config.parquet_dir)
                .ok()
                .into_iter()
                .flat_map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()))
                .filter(|p| {
                    let fname = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
                    fname.starts_with(&pattern)
                        && fname.ends_with(".parquet")
                        && !fname.ends_with("_latest.parquet")
                })
                .collect();

            files.sort();
            files.reverse();

            for f in files {
                match LazyFrame::scan_parquet(&f, Default::default()) {
                    Ok(lf) => match lf.collect() {
                        Ok(df) => return Ok(df),
                        Err(_) => continue,
                    },
                    Err(_) => continue,
                }
            }
        }

        Ok(DataFrame::default())
    }

    /// Load market data from poly_data dataset.
    fn load_poly_data_markets(&self) -> Result<DataFrame> {
        if !self.config.poly_data_dir.exists() {
            return Ok(DataFrame::default());
        }

        // Try known market file patterns
        for pattern in &["markets", "market_data"] {
            if let Some(df) = self.try_load_parquet_with_columns(
                &self.config.poly_data_dir,
                pattern,
                &["question", "conditionId"],
            ) {
                info!(
                    path = %self.config.poly_data_dir.display(),
                    rows = df.height(),
                    "loader.poly_data.markets"
                );
                return Ok(df);
            }
        }

        // Try any Parquet file that looks like market data
        if let Some(df) = self.try_load_any_parquet_with_columns(
            &self.config.poly_data_dir,
            &["question", "conditionId"],
        ) {
            return Ok(df);
        }

        Ok(DataFrame::default())
    }

    /// Load trade data from poly_data dataset.
    fn load_poly_data_trades(&self) -> Result<DataFrame> {
        if !self.config.poly_data_dir.exists() {
            return Ok(DataFrame::default());
        }

        for pattern in &["trades", "fills"] {
            if let Some(df) = self.try_load_parquet_with_columns(
                &self.config.poly_data_dir,
                pattern,
                &["price", "size", "amount"],
            ) {
                info!(
                    path = %self.config.poly_data_dir.display(),
                    rows = df.height(),
                    "loader.poly_data.trades"
                );
                return Ok(df);
            }
        }

        if let Some(df) = self.try_load_any_parquet_with_columns(
            &self.config.poly_data_dir,
            &["price", "size", "amount"],
        ) {
            return Ok(df);
        }

        Ok(DataFrame::default())
    }

    /// Load orderbook snapshots from pmxt.dev.
    fn load_pmxt_orderbooks(&self) -> Result<DataFrame> {
        if !self.config.pmxt_dir.exists() {
            return Ok(DataFrame::default());
        }

        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.config.pmxt_dir)
            .ok()
            .into_iter()
            .flat_map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e == "parquet")
            })
            .collect();

        files.sort();
        files.reverse();

        for f in files {
            match LazyFrame::scan_parquet(&f, Default::default()) {
                Ok(lf) => match lf.collect() {
                    Ok(df) => {
                        info!(
                            path = %f.display(),
                            rows = df.height(),
                            "loader.pmxt.orderbooks"
                        );
                        return Ok(df);
                    }
                    Err(e) => {
                        warn!(error = %e, "loader.pmxt_error");
                    }
                },
                Err(e) => {
                    warn!(error = %e, "loader.pmxt_scan_error");
                }
            }
        }

        Ok(DataFrame::default())
    }

    /// Load market data from Kaggle datasets.
    fn load_kaggle_markets(&self) -> Result<DataFrame> {
        if !self.config.kaggle_dir.exists() {
            return Ok(DataFrame::default());
        }

        // Try CSV files
        if let Some(df) =
            self.try_load_csv_with_columns(&self.config.kaggle_dir, &["question", "market"])
        {
            info!(
                path = %self.config.kaggle_dir.display(),
                rows = df.height(),
                "loader.kaggle.markets"
            );
            return Ok(df);
        }

        // Try Parquet files
        if let Some(df) =
            self.try_load_any_parquet_with_columns(&self.config.kaggle_dir, &["question", "market"])
        {
            info!(
                path = %self.config.kaggle_dir.display(),
                rows = df.height(),
                "loader.kaggle.markets"
            );
            return Ok(df);
        }

        Ok(DataFrame::default())
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    /// Try to load a Parquet file matching a name pattern that contains
    /// at least one of the expected columns.
    fn try_load_parquet_with_columns(
        &self,
        dir: &Path,
        name_pattern: &str,
        expected_columns: &[&str],
    ) -> Option<DataFrame> {
        if !dir.exists() {
            return None;
        }

        let mut files: Vec<PathBuf> = collect_parquet_files_recursive(dir);
        files.sort();
        files.reverse();

        for f in files {
            let fname = f.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.contains(name_pattern) {
                continue;
            }

            if let Ok(lf) = LazyFrame::scan_parquet(&f, Default::default())
                && let Ok(df) = lf.collect()
            {
                let col_names: Vec<String> = df
                    .get_column_names()
                    .iter()
                    .map(|c| c.to_string())
                    .collect();
                let has_expected = expected_columns
                    .iter()
                    .any(|ec| col_names.iter().any(|cn| cn == ec));
                if has_expected {
                    return Some(df);
                }
            }
        }

        None
    }

    /// Try to load any Parquet file in the directory that contains at least
    /// one of the expected columns.
    fn try_load_any_parquet_with_columns(
        &self,
        dir: &Path,
        expected_columns: &[&str],
    ) -> Option<DataFrame> {
        if !dir.exists() {
            return None;
        }

        let mut files = collect_parquet_files_recursive(dir);
        files.sort();
        files.reverse();

        for f in files {
            if let Ok(lf) = LazyFrame::scan_parquet(&f, Default::default())
                && let Ok(df) = lf.collect()
            {
                let col_names: Vec<String> = df
                    .get_column_names()
                    .iter()
                    .map(|c| c.to_string())
                    .collect();
                let has_expected = expected_columns
                    .iter()
                    .any(|ec| col_names.iter().any(|cn| cn == ec));
                if has_expected {
                    return Some(df);
                }
            }
        }

        None
    }

    /// Try to load CSV files in a directory that contain at least one
    /// expected column.
    fn try_load_csv_with_columns(
        &self,
        dir: &Path,
        expected_columns: &[&str],
    ) -> Option<DataFrame> {
        if !dir.exists() {
            return None;
        }

        let mut files: Vec<PathBuf> = collect_files_recursive(dir, "csv");
        files.sort();
        files.reverse();

        for f in files {
            if let Ok(df) = CsvReadOptions::default()
                .try_into_reader_with_file_path(Some(f.clone()))
                .and_then(|r| r.finish())
            {
                let col_names: Vec<String> = df
                    .get_column_names()
                    .iter()
                    .map(|c| c.to_string())
                    .collect();
                let has_expected = expected_columns
                    .iter()
                    .any(|ec| col_names.iter().any(|cn| cn == ec));
                if has_expected {
                    return Some(df);
                }
            }
        }

        None
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Filter a DataFrame by token_id column if market_ids is Some.
fn filter_by_token_id(df: DataFrame, market_ids: Option<&[String]>) -> DataFrame {
    if df.height() == 0 {
        return df;
    }
    let col_names: Vec<String> = df
        .get_column_names()
        .iter()
        .map(|c| c.to_string())
        .collect();
    let has_token_id = col_names.iter().any(|c| c == "token_id");

    if let Some(ids) = market_ids
        && has_token_id
        && !ids.is_empty()
    {
        use std::collections::HashSet;
        let id_set: HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();
        if let Ok(col) = df.column("token_id") {
            let mask = col.str().map(|ca| {
                ca.into_iter()
                    .map(|opt| opt.is_some_and(|v| id_set.contains(v)))
                    .collect::<BooleanChunked>()
            });
            if let Ok(mask) = mask {
                match df.filter(&mask) {
                    Ok(filtered) => return filtered,
                    Err(e) => {
                        warn!(error = %e, "loader.filter_error");
                        return df;
                    }
                }
            }
        }
    }

    df
}

/// Scan a directory for files matching a pattern and return source info.
fn scan_directory(dir: &Path, extension_pattern: &str) -> SourceInfo {
    if !dir.exists() {
        return SourceInfo {
            path: dir.to_path_buf(),
            ..Default::default()
        };
    }

    let ext = extension_pattern.trim_start_matches("*.");
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flat_map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == ext)
        })
        .collect();

    let total_bytes: u64 = files
        .iter()
        .filter_map(|f| std::fs::metadata(f).ok())
        .map(|m| m.len())
        .sum();

    SourceInfo {
        available: !files.is_empty(),
        path: dir.to_path_buf(),
        file_count: files.len(),
        total_bytes,
    }
}

/// Recursively scan a directory for files matching a pattern.
fn scan_directory_recursive(dir: &Path, extension_pattern: &str) -> SourceInfo {
    if !dir.exists() {
        return SourceInfo {
            path: dir.to_path_buf(),
            ..Default::default()
        };
    }

    let ext = extension_pattern.trim_start_matches("*.");
    let files = collect_files_recursive(dir, ext);

    let total_bytes: u64 = files
        .iter()
        .filter_map(|f| std::fs::metadata(f).ok())
        .map(|m| m.len())
        .sum();

    SourceInfo {
        available: !files.is_empty(),
        path: dir.to_path_buf(),
        file_count: files.len(),
        total_bytes,
    }
}

/// Collect all files with a given extension recursively.
fn collect_files_recursive(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let mut results = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                results.extend(collect_files_recursive(&path, extension));
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == extension)
            {
                results.push(path);
            }
        }
    }
    results
}

/// Collect all Parquet files recursively.
fn collect_parquet_files_recursive(dir: &Path) -> Vec<PathBuf> {
    collect_files_recursive(dir, "parquet")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use polars::io::parquet::write::ParquetWriter;
    use std::fs;

    /// Create a temporary directory for tests.
    fn setup_temp_dir() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_path_buf();
        (dir, path)
    }

    /// Create a standard data directory structure for testing.
    fn setup_data_dir() -> (tempfile::TempDir, LoaderConfig) {
        let (dir, root) = setup_temp_dir();
        let config = LoaderConfig::from_data_dir(&root);
        fs::create_dir_all(&config.parquet_dir).unwrap();
        fs::create_dir_all(&config.poly_data_dir).unwrap();
        fs::create_dir_all(&config.pmxt_dir).unwrap();
        fs::create_dir_all(&config.kaggle_dir).unwrap();
        (dir, config)
    }

    /// Write a dummy Parquet file with the given columns.
    fn write_test_parquet(path: &Path, columns: Vec<Column>) {
        let mut df = DataFrame::new(columns).unwrap();
        let file = fs::File::create(path).unwrap();
        ParquetWriter::new(file).finish(&mut df).unwrap();
    }

    // -- DataSource tests --

    #[test]
    fn test_data_source_all() {
        let sources = DataSource::all();
        assert_eq!(sources.len(), 4);
        assert_eq!(sources[0], DataSource::LocalParquet);
        assert_eq!(sources[3], DataSource::Kaggle);
    }

    #[test]
    fn test_data_source_label() {
        assert_eq!(DataSource::LocalParquet.label(), "parquet");
        assert_eq!(DataSource::PolyData.label(), "poly_data");
        assert_eq!(DataSource::Pmxt.label(), "pmxt");
        assert_eq!(DataSource::Kaggle.label(), "kaggle");
    }

    #[test]
    fn test_data_source_display() {
        assert_eq!(format!("{}", DataSource::LocalParquet), "parquet");
        assert_eq!(format!("{}", DataSource::Pmxt), "pmxt");
    }

    #[test]
    fn test_data_source_serialization() {
        let source = DataSource::PolyData;
        let json = serde_json::to_string(&source).unwrap();
        let deserialized: DataSource = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, DataSource::PolyData);
    }

    #[test]
    fn test_data_source_hash() {
        let mut map = HashMap::new();
        map.insert(DataSource::LocalParquet, "test");
        assert_eq!(map.get(&DataSource::LocalParquet), Some(&"test"));
        assert_eq!(map.get(&DataSource::Kaggle), None);
    }

    // -- SourceInfo tests --

    #[test]
    fn test_source_info_default() {
        let info = SourceInfo::default();
        assert!(!info.available);
        assert_eq!(info.file_count, 0);
        assert_eq!(info.total_bytes, 0);
    }

    #[test]
    fn test_source_info_serialization() {
        let info = SourceInfo {
            available: true,
            path: PathBuf::from("/data/parquet"),
            file_count: 5,
            total_bytes: 1024,
        };
        let json = serde_json::to_string(&info).unwrap();
        let deserialized: SourceInfo = serde_json::from_str(&json).unwrap();
        assert!(deserialized.available);
        assert_eq!(deserialized.file_count, 5);
        assert_eq!(deserialized.total_bytes, 1024);
    }

    // -- LoaderConfig tests --

    #[test]
    fn test_config_default() {
        let config = LoaderConfig::default();
        assert_eq!(config.data_dir, PathBuf::from("data"));
        assert_eq!(config.parquet_dir, PathBuf::from("data/parquet"));
        assert_eq!(config.poly_data_dir, PathBuf::from("data/poly_data"));
        assert_eq!(config.pmxt_dir, PathBuf::from("data/pmxt"));
        assert_eq!(config.kaggle_dir, PathBuf::from("data/kaggle"));
    }

    #[test]
    fn test_config_from_data_dir() {
        let config = LoaderConfig::from_data_dir("/my/data");
        assert_eq!(config.data_dir, PathBuf::from("/my/data"));
        assert_eq!(config.parquet_dir, PathBuf::from("/my/data/parquet"));
        assert_eq!(config.poly_data_dir, PathBuf::from("/my/data/poly_data"));
    }

    #[test]
    fn test_config_serialization() {
        let config = LoaderConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: LoaderConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.data_dir, config.data_dir);
    }

    // -- DataLoader construction tests --

    #[test]
    fn test_loader_new() {
        let config = LoaderConfig::default();
        let loader = DataLoader::new(config.clone());
        assert_eq!(loader.config().data_dir, config.data_dir);
    }

    #[test]
    fn test_loader_with_defaults() {
        let loader = DataLoader::with_defaults();
        assert_eq!(loader.config().data_dir, PathBuf::from("data"));
    }

    #[test]
    fn test_loader_from_data_dir() {
        let loader = DataLoader::from_data_dir("/custom/data");
        assert_eq!(loader.config().data_dir, PathBuf::from("/custom/data"));
        assert_eq!(
            loader.config().parquet_dir,
            PathBuf::from("/custom/data/parquet")
        );
    }

    // -- load_markets tests --

    #[test]
    fn test_load_markets_empty_dirs() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let df = loader.load_markets().unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_load_markets_from_parquet() {
        let (_dir, config) = setup_data_dir();

        // Write a markets parquet file
        let path = config.parquet_dir.join("markets_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("condition_id".into(), &["c1", "c2"]),
                Column::new("question".into(), &["Q1?", "Q2?"]),
                Column::new("volume".into(), &[1000.0f64, 2000.0]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_markets().unwrap();
        assert_eq!(df.height(), 2);
    }

    // -- load_trades tests --

    #[test]
    fn test_load_trades_empty() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let df = loader.load_trades(None).unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_load_trades_from_parquet() {
        let (_dir, config) = setup_data_dir();

        let path = config.parquet_dir.join("trades_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("token_id".into(), &["t1", "t1", "t2"]),
                Column::new("price".into(), &[0.5f64, 0.6, 0.7]),
                Column::new("size".into(), &[100.0f64, 200.0, 300.0]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_trades(None).unwrap();
        assert_eq!(df.height(), 3);
    }

    #[test]
    fn test_load_trades_filtered() {
        let (_dir, config) = setup_data_dir();

        let path = config.parquet_dir.join("trades_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("token_id".into(), &["t1", "t1", "t2", "t3"]),
                Column::new("price".into(), &[0.5f64, 0.6, 0.7, 0.8]),
                Column::new("size".into(), &[100.0f64, 200.0, 300.0, 400.0]),
            ],
        );

        let loader = DataLoader::new(config);
        let filter_ids = vec!["t1".to_string()];
        let df = loader.load_trades(Some(&filter_ids)).unwrap();
        assert_eq!(df.height(), 2);
    }

    // -- load_orderbooks tests --

    #[test]
    fn test_load_orderbooks_empty() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let df = loader.load_orderbooks(None).unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_load_orderbooks_from_parquet() {
        let (_dir, config) = setup_data_dir();

        let path = config.parquet_dir.join("orderbooks_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("token_id".into(), &["t1", "t1"]),
                Column::new("side".into(), &["bid", "ask"]),
                Column::new("price".into(), &[0.5f64, 0.55]),
                Column::new("size".into(), &[100.0f64, 200.0]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_orderbooks(None).unwrap();
        assert_eq!(df.height(), 2);
    }

    // -- load_prices tests --

    #[test]
    fn test_load_prices_empty() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let df = loader.load_prices(None).unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_load_prices_from_parquet() {
        let (_dir, config) = setup_data_dir();

        let path = config.parquet_dir.join("prices_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("token_id".into(), &["t1", "t2"]),
                Column::new("price".into(), &[0.65f64, 0.35]),
                Column::new("timestamp".into(), &["2025-01-01", "2025-01-01"]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_prices(None).unwrap();
        assert_eq!(df.height(), 2);
    }

    // -- load_resolutions tests --

    #[test]
    fn test_load_resolutions_empty() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let df = loader.load_resolutions().unwrap();
        assert_eq!(df.height(), 0);
    }

    #[test]
    fn test_load_resolutions_from_markets() {
        let (_dir, config) = setup_data_dir();

        let path = config.parquet_dir.join("markets_latest.parquet");
        write_test_parquet(
            &path,
            vec![
                Column::new("condition_id".into(), &["c1", "c2", "c3"]),
                Column::new("question".into(), &["Q1?", "Q2?", "Q3?"]),
                Column::new("closed".into(), &[true, true, false]),
                Column::new("resolved_price".into(), &[1.0f64, -1.0, 0.5]),
                Column::new("category".into(), &["a", "b", "c"]),
                Column::new("volume".into(), &[100.0f64, 200.0, 300.0]),
                Column::new("yes_price".into(), &[0.9f64, 0.5, 0.5]),
                Column::new("no_price".into(), &[0.1f64, 0.5, 0.5]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_resolutions().unwrap();
        // Only c1 is closed with resolved_price >= 0
        assert_eq!(df.height(), 1);
    }

    // -- available_sources tests --

    #[test]
    fn test_available_sources_empty() {
        let (_dir, config) = setup_data_dir();
        let loader = DataLoader::new(config);
        let sources = loader.available_sources();
        assert_eq!(sources.len(), 4);
        for (_, info) in &sources {
            assert!(!info.available);
            assert_eq!(info.file_count, 0);
        }
    }

    #[test]
    fn test_available_sources_with_parquet() {
        let (_dir, config) = setup_data_dir();

        // Write a parquet file
        let path = config.parquet_dir.join("markets_latest.parquet");
        write_test_parquet(&path, vec![Column::new("x".into(), &[1i64])]);

        let loader = DataLoader::new(config);
        let sources = loader.available_sources();
        let parquet_info = &sources[&DataSource::LocalParquet];
        assert!(parquet_info.available);
        assert_eq!(parquet_info.file_count, 1);
        assert!(parquet_info.total_bytes > 0);
    }

    // -- scan_directory tests --

    #[test]
    fn test_scan_directory_nonexistent() {
        let info = scan_directory(Path::new("/nonexistent/path"), "*.parquet");
        assert!(!info.available);
        assert_eq!(info.file_count, 0);
    }

    #[test]
    fn test_scan_directory_empty() {
        let (dir, path) = setup_temp_dir();
        let info = scan_directory(&path, "*.parquet");
        assert!(!info.available);
        assert_eq!(info.file_count, 0);
        drop(dir);
    }

    #[test]
    fn test_scan_directory_with_files() {
        let (_dir, path) = setup_temp_dir();
        fs::File::create(path.join("test.parquet")).unwrap();
        fs::File::create(path.join("test2.parquet")).unwrap();
        fs::File::create(path.join("test.csv")).unwrap();

        let info = scan_directory(&path, "*.parquet");
        assert!(info.available);
        assert_eq!(info.file_count, 2);
    }

    // -- collect_files_recursive tests --

    #[test]
    fn test_collect_files_recursive_empty() {
        let (_dir, path) = setup_temp_dir();
        let files = collect_files_recursive(&path, "parquet");
        assert!(files.is_empty());
    }

    #[test]
    fn test_collect_files_recursive_nested() {
        let (_dir, path) = setup_temp_dir();
        let subdir = path.join("subdir");
        fs::create_dir_all(&subdir).unwrap();
        fs::File::create(path.join("a.parquet")).unwrap();
        fs::File::create(subdir.join("b.parquet")).unwrap();

        let files = collect_files_recursive(&path, "parquet");
        assert_eq!(files.len(), 2);
    }

    // -- filter_by_token_id tests --

    #[test]
    fn test_filter_by_token_id_none() {
        let df = DataFrame::new(vec![
            Column::new("token_id".into(), &["t1", "t2"]),
            Column::new("price".into(), &[0.5f64, 0.6]),
        ])
        .unwrap();
        let result = filter_by_token_id(df.clone(), None);
        assert_eq!(result.height(), 2);
    }

    #[test]
    fn test_filter_by_token_id_empty_filter() {
        let df = DataFrame::new(vec![
            Column::new("token_id".into(), &["t1", "t2"]),
            Column::new("price".into(), &[0.5f64, 0.6]),
        ])
        .unwrap();
        let empty: Vec<String> = vec![];
        let result = filter_by_token_id(df.clone(), Some(&empty));
        assert_eq!(result.height(), 2);
    }

    #[test]
    fn test_filter_by_token_id_no_column() {
        let df = DataFrame::new(vec![
            Column::new("other_col".into(), &["a", "b"]),
            Column::new("price".into(), &[0.5f64, 0.6]),
        ])
        .unwrap();
        let ids = vec!["t1".to_string()];
        let result = filter_by_token_id(df.clone(), Some(&ids));
        assert_eq!(result.height(), 2);
    }

    #[test]
    fn test_filter_by_token_id_empty_df() {
        let df = DataFrame::default();
        let ids = vec!["t1".to_string()];
        let result = filter_by_token_id(df, Some(&ids));
        assert_eq!(result.height(), 0);
    }

    // -- Parquet loading with fallback tests --

    #[test]
    fn test_load_parquet_latest_priority() {
        let (_dir, config) = setup_data_dir();

        // Write both latest and timestamped
        write_test_parquet(
            &config.parquet_dir.join("markets_latest.parquet"),
            vec![
                Column::new("condition_id".into(), &["latest_c1"]),
                Column::new("question".into(), &["Latest?"]),
            ],
        );
        write_test_parquet(
            &config.parquet_dir.join("markets_20240101.parquet"),
            vec![
                Column::new("condition_id".into(), &["old_c1", "old_c2"]),
                Column::new("question".into(), &["Old1?", "Old2?"]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_markets().unwrap();
        // Should load latest (1 row) not the timestamped (2 rows)
        assert_eq!(df.height(), 1);
    }

    #[test]
    fn test_load_parquet_fallback_to_timestamped() {
        let (_dir, config) = setup_data_dir();

        // Only write timestamped file (no latest)
        write_test_parquet(
            &config.parquet_dir.join("markets_20240615.parquet"),
            vec![
                Column::new("condition_id".into(), &["c1", "c2"]),
                Column::new("question".into(), &["Q1?", "Q2?"]),
            ],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_parquet("markets").unwrap();
        assert_eq!(df.height(), 2);
    }

    #[test]
    fn test_load_parquet_picks_most_recent_timestamped() {
        let (_dir, config) = setup_data_dir();

        write_test_parquet(
            &config.parquet_dir.join("trades_20240101.parquet"),
            vec![Column::new("token_id".into(), &["t1"])],
        );
        write_test_parquet(
            &config.parquet_dir.join("trades_20240615.parquet"),
            vec![Column::new("token_id".into(), &["t1", "t2", "t3"])],
        );

        let loader = DataLoader::new(config);
        let df = loader.load_parquet("trades").unwrap();
        // Should pick the most recent (3 rows)
        assert_eq!(df.height(), 3);
    }
}
