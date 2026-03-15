//! Fast Parquet data store for backtesting.
//!
//! Uses Polars lazy evaluation for memory-efficient processing of large
//! Parquet datasets.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use polars::prelude::*;
use tracing::debug;

// ---------------------------------------------------------------------------
// Default data directory
// ---------------------------------------------------------------------------

/// Return the default data directory (`<project_root>/data/parquet`).
///
/// Falls back to `./data/parquet` if the project root cannot be determined.
fn default_data_dir() -> PathBuf {
    // Attempt to locate the project root from the cargo manifest
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    if !manifest.is_empty() {
        let project_root = Path::new(&manifest)
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(Path::new("."));
        return project_root.join("data").join("parquet");
    }
    PathBuf::from("data/parquet")
}

// ---------------------------------------------------------------------------
// ParquetStore
// ---------------------------------------------------------------------------

/// Read market data from Parquet files for backtesting.
pub struct ParquetStore {
    dir: PathBuf,
}

impl ParquetStore {
    /// Create a new store pointing at the given directory.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: data_dir.into(),
        }
    }

    /// Create a store using the default data directory.
    pub fn default_dir() -> Self {
        Self::new(default_data_dir())
    }

    /// Return the data directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    // ------------------------------------------------------------------
    // Eager loading (DataFrames)
    // ------------------------------------------------------------------

    /// Load markets DataFrame.
    pub fn load_markets(&self, latest: bool) -> Result<DataFrame> {
        self.load("markets", latest)
    }

    // ------------------------------------------------------------------
    // Lazy loading (LazyFrames) — memory-efficient for large files
    // ------------------------------------------------------------------

    /// Load prices as LazyFrame for memory efficiency.
    pub fn load_prices(&self, latest: bool) -> Result<LazyFrame> {
        self.load_lazy("prices", latest)
    }

    /// Load trades as LazyFrame.
    pub fn load_trades(&self, latest: bool) -> Result<LazyFrame> {
        self.load_lazy("trades", latest)
    }

    /// Load orderbooks as LazyFrame.
    pub fn load_orderbooks(&self, latest: bool) -> Result<LazyFrame> {
        self.load_lazy("orderbooks", latest)
    }

    // ------------------------------------------------------------------
    // Filtered queries
    // ------------------------------------------------------------------

    /// Get price history for a specific market (fast filtered read).
    pub fn get_market_prices(&self, token_id: &str) -> Result<DataFrame> {
        let prices = self.load_prices(true)?;
        prices
            .filter(col("token_id").eq(lit(token_id)))
            .sort(["timestamp"], Default::default())
            .collect()
            .context("failed to collect market prices")
    }

    /// Get all markets that have resolved (for backtesting).
    pub fn get_resolved_markets(&self) -> Result<DataFrame> {
        let markets = self.load_markets(true)?;
        markets
            .lazy()
            .filter(
                col("closed")
                    .eq(lit(true))
                    .and(col("resolved_price").gt_eq(lit(0))),
            )
            .collect()
            .context("failed to filter resolved markets")
    }

    /// Get active markets above a volume threshold.
    pub fn get_active_markets_with_volume(&self, min_volume: f64) -> Result<DataFrame> {
        let markets = self.load_markets(true)?;
        markets
            .lazy()
            .filter(
                col("active")
                    .eq(lit(true))
                    .and(col("volume").gt_eq(lit(min_volume))),
            )
            .collect()
            .context("failed to filter active markets")
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    /// Eagerly load a Parquet file into a DataFrame.
    fn load(&self, name: &str, latest: bool) -> Result<DataFrame> {
        let path = self.resolve_path(name, latest)?;
        let df = LazyFrame::scan_parquet(&path, Default::default())
            .with_context(|| format!("failed to scan parquet file: {}", path.display()))?
            .collect()
            .with_context(|| format!("failed to collect parquet file: {}", path.display()))?;
        debug!(name, rows = df.height(), path = %path.display(), "parquet.loaded");
        Ok(df)
    }

    /// Lazily scan a Parquet file.
    fn load_lazy(&self, name: &str, latest: bool) -> Result<LazyFrame> {
        let path = self.resolve_path(name, latest)?;
        let lf = LazyFrame::scan_parquet(&path, Default::default())
            .with_context(|| format!("failed to scan parquet file: {}", path.display()))?;
        debug!(name, path = %path.display(), "parquet.scanned");
        Ok(lf)
    }

    /// Resolve the file path for a given dataset name.
    ///
    /// If `latest` is true, looks for `<name>_latest.parquet` first.
    /// Falls back to the most recent timestamped file matching `<name>_*.parquet`.
    fn resolve_path(&self, name: &str, latest: bool) -> Result<PathBuf> {
        if latest {
            let path = self.dir.join(format!("{}_latest.parquet", name));
            if path.exists() {
                return Ok(path);
            }
        }

        // Fall back to most recent timestamped file
        let pattern = format!("{}_*.parquet", name);
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .with_context(|| format!("failed to read directory: {}", self.dir.display()))?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|f| f.to_str())
                    .is_some_and(|f| glob_match::glob_match(&pattern, f))
            })
            .collect();

        files.sort();
        files.reverse();

        files.into_iter().next().with_context(|| {
            format!(
                "no parquet files found for '{}' in {}",
                name,
                self.dir.display()
            )
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Create a temporary directory with a dummy Parquet file.
    fn setup_temp_dir() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_path_buf();
        (dir, path)
    }

    #[test]
    fn test_parquet_store_new() {
        let store = ParquetStore::new("/tmp/test_parquet");
        assert_eq!(store.dir(), Path::new("/tmp/test_parquet"));
    }

    #[test]
    fn test_resolve_path_latest_not_found_falls_back() {
        let (_dir, path) = setup_temp_dir();
        // Create a timestamped file
        let file_path = path.join("markets_20240101.parquet");
        fs::File::create(&file_path).unwrap();

        let store = ParquetStore::new(&path);
        let resolved = store.resolve_path("markets", true).unwrap();
        assert_eq!(resolved, file_path);
    }

    #[test]
    fn test_resolve_path_latest_found() {
        let (_dir, path) = setup_temp_dir();
        let latest = path.join("markets_latest.parquet");
        fs::File::create(&latest).unwrap();
        // Also create a timestamped one
        fs::File::create(path.join("markets_20240101.parquet")).unwrap();

        let store = ParquetStore::new(&path);
        let resolved = store.resolve_path("markets", true).unwrap();
        assert_eq!(resolved, latest);
    }

    #[test]
    fn test_resolve_path_no_files() {
        let (_dir, path) = setup_temp_dir();
        let store = ParquetStore::new(&path);
        let result = store.resolve_path("markets", true);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_path_not_latest() {
        let (_dir, path) = setup_temp_dir();
        let file_path = path.join("prices_20240615.parquet");
        fs::File::create(&file_path).unwrap();

        let store = ParquetStore::new(&path);
        let resolved = store.resolve_path("prices", false).unwrap();
        assert_eq!(resolved, file_path);
    }

    #[test]
    fn test_resolve_path_picks_most_recent() {
        let (_dir, path) = setup_temp_dir();
        fs::File::create(path.join("trades_20240101.parquet")).unwrap();
        fs::File::create(path.join("trades_20240615.parquet")).unwrap();
        fs::File::create(path.join("trades_20240301.parquet")).unwrap();

        let store = ParquetStore::new(&path);
        let resolved = store.resolve_path("trades", false).unwrap();
        assert!(
            resolved
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .contains("20240615"),
            "expected most recent file, got {:?}",
            resolved
        );
    }

    #[test]
    fn test_resolve_path_ignores_different_names() {
        let (_dir, path) = setup_temp_dir();
        // Create files for different datasets
        fs::File::create(path.join("markets_20240101.parquet")).unwrap();
        fs::File::create(path.join("prices_20240101.parquet")).unwrap();

        let store = ParquetStore::new(&path);
        let resolved = store.resolve_path("markets", false).unwrap();
        assert!(
            resolved
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("markets")
        );
    }

    #[test]
    fn test_load_nonexistent_dir() {
        let store = ParquetStore::new("/nonexistent/path/to/parquet");
        let result = store.load_markets(true);
        assert!(result.is_err());
    }

    #[test]
    fn test_dir_accessor() {
        let store = ParquetStore::new("/my/data/path");
        assert_eq!(store.dir(), Path::new("/my/data/path"));
    }
}
