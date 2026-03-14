"""Fast Parquet data store for backtesting.

Uses Polars lazy evaluation for memory-efficient processing of large datasets.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import structlog

logger = structlog.get_logger()

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "parquet"


class ParquetStore:
    """Read market data from Parquet files for backtesting."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._dir = data_dir or DATA_DIR

    def load_markets(self, latest: bool = True) -> pl.DataFrame:
        """Load markets DataFrame."""
        return self._load("markets", latest)

    def load_prices(self, latest: bool = True) -> pl.LazyFrame:
        """Load prices as LazyFrame for memory efficiency."""
        return self._load_lazy("prices", latest)

    def load_trades(self, latest: bool = True) -> pl.LazyFrame:
        """Load trades as LazyFrame."""
        return self._load_lazy("trades", latest)

    def load_orderbooks(self, latest: bool = True) -> pl.LazyFrame:
        """Load orderbooks as LazyFrame."""
        return self._load_lazy("orderbooks", latest)

    def get_market_prices(self, token_id: str) -> pl.DataFrame:
        """Get price history for a specific market (fast filtered read)."""
        prices = self.load_prices()
        return prices.filter(pl.col("token_id") == token_id).sort("timestamp").collect()

    def get_resolved_markets(self) -> pl.DataFrame:
        """Get all markets that have resolved (for backtesting)."""
        markets = self.load_markets()
        return markets.filter(
            (pl.col("closed") == True) & (pl.col("resolved_price") >= 0)  # noqa: E712
        )

    def get_active_markets_with_volume(self, min_volume: float = 1000) -> pl.DataFrame:
        """Get active markets above a volume threshold."""
        markets = self.load_markets()
        return markets.filter(
            (pl.col("active") == True) & (pl.col("volume") >= min_volume)  # noqa: E712
        )

    def _load(self, name: str, latest: bool) -> pl.DataFrame:
        path = self._resolve_path(name, latest)
        df = pl.read_parquet(path)
        logger.debug("parquet.loaded", name=name, rows=len(df), path=str(path))
        return df

    def _load_lazy(self, name: str, latest: bool) -> pl.LazyFrame:
        path = self._resolve_path(name, latest)
        lf = pl.scan_parquet(path)
        logger.debug("parquet.scanned", name=name, path=str(path))
        return lf

    def _resolve_path(self, name: str, latest: bool) -> Path:
        if latest:
            path = self._dir / f"{name}_latest.parquet"
            if path.exists():
                return path
        # Fall back to most recent timestamped file
        files = sorted(self._dir.glob(f"{name}_*.parquet"), reverse=True)
        if not files:
            msg = f"No parquet files found for '{name}' in {self._dir}"
            raise FileNotFoundError(msg)
        return files[0]
