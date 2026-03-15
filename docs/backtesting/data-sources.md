# Data Sources

Backtesting requires historical market data. Polybot supports multiple data sources through the unified `DataLoader` API in the `polybot-data` crate.

## Available sources

### Tier 1: Pre-built datasets

These are downloadable datasets that require no API access:

| Source | Data Type | Format | Coverage |
|--------|-----------|--------|----------|
| `poly_data` | On-chain trades, market metadata | Parquet | Historical (full chain history) |
| `pmxt` | Hourly orderbook snapshots | Parquet | Rolling window |
| `kaggle` | Various (community-contributed) | CSV / Parquet | Varies |

Download all available datasets:

```bash
make download-data
```

### Tier 2: Collector output

The `BulkCollector` in `polybot-data` produces local Parquet files from Polymarket's REST API:

| File | Content |
|------|---------|
| `data/parquet/markets_latest.parquet` | Market catalog (questions, categories, status) |
| `data/parquet/trades_latest.parquet` | Historical trades per token |
| `data/parquet/orderbooks_latest.parquet` | Orderbook snapshots per token |
| `data/parquet/prices_latest.parquet` | Historical price series |
| `data/parquet/prices_current_latest.parquet` | Current prices snapshot |

Run the collector:

```bash
make collect
```

!!! note "VPN required"
    The collector accesses Polymarket APIs directly, which requires a VPN for users in geoblocked regions. See [VPN Setup](../getting-started/vpn-setup.md).

### Tier 3: Resolution data

Resolution data (which markets resolved YES/NO and when) comes from two sources:

1. **Dedicated resolution Parquet files** -- if available from the collector
2. **Extracted from market catalog** -- the `DataLoader` can extract resolution data from the `resolved_price` column of market metadata

The `SubgraphClient` in `polybot-data` can also fetch resolution data from The Graph's GraphQL API for ground-truth labels.

## DataLoader API

The `DataLoader` provides a unified interface that auto-selects the best available source.

### Source priority

| Method | Priority 1 | Priority 2 | Priority 3 |
|--------|-----------|-----------|-----------|
| `load_markets()` | parquet | poly_data | kaggle |
| `load_trades()` | parquet | poly_data | -- |
| `load_orderbooks()` | parquet | pmxt | -- |
| `load_prices()` | parquet | parquet_current | -- |
| `load_resolutions()` | parquet | extracted from markets | -- |

## Data quality

### Coverage

Always collect ALL market data. Strategies like sub-dollar arbitrage and correlation arbitrage depend on seeing the complete market universe. The collector fetches all active tokens without volume filtering.

### Timestamps

All timestamps are in UTC. The `DataLoader` returns data with consistent column naming across sources.

### Missing data

When data is unavailable from any source, `DataLoader` returns an empty result. Backtesting code should handle empty datasets gracefully.

## Recommended workflow

1. Run `make download-data` to get pre-built datasets (fast, no VPN)
2. Run `make collect` to get current market state (VPN required)
3. Use `DataLoader` with auto source selection for backtesting
4. Check available sources to verify data coverage before running backtests
