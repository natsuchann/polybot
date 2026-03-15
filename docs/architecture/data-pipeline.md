# Data Pipeline

Polybot uses a three-tier data system to ensure strategies always have access to comprehensive market data, from historical datasets for backtesting to real-time WebSocket streams for live trading.

## Overview

```mermaid
graph TB
    subgraph Tier1["Tier 1: Pre-built Datasets"]
        PD["poly_data<br/>On-chain trade history"]
        PMXT["pmxt.dev<br/>Hourly orderbook snapshots"]
        KG["Kaggle<br/>Community datasets"]
    end

    subgraph Tier2["Tier 2: Smart REST Collector"]
        BC["BulkCollector<br/>Streaming batch writes"]
        PQ["Parquet files<br/>data/parquet/"]
    end

    subgraph Tier3["Tier 3: Real-time WebSocket"]
        WS_PM["Polymarket WS"]
        WS_BN["Binance WS"]
        REDIS["Redis pub/sub"]
    end

    subgraph Consumer["Data Consumers"]
        DL["DataLoader<br/>(unified API)"]
        BT["Backtester"]
        BOT["Bot (live)"]
    end

    PD --> DL
    PMXT --> DL
    KG --> DL
    BC --> PQ --> DL
    DL --> BT
    WS_PM --> REDIS --> BOT
    WS_BN --> REDIS --> BOT
```

## Tier 1: Pre-built datasets

Pre-built datasets provide historical data for backtesting. They require no API access and can be downloaded in minutes.

### poly_data

The `warproxxx/poly_data` dataset contains on-chain Polymarket trades. It is cloned into `data/poly_data/` and provides:

- Historical trade data with price, size, and timestamp
- Market metadata (questions, categories, resolution status)
- Coverage across all market types

### pmxt.dev

The `pmxt.dev` dataset provides hourly orderbook snapshots. Downloaded into `data/pmxt/`, it gives strategies access to historical bid/ask depth.

### Kaggle

Community-contributed datasets from Kaggle are stored in `data/kaggle/`. These vary in coverage and format but provide additional perspectives on market dynamics.

### Download command

```bash
make download-data
```

This populates the data directory without requiring VPN or API access.

## Tier 2: Smart REST collector

The `BulkCollector` in `polybot-data` fetches current market state from Polymarket's REST API. It uses several optimizations:

### Bulk price fetching

Instead of fetching prices for each market individually (N requests), the collector uses the bulk `/prices` endpoint to fetch all current prices in approximately N/100 requests.

### Streaming batch writes

Data is written to Parquet files in streaming batches:

- Orderbooks: batches of 500 tokens
- Trades: batches of 200 tokens
- Prices: batches of 200 tokens

Each batch is immediately flushed to disk, so a partial collection still produces usable data.

### No filtering

The collector fetches ALL active tokens -- no volume or liquidity filtering. This ensures strategies have complete market coverage for arbitrage detection.

!!! important "Collect all data"
    Never subset or filter the data collection. Strategies like sub-dollar arbitrage and correlation arbitrage depend on seeing the full market universe to detect opportunities.

### Running the collector

```bash
# Full collection (VPN required for UK users)
make collect
```

Output is written to `data/parquet/` with timestamped filenames:

```
data/parquet/
  markets_latest.parquet
  trades_latest.parquet
  orderbooks_latest.parquet
  prices_latest.parquet
  prices_current_latest.parquet
```

## Tier 3: Real-time WebSocket

For live trading, the `polybot-ws` crate provides real-time data via WebSocket clients:

### Polymarket WebSocket

`polybot-ws` connects to `wss://ws-subscriptions-clob.polymarket.com/ws/market` and subscribes to orderbook updates and trades for specified token IDs.

Features:

- Automatic reconnection with exponential backoff (max 10 attempts)
- Ping/pong keepalive handling
- Message classification (orderbook update vs trade vs unknown)
- Wire-format parsing into core types (`Orderbook`, `OrderbookLevel`)

### Binance WebSocket

A separate client connects to Binance spot WebSocket for real-time crypto price data. This provides the reference price delta used by the late-window strategy.

### Data flow

```
Polymarket WS --> polybot-ws --> polybot-data --> Redis pub/sub --> polybot-bot
                                     |
                                     v
                                ClickHouse (storage)
```

## DataLoader API

The `DataLoader` in `polybot-data` provides a unified interface that automatically selects the best available data source.

### Priority order

For each data type, DataLoader tries sources in order:

| Data Type | Priority 1 | Priority 2 | Priority 3 |
|-----------|-----------|-----------|-----------|
| Markets | Local Parquet | poly_data | Kaggle |
| Trades | Local Parquet | poly_data | -- |
| Orderbooks | Local Parquet | pmxt | -- |
| Prices | Local Parquet | -- | -- |
| Resolutions | Local Parquet | Extracted from markets | -- |

## Subgraph client

The `SubgraphClient` in `polybot-data` fetches resolution data via The Graph's GraphQL API. This provides ground-truth labels for backtesting -- which markets resolved YES or NO, and when.

Using the subgraph avoids making per-market API calls to determine resolution outcomes, which is essential when backtesting across thousands of markets.

## Storage

### ClickHouse

The `polybot-data` crate writes normalized market data to ClickHouse using streaming inserts. ClickHouse is optimized for:

- High write throughput (millions of rows per second)
- Efficient columnar compression for time-series data
- Fast analytical queries for strategy research

### Parquet

The bulk collector writes data as Parquet files for offline use. The data loader reads Parquet natively, making backtesting fast without requiring a running database.
