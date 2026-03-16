# Polybot

<!-- CI badge placeholder: [![CI](https://github.com/teren/polybot/actions/workflows/ci.yml/badge.svg)](https://github.com/teren/polybot/actions) -->
![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange)
![License MIT](https://img.shields.io/badge/license-MIT-green)

> Autonomous trading bot for Polymarket prediction markets. Fully written in Rust -- strategies, backtesting, ML pipeline, data collection, execution, and WebSocket clients.

## Features

- **20 signal generators** -- sub-dollar arb, longshot bias, neg-risk arb, correlation, smart money, volatility, VWAP divergence, Kalman edge, Hawkes informed, HMM regime, and more
- **ML-gated execution** -- BayesianStacker combines multi-strategy signals per market, Thompson Sampling MAB learns strategy win rates, Kelly criterion sizes positions dynamically
- **Backtesting** -- streaming tick simulator (handles 410M trades without OOM), walk-forward validation, Monte Carlo, parameter optimization
- **3-tier data pipeline** -- pre-built historical datasets, REST bulk collector, live WebSocket
- **Production infrastructure** -- Docker Compose with Redis, ClickHouse, Prometheus, and Grafana
- **Risk management** -- kill switch, circuit breakers, exposure limits, inventory management, position reconciliation
- **Zero-cost LLM inference** -- Groq (free API), Ollama (local), Cerebras (free API), ONNX Runtime (local)
- **No GPU required** -- CPU-only ONNX and Ollama

## Architecture

```mermaid
graph LR
    subgraph External
        PMW[Polymarket WebSocket]
        BW[Binance WebSocket]
        CLOB[Polymarket CLOB API]
    end

    subgraph Rust Workspace
        WS[polybot-ws]
        EX[polybot-execution]
        DATA[polybot-data]
        STRAT[polybot-strategy]
        BT[polybot-backtest]
        BOT[polybot-bot]
    end

    subgraph Storage & Monitoring
        CH[(ClickHouse)]
        R[(Redis)]
        PROM[Prometheus]
        GF[Grafana]
    end

    PMW -->|live orderbook/trades| WS
    BW -->|spot delta reference| WS
    WS --> DATA --> R
    DATA --> CH
    R --> STRAT --> BOT
    BOT --> EX -->|EIP-712 signed orders| CLOB
    BOT --> PROM --> GF
```

## Quick Start

```bash
git clone https://github.com/teren/polybot.git && cd polybot
cp .env.example .env          # fill in API keys (POLYMARKET_PRIVATE_KEY, GROQ_API_KEY)

# Build
cargo build

# Infrastructure
cd infra && docker compose up -d && cd ..

# Run
make paper                    # start paper trading
make backtest                 # run backtest suite
```

## Strategies

| Strategy | Type | Data Source | Target Markets |
|---|---|---|---|
| Market Maker | Liquidity provision (Avellaneda-Stoikov) | Live orderbook | Crypto epochs |
| Sub-Dollar Arb | YES+NO < $1 | Market prices | All (prefer fee-free) |
| Correlation | Implication graph | Market prices | All categories |
| Late Window | Epoch timing | Binance spot delta | Crypto epochs |
| AI Arb | LLM ensemble | Groq/Ollama/Cerebras | Non-crypto (subjective) |
| Cross-Platform | Polymarket vs Kalshi | Both APIs | Politics, Economics |
| NegRisk Arb | Multi-outcome sum arbitrage | Market prices | NegRisk markets |
| Longshot Bias | Favorite-longshot exploitation | Market prices, category data | Entertainment, World Events |
| Oracle Window | UMA resolution window | Resolution state | Markets with UMA oracle |
| Smart Money | On-chain wallet tracking | Blockchain data | All markets |

**Fee formula:** `fee = quantity * 0.25 * p * (1 - p)^2`

## Configuration

Three-tier TOML configuration:

| File | Purpose |
|---|---|
| `config/base.toml` | Default settings for all modes |
| `config/paper.toml` | Paper trading overrides |
| `config/production.toml` | Live trading overrides |

Per-strategy configuration lives in `config/strategies/`.

See the config files for the full reference of available options.

## Data Pipeline

Three-tier system for comprehensive market data:

**Tier 1 -- HuggingFace datasets** (backtesting, primary source):
- `data/hf_polymarket/markets.parquet` -- 538K markets with real resolution data (85MB)
- `data/hf_polymarket/quant.parquet` -- 418M YES-normalized trades (29GB)
- `data/hf_polymarket/trades.parquet` -- 418M raw trades with YES/NO distinction (29GB)
- `data/hf_polymarket/users.parquet` -- wallet-level data for smart money analysis (29GB)
- Download: `huggingface-cli download SII-WANGZJ/Polymarket_data --local-dir data/hf_polymarket/`

**Tier 2 -- Smart REST collector** (daily refresh, streaming writes):
- `crates/polybot-data/` -- Bulk collector with streaming batch Parquet writes
- Bulk `/prices` endpoint for current prices (~N/100 requests instead of N)
- Collects ALL active tokens with no volume filtering

**Tier 3 -- Real-time WebSocket** (live trading):
- `crates/polybot-ws/` -- Rust WebSocket clients for live Polymarket orderbook/trades and Binance spot data

**Unified data loader** (`crates/polybot-data/`):
- Auto source selection: local Parquet -> poly_data -> pmxt -> kaggle
- Market, trade, orderbook, price, and resolution loading

## Project Structure

```
crates/                  # Rust workspace (all active code)
  polybot-core/          # Shared types, config, errors, fee formula
  polybot-ws/            # WebSocket clients (Polymarket + Binance) with reconnection
  polybot-execution/     # Order engine (paper+live), EIP-712 signing, fees
  polybot-data/          # API clients, feature eng, collectors, loader, storage
  polybot-strategy/      # 12 strategies, ML pipeline (BayesianStacker, MAB, Kalman, HMM, Hawkes), risk, optimization
  polybot-backtest/      # Streaming tick simulator, 20 signal generators, metrics, Monte Carlo, walk-forward
  polybot-bot/           # ML-gated orchestrator, signal adapter, alerting, HTTP server, tournament
  polybot-mcp/           # Custom trading MCP server
infra/                   # Docker Compose + Grafana dashboards + Dockerfiles
config/                  # TOML configuration (base/paper/production)
scripts/                 # Data collection, backtesting, backup utilities
```

## Development

```bash
# Build
cargo build

# Test
cargo test --workspace

# Lint and format
cargo clippy --workspace
cargo fmt --all -- --check

# Infrastructure
cd infra && docker compose up -d

# Full check
cargo test --workspace && cargo clippy --workspace
```

## Safety

- **Kill switch** -- `POST /kill` (requires `POLYBOT_KILL_TOKEN` or localhost) cancels all orders and triggers SHUTDOWN
- **Circuit breaker** -- consecutive losses, daily loss limit, or weekly loss limit triggers HALT with Discord/Telegram alert
- **ML gating** -- conflicting signals dropped, BayesianStacker probability must exceed 0.52 threshold
- **Kelly sizing** -- positions sized dynamically from rolling trade P&L (1-15% of capital)
- **Order validation** -- price must be (0, 1], quantity > 0, market_id non-empty
- **Market quality filter** -- rejects low-volume, extreme-price, and low-liquidity markets
- **Stale position cleanup** -- zero-quantity positions automatically removed each loop iteration

## HTTP API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Uptime, mode, position count |
| `/status` | GET | Daily/weekly P&L, circuit breaker state, trade count |
| `/positions` | GET | Current open positions |
| `/trades` | GET | Last 100 trades |
| `/metrics` | GET | Prometheus metrics |
| `/kill` | POST | Emergency shutdown (requires auth) |

## Backtesting

```bash
# Streaming tick simulator (full 410M dataset, memory-safe)
cargo run --release --bin run-backtest -- --tick-sim-streaming

# In-memory tick simulator (up to 50M ticks)
cargo run --release --bin run-backtest -- --tick-sim --max-ticks 50000000

# Batch backtest with optimization + walk-forward + Monte Carlo
cargo run --release --bin run-backtest -- --strategy all --optimize --walk-forward --monte-carlo 1000
```

## License

[MIT](LICENSE)
