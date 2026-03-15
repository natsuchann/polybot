# Polybot

<!-- CI badge placeholder: [![CI](https://github.com/teren/polybot/actions/workflows/ci.yml/badge.svg)](https://github.com/teren/polybot/actions) -->
![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange)
![License MIT](https://img.shields.io/badge/license-MIT-green)

> Autonomous trading bot for Polymarket prediction markets. Fully written in Rust -- strategies, backtesting, ML pipeline, data collection, execution, and WebSocket clients.

## Features

- **10 trading strategies** -- market making, sub-dollar arbitrage, correlation/implication arbitrage, late window, AI arbitrage (LLM ensemble), cross-platform (Kalshi), HMM regime detection, and more
- **ML/RL pipeline** -- half-Kelly allocation (MetaController), reinforcement learning agent, online learning, hyperparameter optimization, walk-forward validation
- **Backtesting** -- vectorized engine with walk-forward validation and Monte Carlo simulation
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

**Tier 1 -- Pre-built datasets** (backtesting, minutes to set up):
- `data/poly_data/` -- warproxxx/poly_data on-chain trades (git clone + snapshot download)
- `data/pmxt/` -- pmxt.dev hourly orderbook snapshots
- `data/kaggle/` -- Kaggle datasets (manual download)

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
  polybot-strategy/      # 10 strategies, ML pipeline, risk, optimization, market selection
  polybot-backtest/      # Vectorized backtesting, metrics, Monte Carlo, walk-forward
  polybot-bot/           # Main orchestrator binary, alerting, HTTP server, tournament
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

- **Kill switch** -- `POST /kill` or Ctrl+C cancels all orders, logs positions, triggers SHUTDOWN
- **Circuit breaker** -- consecutive losses or daily loss limit triggers HALT and auto-cancels all orders
- **Position reconciliation** -- periodic comparison of local state vs API state (live mode)
- **Exposure limits** -- per-strategy and total portfolio caps
- **Inventory management** -- automatic position sizing and rebalancing

## License

[MIT](LICENSE)
