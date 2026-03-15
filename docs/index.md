# Polybot

Autonomous trading bot for [Polymarket](https://polymarket.com) prediction markets with an ML pipeline, ten trading strategies, backtesting, and production monitoring. Fully written in Rust.

## What Is Polybot?

Polybot is a monorepo that implements ten distinct trading strategies across all Polymarket market types -- crypto epochs, politics, economics, pop culture, and more. The entire system is written in Rust, providing low-latency WebSocket streaming, order execution, ML-based signal generation, backtesting, and reinforcement learning in a single unified codebase.

### Key capabilities

- **10 strategies** covering market making, arbitrage, LLM-based probability estimation, cross-platform divergence, on-chain tracking, and more
- **12 ML modules** implemented in Rust including HMM regime detection, Kalman filtering, Hawkes processes, online learning, Bayesian signal combination, and Thompson Sampling
- **MetaController** that allocates capital across strategies using half-Kelly criterion
- **3-tier data pipeline** from pre-built historical datasets to live WebSocket streaming
- **Production-grade infrastructure** with Docker Compose, Prometheus metrics, Grafana dashboards, circuit breakers, and a kill switch
- **Zero-cost LLM integration** using Groq, Ollama, Cerebras, and FinBERT -- no GPU required

## Quick start

```bash
# Clone and set up
git clone https://github.com/teren/polybot.git
cd polybot

# Build
cargo build

# Start infrastructure
make docker-up

# Download historical data
make download-data

# Run paper trading
make paper

# Run tests
make test
```

## Project structure

```
crates/                  # Rust workspace (8 crates)
  polybot-core/          # Shared types, config, errors, fee formula
  polybot-ws/            # WebSocket clients (Polymarket + Binance)
  polybot-execution/     # Order engine (paper+live), EIP-712 signing
  polybot-data/          # API clients, feature eng, collector, loader, storage
  polybot-strategy/      # 10 strategies, 12 ML modules, risk, optimization, market selection
  polybot-backtest/      # Backtesting engine, metrics, Monte Carlo, walk-forward
  polybot-bot/           # Main orchestrator binary, alerting, HTTP server, tournament
  polybot-mcp/           # Custom MCP server (5 tools)
infra/                   # Docker Compose + monitoring
config/                  # TOML configuration files
tests/                   # Integration tests
scripts/                 # Data collection and utility scripts
```

## Next steps

- [Installation](getting-started/installation.md) -- full prerequisites and setup guide
- [Configuration](getting-started/configuration.md) -- understand the TOML config system
- [Architecture Overview](architecture/overview.md) -- how the components fit together
- [Crate Architecture](architecture/crate-architecture.md) -- the 8 crates and their interactions
- [Strategies Overview](strategies/overview.md) -- all ten strategies compared
