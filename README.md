# Polybot

[![CI](https://github.com/teren/polybot/actions/workflows/ci.yml/badge.svg)](https://github.com/teren/polybot/actions/workflows/ci.yml)
![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange)
![Tests](https://img.shields.io/badge/tests-1435%20passing-brightgreen)
![License MIT](https://img.shields.io/badge/license-MIT-blue)

Autonomous prediction market trading bot for [Polymarket](https://polymarket.com). Written entirely in Rust — strategies, backtesting, ML pipeline, data ingestion, order execution, and real-time WebSocket clients.

<br>

## Strategies

Four validated, production-ready strategies with ML-gated signal execution:

| Strategy | Mechanism | Sharpe | Edge Source |
|---|---|---|---|
| **Longshot Bias** | Sells NO on overpriced longshot outcomes | 12.14 | Behavioral mispricing in low-probability events |
| **Correlation Arb** | Exploits implication violations across related markets | 17.25 | Logical pricing inconsistencies between correlated outcomes |
| **NegRisk Arb** | Multi-outcome sum arbitrage (Σ outcomes ≠ $1.00) | 9.34 | Structural mispricing in NegRisk adapter markets |
| **Sub-Dollar Arb** | YES + NO < $1.00 after fees | 6.51 | Pure mathematical arbitrage |

<br>

## Architecture

```mermaid
graph LR
    subgraph Data Sources
        PM[Polymarket API]
        WS[Polymarket WebSocket]
        BN[Binance WebSocket]
    end

    subgraph polybot &ensp;·&ensp; Rust Workspace
        DATA[polybot-data]
        STRAT[polybot-strategy]
        ML[ML Pipeline]
        BOT[polybot-bot]
        EX[polybot-execution]
        BT[polybot-backtest]
    end

    subgraph Infrastructure
        R[(Redis)]
        CH[(ClickHouse)]
        PR[Prometheus]
        GF[Grafana]
    end

    PM --> DATA
    WS --> DATA
    BN --> DATA
    DATA --> R
    DATA --> CH
    R --> STRAT
    STRAT --> ML
    ML --> BOT
    BOT --> EX
    EX -->|EIP-712 signed| PM
    BOT --> PR --> GF
```

<br>

## Signal Pipeline

Every loop iteration (1–2 seconds):

```
Market Data → 4 Signal Generators → Conflict Resolution → BayesianStacker
→ ML Gate (threshold 0.50) → Thompson Sampling MAB → Kelly Sizing
→ Risk Checks → Order Execution → P&L → Circuit Breaker / ADWIN Drift
```

- **BayesianStacker** — combines multi-strategy signals with online Bayesian weight updates
- **Thompson Sampling MAB** — learns per-strategy win rates, boosts best-performing arm 1.3×
- **ADWIN drift detection** — monitors P&L distribution, tightens ML gate +0.05 during regime shifts
- **Kelly criterion** — regime-aware position sizing (5–15% of capital based on win rate)

<br>

## Quick Start

```bash
git clone https://github.com/teren/polybot.git && cd polybot
cp .env.example .env                    # configure API keys

cargo build --release                   # build workspace
cd infra && docker compose up -d        # start Redis, ClickHouse, Prometheus, Grafana

cargo run --release --bin polybot \
  -- -c config/flb.toml                 # start paper trading
```

Dashboard available at `http://localhost:8080`.

<br>

## Backtesting

Tick-level simulator processes 410M+ trades from [HuggingFace datasets](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data):

```bash
# Streaming tick simulator (full dataset, constant memory)
cargo run --release --bin run-backtest -- --tick-sim-streaming

# Batch optimization + walk-forward + Monte Carlo
cargo run --release --bin run-backtest -- --strategy all --optimize --walk-forward --monte-carlo 1000
```

Download historical data:
```bash
huggingface-cli download SII-WANGZJ/Polymarket_data --local-dir data/hf_polymarket/
```

<br>

## Project Structure

```
crates/
  polybot-core/          Shared types, config, errors, fee formula
  polybot-ws/            WebSocket clients (Polymarket + Binance) with reconnection
  polybot-execution/     Order engine (paper + live), EIP-712 signing
  polybot-data/          API clients, data pipeline, collectors, loaders
  polybot-strategy/      4 strategies, ML pipeline, market selection, optimization
  polybot-backtest/      Tick simulator, signal generators, metrics, Monte Carlo
  polybot-bot/           Orchestrator, signal adapter, alerting, HTTP server, tournament
  polybot-mcp/           MCP server with trading tools
frontend/                SvelteKit 5 dashboard (Apple-style light theme)
infra/                   Docker Compose, Grafana dashboards, Dockerfiles
config/                  TOML configuration (base → flb / production)
```

<br>

## Configuration

Three-layer TOML with deep-merge inheritance:

| File | Purpose |
|---|---|
| `config/base.toml` | Defaults — risk limits, fees, market selection, all 4 strategies |
| `config/flb.toml` | Paper trading — relaxed thresholds for signal volume |
| `config/production.toml` | Live trading — optimizer-calibrated parameters |

Key parameters:
```toml
[market_selection]
scan_interval_seconds = 5              # near-realtime opportunity scoring
max_days_to_resolution = 5             # only trade short-horizon markets

[strategies.longshot_bias]
min_bias_bps = 200                     # minimum 2% mispricing to trade
target_categories = ["Entertainment", "Crypto", "World Events", "Sports", "Science"]
```

<br>

## Safety

| System | Description |
|---|---|
| **Kill switch** | `POST /api/kill` — cancels all orders, halts execution |
| **Circuit breaker** | Halts on: 5 consecutive losses, 10% daily loss, or 25% weekly loss |
| **ML gate** | BayesianStacker probability must exceed threshold; conflicting signals dropped |
| **ADWIN drift** | Detects P&L distribution shifts, auto-tightens gate during regime changes |
| **Inventory limits** | Per-market concentration capped at 30% of portfolio |
| **Kelly sizing** | Win rate ≥ 50% → max 15%; ≥ 40% → 8%; else → 5% |
| **Order validation** | Price ∈ (0, 1], quantity > 0, market_id non-empty |

<br>

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Uptime, mode, position count |
| `/status` | GET | Daily/weekly P&L, circuit breaker, trade count |
| `/positions` | GET | Open positions |
| `/trades` | GET | Recent trades |
| `/metrics` | GET | Prometheus metrics |
| `/api/kill` | POST | Emergency shutdown (auth required) |

<br>

## Development

```bash
cargo test --workspace                  # 1,435 tests
cargo clippy --workspace                # zero warnings
cargo fmt --all -- --check              # format check
cd frontend && npm run build            # build dashboard
```

<br>

## License

[MIT](LICENSE)
