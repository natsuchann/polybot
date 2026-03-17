<p align="center">
  <h1 align="center">Polybot</h1>
  <p align="center">
    Autonomous prediction market trading bot for <a href="https://polymarket.com">Polymarket</a><br>
    Written entirely in Rust
  </p>
  <p align="center">
    <a href="https://github.com/natsuchann/polybot/actions/workflows/ci.yml"><img src="https://github.com/natsuchann/polybot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/rust-2024%20edition-orange" alt="Rust 2024">
    <img src="https://img.shields.io/badge/tests-1435%20passing-brightgreen" alt="Tests">
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="License">
  </p>
</p>

<br>

## How It Works

```mermaid
flowchart LR
    subgraph Sources
        A1[Polymarket API]
        A2[Polymarket WS]
        A3[Binance WS]
    end

    subgraph Strategies
        B1[Longshot Bias]
        B2[Correlation Arb]
        B3[NegRisk Arb]
        B4[Sub-Dollar Arb]
    end

    subgraph ML Gate
        C1[BayesianStacker]
        C2[Thompson MAB]
        C3[ADWIN Drift]
    end

    subgraph Execution
        D1[Kelly Sizing]
        D2[Risk Checks]
        D3[EIP-712 Orders]
    end

    A1 & A2 & A3 --> B1 & B2 & B3 & B4
    B1 & B2 & B3 & B4 --> C1
    C1 --> C2 --> D1
    C3 -.->|tighten gate| C1
    D1 --> D2 --> D3
    D3 -->|signed orders| A1
```

Every 1-2 seconds, the bot scans markets, generates signals across all four strategies, gates them through a Bayesian ML pipeline, sizes positions with Kelly criterion, and executes via signed orders on the Polymarket CLOB.

<br>

## Strategies

```mermaid
quadrantChart
    title Strategy Landscape
    x-axis Low Frequency --> High Frequency
    y-axis Statistical Edge --> Structural Edge
    quadrant-1 Pure Arbitrage
    quadrant-2 Structural Alpha
    quadrant-3 Behavioral Alpha
    quadrant-4 Speed Alpha
    Sub-Dollar Arb: [0.85, 0.90]
    NegRisk Arb: [0.75, 0.82]
    Correlation Arb: [0.55, 0.70]
    Longshot Bias: [0.35, 0.30]
```

| Strategy | Sharpe | What it does |
|:---|:---:|:---|
| **Longshot Bias** | 12.14 | Sells NO on overpriced longshots. Exploits the well-documented favorite-longshot bias in prediction markets |
| **Correlation Arb** | 17.25 | Detects logical violations across related markets (e.g., "wins division" priced higher than "makes playoffs") |
| **NegRisk Arb** | 9.34 | Finds multi-outcome markets where the sum of all outcomes deviates from $1.00 |
| **Sub-Dollar Arb** | 6.51 | Buys YES + NO when their combined cost is less than $1.00 after fees. Riskless profit |

<br>

## ML Pipeline

```mermaid
flowchart TD
    S[4 Strategy Signals] --> CONFLICT{Conflicting<br>directions?}
    CONFLICT -->|Yes| DROP[Drop signal]
    CONFLICT -->|No| BAYES[BayesianStacker<br>Combine probabilities]
    BAYES --> GATE{P > 0.50?}
    GATE -->|No| SKIP[Skip trade]
    GATE -->|Yes| MAB[Thompson Sampling MAB<br>Strategy selection]
    MAB --> KELLY[Kelly Criterion<br>Position sizing]
    KELLY --> RISK{Passes risk<br>checks?}
    RISK -->|No| BLOCK[Blocked]
    RISK -->|Yes| EXEC[Execute Order]
    EXEC --> PNL[P&L Result]
    PNL --> ADWIN{ADWIN<br>drift?}
    ADWIN -->|Yes| TIGHTEN[Tighten gate +0.05]
    ADWIN -->|No| LEARN[Update MAB + Stacker]
    TIGHTEN --> LEARN
    LEARN -.-> BAYES
```

<br>

## Safety

```mermaid
flowchart LR
    subgraph Pre-Trade
        A[Order Validation<br>price in 0-1, qty > 0]
        B[Exposure Check<br>max portfolio USD]
        C[Position Limit<br>max concurrent]
        D[Inventory Cap<br>30% per market]
        E[Kelly Cap<br>5-15% per trade]
    end

    subgraph Runtime
        F[Circuit Breaker<br>5 losses / 10% daily / 25% weekly]
        G[ADWIN Drift<br>P&L distribution shift]
        H[Kill Switch<br>POST /api/kill]
    end

    A --> B --> C --> D --> E --> TRADE((Trade))
    TRADE --> F
    TRADE --> G
    H -->|emergency| HALT((HALT))
    F -->|triggered| HALT
```

<br>

## Quick Start

```bash
git clone https://github.com/natsuchann/polybot.git && cd polybot
cp .env.example .env                    # configure API keys

cargo build --release                   # build all 8 crates
cd infra && docker compose up -d        # Redis, ClickHouse, Prometheus, Grafana

cargo run --release --bin polybot \
  -- -c config/flb.toml                 # paper trading on localhost:8080
```

<br>

## Backtesting

Tick-level simulator over 410M+ trades from [HuggingFace](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data):

```bash
# download historical data
huggingface-cli download SII-WANGZJ/Polymarket_data --local-dir data/hf_polymarket/

# streaming tick simulation (constant memory)
cargo run --release --bin run-backtest -- --tick-sim-streaming

# full optimization suite
cargo run --release --bin run-backtest -- --strategy all --optimize --walk-forward --monte-carlo 1000
```

<br>

## Project Structure

```
crates/
  polybot-core/          Shared types, config, errors, fee formula
  polybot-ws/            WebSocket clients with auto-reconnection
  polybot-execution/     Paper + live order engine, EIP-712 signing
  polybot-data/          API clients, data pipeline, collectors
  polybot-strategy/      4 strategies, ML pipeline, market selection
  polybot-backtest/      Tick simulator, signal generators, Monte Carlo
  polybot-bot/           Orchestrator, HTTP server, alerting, tournament
  polybot-mcp/           MCP server with trading tools
frontend/                SvelteKit 5 dashboard
infra/                   Docker Compose + Grafana dashboards
config/                  TOML config (base / flb / production)
```

<br>

## Configuration

Three-layer TOML with deep-merge inheritance: `base.toml` -> `flb.toml` / `production.toml`

```toml
[market_selection]
scan_interval_seconds = 5         # near-realtime scoring
max_days_to_resolution = 5        # short-horizon only

[strategies.longshot_bias]
min_bias_bps = 200                # 2% minimum mispricing
target_categories = ["Entertainment", "Crypto", "World Events"]
```

<br>

## Development

```bash
cargo test --workspace              # 1,435 tests
cargo clippy --workspace            # zero warnings
cargo fmt --all -- --check
cd frontend && npm run build
```

<br>

## License

[MIT](LICENSE)
