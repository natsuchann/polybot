<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="Polybot Banner">
</p>

<p align="center">
  <a href="https://github.com/natsuchann/polybot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/natsuchann/polybot/ci.yml?style=flat-square&label=CI&logo=github" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-1435%20passing-10B981?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/strategies-4-6366F1?style=flat-square" alt="Strategies">
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/SvelteKit-FF3E00?style=flat-square&logo=svelte&logoColor=white" alt="SvelteKit">
  <img src="https://img.shields.io/badge/Redis-DC382D?style=flat-square&logo=redis&logoColor=white" alt="Redis">
  <img src="https://img.shields.io/badge/ClickHouse-FFCC01?style=flat-square&logo=clickhouse&logoColor=black" alt="ClickHouse">
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Grafana-F46800?style=flat-square&logo=grafana&logoColor=white" alt="Grafana">
  <img src="https://img.shields.io/badge/Ethereum-3C3C3D?style=flat-square&logo=ethereum&logoColor=white" alt="Ethereum">
</p>

<br>

## How It Works

```mermaid
flowchart LR
    subgraph Sources
        A1[Polymarket API]:::src
        A2[Polymarket WS]:::src
        A3[Binance WS]:::src
    end

    subgraph Strategies
        B1[Longshot Bias]:::strat
        B2[Correlation Arb]:::strat
        B3[NegRisk Arb]:::strat
        B4[Sub-Dollar Arb]:::strat
    end

    subgraph ML Gate
        C1[BayesianStacker]:::ml
        C2[Thompson MAB]:::ml
        C3[ADWIN Drift]:::ml
    end

    subgraph Execution
        D1[Kelly Sizing]:::exec
        D2[Risk Checks]:::exec
        D3[EIP-712 Orders]:::exec
    end

    A1 & A2 & A3 --> B1 & B2 & B3 & B4
    B1 & B2 & B3 & B4 --> C1
    C1 --> C2 --> D1
    C3 -.->|tighten| C1
    D1 --> D2 --> D3
    D3 -->|signed| A1

    classDef src fill:#3B82F6,stroke:#2563EB,color:#fff,stroke-width:2px
    classDef strat fill:#6366F1,stroke:#4F46E5,color:#fff,stroke-width:2px
    classDef ml fill:#8B5CF6,stroke:#7C3AED,color:#fff,stroke-width:2px
    classDef exec fill:#10B981,stroke:#059669,color:#fff,stroke-width:2px
```

> Every **1-2 seconds**, the bot scans markets, generates signals across all four strategies, gates them through a Bayesian ML pipeline, sizes positions with Kelly criterion, and executes via EIP-712 signed orders on the Polymarket CLOB.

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

<details open>
<summary><b>Longshot Bias</b> &nbsp; $\color{#6366F1}{\textsf{Sharpe 12.14}}$</summary>
<br>

Exploits the well-documented [favorite-longshot bias](https://en.wikipedia.org/wiki/Favourite-longshot_bias) in prediction markets. Sells NO on overpriced longshot outcomes where the implied probability exceeds the true probability by a calibrated category-specific margin.

- **Categories**: Entertainment (4.79pp), World Events (7.32pp), Crypto (2.69pp), Sports (2.87pp)
- **Signal**: Always Short (sell NO on overpriced YES)
- **Edge**: 2-7 percentage points of behavioral mispricing

</details>

<details>
<summary><b>Correlation Arb</b> &nbsp; $\color{#8B5CF6}{\textsf{Sharpe 17.25}}$</summary>
<br>

Builds an implication graph across related markets and detects logical pricing violations. If "Team wins division" is priced higher than "Team makes playoffs", that's a violation — the first logically implies the second.

- **Detection**: Pairwise + transitive implication scanning
- **Action**: Sell overpriced source, buy underpriced target
- **Edge**: Cross-market logical inconsistencies

</details>

<details>
<summary><b>NegRisk Arb</b> &nbsp; $\color{#3B82F6}{\textsf{Sharpe 9.34}}$</summary>
<br>

Exploits multi-outcome markets (via Polymarket's NegRisk adapter) where the sum of all outcome prices deviates from $1.00.

- **Sum Below**: All outcomes sum to < $1 → buy YES on everything (riskless)
- **Sum Above**: Outcomes sum to > $1 → buy cheapest NO
- **Pairwise**: NO price < complement of YES price → arbitrage

</details>

<details>
<summary><b>Sub-Dollar Arb</b> &nbsp; $\color{#10B981}{\textsf{Sharpe 6.51}}$</summary>
<br>

Pure mathematical arbitrage. When YES + NO costs less than $1.00 after fees, buy both for guaranteed profit at resolution.

- **Formula**: `profit = 1.00 - YES - NO - fee(YES) - fee(NO)`
- **Prefers**: Fee-free markets (Politics, Economics) for maximum margin
- **Risk**: Zero (guaranteed profit if fill occurs)

</details>

<br>

## ML Pipeline

```mermaid
flowchart TD
    S[4 Strategy Signals]:::strat --> CONFLICT{Conflicting\ndirections?}:::check
    CONFLICT -->|Yes| DROP[Drop]:::drop
    CONFLICT -->|No| BAYES[BayesianStacker\nCombine probabilities]:::ml
    BAYES --> GATE{P > 0.50 ?}:::check
    GATE -->|No| SKIP[Skip]:::drop
    GATE -->|Yes| MAB[Thompson Sampling MAB\nStrategy selection]:::ml
    MAB -->|boost 1.3x| KELLY[Kelly Criterion\nPosition sizing]:::exec
    KELLY --> RISK{Risk checks\npassed?}:::check
    RISK -->|No| BLOCK[Blocked]:::drop
    RISK -->|Yes| EXEC[Execute Order]:::exec
    EXEC --> PNL[P&L Result]:::result
    PNL --> ADWIN{ADWIN drift\ndetected?}:::check
    ADWIN -->|Yes| TIGHTEN[Gate +0.05]:::warn
    ADWIN -->|No| OK[ ]:::hidden
    TIGHTEN & OK --> LEARN[Update weights]:::ml
    LEARN -.-> BAYES

    classDef strat fill:#6366F1,stroke:#4F46E5,color:#fff,stroke-width:2px
    classDef ml fill:#8B5CF6,stroke:#7C3AED,color:#fff,stroke-width:2px
    classDef exec fill:#10B981,stroke:#059669,color:#fff,stroke-width:2px
    classDef check fill:#F5F5F7,stroke:#6E6E73,color:#1D1D1F,stroke-width:1px
    classDef drop fill:#EF4444,stroke:#DC2626,color:#fff,stroke-width:1px
    classDef warn fill:#F59E0B,stroke:#D97706,color:#fff,stroke-width:1px
    classDef result fill:#3B82F6,stroke:#2563EB,color:#fff,stroke-width:2px
    classDef hidden fill:none,stroke:none,color:none
```

<br>

## Safety

```mermaid
flowchart LR
    subgraph Before Trade
        A[Order\nValidation]:::safe
        B[Exposure\nLimit]:::safe
        C[Position\nCap]:::safe
        D[Inventory\n30% max]:::safe
        E[Kelly\nSizing]:::safe
    end

    subgraph Runtime Protection
        F[Circuit Breaker\n5 losses / 10% daily]:::warn
        G[ADWIN Drift\nRegime detection]:::warn
        H[Kill Switch\nPOST /api/kill]:::danger
    end

    A --> B --> C --> D --> E --> T((Trade)):::exec
    T --> F & G
    H -->|shutdown| HALT((HALT)):::danger
    F -->|triggered| HALT

    classDef safe fill:#10B981,stroke:#059669,color:#fff,stroke-width:2px
    classDef warn fill:#F59E0B,stroke:#D97706,color:#fff,stroke-width:2px
    classDef danger fill:#EF4444,stroke:#DC2626,color:#fff,stroke-width:2px
    classDef exec fill:#6366F1,stroke:#4F46E5,color:#fff,stroke-width:2px
```

> [!CAUTION]
> The kill switch (`POST /api/kill`) cancels **all** open orders and permanently halts the bot. Requires `X-Kill-Token` header or localhost access.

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

> [!TIP]
> Start with paper trading (`config/flb.toml`) to validate signals before switching to `config/production.toml` for live execution.

<br>

## Backtesting

Tick-level simulator over **410M+ trades** from [HuggingFace](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data):

```bash
# download historical data (~87 GB)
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
  polybot-execution/     Paper + live engine, EIP-712 signing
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

Three-layer TOML with deep-merge inheritance:

```
base.toml  ──>  flb.toml          (paper trading)
           ──>  production.toml   (live trading)
```

<details>
<summary><b>Key parameters</b></summary>

```toml
[market_selection]
scan_interval_seconds = 5         # near-realtime scoring
max_days_to_resolution = 5        # short-horizon only

[strategies.longshot_bias]
min_bias_bps = 200                # 2% minimum mispricing
target_categories = ["Entertainment", "Crypto", "World Events"]

[risk]
circuit_breaker_consecutive_losses = 5
circuit_breaker_daily_loss_pct = 10.0
inventory_limit_pct = 30.0
```

</details>

<br>

## Development

```bash
cargo test --workspace              # 1,435 tests
cargo clippy --workspace            # zero warnings
cargo fmt --all -- --check
cd frontend && npm run build
```

<br>

<p align="center">
  <sub>MIT License</sub>
</p>
