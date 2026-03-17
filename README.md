<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="polybot">
</p>

<p align="center">
  <a href="https://github.com/natsuchann/polybot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/natsuchann/polybot/ci.yml?style=flat-square&label=build" alt="CI"></a>&nbsp;
  <img src="https://img.shields.io/badge/tests-1435_passing-6366F1?style=flat-square" alt="Tests">&nbsp;
  <img src="https://img.shields.io/badge/license-MIT-6366F1?style=flat-square" alt="License">
</p>

<br>

<p align="center">
Trades <a href="https://polymarket.com">Polymarket</a> prediction markets autonomously.<br>
Four strategies, Bayesian ML gate, Kelly sizing, EIP-712 execution.<br>
Entirely Rust.
</p>

<br>

### &ensp; How It Works

```mermaid
flowchart LR
    subgraph Sources
        A1([Polymarket API]):::src
        A2([Polymarket WS]):::src
        A3([Binance WS]):::src
    end

    subgraph Strategies
        B1[Longshot Bias]:::strat
        B2[Correlation]:::strat
        B3[NegRisk]:::strat
        B4[Sub-Dollar]:::strat
    end

    subgraph ML
        C1[BayesianStacker]:::ml
        C2[Thompson MAB]:::ml
        C3[ADWIN Drift]:::drift
    end

    subgraph Execution
        D1[Kelly Sizing]:::exec
        D2[Risk Gate]:::exec
        D3[EIP-712 Sign]:::exec
    end

    A1 & A2 & A3 --> B1 & B2 & B3 & B4
    B1 & B2 & B3 & B4 --> C1 --> C2
    C2 --> D1 --> D2 --> D3
    D3 -->|signed orders| A1
    D3 -.->|P&L| C3
    C3 -.->|tighten gate| C1

    classDef src fill:#DBEAFE,stroke:#3B82F6,color:#1E40AF,stroke-width:1.5px
    classDef strat fill:#E0E7FF,stroke:#6366F1,color:#3730A3,stroke-width:1.5px
    classDef ml fill:#EDE9FE,stroke:#8B5CF6,color:#5B21B6,stroke-width:1.5px
    classDef drift fill:#FEF3C7,stroke:#F59E0B,color:#92400E,stroke-width:1.5px
    classDef exec fill:#D1FAE5,stroke:#10B981,color:#065F46,stroke-width:1.5px
```

<br>

### &ensp; Strategies

&ensp; &ensp; **Longshot Bias** &ensp; · &ensp; sells NO on overpriced longshots &ensp; · &ensp; *sharpe 12.14*

&ensp; &ensp; **Correlation** &ensp; · &ensp; exploits logical pricing violations across related markets &ensp; · &ensp; *sharpe 17.25*

&ensp; &ensp; **NegRisk** &ensp; · &ensp; multi-outcome sum arbitrage &ensp; · &ensp; *sharpe 9.34*

&ensp; &ensp; **Sub-Dollar** &ensp; · &ensp; YES + NO < $1.00 after fees &ensp; · &ensp; *sharpe 6.51*

<br>

### &ensp; Signal Pipeline

```mermaid
flowchart TD
    A[Market Scan]:::src --> B[4 Signal Generators]:::strat
    B --> C{Conflicts?}:::check
    C -->|yes — drop| X1(( )):::drop
    C -->|no| D[BayesianStacker]:::ml
    D --> E{P > 0.50 ?}:::check
    E -->|no — skip| X2(( )):::drop
    E -->|yes| F[MAB Strategy Select]:::ml
    F -->|boost 1.3x| G[Kelly Sizing]:::exec
    G --> H{Risk Checks}:::check
    H -->|blocked| X3(( )):::drop
    H -->|clear| I[Execute Order]:::exec
    I --> J[P&L Result]:::src
    J -.->|update weights| D
    J -.->|feed drift detector| K[ADWIN]:::drift
    K -.->|regime shift — tighten gate +0.05| E

    classDef src fill:#DBEAFE,stroke:#3B82F6,color:#1E40AF,stroke-width:1.5px
    classDef strat fill:#E0E7FF,stroke:#6366F1,color:#3730A3,stroke-width:1.5px
    classDef ml fill:#EDE9FE,stroke:#8B5CF6,color:#5B21B6,stroke-width:1.5px
    classDef exec fill:#D1FAE5,stroke:#10B981,color:#065F46,stroke-width:1.5px
    classDef drift fill:#FEF3C7,stroke:#F59E0B,color:#92400E,stroke-width:1.5px
    classDef check fill:#F4F4F5,stroke:#A1A1AA,color:#52525B,stroke-width:1px
    classDef drop fill:#FEE2E2,stroke:#EF4444,color:#991B1B,stroke-width:1px
```

<br>

### &ensp; Quick Start

```bash
git clone https://github.com/natsuchann/polybot.git && cd polybot
cp .env.example .env

cargo build --release
cd infra && docker compose up -d
cargo run --release --bin polybot -- -c config/flb.toml
```

<br>

### &ensp; Crates

```
core           types, config, fees
ws             websocket clients
data           api clients, pipeline
strategy       strategies, ml, market selection
backtest       tick simulator, monte carlo
execution      paper + live engine, eip-712
bot            orchestrator, http, alerting
mcp            mcp trading tools
```

<br>

### &ensp; Docs

[Development Guide](CLAUDE.md) &ensp; · &ensp; [Contributing](CONTRIBUTING.md) &ensp; · &ensp; [Changelog](CHANGELOG.md)

<br>

<p align="center">
  <sub>MIT</sub>
</p>
