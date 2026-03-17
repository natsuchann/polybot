<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="polybot">
</p>

<p align="center">
  <a href="https://github.com/natsuchann/polybot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/natsuchann/polybot/ci.yml?style=flat-square&label=build&color=18181B&labelColor=18181B" alt="CI"></a>&nbsp;
  <img src="https://img.shields.io/badge/tests-1435-18181B?style=flat-square&labelColor=18181B" alt="Tests">&nbsp;
  <img src="https://img.shields.io/badge/license-MIT-18181B?style=flat-square&labelColor=18181B" alt="License">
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
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#18181B', 'primaryTextColor': '#FAFAFA', 'primaryBorderColor': '#27272A', 'lineColor': '#3F3F46', 'secondaryColor': '#18181B', 'tertiaryColor': '#18181B', 'fontSize': '13px'}}}%%
flowchart LR
    subgraph data [" "]
        A1([Polymarket API]):::dim
        A2([Polymarket WS]):::dim
        A3([Binance WS]):::dim
    end

    subgraph strategies [" "]
        B1[Longshot Bias]:::core
        B2[Correlation]:::core
        B3[NegRisk]:::core
        B4[Sub-Dollar]:::core
    end

    subgraph ml [" "]
        C1[BayesianStacker]:::accent
        C2[Thompson MAB]:::accent
    end

    subgraph exec [" "]
        D1[Kelly Sizing]:::muted
        D2[Risk Gate]:::muted
        D3[EIP-712]:::muted
    end

    A1 & A2 & A3 --> B1 & B2 & B3 & B4
    B1 & B2 & B3 & B4 --> C1 --> C2
    C2 --> D1 --> D2 --> D3
    D3 -->|signed orders| A1

    classDef dim fill:#09090B,stroke:#27272A,color:#71717A
    classDef core fill:#18181B,stroke:#6366F1,color:#E4E4E7,stroke-width:1.5px
    classDef accent fill:#18181B,stroke:#8B5CF6,color:#C4B5FD,stroke-width:1.5px
    classDef muted fill:#18181B,stroke:#27272A,color:#A1A1AA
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
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#18181B', 'primaryTextColor': '#FAFAFA', 'primaryBorderColor': '#27272A', 'lineColor': '#3F3F46', 'fontSize': '12px'}}}%%
flowchart TD
    A[Market Scan]:::dim --> B[4 Signal Generators]:::core
    B --> C{Conflicts?}:::check
    C -->|drop| X[ ]:::gone
    C -->|clean| D[BayesianStacker]:::accent
    D --> E{ML Gate}:::check
    E -->|below threshold| X
    E -->|pass| F[MAB Select]:::accent
    F --> G[Kelly Size]:::muted
    G --> H{Risk Check}:::check
    H -->|blocked| X
    H -->|clear| I[Execute]:::exec
    I --> J[P&L]:::dim
    J -.->|learn| D

    classDef dim fill:#09090B,stroke:#27272A,color:#71717A
    classDef core fill:#18181B,stroke:#6366F1,color:#E4E4E7,stroke-width:1.5px
    classDef accent fill:#18181B,stroke:#8B5CF6,color:#C4B5FD,stroke-width:1.5px
    classDef muted fill:#18181B,stroke:#27272A,color:#A1A1AA
    classDef check fill:#09090B,stroke:#3F3F46,color:#A1A1AA
    classDef exec fill:#18181B,stroke:#10B981,color:#6EE7B7,stroke-width:1.5px
    classDef gone fill:none,stroke:none,color:none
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
