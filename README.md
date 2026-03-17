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

### &ensp; Strategies

&ensp; &ensp; **Longshot Bias** &ensp; · &ensp; sells NO on overpriced longshots &ensp; · &ensp; *sharpe 12.14*

&ensp; &ensp; **Correlation** &ensp; · &ensp; exploits logical pricing violations across related markets &ensp; · &ensp; *sharpe 17.25*

&ensp; &ensp; **NegRisk** &ensp; · &ensp; multi-outcome sum arbitrage &ensp; · &ensp; *sharpe 9.34*

&ensp; &ensp; **Sub-Dollar** &ensp; · &ensp; YES + NO < $1.00 after fees &ensp; · &ensp; *sharpe 6.51*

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
