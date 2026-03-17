<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="polybot">
</p>

<p align="center">
  <a href="https://github.com/natsuchann/polybot/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/natsuchann/polybot/ci.yml?style=flat-square&label=CI" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-1435-brightgreen?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License">
</p>

<br>

Polybot trades [Polymarket](https://polymarket.com) prediction markets autonomously. Four strategies generate signals every 1-2 seconds, gated through a Bayesian ML pipeline, sized by Kelly criterion, and executed via EIP-712 signed orders.

Built entirely in Rust. No Python.

<br>

## Getting Started

```bash
git clone https://github.com/natsuchann/polybot.git && cd polybot
cp .env.example .env

cargo build --release
cd infra && docker compose up -d

cargo run --release --bin polybot -- -c config/flb.toml
```

Dashboard at `http://localhost:8080`.

<br>

## Strategies

| Strategy | Sharpe | Mechanism |
|:---|:---:|:---|
| Longshot Bias | 12.14 | Sells NO on overpriced longshot outcomes |
| Correlation | 17.25 | Exploits logical pricing violations across related markets |
| NegRisk | 9.34 | Multi-outcome sum arbitrage |
| Sub-Dollar | 6.51 | YES + NO < $1.00 after fees |

<br>

## Architecture

```
polybot-core         types, config, fees
polybot-ws           websocket clients (polymarket, binance)
polybot-data         api clients, data pipeline
polybot-strategy     strategies, ml pipeline, market selection
polybot-backtest     tick simulator, monte carlo, optimization
polybot-execution    paper + live engine, eip-712 signing
polybot-bot          orchestrator, http server, alerting
polybot-mcp          mcp trading tools
```

<br>

## Documentation

See [`CLAUDE.md`](CLAUDE.md) for the full development guide, [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines, and [`CHANGELOG.md`](CHANGELOG.md) for release history.

<br>

## License

[MIT](LICENSE)
