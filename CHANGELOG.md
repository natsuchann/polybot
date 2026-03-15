# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2025-XX-XX

### Added
- Core trading engine with paper and live modes
- 10 trading strategies: market maker (Avellaneda-Stoikov), sub-dollar arb, correlation/implication arb, late window, AI arb (LLM ensemble), cross-platform (Kalshi), NegRisk arb, longshot bias, oracle window, smart money
- Full ML pipeline in Rust (12 modules): MetaController with half-Kelly allocation, SAC agent, OnlineLearner, hyperparameter optimization, and more
- Backtesting engine with walk-forward validation, Monte Carlo simulation, deflated Sharpe ratio, and combinatorially purged cross-validation (CPCV)
- 3-tier data pipeline fully in Rust (pre-built datasets, REST collector, live WebSocket)
- Rust WebSocket clients (Polymarket + Binance) with automatic reconnection
- Rust order execution engine with EIP-712 signing
- Bot orchestrator with alerting, HTTP server, and tournament system
- Docker Compose infrastructure (Redis, ClickHouse, Prometheus, Grafana)
- Risk management (circuit breakers, exposure limits, inventory management)
- Position reconciliation system (local vs API state)
- Discord/Telegram alerting
- MCP server with 5 custom trading tools
- 8 Rust crates, 1,186 tests
