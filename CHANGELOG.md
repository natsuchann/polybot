# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Max resolution time filter — only trades markets resolving within 5 days (`max_days_to_resolution`)
- Inventory concentration limits — per-market exposure capped at `inventory_limit_pct` (30%)
- `max_position_pct` enforcement in exposure checks
- Market scorer weights for `longshot_bias` (bias-heavy 40%) and `negrisk_arb` (fee/liquidity-heavy)
- Price range validation in scorer — NaN/Inf/out-of-range prices produce composite = 0
- Signal adapter staleness detection — clears rolling state after 60s without updates
- Universe prune logging — per-market debug trace of evicted entries
- 191 new tests across all modules (1,435 total)

### Fixed
- **Critical:** FOK order fills had fee hardcoded to zero — P&L was overstated for all live FOK trades
- **Critical:** NegRisk pairwise conversion signal direction was Long (should be Short) — bot would trade the wrong side
- **Critical:** Paper trade Decimal conversion fell back to price = 0 on failure — breaks all P&L math
- Sub-dollar strategy ignored `fee_rate_bps` parameter — now routes to correct fee category
- Kelly sizing oversized positions 100× on sub-penny markets — now skips signals with price < 0.01
- Drift clearing used arbitrary heuristic — now consults ADWIN's actual distribution state

### Changed
- `scan_interval_seconds` reduced from 300 to 5 (near-realtime opportunity scoring)
- `rescan_interval_seconds` reduced from 600 to 30 (faster correlation discovery)
- `Market.expiry` now populated from Gamma API `end_date` (was always `None`)

## [0.1.0] - 2025-03-15

### Added
- Core trading engine with paper and live execution modes
- 4 validated strategies: longshot bias, correlation arb, NegRisk arb, sub-dollar arb
- ML pipeline: BayesianStacker signal combiner, Thompson Sampling MAB, ADWIN drift detection
- Streaming tick simulator (handles 410M+ trades without OOM)
- Walk-forward validation, Monte Carlo simulation, parameter optimization
- 3-tier data pipeline (HuggingFace datasets, REST bulk collector, live WebSocket)
- Rust WebSocket clients (Polymarket + Binance) with automatic reconnection
- EIP-712 order signing for Polymarket CLOB
- Bot orchestrator with ML-gated execution, alerting, HTTP API, and Elo tournament
- Docker Compose infrastructure (Redis, ClickHouse, Prometheus, Grafana)
- Risk management: circuit breakers, exposure limits, kill switch, position reconciliation
- SvelteKit 5 dashboard with real-time SSE updates
- MCP server with custom trading tools
- Discord and Telegram alerting
- 8 Rust crates, 1,244 tests
