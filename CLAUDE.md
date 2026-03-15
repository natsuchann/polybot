# Polybot — Autonomous Polymarket Trading Bot

## Overview
Monorepo implementing 10 strategies across all Polymarket market types (crypto, politics, economics, pop culture) with ML/RL pipeline, backtesting, self-improvement, and production monitoring. Fully written in Rust.

## IMPORTANT: Rust-Only Policy
**ALL code in this project MUST be written in Rust. No Python, no other languages.**
Never write Python code. Never suggest Python solutions. Always use Rust.

## Tech Stack
- **Rust** (everything): All strategies, backtesting, ML, data pipeline, bot orchestrator, execution, WebSocket clients, market selection, optimization
- **Infra**: Docker Compose (Redis, ClickHouse, Prometheus, Grafana)
- **LLM inference**: ONNX Runtime via `ort` crate, HTTP calls to Groq/Ollama/Cerebras via `reqwest`
- **MCP**: caiovicento polymarket-mcp-server (45 tools) + custom polybot-mcp (execution)
- **No GPU** — CPU-only ONNX, Ollama on CPU

## Structure
```
crates/                  # Rust workspace (all active code)
  polybot-core/          # Shared types, config, errors, fee formula
  polybot-ws/            # WebSocket clients (Polymarket + Binance) with reconnection
  polybot-execution/     # Order engine (paper+live), EIP-712 signing, fees
  polybot-data/          # API clients, feature eng, collectors, loader, storage
  polybot-strategy/      # 10 strategies, ML pipeline, risk, optimization, market selection
  polybot-backtest/      # Vectorized backtesting, metrics, Monte Carlo, walk-forward
  polybot-bot/           # Main orchestrator binary, alerting, HTTP server, tournament
  polybot-mcp/           # Custom trading MCP server
infra/                   # Docker Compose + Grafana dashboards + Dockerfiles
config/                  # TOML configuration (base/paper/production)
tests/                   # Rust integration tests (via cargo test)
scripts/                 # Data collection, backtesting, backup utilities
```

## Conventions
- Follow existing codebase patterns
- Conventional commits: `type(scope): description`
- Run `cargo test --workspace` before committing
- Rust: clippy for linting, tracing for logging
- Use `rust_decimal::Decimal` for prices (never f64)
- Fee formula (crypto): `fee = quantity * 0.25 * (p * (1 - p))^2` — max 1.56% at p=0.50
- Collect ALL market data — never subset or filter unless specifically asked
- Keep all documentation (CLAUDE.md, README.md, CONTRIBUTING.md, docs/) updated when making structural changes

## Build Commands
```bash
# Build
cargo build
cargo build --release

# Test
cargo test --workspace

# Lint and format
cargo clippy --workspace
cargo fmt --all -- --check

# Infrastructure
cd infra && docker compose up -d
docker compose -f infra/docker-compose.yml ps

# Full check
cargo test --workspace && cargo clippy --workspace
```

## Data Pipeline
Three-tier system for comprehensive market data:

**PRIMARY — HuggingFace SII-WANGZJ/Polymarket_data** (backtesting, real resolutions):
- `data/hf_polymarket/markets.parquet` — 85MB, 538K markets with REAL resolution data
- `data/hf_polymarket/quant.parquet` — 29GB, 418M YES-normalized trades
- `data/hf_polymarket/trades.parquet` — 29GB, 418M raw trades (YES/NO distinct)
- `data/hf_polymarket/users.parquet` — 29GB, wallet-level data for smart money analysis
- All backtesting uses HF data by default. No synthetic/hash-based resolutions.

**LEGACY — warproxxx/poly_data** (backward compatibility only):
- `data/poly_data/` — warproxxx/poly_data on-chain trades
- `data/backtest/trades.parquet` — processed legacy trades
- Use `--legacy-trades` flag to use this data

**Tier 2 — Smart REST collector** (daily refresh, streaming writes):
- `crates/polybot-data/` — Bulk collector with streaming batch Parquet writes
- Bulk `/prices` endpoint for current prices (~N/100 requests instead of N)
- Collects ALL active tokens — no volume filtering

**Tier 3 — Real-time WebSocket** (live trading):
- `crates/polybot-ws/` — Rust WS clients for live orderbook/trades (Polymarket + Binance)

**Unified data loader** (`crates/polybot-data/`):
- Auto source selection: local parquet -> poly_data -> pmxt -> kaggle
- Market, trade, orderbook, price, and resolution loading

## Environment Variables
See `.env` for all variables (never commit this file).
Required: POLYMARKET_PRIVATE_KEY, GROQ_API_KEY (free)
Optional: CEREBRAS_API_KEY, FRED_API_KEY, DISCORD_WEBHOOK_URL, TELEGRAM_BOT_TOKEN

## Key Files
- `config/base.toml` — default configuration
- `config/paper.toml` — paper trading overrides
- `config/production.toml` — live trading overrides
- `crates/polybot-bot/` — main orchestrator (signals -> risk -> execution -> P&L)
- `crates/polybot-strategy/` — 14 strategies (11 hold-to-resolution + 3 pre-resolution exit), ML pipeline, risk, optimization, market selection
- `crates/polybot-backtest/` — vectorized backtesting, Monte Carlo, walk-forward
- `crates/polybot-data/` — API clients, feature eng, collectors, loader, storage
- `crates/polybot-execution/src/engine.rs` — order execution (paper + live)
- `crates/polybot-execution/src/signing.rs` — EIP-712 signing for Polymarket CLOB
- `crates/polybot-mcp/src/server.rs` — MCP tool endpoints
- `crates/polybot-ws/` — WebSocket clients (Polymarket + Binance)

## VPN / Split Routing
- NordVPN always ON for Polymarket access (UK geoblocked)
- Groq/Cerebras APIs block VPN IPs — need split routing

**NordVPN Split Tunneling Setup (recommended):**
1. Open NordVPN → Settings → Networking → Split Tunneling → Enable
2. Add `api.groq.com` and `api.cerebras.ai` to **bypass VPN** list
3. All other traffic (including Polymarket) goes through VPN
4. Result: Groq/Cerebras work at full speed, Polymarket stays behind VPN

**Code-Level Proxy (fallback when split tunneling unavailable):**
- `llm_ensemble.rs` has `ProxyConfig` per-provider: `Direct` (bypass VPN), `Proxy(url)`, `SystemDefault`
- Groq and Cerebras default to `ProxyConfig::Direct` (no_proxy)
- Ollama defaults to `ProxyConfig::SystemDefault` (localhost, no VPN needed)
- See `.env` for `POLYMARKET_PROXY` and `LLM_BYPASS_VPN` config

## Safety Features
- Kill switch: `POST /kill` or Ctrl+C -> cancels all orders, logs positions, SHUTDOWN
- Circuit breaker: consecutive losses or daily loss limit -> HALT -> auto-cancel all orders
- Position reconciliation: periodic local vs API state comparison (live mode)
- Exposure limits: per-strategy and total portfolio caps

## Security
- NEVER commit .env or private keys
- Use separate hot wallet with limited funds
