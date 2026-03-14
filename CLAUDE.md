# Polybot — Autonomous Polymarket Trading Bot

## Overview
Monorepo implementing 7 strategies across all Polymarket market types (crypto, politics, economics, pop culture) with ML/RL pipeline, backtesting, self-improvement, and production monitoring.

## Tech Stack
- **Rust** (hot path): WebSocket clients, order execution, EIP-712 signing, data normalization, ClickHouse storage
- **Python 3.12** (ML/strategy): strategies, backtesting, RL meta-controller, optimization, risk management
- **Bridge**: Redis pub/sub (Rust ↔ Python)
- **Infra**: Docker Compose (Redis, ClickHouse, Prometheus, Grafana)
- **LLM**: Groq (free), Ollama (local), Cerebras (free), FinBERT (local) — zero cost
- **MCP**: caiovicento polymarket-mcp-server (45 tools, market discovery/analysis) + custom polybot-mcp (execution)
- **No GPU** — CPU-only PyTorch, Ollama on CPU

## Structure
```
crates/              # Rust workspace (135+ tests)
  polybot-core/      # Shared types, config, errors, fee formula
  polybot-ws/        # WebSocket clients (Polymarket + Binance) with reconnection
  polybot-execution/ # Order engine (paper+live), EIP-712 signing, fees
  polybot-data/      # Normalization, ClickHouse storage, Redis bridge
  polybot-mcp/       # Custom trading MCP server (5 tools wired to engine)
python/              # Python packages (350+ tests)
  strategy/          # 7 strategies + RL + online learner + meta-controller
  backtest/          # Vectorized Polars backtesting + walk-forward
  data/              # API clients, feature engineering, collector
  optimization/      # Optuna, drift monitoring, walk-forward, Kelly
  risk/              # Circuit breakers, exposure, inventory, reconciliation
  alerting.py        # Discord/Telegram alerting
  bot.py             # Main orchestrator with execution pipeline
  bridge.py          # Redis pub/sub bridge
  models.py          # 22 Pydantic models
infra/               # Docker Compose + Grafana dashboards + Dockerfiles
config/              # TOML configuration (base/paper/production)
tests/               # unit/ and integration/ test directories
scripts/             # Data collection, backtesting, backup utilities
```

## Conventions
- Follow existing codebase patterns
- Conventional commits: `type(scope): description`
- Run `cargo test` and `uv run pytest` before committing
- Python: ruff for linting, mypy for type checking, structlog for logging
- Rust: clippy for linting, tracing for logging
- Use pydantic BaseModel for Python data classes
- Use rust_decimal::Decimal for prices (never f64)
- Fee formula: `fee = quantity * 0.25 * p * (1 - p)^2`
- Collect ALL market data — never subset or filter unless specifically asked

## Build Commands
```bash
# Rust
cargo build
cargo test --workspace
cargo clippy --workspace
cargo fmt --all -- --check

# Python
uv sync
uv run pytest tests/unit/ -q
uv run pytest tests/integration/ -q --ignore=tests/integration/test_redis_bridge.py
uv run ruff check python/ tests/

# Infrastructure
cd infra && docker compose up -d
docker compose -f infra/docker-compose.yml ps

# Data collection (VPN must be ON)
uv run python scripts/collect_all_data.py

# Full check
cargo test --workspace && uv run pytest tests/ -q && uv run ruff check python/
```

## Environment Variables
See `.env` for all variables (never commit this file).
Required: POLYMARKET_PRIVATE_KEY, GROQ_API_KEY (free)
Optional: CEREBRAS_API_KEY, FRED_API_KEY, DISCORD_WEBHOOK_URL, TELEGRAM_BOT_TOKEN

## Key Files
- `config/base.toml` — default configuration
- `config/paper.toml` — paper trading overrides
- `config/production.toml` — live trading overrides
- `python/bot.py` — main orchestrator (signals → risk → execution → P&L)
- `python/strategy/meta_controller.py` — half-Kelly capital allocation
- `python/risk/reconciliation.py` — position reconciliation (local vs API)
- `crates/polybot-execution/src/engine.rs` — order execution (paper + live)
- `crates/polybot-execution/src/signing.rs` — EIP-712 signing for Polymarket CLOB
- `crates/polybot-mcp/src/server.rs` — MCP tool endpoints

## VPN / Split Routing
- NordVPN always ON for Polymarket access (UK geoblocked)
- Groq API blocks VPN IPs — LLM ensemble falls back to Ollama (local)
- See `.env` for `POLYMARKET_PROXY` and `VPN_ENABLED` config

## Safety Features
- Kill switch: `POST /kill` or Ctrl+C → cancels all orders, logs positions, SHUTDOWN
- Circuit breaker: consecutive losses or daily loss limit → HALT → auto-cancel all orders
- Position reconciliation: periodic local vs API state comparison (live mode)
- Exposure limits: per-strategy and total portfolio caps

## Security
- NEVER commit .env or private keys
- Use separate hot wallet with limited funds
