# Polybot — Autonomous Polymarket Trading Bot

## Overview
Monorepo implementing 7 strategies across all Polymarket market types (crypto, politics, economics, pop culture) with ML/RL pipeline, backtesting, self-improvement, and production monitoring.

## Tech Stack
- **Rust** (hot path): WebSocket clients, order execution, EIP-712 signing, data normalization
- **Python 3.12** (ML/strategy): strategies, backtesting, RL meta-controller, optimization
- **Bridge**: Redis pub/sub (Rust ↔ Python)
- **Infra**: Docker Compose (Redis, ClickHouse, Prometheus, Grafana)
- **LLM**: Groq (free), Ollama (local), Cerebras (free), FinBERT (local) — zero cost
- **No GPU** — CPU-only PyTorch, Ollama on CPU

## Structure
```
crates/              # Rust workspace
  polybot-core/      # Shared types, config, errors
  polybot-ws/        # WebSocket clients (Polymarket + Binance)
  polybot-execution/ # Order engine, EIP-712 signing
  polybot-data/      # Market data normalization + storage
  polybot-mcp/       # Custom trading MCP server
python/              # Python packages
  strategy/          # All 7 strategy implementations + RL
  backtest/          # Event-driven backtesting framework
  data/              # API clients, feature engineering
  optimization/      # Optuna, drift monitoring, walk-forward
  risk/              # Circuit breakers, exposure, inventory
infra/               # Docker Compose + configs
config/              # TOML configuration (base/paper/production)
tests/               # rust/ and unit/ test directories
scripts/             # Utility scripts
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

## Build Commands
```bash
# Rust
cargo build
cargo test
cargo clippy --workspace

# Python
uv sync
uv run pytest
uv run ruff check python/
uv run mypy python/

# Infrastructure
cd infra && docker compose up -d
docker compose -f infra/docker-compose.yml ps

# Full check
cargo test && uv run pytest && uv run ruff check python/
```

## Environment Variables
See `.env` for all variables (never commit this file).
Required: POLYMARKET_PRIVATE_KEY, GROQ_API_KEY (free)
Optional: CEREBRAS_API_KEY, FRED_API_KEY

## Key Files
- `config/base.toml` — default configuration
- `config/paper.toml` — paper trading overrides
- `config/production.toml` — live trading overrides
- `python/strategy/meta_controller.py` — capital allocation
- `python/strategy/sac_agent.py` — RL meta-controller
- `crates/polybot-execution/src/engine.rs` — order execution

## Current Focus
Initial build: environment setup, data pipeline, core strategies, backtesting.

## VPN / Split Routing
- NordVPN required for Polymarket trading (UK geoblocked)
- Groq API blocks VPN IPs — LLM calls must go DIRECT
- Current approach: VPN ON for trading, LLM ensemble falls back to Ollama (local) when Groq is unreachable
- Future: `POLYMARKET_PROXY` env var for SOCKS5 proxy routing (Polymarket through VPN, LLMs direct)
- See `.env` for `POLYMARKET_PROXY` and `VPN_ENABLED` config

## Security
- NEVER commit .env or private keys
- Use separate hot wallet with limited funds
