# Polybot — Autonomous Polymarket Trading Bot

## Overview
Focused FLB (Favorite-Longshot Bias) trading bot for Polymarket. 4 validated strategies with ML-gated signal pipeline, backtesting, and production monitoring. Fully written in Rust.

## IMPORTANT: Rust-Only Policy
**ALL code in this project MUST be written in Rust. No Python, no other languages.**
Never write Python code. Never suggest Python solutions. Always use Rust.

## Strategy Focus
**Only 4 strategies are approved. Do NOT add or re-enable others.**
1. **longshot_bias** — Primary. Sharpe 12.14 (tick sim), 7.67 (optimizer). Exploits favorite-longshot bias.
2. **correlation** — Sharpe 17.25. Cross-market correlation arbitrage.
3. **negrisk_arb** — Sharpe 9.34. Multi-outcome negative risk arbitrage.
4. **sub_dollar** — Sharpe 6.51. YES+NO sub-$1 pure math arbitrage.

All optimization and ML work should focus exclusively on these 4 strategies.

## Tech Stack
- **Rust** (everything): Strategies, backtesting, ML, data pipeline, bot orchestrator, execution, WebSocket clients
- **Infra**: Docker Compose (Redis, ClickHouse, Prometheus, Grafana)
- **Frontend**: SvelteKit 5 + Lightweight Charts (Apple-style light theme)
- **No GPU** — CPU-only

## Structure
```
crates/                  # Rust workspace (all active code)
  polybot-core/          # Shared types, config, errors, fee formula
  polybot-ws/            # WebSocket clients (Polymarket + Binance) with reconnection
  polybot-execution/     # Order engine (paper+live), EIP-712 signing, fees
  polybot-data/          # API clients, feature eng, collectors, loader, storage
  polybot-strategy/      # 4 strategies, ML pipeline (BayesianStacker, MAB, ADWIN), risk, optimization
  polybot-backtest/      # Tick simulator (streaming + in-memory), 4 signal generators, metrics, Monte Carlo, walk-forward
  polybot-bot/           # ML-gated orchestrator (signal_adapter, BayesianStacker gating, MAB), alerting, HTTP server, tournament
  polybot-mcp/           # Custom trading MCP server
frontend/                # SvelteKit 5 dashboard (served by bot HTTP server)
infra/                   # Docker Compose + Grafana dashboards + Dockerfiles
config/                  # TOML configuration (base/flb/production)
```

## Conventions
- Follow existing codebase patterns
- Conventional commits: `type(scope): description`
- Run `cargo test --workspace` before committing
- Rust: clippy for linting, tracing for logging
- Use `rust_decimal::Decimal` for prices (never f64)
- Fee formula (crypto): `fee = qty * p * 0.25 * (p * (1 - p))^2` — max 1.56% effective rate at p=0.50
- Collect ALL market data — never subset or filter unless specifically asked

## Build Commands
```bash
cargo build --release2
cargo test --workspace && cargo clippy --workspace
cd frontend && npm run build
```

## ML Pipeline (Signal → Execution)
1. **4 LiveSignalGenerators** run on every market each loop iteration
2. **Signals grouped by market** — conflicting directions (long + short) are dropped
3. **BayesianStacker** combines multi-strategy signals per market; gated at ML threshold
4. **Thompson Sampling MAB** selects best strategy, boosts its signals 1.3x
5. **ADWIN drift detection** monitors P&L; tightens ML gate +0.05 during drift
6. **Regime-aware Kelly sizing** — WR≥50%: 15%, WR≥40%: 8%, else 5% max
7. **Real P&L flows** through circuit breaker, tournament, MAB, BayesianStacker
8. **Tournament system** evaluates strategies via Elo ratings

## Safety Features
- Kill switch: `POST /api/kill` (with X-Kill-Token auth) or Ctrl+C
- Circuit breaker: consecutive losses (5), daily loss limit (10%), weekly loss limit (25%) → HALT
- ADWIN drift detection → tightens ML gate automatically
- Stale position cleanup each loop, trades capped at 10K entries
- Exposure limits: total portfolio caps, order validation (price [0,1], qty > 0)

## Environment Variables
See `.env` for all variables (never commit this file).
Required: POLYMARKET_PRIVATE_KEY (live only)
Optional: GROQ_API_KEY, DISCORD_WEBHOOK_URL, TELEGRAM_BOT_TOKEN

## Key Files
- `config/flb.toml` — FLB paper trading (primary config)
- `config/production.toml` — live trading overrides
- `config/base.toml` — default configuration
- `crates/polybot-bot/src/bot.rs` — main orchestrator (signals → ML gate → Kelly → execution → P&L)
- `crates/polybot-bot/src/signal_adapter.rs` — LiveStateAccumulator (REST → rolling state)
- `crates/polybot-backtest/src/signal_generator.rs` — 4 LiveSignalGenerator implementations
- `crates/polybot-strategy/src/strategy/` — 4 strategy implementations
- `crates/polybot-execution/src/engine.rs` — order execution (paper + live)
- `frontend/src/` — SvelteKit 5 dashboard

## Autonomous Mode
When running autonomously, follow this loop:

### Workflow
1. Run `cargo test --workspace` — fix any failures
2. Run `cargo clippy --workspace` — fix any warnings
3. Identify one improvement area (strategy logic, ML pipeline, execution engine, config, tests)
4. Implement the improvement with minimal changes
5. Run tests + clippy again to verify
6. If all green, commit with descriptive message
7. Repeat from step 1

### Boundaries
- NEVER push to remote — only commit locally
- NEVER delete data files, parquet files, or backtest results
- NEVER modify .env or production secrets
- NEVER add new strategies beyond the 4 approved (longshot_bias, sub_dollar, negrisk_arb, correlation)
- NEVER add Python or non-Rust code
- Always run tests before and after changes
- Keep commits small and focused (one improvement per commit)

### Change Logging
- After each commit, save a memory summarizing what was changed, why, and the test results
- Use memory type `project` with a descriptive name (e.g., `autonomous_session_YYYY-MM-DD.md`)
- Each memory entry should include: what was changed, why, files modified, test/clippy pass status, and commit hash
- At the end of a session, update the memory with a summary of all changes made during that session
- If a change is reverted or a different approach is taken, document why

### Optimization Priorities (in order)
1. Fix bugs that would affect live trading
2. Improve strategy parameters for the degraded regime (post-Nov 2025)
3. Harden the execution engine (fee accuracy, fill tracking, position reconciliation)
4. Improve ML pipeline (BayesianStacker learning, MAB convergence, ADWIN calibration)
5. Add missing tests for edge cases
6. Remove dead code and obsolete references
7. Improve frontend accuracy and UX

## Deployment
```bash
# Paper trading (recommended first)
cargo run --release --bin polybot -- -c config/flb.toml
# Dashboard at http://localhost:8080

# Live trading
cargo run --release --bin polybot -- -c config/production.toml
```
