# Crate Architecture

Polybot is a pure Rust workspace consisting of eight crates. Each crate has a focused responsibility, and the dependency graph ensures clean separation between data ingestion, strategy logic, execution, and orchestration.

## Workspace overview

```mermaid
graph TB
    CORE["polybot-core<br/>Types, Config, Fees"]
    WS["polybot-ws<br/>WebSocket Clients"]
    EXEC["polybot-execution<br/>Order Engine"]
    DATA["polybot-data<br/>API Clients, Storage"]
    STRAT["polybot-strategy<br/>Strategies, ML, Risk"]
    BT["polybot-backtest<br/>Backtesting Engine"]
    BOT["polybot-bot<br/>Orchestrator Binary"]
    MCP["polybot-mcp<br/>MCP Server"]

    WS --> CORE
    EXEC --> CORE
    DATA --> CORE
    STRAT --> CORE
    STRAT --> DATA
    BT --> CORE
    BT --> STRAT
    BT --> DATA
    BOT --> CORE
    BOT --> WS
    BOT --> EXEC
    BOT --> DATA
    BOT --> STRAT
    BOT --> BT
    MCP --> EXEC
    MCP --> CORE
```

## Crate responsibilities

| Crate | Purpose |
|-------|---------|
| `polybot-core` | Shared types (`Market`, `Order`, `Position`, `Orderbook`), config parsing, fee formula, error types |
| `polybot-ws` | WebSocket clients for Polymarket CLOB and Binance spot with automatic reconnection |
| `polybot-execution` | Order lifecycle management (paper fills + live CLOB submission), EIP-712 signing, position tracking |
| `polybot-data` | 5 API clients, feature engineering, bulk collector, unified data loader, Parquet and ClickHouse storage |
| `polybot-strategy` | 10 trading strategies, 12 ML modules, risk management (circuit breaker, exposure, inventory, reconciliation), optimization (Kelly criterion), market selection (scorer, filter, universe, auto-discovery, scanner) |
| `polybot-backtest` | Backtesting engine, performance metrics (Sharpe, Sortino, drawdown, deflated Sharpe, CPCV), Monte Carlo simulation, walk-forward validation, optimizer (grid/random search), drift monitor (PSI + ADWIN) |
| `polybot-bot` | Main orchestrator binary, alerting (Discord/Telegram), Redis event bus, HTTP server (health/metrics/kill), tournament (shadow strategy Elo ranking) |
| `polybot-mcp` | Custom MCP server exposing trading tools for external orchestration |

## Dependency graph

The dependency graph follows a layered architecture:

**Foundation layer**: `polybot-core` provides shared types and configuration. Every other crate depends on it.

**Infrastructure layer**: `polybot-ws`, `polybot-execution`, and `polybot-data` provide I/O primitives -- WebSocket streaming, order execution, and data access respectively. These crates depend only on `polybot-core`.

**Intelligence layer**: `polybot-strategy` implements all trading strategies, ML modules, risk management, and market selection. It depends on `polybot-core` and `polybot-data` (for data access during feature engineering).

**Evaluation layer**: `polybot-backtest` depends on `polybot-strategy` (to run strategies), `polybot-data` (to load historical data), and `polybot-core` (for shared types).

**Orchestration layer**: `polybot-bot` ties everything together. It depends on all lower-layer crates to connect WebSocket streams, route data through strategies, enforce risk checks, and execute orders.

**External interface**: `polybot-mcp` exposes trading tools via the Model Context Protocol. It depends on `polybot-execution` and `polybot-core`.

## Data flow

The runtime data flow through the crates follows this sequence:

1. **Ingest** (`polybot-ws`): WebSocket clients receive orderbook updates, trades, and price ticks from Polymarket and Binance
2. **Normalize and store** (`polybot-data`): Raw wire formats are normalized into core types, written to ClickHouse, and published to Redis channels
3. **Route** (`polybot-bot`): The orchestrator receives events from Redis and dispatches to the appropriate strategies
4. **Analyze** (`polybot-strategy`): Strategies generate trading signals; ML modules provide regime detection, forecasting, and signal combination
5. **Risk check** (`polybot-strategy`): Signals pass through the circuit breaker, exposure limits, and inventory checks
6. **Execute** (`polybot-execution`): Valid orders are filled locally (paper mode) or submitted to the Polymarket CLOB API with EIP-712 signatures (live mode)
7. **Track** (`polybot-bot`): Positions, P&L, and metrics are updated and exposed via the HTTP server to Prometheus

## Inter-crate communication

Crates communicate through three mechanisms:

- **Direct function calls**: Most crate-to-crate interaction uses standard Rust function calls and trait implementations
- **Redis pub/sub** (`polybot-bot`): The orchestrator uses Redis as an event bus for decoupling WebSocket ingestion from strategy processing and for caching market state
- **Shared types** (`polybot-core`): All crates use the same `Market`, `Order`, `Position`, and `Orderbook` types, ensuring type safety across the entire pipeline

## Build and test

```bash
# Build all 8 crates
cargo build

# Test all crates (1,186 tests)
cargo test --workspace

# Lint
cargo clippy --workspace -- -D warnings

# Format
cargo fmt --all
```
