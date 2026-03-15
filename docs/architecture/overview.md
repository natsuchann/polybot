# Architecture Overview

Polybot is a pure Rust system consisting of eight crates. The crates handle the full pipeline from real-time WebSocket streaming and data normalization through strategy evaluation, risk management, and order execution. Redis serves as an event bus for decoupling components; ClickHouse stores time-series data.

## System diagram

```mermaid
graph TB
    subgraph External["External Services"]
        PM_WS["Polymarket WebSocket"]
        BN_WS["Binance WebSocket"]
        PM_CLOB["Polymarket CLOB API"]
        LLM["LLM APIs<br/>(Groq / Cerebras)"]
        Ollama["Ollama (local)"]
    end

    subgraph Rust["Rust Workspace"]
        WS["polybot-ws<br/>WebSocket Clients"]
        EXEC["polybot-execution<br/>Order Engine + Signing"]
        DATA["polybot-data<br/>API Clients + Storage"]
        STRAT["polybot-strategy<br/>10 Strategies + 12 ML Modules"]
        BT["polybot-backtest<br/>Backtesting Engine"]
        BOT["polybot-bot<br/>Orchestrator"]
        MCP["polybot-mcp<br/>MCP Server"]
    end

    subgraph EventBus["Redis"]
        R_OB["polybot:orderbook"]
        R_TR["polybot:trades"]
        R_PR["polybot:prices"]
        R_BN["polybot:binance"]
        R_OR["polybot:orders"]
    end

    subgraph Infra["Infrastructure"]
        Redis[("Redis")]
        CH[("ClickHouse")]
        Prom["Prometheus"]
        Graf["Grafana"]
    end

    PM_WS --> WS
    BN_WS --> WS
    WS --> DATA
    DATA --> R_OB & R_TR & R_PR & R_BN
    R_OB & R_TR & R_PR --> BOT
    BOT --> STRAT
    STRAT --> BOT
    BOT --> EXEC
    EXEC --> PM_CLOB
    LLM --> STRAT
    Ollama --> STRAT
    DATA --> CH
    BOT --> Prom
    Prom --> Graf
    MCP --> EXEC
```

## Component responsibilities

| Crate | Responsibility |
|-------|---------------|
| `polybot-core` | Shared types (`Market`, `Order`, `Position`, `Orderbook`), config parsing, fee formula, error types |
| `polybot-ws` | WebSocket clients for Polymarket CLOB and Binance spot, with automatic reconnection and exponential backoff |
| `polybot-execution` | Order lifecycle management (paper fills and live CLOB submission), EIP-712 signing, position tracking |
| `polybot-data` | 5 API clients, feature engineering, bulk collector, unified data loader, Parquet and ClickHouse storage |
| `polybot-strategy` | 10 trading strategies, 12 ML modules, risk management (circuit breaker, exposure, inventory, reconciliation), optimization (Kelly criterion), market selection |
| `polybot-backtest` | Backtesting engine, performance metrics (Sharpe, Sortino, drawdown, deflated Sharpe, CPCV), Monte Carlo simulation, walk-forward validation, optimizer, drift monitor |
| `polybot-bot` | Main orchestrator binary, alerting (Discord/Telegram), Redis event bus, HTTP server (health/metrics/kill), tournament (shadow strategy Elo ranking) |
| `polybot-mcp` | MCP (Model Context Protocol) server exposing 5 trading tools for external orchestration |

## Data flow

The execution pipeline follows a strict sequence:

1. **Ingest**: WebSocket clients (`polybot-ws`) receive orderbook updates, trades, and price ticks from Polymarket and Binance
2. **Normalize**: `polybot-data` normalizes wire formats into core types and writes to ClickHouse
3. **Publish**: Normalized data is published to Redis channels (`polybot:orderbook`, `polybot:trades`, `polybot:prices`)
4. **Route**: The orchestrator (`polybot-bot`) receives events from Redis and dispatches to relevant strategies
5. **Analyze**: Strategies (`polybot-strategy`) generate trading signals, informed by ML modules (HMM regime detection, Kalman filtering, signal combination, etc.)
6. **Risk check**: Signals pass through exposure limits, circuit breaker validation, and inventory checks
7. **Execute**: Valid orders are routed to the execution engine (`polybot-execution`) -- paper mode simulates fills; live mode submits to the Polymarket CLOB API with EIP-712 signatures
8. **Track**: Positions, P&L, and metrics are updated and exposed to Prometheus via the HTTP server

## Key design decisions

### Why Rust for everything?

Rust provides sub-millisecond WebSocket processing, zero-cost abstractions for the order book, and memory safety for the execution engine. By implementing strategies, ML modules, and backtesting in Rust as well, the entire pipeline runs in a single process with no serialization overhead, no inter-process communication latency, and no GC pauses. The ML modules use pure Rust implementations (Baum-Welch for HMM, SGD for logistic regression, ADWIN for drift detection) and HTTP calls for LLM inference.

### Why Redis as the event bus?

Redis pub/sub provides a fast, well-understood message bus for decoupling WebSocket ingestion from strategy processing. It also serves as a cache for market state. Redis adds less than 1ms of latency per message.

### Why ClickHouse?

ClickHouse is optimized for time-series analytics. It handles the high write throughput from WebSocket streaming and enables fast analytical queries for backtesting and strategy evaluation. Column-oriented storage compresses market data efficiently.

### Decimal precision

All prices and quantities use `rust_decimal::Decimal` -- never floating point. This prevents rounding errors in fee calculations and P&L tracking. The fee formula `fee = qty * 0.25 * p * (1 - p)^2` is sensitive to precision at extreme prices (near 0 or 1).
