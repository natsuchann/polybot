# Rust Crates

Polybot's Rust workspace consists of eight crates, each with a focused responsibility. The workspace is configured in the root `Cargo.toml` with shared dependencies and the 2024 edition.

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

All crates depend on `polybot-core` for shared types. `polybot-bot` is the top-level orchestrator that depends on all lower-layer crates. `polybot-mcp` additionally depends on `polybot-execution` to expose trading tools.

## polybot-core

**Path**: `crates/polybot-core/`

**Purpose**: Shared types, configuration, error handling, and the fee formula. This is the foundation crate that all other crates depend on.

### Key types

```rust
pub struct Market {
    pub id: String,
    pub condition_id: String,
    pub question: String,
    pub outcome_yes_token: String,
    pub outcome_no_token: String,
    pub active: bool,
}

pub struct Order {
    pub id: Uuid,
    pub market_id: String,
    pub side: OrderSide,
    pub order_type: OrderType,
    pub price: Decimal,
    pub quantity: Decimal,
    pub status: OrderStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

pub struct Orderbook {
    pub market_id: String,
    pub bids: Vec<OrderbookLevel>,
    pub asks: Vec<OrderbookLevel>,
    pub timestamp: DateTime<Utc>,
}
```

### Fee formula

The fee formula is implemented in `types.rs`:

```rust
pub fn calculate_fee(price: Decimal, quantity: Decimal) -> Decimal {
    let one = Decimal::ONE;
    let quarter = Decimal::new(25, 2); // 0.25
    let complement = one - price;
    let complement_sq = complement * complement;
    quantity * quarter * price * complement_sq
}
```

A second implementation in `polybot-execution/src/fees.rs` adds a configurable `fee_rate_bps` parameter for markets with non-standard fee rates.

### Config

The `Config` struct parsed from TOML provides runtime configuration to all crates:

```rust
pub struct Config {
    pub trading_mode: String,     // "paper" or "live"
    pub redis_url: String,
    pub clickhouse_url: String,
    // ... other fields
}
```

### Dependencies

- `rust_decimal` -- arbitrary precision decimal arithmetic
- `serde` / `serde_json` -- serialization
- `chrono` -- timestamps
- `uuid` -- order IDs
- `thiserror` -- error type definitions

## polybot-ws

**Path**: `crates/polybot-ws/`

**Purpose**: WebSocket clients for Polymarket CLOB and Binance spot markets.

### Polymarket client

The `PolymarketWsClient` connects to `wss://ws-subscriptions-clob.polymarket.com/ws/market` and provides:

- **Connection**: `connect()` and `connect_with_retry()` (exponential backoff, max 10 attempts)
- **Subscription**: `subscribe_orderbook(token_id)` sends subscription messages
- **Message parsing**: `next_message()` reads and classifies incoming messages
- **Ping/pong**: automatic keepalive handling
- **Reconnection**: detects disconnects and supports retry logic

Message types:

```rust
pub enum PolymarketMessage {
    OrderbookUpdate(WsOrderbookUpdate),  // Bids/asks present
    TradeUpdate(WsTradeUpdate),          // Price/size present
    Unknown(String),                      // Unrecognized format
}
```

### Binance client

A separate client (`binance.rs`) connects to Binance spot WebSocket for real-time crypto prices, used by the late-window strategy as a reference price source.

### Dependencies

- `tokio-tungstenite` -- async WebSocket client
- `futures-util` -- stream processing
- `polybot-core` -- shared types

## polybot-execution

**Path**: `crates/polybot-execution/`

**Purpose**: Order lifecycle management for both paper and live trading.

### Execution engine

The `ExecutionEngine` manages orders and positions:

```rust
pub struct ExecutionEngine {
    config: Config,
    open_orders: Arc<DashMap<String, Order>>,
    positions: Arc<DashMap<String, Position>>,
    clob_base_url: String,
    http: reqwest::Client,
    private_key: Option<String>,
}
```

Key methods:

- `place_order()` -- routes to paper fill or live submit based on mode
- `cancel_order()` -- removes from tracking (paper) or sends DELETE to CLOB (live)
- `cancel_all()` -- cancels all open orders (used by kill switch)
- `get_positions()` / `get_open_orders()` -- state snapshots

### Paper mode

In paper mode, orders are filled immediately at the requested price. The engine updates its internal position tracking (weighted average entry price, quantity).

### Live mode

In live mode, orders are:

1. Signed using EIP-712 (via `signing.rs`)
2. Submitted to the Polymarket CLOB API as POST requests
3. Tracked as open orders until filled or cancelled

### EIP-712 signing

The `signing` module handles Polymarket's EIP-712 order signing:

```rust
pub struct SignableOrder {
    pub salt: U256,
    pub maker: Address,
    pub signer: Address,
    pub taker: Address,
    pub token_id: U256,
    pub maker_amount: U256,
    pub taker_amount: U256,
    pub expiration: U256,
    pub nonce: U256,
    pub fee_rate_bps: U256,
    pub side: OrderSide,
    pub signature_type: SignatureType,
}
```

Amounts are scaled to 6 decimal places (USDC has 6 decimals: 1.0 USDC = 1,000,000).

### Dependencies

- `reqwest` -- HTTP client for CLOB API
- `alloy` -- Ethereum primitives and EIP-712 signing
- `dashmap` -- concurrent hash map for thread-safe order/position tracking

## polybot-data

**Path**: `crates/polybot-data/`

**Purpose**: API clients, feature engineering, bulk data collection, unified data loader, and Parquet/ClickHouse storage.

### API clients

Five API clients provide access to market data:

- Polymarket CLOB REST API
- Polymarket Gamma API
- Binance spot REST API
- The Graph subgraph (resolution data)
- FRED (Federal Reserve Economic Data)

### Feature engineering

The feature engineering module computes derived features from raw market data for use by ML modules and strategies.

### Data loader

The unified `DataLoader` automatically selects the best available data source (local Parquet, poly_data, pmxt, kaggle) and provides a consistent interface for loading markets, trades, orderbooks, prices, and resolution data.

### Bulk collector

The `BulkCollector` fetches current market state from Polymarket's REST API with streaming batch writes to Parquet files.

### Redis bridge

The `RedisPublisher` publishes normalized market data to Redis channels for consumption by the orchestrator:

```rust
pub struct RedisPublisher {
    conn: redis::aio::MultiplexedConnection,
}
// Channels: polybot:orderbook, polybot:trades, polybot:prices, polybot:binance
```

### ClickHouse storage

The `storage` module writes normalized data to ClickHouse using the `clickhouse` crate's inserter for high-throughput streaming writes.

### Dependencies

- `redis` -- async Redis client
- `clickhouse` -- ClickHouse client with inserter
- `reqwest` -- HTTP client for API access
- `polars` -- DataFrame operations for Parquet I/O

## polybot-strategy

**Path**: `crates/polybot-strategy/`

**Purpose**: All trading strategies, ML modules, risk management, optimization, and market selection.

### Strategies (10)

| Strategy | Description |
|----------|-------------|
| `market_maker` | Inventory-aware quoting on crypto epochs |
| `sub_dollar` | YES + NO < $1 arbitrage |
| `correlation` | Implication graph multi-leg arbitrage |
| `late_window` | Epoch final-seconds delta strategy |
| `cross_platform` | Polymarket vs Kalshi divergence |
| `ai_arb` | LLM ensemble probability estimation |
| `negrisk_arb` | Multi-outcome sum arbitrage on NegRisk markets |
| `longshot_bias` | Systematic NO-selling on biased categories |
| `oracle_window` | Oracle resolution timing exploitation |
| `smart_money` | On-chain wallet consensus tracking |

### ML modules (12)

| Module | Description |
|--------|-------------|
| `hmm_regime` | Gaussian HMM with Baum-Welch for regime detection |
| `sgd_logistic` | SGD logistic regression from scratch |
| `adwin` | ADWIN drift detection |
| `kalman` | 2x2 Kalman filter |
| `hawkes` | Hawkes process for event clustering |
| `online_learner` | Streaming ML pipeline |
| `llm_ensemble` | Multi-provider LLM inference (Groq, Ollama, Cerebras) |
| `sentiment` | HTTP sentiment providers |
| `price_forecast` | SMA + external price forecasting |
| `signal_combiner` | Bayesian stacking for signal combination |
| `mab` | Thompson Sampling multi-armed bandit |
| `sac_agent` | SAC reinforcement learning placeholder |

### Risk management

- **Circuit breaker**: state machine (CONTINUE / PAUSE / HALT / SHUTDOWN) triggered by consecutive losses or daily/weekly loss limits
- **Exposure manager**: per-strategy and total portfolio exposure caps
- **Inventory manager**: position concentration limits with force-reduce thresholds
- **Reconciliation**: periodic comparison of local vs API position state (live mode)

### Optimization

- **Kelly criterion**: half-Kelly capital allocation across strategies
- **Market selection**: scorer, filter, universe manager, auto-discovery, scanner

### Dependencies

- `polybot-core` -- shared types
- `polybot-data` -- data access for feature engineering

## polybot-backtest

**Path**: `crates/polybot-backtest/`

**Purpose**: Backtesting engine with comprehensive performance evaluation.

### Components

- **Backtesting engine**: replays historical data through strategies with realistic fee calculation
- **Metrics**: Sharpe ratio, Sortino ratio, max drawdown, deflated Sharpe ratio, CPCV (combinatorially purged cross-validation)
- **Monte Carlo**: simulation for confidence intervals on strategy performance
- **Walk-forward**: sequential train/test validation to prevent overfitting
- **Optimizer**: grid search and random search for hyperparameter tuning
- **Drift monitor**: PSI (Population Stability Index) and ADWIN for detecting distribution shifts

### Dependencies

- `polybot-core` -- shared types
- `polybot-strategy` -- strategy implementations
- `polybot-data` -- historical data loading

## polybot-bot

**Path**: `crates/polybot-bot/`

**Purpose**: Main orchestrator binary that ties all components together.

### Components

- **Orchestrator**: routes market data to strategies, enforces risk checks, manages execution
- **Alerting**: Discord and Telegram notifications for critical events
- **Redis bridge**: event bus for decoupling WebSocket ingestion from strategy processing
- **HTTP server**: health check, Prometheus metrics, and kill switch endpoints
- **Tournament**: shadow strategy Elo ranking system for comparing strategy variants

### Dependencies

- All lower-layer crates (`polybot-core`, `polybot-ws`, `polybot-execution`, `polybot-data`, `polybot-strategy`, `polybot-backtest`)

## polybot-mcp

**Path**: `crates/polybot-mcp/`

**Purpose**: Model Context Protocol (MCP) server that exposes trading tools for external orchestration.

### Architecture

The MCP server runs as a standalone binary (`src/main.rs`) that connects to the execution engine and exposes 5 tools:

```rust
// src/server.rs
// Tools: place_order, cancel_order, get_positions, get_orders, market_info
```

This allows external systems (including Claude and other AI agents) to interact with Polybot's trading capabilities through the MCP protocol.

### Dependencies

- `polybot-execution` -- order execution
- `polybot-core` -- shared types

## Workspace configuration

All crates share common settings via `[workspace.package]` and `[workspace.dependencies]`:

```toml
[workspace.package]
version = "0.1.0"
edition = "2024"
license = "MIT"

[workspace.dependencies]
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
redis = { version = "1", features = ["tokio-comp", "aio"] }
rust_decimal = { version = "1", features = ["serde-with-str"] }
reqwest = { version = "0.12", features = ["json"] }
# ... more shared dependencies
```

## Building and testing

```bash
# Build all crates
cargo build

# Test all crates (1,186 tests)
cargo test --workspace

# Test a specific crate
cargo test -p polybot-core

# Lint all crates
cargo clippy --workspace -- -D warnings

# Format all crates
cargo fmt --all
```
