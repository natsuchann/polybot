# Testing

Polybot has 1,186 tests across all eight Rust crates. Tests are organized into unit tests (inline in source files) and integration tests (in the `tests/` directory).

## Running tests

```bash
# Run all tests
make test

# Run all tests directly
cargo test --workspace

# Run integration tests (requires running infrastructure)
make test-integration

# Run everything including integration
make test-all
```

### Individual crate tests

```bash
# Run a specific crate's tests
cargo test -p polybot-core
cargo test -p polybot-strategy
cargo test -p polybot-backtest

# Run a specific test by name
cargo test -p polybot-core test_fee_at_half

# Run tests with output
cargo test -p polybot-execution -- --nocapture
```

## Test structure

```
crates/
  polybot-core/src/        # Unit tests (inline in source files)
  polybot-ws/src/           # Unit tests
  polybot-execution/src/    # Unit tests
  polybot-data/src/         # Unit tests
  polybot-strategy/src/     # Unit tests
  polybot-backtest/src/     # Unit tests
  polybot-bot/src/          # Unit tests
  polybot-mcp/src/          # Unit tests
tests/                      # Integration tests (require Redis, ClickHouse, etc.)
```

### Rust test configuration

Rust tests are inline within source files using `#[cfg(test)]` modules. Each crate has its own test suite:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_fee_at_half() {
        let fee = calculate_fee(dec!(0.5), dec!(100));
        assert_eq!(fee, dec!(3.125));
    }

    #[tokio::test]
    async fn test_paper_fill() {
        let engine = paper_engine();
        let order = engine.place_order(...).await.unwrap();
        assert_eq!(order.status, OrderStatus::Filled);
    }
}
```

## Unit tests vs integration tests

### Unit tests

Unit tests run without external dependencies (no Redis, no ClickHouse, no network). They test individual functions and modules in isolation.

Examples:

- Fee calculation produces correct results
- Strategy generates signals for known inputs
- Circuit breaker triggers at the configured threshold
- Config loading merges base and override correctly
- ML module outputs are within expected ranges
- Backtest metrics compute correctly

```bash
# Run all unit tests
cargo test --workspace
```

### Integration tests

Integration tests require running infrastructure (start with `make docker-up`). They test interactions between components.

Examples:

- Redis pub/sub message delivery
- ClickHouse write and read round-trip
- End-to-end signal-to-order pipeline
- Health endpoint returns correct JSON

```bash
# Run integration tests (requires infrastructure)
make test-integration
```

## Writing new tests

### Rust unit test template

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_basic_case() {
        let result = my_function(dec!(0.5), dec!(100));
        assert_eq!(result, dec!(3.125));
    }

    #[test]
    fn test_edge_case_zero() {
        let result = my_function(dec!(0.0), dec!(100));
        assert_eq!(result, dec!(0.0));
    }

    #[tokio::test]
    async fn test_async_operation() {
        let engine = create_test_engine();
        let result = engine.do_something().await;
        assert!(result.is_ok());
    }
}
```

## Linting and formatting

Tests should also pass lint and format checks:

```bash
# Check formatting
cargo fmt --all -- --check

# Run linter
cargo clippy --workspace -- -D warnings

# Auto-fix formatting
cargo fmt --all
```

Rust linting uses `clippy` with `-D warnings` (all warnings are errors).

## Test coverage areas

| Crate | Test Focus | Count |
|-------|-----------|-------|
| `polybot-core` | Fee calculation, config parsing, type serialization | 60+ |
| `polybot-ws` | JSON deserialization, message classification, reconnection | 80+ |
| `polybot-execution` | Paper fills, position tracking, cancel logic, EIP-712 signing | 90+ |
| `polybot-data` | API clients, feature engineering, data loader, storage | 120+ |
| `polybot-strategy` | 10 strategies, 12 ML modules, risk management, market selection | 500+ |
| `polybot-backtest` | Metrics computation, Monte Carlo, walk-forward, optimizer | 200+ |
| `polybot-bot` | Orchestrator logic, alerting, HTTP endpoints, tournament | 100+ |
| `polybot-mcp` | MCP tool endpoints, request/response handling | 36+ |

## Makefile commands

```bash
make test              # cargo test --workspace
make test-integration  # cargo test --workspace -- --ignored
make test-all          # cargo test --workspace && cargo test --workspace -- --ignored
make lint              # cargo clippy --workspace -- -D warnings
make fmt               # cargo fmt --all
make fmt-check         # cargo fmt --all -- --check
```
