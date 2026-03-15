# Writing Custom Strategies

This guide walks through adding a new trading strategy to Polybot. The process involves implementing the strategy module, registering it in the crate, adding configuration, and wiring it into the bot orchestrator.

## Step 1: Create the strategy module

Create a new Rust file in `crates/polybot-strategy/src/strategies/`:

```rust
// crates/polybot-strategy/src/strategies/my_strategy.rs
//! My custom trading strategy.

use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use tracing::info;

use polybot_core::{Market, Signal, SignalDirection};

pub struct MyStrategy {
    min_edge: Decimal,
}

impl MyStrategy {
    pub fn new(min_edge: Decimal) -> Self {
        Self { min_edge }
    }

    /// Evaluate markets and return trading signals.
    pub fn evaluate(&self, markets: &[Market]) -> Vec<Signal> {
        let mut signals = Vec::new();

        for market in markets {
            let edge = self.calculate_edge(market);
            if edge < self.min_edge {
                continue;
            }

            let direction = SignalDirection::Long; // or Short based on your logic
            let signal = Signal {
                direction,
                strength: (edge / dec!(0.20)).min(Decimal::ONE), // normalize to 0-1
                price: market.yes_price,
                quantity: dec!(10),
                market_id: market.id.clone(),
                strategy: "my_strategy".to_string(),
                metadata: Some(format!("edge={}", edge)),
            };
            signals.push(signal);
            info!(
                market_id = %market.id,
                edge = %edge,
                "my_strategy.signal"
            );
        }

        signals
    }

    fn calculate_edge(&self, market: &Market) -> Decimal {
        // Implement your edge detection logic here
        Decimal::ZERO
    }
}
```

### Key requirements

- Use `rust_decimal::Decimal` for all prices and quantities (never `f64`)
- Return `Signal` structs from `polybot-core`
- Use `tracing` for logging
- Set `strategy: "my_strategy"` on all signals (must match the config key)

## Step 2: Register in the strategies module

Add your strategy to the module in `crates/polybot-strategy/src/strategies/mod.rs`:

```rust
pub mod my_strategy;

pub use my_strategy::MyStrategy;
```

## Step 3: Add configuration

Add a configuration section to `config/base.toml`:

```toml
[strategies.my_strategy]
enabled = false
min_edge = 0.05
target_categories = []     # Empty = all categories
# Add any strategy-specific parameters here
```

Then enable it in `config/paper.toml` for testing:

```toml
[strategies.my_strategy]
enabled = true
min_edge = 0.03  # Lower threshold for paper testing
```

## Step 4: Wire into the orchestrator

Add the strategy initialization and event handling in `crates/polybot-bot/src/orchestrator.rs`:

### Initialize in strategy setup

```rust
if config.strategies.get("my_strategy").map_or(false, |c| c.enabled) {
    let my_cfg = &config.strategies["my_strategy"];
    let strategy = MyStrategy::new(my_cfg.min_edge);
    strategies.insert("my_strategy".to_string(), Box::new(strategy));
}
```

### Handle events

Wire your strategy into the appropriate event handler. Most strategies process price updates:

```rust
if let Some(strategy) = strategies.get("my_strategy") {
    match strategy.evaluate(&markets) {
        Ok(signals) => {
            for signal in signals {
                self.execute_signal(signal).await?;
            }
        }
        Err(e) => {
            tracing::error!(error = %e, "my_strategy evaluation failed");
        }
    }
}
```

## Step 5: Write tests

Create unit tests inline in the strategy module:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    fn make_market(yes_price: Decimal, no_price: Decimal) -> Market {
        Market {
            id: "test-1".to_string(),
            question: "Test market?".to_string(),
            yes_price,
            no_price,
            ..Default::default()
        }
    }

    #[test]
    fn test_no_signals_when_no_edge() {
        let strategy = MyStrategy::new(dec!(0.05));
        let markets = vec![make_market(dec!(0.50), dec!(0.50))];
        let signals = strategy.evaluate(&markets);
        assert!(signals.is_empty());
    }

    #[test]
    fn test_signal_when_edge_detected() {
        let strategy = MyStrategy::new(dec!(0.01));
        let markets = vec![make_market(dec!(0.30), dec!(0.50))];
        let signals = strategy.evaluate(&markets);
        for signal in &signals {
            assert_eq!(signal.strategy, "my_strategy");
            assert!(signal.price > Decimal::ZERO);
        }
    }

    #[test]
    fn test_strategy_name_in_signals() {
        let strategy = MyStrategy::new(Decimal::ZERO);
        let markets = vec![make_market(dec!(0.50), dec!(0.50))];
        let signals = strategy.evaluate(&markets);
        for signal in &signals {
            assert_eq!(signal.strategy, "my_strategy");
        }
    }
}
```

Run your tests:

```bash
cargo test -p polybot-strategy test_my_strategy
```

## Strategy interface patterns

Looking at existing strategies, there are three common patterns:

### Single-market evaluator

Used by Late Window and AI Arb -- evaluates one market at a time:

```rust
fn evaluate(&self, data: &WindowData) -> Option<Signal> {
    // Return a signal or None
}
```

### Multi-market scanner

Used by Sub-Dollar and Correlation -- scans the full market universe:

```rust
fn scan(&self, markets: &[Market]) -> Vec<ArbOpportunity> {
    // Return a list of arbitrage opportunities
}
```

### Orderbook-driven quoter

Used by Market Maker -- generates quotes based on orderbook state:

```rust
fn generate_quotes(&self, orderbook: &Orderbook, position: &Position, config: &StrategyConfig) -> Vec<Order> {
    // Return bid and ask orders
}
```

Choose the pattern that best fits your strategy's logic.

## Checklist

- [ ] Create `crates/polybot-strategy/src/strategies/my_strategy.rs` with strategy struct
- [ ] Add to `crates/polybot-strategy/src/strategies/mod.rs` exports
- [ ] Add `[strategies.my_strategy]` section to `config/base.toml`
- [ ] Enable in `config/paper.toml` for testing
- [ ] Wire into the orchestrator in `crates/polybot-bot/`
- [ ] Write unit tests inline in the module
- [ ] Run `cargo test --workspace` to verify nothing is broken
- [ ] Paper trade to validate signal quality before enabling in production
