# Correlation Arbitrage

The correlation strategy identifies logical relationships between prediction markets and detects when prices violate these relationships. It constructs an implication graph and executes multi-leg arbitrage when mispricing is found.

## How it works

Many prediction markets are logically connected. For example:

- "Will Party X win the election?" implies "Will Party X's candidate win their state?"
- "Will Team A win the tournament?" implies "Will Team A win their semifinal?"
- "Will BTC exceed $100k by March?" is implied by "Will BTC exceed $100k by February?"

When market prices violate these logical relationships, an arbitrage opportunity exists.

## Implication graph

The strategy builds a directed graph where nodes are markets and edges represent logical implications:

```mermaid
graph TD
    A["Party X wins election<br/>p = 0.60"] --> B["Party X wins State A<br/>p = 0.45"]
    A --> C["Party X wins State B<br/>p = 0.55"]
    D["BTC > $100k by March<br/>p = 0.40"] --> E["BTC > $100k by Feb<br/>p = 0.50"]
```

### Violation detection

An implication A --> B means P(A) <= P(B). If the market prices show P(A) > P(B), there is a mispricing.

In the BTC example above:

- P(BTC > $100k by March) = 0.40
- P(BTC > $100k by February) = 0.50
- This is consistent: a shorter deadline should have lower or equal probability

But if the prices were reversed (March = 0.50, February = 0.40), the strategy would detect the violation because if BTC exceeds $100k by February, it must also exceed $100k by March.

### Edge construction

Edges are constructed from:

- **Event groups**: markets within the same event that have logical relationships
- **Temporal ordering**: markets with the same question but different deadlines
- **Category links**: cross-category implications (e.g., election outcome implies policy changes)

## Arbitrage execution

When a violation is detected, the strategy constructs a multi-leg trade:

1. **Buy the underpriced side** of the implication
2. **Sell the overpriced side** of the implication
3. Calculate the expected profit as the price difference minus fees

```rust
ArbOpportunity {
    market_ids: vec!["0xmarket_a", "0xmarket_b"],
    expected_profit: dec!(0.08),
    legs: vec![
        Order { market_id: "0xa", side: Side::Buy,  price: dec!(0.40), quantity: dec!(50) },
        Order { market_id: "0xb", side: Side::Sell, price: dec!(0.50), quantity: dec!(50) },
    ],
    description: "Implication violation: A implies B but P(A) > P(B)",
}
```

## Configuration

```toml
[strategies.correlation]
enabled = true
min_edge_pct = 5.0         # Minimum mispricing edge in percent
target_categories = []     # Empty = all categories
```

| Parameter | Paper | Production | Description |
|-----------|-------|------------|-------------|
| `min_edge_pct` | 5.0 | 7.0 | Minimum edge before trading (higher in prod for safety) |

## Target markets

The correlation strategy works across all market categories but is strongest on:

- **Politics**: elections, primaries, and policy votes have many logical dependencies
- **Sports**: tournament brackets create clear implication chains
- **Economics**: GDP, inflation, and employment targets are interrelated

Crypto epoch markets are independent of each other (each resolves on a different price threshold), so they produce fewer correlation arbitrage opportunities.

## Challenges

### Graph maintenance

The implication graph must be updated as new markets are created and existing markets resolve. Stale edges (pointing to resolved markets) must be pruned.

### Multi-leg execution risk

Like sub-dollar arbitrage, correlation arbitrage requires executing multiple legs simultaneously. Partial fills on one leg without the other create unwanted directional exposure.

### Edge estimation

Not all logical relationships are absolute. "Soft" implications (A makes B more likely but does not guarantee it) require different edge thresholds than "hard" implications (A logically entails B).

### Slippage

In thin markets, the available liquidity at the quoted price may not be enough to fill the desired quantity. The strategy checks orderbook depth before sizing trades.

## Signal flow

```mermaid
graph LR
    PRICES["Price Update"] --> SCAN["Scan Implication Graph"]
    SCAN --> DETECT["Detect Violations"]
    DETECT --> FILTER["Filter by min_edge"]
    FILTER --> SIZE["Size Legs"]
    SIZE --> SIGNAL["Emit ArbOpportunity"]
    SIGNAL --> EXEC["Execute Both Legs"]
```

Each leg is converted to a `Signal` with `strength=0.7` and processed through the standard risk check pipeline.
