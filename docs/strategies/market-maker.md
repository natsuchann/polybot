# Market Maker Strategy

The market maker strategy provides liquidity on Polymarket crypto epoch markets by placing bid and ask orders around the mid price. It earns the bid-ask spread while managing inventory risk through dynamic spread adjustment and forced reduction.

## Why crypto epochs?

Crypto epoch markets on Polymarket resolve every 60 seconds based on whether a cryptocurrency's price exceeds a threshold. These markets have several properties that make them ideal for market making:

- **High frequency**: new epochs create constant trading activity
- **Tight spreads**: competitive but sufficient for profitable quoting
- **Zero maker fees**: market makers pay no fees on crypto epochs
- **25% rebate**: makers earn a rebate on the counterparty's fees
- **Short duration**: positions are naturally closed at epoch resolution, limiting inventory risk

## Configuration

```toml
[strategies.market_maker]
enabled = true
spread_bps = 50          # Base spread in basis points (0.50%)
min_spread_bps = 20      # Minimum spread before quoting stops
inventory_limit = 0.3    # Maximum inventory as fraction of max_position
target_categories = ["Crypto"]
requires_fee_enabled = true
```

| Parameter | Paper | Production | Description |
|-----------|-------|------------|-------------|
| `spread_bps` | 50 | 40 | Base half-spread in basis points |
| `min_spread_bps` | 20 | 15 | Minimum spread floor |
| `inventory_limit` | 0.3 | 0.25 | Inventory limit as fraction of max position |

## How it works

### Quote generation

On each orderbook update, the strategy:

1. Computes the **mid price** from best bid and best ask
2. Calculates the **inventory ratio** (current position / max position)
3. Determines the **optimal spread** based on inventory level
4. Computes **orderbook imbalance** from top-5 bid/ask volume
5. Adjusts bid and ask prices with **inventory skew** and **imbalance skew**
6. Clamps prices to the valid (0, 1) range for prediction markets

### Spread calculation

The base spread widens as inventory grows beyond the warning threshold:

```
spread = base_spread_bps * (1.0 + max(0, inv_ratio - 0.25) * 4.0)
```

At 25% inventory utilization, the spread starts widening. At 30% it is 1.2x the base spread. At 40% (force-reduce), the strategy stops normal quoting entirely.

### Inventory management

Three thresholds control inventory behavior:

| Threshold | Ratio | Action |
|-----------|-------|--------|
| Warning | 25% | Log warning, begin spread widening |
| High | 30% | Wider spread to discourage same-direction fills |
| Force reduce | 40% | Cancel all quotes, place aggressive orders to reduce position |

When the inventory ratio exceeds 40%, the strategy enters **force-reduce mode**: it places a single aggressive order at the mid price on the opposite side of the current inventory to reduce exposure as quickly as possible.

### Imbalance skew

Orderbook imbalance is computed from the top 5 levels:

```
imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
```

Positive imbalance (more bid pressure) causes the strategy to raise both bid and ask slightly, leaning into demand. The adjustment magnitude is controlled by `imbalance_skew_factor` (default: 0.3).

### Inventory skew

When holding a long position, the strategy lowers the bid price (discouraging further buying) and lowers the ask price (encouraging selling). The reverse applies for short positions:

```rust
let mut inv_adj = inv_ratio * inventory_skew_factor * spread;
if position.quantity > Decimal::ZERO {
    inv_adj = -inv_adj;  // long: push bid/ask down to encourage selling
}
```

## Cancellation logic

The strategy cancels existing orders when they drift too far from the current mid price:

```rust
fn should_cancel(&self, order: &Order, current_book: &Orderbook) -> bool {
    let mid = self.mid_price(current_book);
    let distance = (order.price - mid).abs();
    let max_distance = Decimal::new(base_spread_bps as i64, 4) * dec!(2);
    distance > max_distance
}
```

Orders more than 2x the base spread away from mid are cancelled and replaced with fresh quotes.

## Position lifecycle

```mermaid
graph LR
    A["Orderbook<br/>Update"] --> B["Compute Mid"]
    B --> C{"Inventory<br/>Ratio?"}
    C -->|"< 40%"| D["Place Bid + Ask"]
    C -->|">= 40%"| E["Force Reduce"]
    D --> F["Fill"]
    E --> F
    F --> G["Update Position"]
    G --> H["Update Metrics"]
```

## Risk controls

- **Max position size**: orders are capped so total position never exceeds `max_position`
- **Price clamping**: bid and ask are always clamped to (0.01, 0.99)
- **Circuit breaker**: the bot-level circuit breaker halts all strategies including market maker
- **Epoch resolution**: crypto epochs resolve every 60 seconds, naturally closing positions
