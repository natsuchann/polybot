# Sub-Dollar Arbitrage

The sub-dollar strategy detects markets where the combined price of YES and NO tokens is less than $1.00, creating a risk-free arbitrage opportunity.

## How it works

On Polymarket, every binary market has two tokens: YES and NO. At resolution, exactly one pays out $1.00 and the other pays $0. Therefore, the fair combined price of YES + NO should always be exactly $1.00.

When YES + NO < $1.00, you can buy both sides and lock in a guaranteed profit equal to the gap:

```
Profit = $1.00 - YES_price - NO_price - fees
```

For example, if YES = $0.45 and NO = $0.50:

- Buy 100 YES at $0.45 = $45.00
- Buy 100 NO at $0.50 = $50.00
- Total cost: $95.00
- Guaranteed payout: $100.00
- Gross profit: $5.00 (minus fees)

## Fee considerations

The profitability of sub-dollar arb depends heavily on fees. Polymarket's fee formula is:

```
fee = quantity * 0.25 * price * (1 - price)^2
```

For the example above:

- Fee on YES (p=0.45): 100 * 0.25 * 0.45 * 0.55^2 = $3.40
- Fee on NO (p=0.50): 100 * 0.25 * 0.50 * 0.50^2 = $3.13
- Total fees: $6.53
- Net profit: $5.00 - $6.53 = **-$1.53 (loss)**

This is why the strategy strongly prefers **fee-free markets** (politics, economics, pop culture). On fee-free markets with the same prices, the full $5.00 profit is realized.

!!! warning "Fee-free market preference"
    The `prefer_fee_free = true` config setting prioritizes markets without fees. On fee-enabled markets, the gap must be large enough to overcome both legs' fees, which is rare.

## Configuration

```toml
[strategies.sub_dollar]
enabled = true
min_profit_bps = 10        # Minimum profit in basis points after fees
target_categories = []     # All categories (arb is pure math)
prefer_fee_free = true     # Prioritize fee-free markets
```

| Parameter | Paper | Production | Description |
|-----------|-------|------------|-------------|
| `min_profit_bps` | 10 | 15 | Minimum edge in basis points |

## Scanning logic

The strategy scans the full market universe on every price update:

1. For each market, check if `yes_price + no_price < 1.00`
2. Calculate the gap: `gap = 1.00 - yes_price - no_price`
3. Estimate fees for both legs (or zero for fee-free markets)
4. If `gap - total_fees > min_profit_bps / 10000`, emit a two-leg signal

The strategy returns an `ArbOpportunity` with two legs (buy YES and buy NO), which the bot executes atomically.

## Why it matters

Sub-dollar opportunities arise from:

- **Stale quotes**: one side of the book updates before the other
- **Low liquidity**: thin markets can have wide YES+NO gaps
- **Cross-market effects**: news events cause rapid price moves

These opportunities are typically short-lived (seconds to minutes) because other arbitrageurs close them. Speed matters: the Rust WebSocket provides low-latency price updates, and the strategy evaluates all markets on each tick.

## Signal structure

The strategy emits signals as `ArbOpportunity` objects:

```rust
ArbOpportunity {
    market_ids: vec!["0xtoken_yes", "0xtoken_no"],
    expected_profit: dec!(0.05),
    legs: vec![
        Order { market_id: "0xyes", side: Side::Buy, price: dec!(0.45), quantity: dec!(100) },
        Order { market_id: "0xno",  side: Side::Buy, price: dec!(0.50), quantity: dec!(100) },
    ],
    description: "Sub-dollar arb: YES+NO=0.95, gap=0.05",
}
```

Each leg is converted to a `Signal` with `strength=0.8` and executed through the standard pipeline.

## Execution considerations

- Both legs should be executed as close to simultaneously as possible
- If one leg fills and the other does not, you have directional exposure instead of arbitrage
- Paper mode simulates immediate fills, which overstates the strategy's profitability
- In live mode, consider using IOC (Immediate or Cancel) orders to avoid partial fills
