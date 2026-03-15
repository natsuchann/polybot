# NegRisk Arbitrage Strategy

The NegRisk Arbitrage strategy targets multi-outcome markets where the sum of all outcome prices deviates from $1.00. In a properly priced NegRisk market, outcome prices should sum to exactly $1.00 (minus fees). When they don't, an arbitrage opportunity exists.

## How it works

1. **Scan NegRisk markets** -- identify markets with multiple mutually exclusive outcomes
2. **Compute price sum** -- sum all outcome YES prices
3. **Detect mispricing** -- if the sum is significantly above or below $1.00, trade the spread
4. **Hedge all legs** -- buy all outcomes (if sum < $1.00) or sell all outcomes (if sum > $1.00)

## Configuration

```toml
[strategies.negrisk_arb]
enabled = false
min_profit_bps = 15
max_position_size = 50.0
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable/disable the strategy |
| `min_profit_bps` | `15` | Minimum profit in basis points after fees |
| `max_position_size` | `50.0` | Maximum position size per leg in USD |

## Target markets

NegRisk markets only -- these are multi-outcome markets on Polymarket where outcomes are mutually exclusive (e.g., "Who will win the election?" with multiple candidates).

## Risk considerations

- Execution risk across multiple legs -- partial fills leave unhedged exposure
- Fee structure affects profitability on thin margins
- Liquidity varies across outcomes; illiquid legs increase slippage
