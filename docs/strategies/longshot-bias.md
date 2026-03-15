# Longshot Bias Strategy

The Longshot Bias strategy systematically sells NO on outcomes that are overpriced due to the well-documented longshot bias -- the tendency for bettors to overprice low-probability events.

## How it works

1. **Identify longshot outcomes** -- find outcomes priced at low probabilities (e.g., < 15%)
2. **Assess bias** -- compare market-implied probability against a fair-value estimate
3. **Sell NO** -- when longshot bias is detected, sell NO tokens (equivalent to betting the outcome won't happen)
4. **Manage portfolio** -- diversify across many uncorrelated longshot positions to reduce variance

## Configuration

```toml
[strategies.longshot_bias]
enabled = false
max_probability = 0.15
min_edge_bps = 30
max_position_size = 20.0
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable/disable the strategy |
| `max_probability` | `0.15` | Maximum market probability to consider (targets low-probability outcomes) |
| `min_edge_bps` | `30` | Minimum edge in basis points to trigger a trade |
| `max_position_size` | `20.0` | Maximum position size in USD per market |

## Target markets

Entertainment and world events categories, where longshot bias is most pronounced. Excludes crypto markets (price-based resolution is less subject to behavioral biases).

## Risk considerations

- Individual longshots can resolve YES, causing full position loss
- Requires diversification across many markets to realize the statistical edge
- Liquidity in longshot outcomes is often thin
