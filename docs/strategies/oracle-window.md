# Oracle Window Strategy

The Oracle Window strategy exploits timing around market resolution events. When a market's resolution oracle publishes data, there is a brief window where the market price has not yet adjusted to reflect the outcome.

## How it works

1. **Monitor resolution events** -- track when resolution data is expected for active markets
2. **Detect early signals** -- identify when oracle data becomes available before market price adjusts
3. **Execute quickly** -- place orders in the brief window between oracle data availability and market price adjustment
4. **Exit on resolution** -- close positions as the market resolves

## Configuration

```toml
[strategies.oracle_window]
enabled = false
min_edge_bps = 50
max_position_size = 25.0
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable/disable the strategy |
| `min_edge_bps` | `50` | Minimum edge in basis points to trigger a trade |
| `max_position_size` | `25.0` | Maximum position size in USD |

## Target markets

All markets with oracle-based resolution. The strategy monitors resolution timing patterns across all categories.

## Risk considerations

- Window duration is very short -- latency matters
- False signals from oracle data that doesn't match expected format
- Market may already reflect the outcome if other participants are faster
