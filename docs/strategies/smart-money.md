# Smart Money Strategy

The Smart Money strategy tracks on-chain wallet activity to identify informed traders ("smart money") and follow their positions. By monitoring wallets with strong historical track records, the strategy infers directional signals from their trading activity.

## How it works

1. **Identify smart wallets** -- track wallets with historically high win rates on Polymarket
2. **Monitor activity** -- watch for new positions opened by these wallets via on-chain data
3. **Aggregate signals** -- when multiple smart wallets agree on a direction, generate a consensus signal
4. **Follow with delay** -- enter positions after confirming consensus, with appropriate sizing

## Configuration

```toml
[strategies.smart_money]
enabled = false
min_wallets = 3
min_consensus = 0.7
max_position_size = 30.0
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable/disable the strategy |
| `min_wallets` | `3` | Minimum number of smart wallets that must agree |
| `min_consensus` | `0.7` | Minimum fraction of tracked wallets agreeing on direction |
| `max_position_size` | `30.0` | Maximum position size in USD |

## Target markets

All markets. Smart money signals are market-agnostic since they rely on trader behavior rather than market-specific features.

## Risk considerations

- Smart wallets may change behavior or stop being predictive over time
- On-chain data has latency -- by the time activity is detected, the edge may be gone
- Front-running risk if many participants track the same wallets
