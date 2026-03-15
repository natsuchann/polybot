# Late Window Strategy

The late window strategy exploits price movements in the final seconds of Polymarket crypto epochs by using Binance spot data as a leading indicator.

## How crypto epochs work

Crypto epoch markets on Polymarket resolve based on whether a cryptocurrency's price exceeds a specific threshold at the end of a fixed window (typically 60 seconds). For example:

> "Will BTC be above $97,500 at 14:05:00 UTC?"

The market opens at 14:04:00 and resolves at 14:05:00. During this 60-second window, traders buy YES or NO based on their prediction of where the crypto price will be at resolution.

## The edge

Polymarket epoch prices are determined by orderbook supply and demand. Binance spot prices update continuously with much higher liquidity and faster price discovery. In the final seconds of an epoch, the Binance spot price provides a strong signal about resolution probability that the Polymarket orderbook has not yet fully incorporated.

The late window strategy:

1. Monitors the Binance spot price delta from the epoch open price
2. In the final N seconds (configurable), compares the delta to the current Polymarket epoch price
3. If the delta exceeds a threshold, places a directional trade

## Configuration

```toml
[strategies.late_window]
enabled = true
delta_threshold = 0.10        # Minimum Binance delta to trigger trade
high_confidence_delta = 0.15  # Delta for high-confidence trades
window_seconds = 30           # Only trade in the last N seconds
target_categories = ["Crypto"]
```

| Parameter | Paper | Production | Description |
|-----------|-------|------------|-------------|
| `delta_threshold` | 0.10 | 0.12 | Minimum delta to trigger a trade |
| `high_confidence_delta` | 0.15 | 0.18 | Delta for maximum position size |
| `window_seconds` | 30 | 20 | Only trade in the final N seconds |

!!! note "Production tightening"
    Production uses higher thresholds and a shorter window (20s vs 30s) to reduce false signals and ensure the delta signal is strong before committing capital.

## Signal evaluation

The strategy receives `WindowData` objects containing:

```rust
pub struct WindowData {
    pub current_price: Decimal,         // Current Polymarket epoch price
    pub open_price: Decimal,            // Epoch opening price
    pub remaining_seconds: f64,         // Seconds until resolution
    pub epoch_duration_seconds: f64,    // Total epoch duration (default 60s)
    pub volume: Decimal,                // Trading volume this epoch
    pub market_id: String,
}
```

The evaluation logic:

1. **Check window**: only evaluate when `remaining_seconds <= window_seconds`
2. **Compute delta**: `delta = abs(current_price - open_price)`
3. **Direction**: if `current_price > open_price`, the Binance price is trending up (buy YES); if lower, buy NO
4. **Threshold check**: only trade if `delta >= delta_threshold`
5. **Confidence**: higher delta = higher position size

## Timing requirements

```mermaid
graph LR
    A["Epoch Opens<br/>t=0s"] --> B["..."]
    B --> C["Window Opens<br/>t=30s"]
    C --> D["Evaluate Delta<br/>t=30-60s"]
    D --> E["Epoch Resolves<br/>t=60s"]

    style C fill:#f9f,stroke:#333
    style D fill:#f9f,stroke:#333
```

The strategy is intentionally restricted to the final portion of the epoch for two reasons:

1. **Signal quality**: the Binance delta is more predictive closer to resolution
2. **Reduced exposure time**: shorter time in position means less risk from adverse moves

## Risk profile

This strategy has a distinctive risk profile:

- **Win rate**: moderate (depends on delta threshold calibration)
- **Average win**: small (a few cents per share)
- **Average loss**: small (same order of magnitude as wins)
- **Duration**: very short (seconds)
- **Frequency**: high (one opportunity per epoch per crypto market)

The strategy generates many small trades, making it suitable for Kelly-based sizing through the MetaController.

## Dependencies

- **Binance WebSocket** (`polybot-ws`): provides real-time spot prices
- **Redis bridge**: delivers market data to the strategy via the event bus
- **Low latency**: the strategy needs to receive price updates and place orders within seconds

!!! warning "Timing sensitivity"
    If the end-to-end latency (Binance WebSocket to Polymarket order placement) exceeds a few seconds, the strategy's edge degrades significantly. Ensure Redis and the Rust WebSocket client are running on the same machine or low-latency network.

## Relationship to market maker

Both the market maker and late window strategies target crypto epoch markets, but they complement each other:

- **Market maker**: earns the spread by providing liquidity throughout the epoch
- **Late window**: takes directional positions in the final seconds based on external price signals

The MetaController allocates capital between them based on which is performing better.
