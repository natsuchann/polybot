# Cross-Platform Arbitrage

The cross-platform strategy identifies price divergences between Polymarket and Kalshi on equivalent markets and trades the spread.

## How it works

Polymarket and Kalshi both list prediction markets on politics and economics topics. When the same event has different prices on the two platforms, an arbitrage opportunity exists:

1. **Match markets**: find equivalent questions across Polymarket and Kalshi
2. **Compare prices**: calculate the price divergence
3. **Trade the spread**: buy the cheaper side and sell the more expensive side

For example, if "Will Candidate X win?" trades at $0.55 on Polymarket and $0.62 on Kalshi, you could buy on Polymarket and hedge on Kalshi to capture the $0.07 spread.

## Market matching

Markets are matched across platforms using the `MatchedMarket` model:

```rust
pub struct MatchedMarket {
    pub polymarket: Market,    // Polymarket listing
    pub kalshi: Market,        // Kalshi listing
    pub similarity: f64,       // Match confidence (0-1)
}
```

Matching uses:

- **Question text similarity**: fuzzy matching on market questions
- **Category alignment**: both platforms categorize markets similarly
- **Resolution criteria**: verifying that both markets resolve on the same underlying event

!!! warning "Matching accuracy"
    Not all seemingly equivalent markets resolve on exactly the same criteria. Small differences in resolution rules can create pseudo-arbitrage that is actually directional risk. Always verify resolution criteria match.

## Configuration

```toml
[strategies.cross_platform]
enabled = false
target_categories = ["Politics", "Economics"]
```

The strategy is disabled by default because it requires:

- Active accounts on both Polymarket and Kalshi
- Capital deployed on both platforms
- Kalshi API access

In paper mode, the strategy is enabled for testing with simulated prices.

## Target markets

The strategy focuses on **Politics** and **Economics** categories because:

- Both platforms actively list these market types
- These markets tend to have sufficient liquidity on both platforms
- Resolution criteria are typically well-defined and consistent across platforms

Kalshi does not list crypto epoch markets, so crypto categories are excluded.

## Divergence sources

Price divergences arise from:

- **Information asymmetry**: one platform's users may process news faster
- **Liquidity differences**: different trader bases create different supply/demand dynamics
- **Fee structure**: Polymarket and Kalshi have different fee structures, affecting equilibrium prices
- **Geographic access**: Kalshi is US-regulated (CFTC); Polymarket is accessible globally

## Execution challenges

Cross-platform arbitrage has unique execution requirements:

### Capital allocation

You need sufficient capital on both platforms. Unlike single-platform strategies, capital cannot be dynamically rebalanced between platforms.

### Settlement timing

The two positions settle independently. If resolution timing differs between platforms, you have temporary directional exposure.

### Platform risk

Each platform has its own counterparty risk. Market-level events (platform outages, regulatory actions) can affect one platform without affecting the other.

## Signal structure

```mermaid
graph LR
    PM["Polymarket<br/>p = 0.55"] --> CMP["Compare<br/>Prices"]
    KA["Kalshi<br/>p = 0.62"] --> CMP
    CMP -->|"Divergence > threshold"| SIG["Trade Signal<br/>Buy PM, Sell Kalshi"]
    CMP -->|"Divergence < threshold"| SKIP["No trade"]
```

The strategy emits signals for the Polymarket leg only (since Polybot currently manages Polymarket execution). Kalshi execution would require additional integration.

## Future development

- Automated Kalshi order placement via Kalshi API
- Real-time matching updates as new markets are listed
- Multi-platform extension to include other prediction market platforms
