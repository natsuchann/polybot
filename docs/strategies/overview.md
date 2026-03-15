# Strategies Overview

Polybot implements ten trading strategies that cover different market types and edge sources. A MetaController allocates capital across strategies using half-Kelly criterion based on trailing performance.

## Strategy comparison

| Strategy | Edge Source | Target Markets | Fee Preference | Default Enabled |
|----------|-----------|----------------|----------------|-----------------|
| Market Maker | Bid/ask spread + rebate | Crypto epochs | Fee-enabled only | Yes |
| Sub-Dollar Arb | YES + NO < $1 mispricing | All markets | Prefer fee-free | Yes |
| Correlation Arb | Logical implication violations | All (esp. politics, sports) | Any | Yes |
| Late Window | Binance delta in final seconds | Crypto epochs | Any | Yes |
| AI Arb | LLM probability vs market price | Non-crypto (politics, economics) | Prefer fee-free | No (paper: yes) |
| Cross-Platform | Polymarket vs Kalshi divergence | Politics, Economics | Any | No (paper: yes) |
| Oracle Window | Oracle resolution timing exploitation | All markets | Any | No (paper: yes) |
| NegRisk Arb | Multi-outcome sum arbitrage | NegRisk markets | Any | No (paper: yes) |
| Longshot Bias | Systematic NO-selling on biased categories | Entertainment, World Events | Any | No (paper: yes) |
| Smart Money | On-chain wallet consensus tracking | All markets | Any | No |

## How strategies interact with the bot

Each strategy implements a method that accepts market data and returns trading signals. The bot orchestrator (`polybot-bot`) routes data to the appropriate strategies based on the event type:

- **Orderbook updates** go to the Market Maker strategy
- **Price updates** go to Sub-Dollar, Correlation, and Late Window strategies
- **Periodic analysis** feeds AI Arb, Cross-Platform, Oracle Window, NegRisk Arb, Longshot Bias, and Smart Money strategies

Signals flow through a uniform execution pipeline:

```mermaid
graph LR
    DATA["Market Data"] --> STRAT["Strategy"]
    STRAT --> SIG["Signal"]
    SIG --> CB["Circuit Breaker<br/>Check"]
    CB --> EXP["Exposure<br/>Check"]
    EXP --> EXEC["Execute<br/>(Paper or Live)"]
    EXEC --> POS["Position<br/>Update"]
    POS --> METRIC["Metrics<br/>Update"]
```

## MetaController

The `MetaController` sits above all strategies and allocates capital using the half-Kelly criterion. It maintains a rolling window of P&L observations for each strategy and computes optimal allocation fractions.

```
f* = 0.5 * (p * b - q) / b
```

Where `p` is win rate, `q = 1 - p`, and `b = avg_win / avg_loss`.

Key parameters:

- **Window**: 100 observations (200 in production)
- **Max allocation**: 40% per strategy (prevents over-concentration)
- **Minimum history**: 5 observations before allocating to a strategy

## Fee considerations

Polymarket's fee formula is:

```
fee = quantity * 0.25 * (price * (1 - price))^2
```

This formula produces fees that are:

- **Zero** at price = 0 and price = 1
- **Maximum** at price = 0.50 (1.56% effective rate)
- **Symmetric** -- fee(p) == fee(1-p)

Some markets (politics, economics, pop culture) have **no fees** and offer a 25% maker rebate. Strategies that depend on thin margins (sub-dollar, AI arb) prefer these fee-free markets.

Crypto epoch markets are **fee-enabled** but offer zero maker fees and a 20% rebate, making them ideal for market making. Sports markets (NCAAB, Serie A) use a different fee formula (fee_rate=0.0175, exponent=1) with a 25% maker rebate.

## Category targeting

Each strategy can specify which market categories to target or exclude:

```toml
# Crypto only
target_categories = ["Crypto"]

# All markets
target_categories = []

# Everything except crypto
exclude_categories = ["Crypto"]
```

This prevents strategies from running on markets where they have no edge. For example, the late-window strategy only makes sense on crypto epochs, while AI arb explicitly excludes crypto (LLMs have no edge on price-based resolution).

## Strategy-specific documentation

- [Market Maker](market-maker.md) -- inventory-aware quoting on crypto epochs
- [Sub-Dollar Arb](sub-dollar.md) -- YES + NO < $1 arbitrage
- [Correlation Arb](correlation.md) -- implication graph multi-leg arbitrage
- [Late Window](late-window.md) -- epoch final-seconds delta strategy
- [AI Arb](ai-arb.md) -- LLM ensemble probability estimation
- [Cross-Platform](cross-platform.md) -- Polymarket vs Kalshi divergence
- [Oracle Window](oracle-window.md) -- oracle resolution timing exploitation
- [NegRisk Arb](negrisk-arb.md) -- multi-outcome sum arbitrage
- [Longshot Bias](longshot-bias.md) -- systematic NO-selling on biased categories
- [Smart Money](smart-money.md) -- on-chain wallet consensus tracking
- [Writing Custom Strategies](writing-custom.md) -- how to add your own
