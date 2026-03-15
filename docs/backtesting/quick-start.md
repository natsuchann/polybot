# Backtesting Quick Start

Run your first backtest against historical Polymarket data to evaluate strategy performance before risking real capital.

## Prerequisites

1. Infrastructure running (`make docker-up`)
2. Historical data downloaded (`make download-data`)
3. Project built (`cargo build`)

## Run a backtest

```bash
make backtest
```

This runs the `polybot-backtest` engine, which:

1. Loads historical data via the `DataLoader` (auto-selects the best available source)
2. Replays price and orderbook data through enabled strategies
3. Simulates order execution with realistic fee calculation
4. Tracks positions, P&L, and performance metrics
5. Outputs results summary and equity curve

## Understanding the output

A backtest produces a `BacktestResult` with the following metrics:

| Field | Description |
|-------|-------------|
| `strategy` | Strategy name |
| `trades` | All executed trades |
| `pnl` | Total realized P&L |
| `sharpe` | Sharpe ratio (annualized) |
| `sortino` | Sortino ratio (downside risk) |
| `max_drawdown` | Maximum peak-to-trough drawdown |
| `win_rate` | Fraction of winning trades |
| `profit_factor` | Gross profit / gross loss |
| `calmar` | Return / max drawdown |
| `total_fees` | Total fees paid |
| `equity_curve` | Cumulative P&L over time |

Additional advanced metrics:

- **Deflated Sharpe ratio**: adjusts for multiple testing bias
- **CPCV**: combinatorially purged cross-validation for robust evaluation

### Key metrics to evaluate

| Metric | Good Range | What It Tells You |
|--------|------------|-------------------|
| Sharpe ratio | > 1.5 | Risk-adjusted return (higher = better) |
| Sortino ratio | > 2.0 | Penalizes downside volatility only |
| Max drawdown | < 15% | Worst peak-to-trough loss |
| Win rate | > 50% | Varies by strategy; arb strategies should be > 70% |
| Profit factor | > 1.5 | Gross profit divided by gross loss |
| Calmar ratio | > 1.0 | Return relative to max drawdown |

!!! warning "Backtest limitations"
    Backtests assume immediate fills at the quoted price. In live trading, slippage, partial fills, and latency reduce performance. Treat backtest results as an upper bound on expected live performance.

## Fee calculation

Backtests use the same fee formula as live trading:

```
fee = quantity * 0.25 * (price * (1 - price))^2
```

For fee-free markets (politics, economics), fees are set to zero. This matches the actual Polymarket fee structure and ensures backtest P&L is realistic.

## Equity curve

The equity curve shows cumulative P&L over time. Look for:

- **Steady upward slope**: consistent profitability
- **Smooth curve**: low variance in returns
- **Quick recovery**: drawdowns recover within a reasonable number of trades
- **No cliff drops**: large sudden losses indicate strategy fragility

A good equity curve looks like a gradually rising line with small, short drawdowns. A bad curve has large drops, long flat periods, or a downward trend.

## Per-strategy evaluation

Run backtests for individual strategies by modifying the config:

```bash
# Create a config that enables only sub-dollar
cat > config/backtest-subdollar.toml << 'EOF'
[trading]
mode = "paper"

[strategies.sub_dollar]
enabled = true
min_profit_bps = 10

[strategies.market_maker]
enabled = false

[strategies.correlation]
enabled = false

[strategies.late_window]
enabled = false
EOF

cargo run -p polybot-backtest -- --config config/backtest-subdollar.toml
```

## Monte Carlo simulation

The backtesting engine includes Monte Carlo simulation for estimating confidence intervals on strategy performance. This resamples trade sequences to produce distributions of expected Sharpe ratios, drawdowns, and P&L.

## Next steps

- [Data Sources](data-sources.md) -- understand where backtest data comes from
- [Walk-Forward Validation](walk-forward.md) -- prevent overfitting with proper validation
