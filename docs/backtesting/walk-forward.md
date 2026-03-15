# Walk-Forward Validation

Walk-forward validation prevents overfitting by splitting historical data into sequential train/test folds. Instead of optimizing parameters on the full dataset (which leads to curve fitting), parameters are optimized on a training window and tested on the subsequent out-of-sample period.

## Why walk-forward?

Standard backtesting optimizes parameters on historical data, then evaluates on the same data. This is circular -- it measures how well the strategy fits the past, not how well it predicts the future.

Walk-forward validation fixes this:

1. Optimize parameters on a training window
2. Test on the next unseen period
3. Slide the window forward and repeat
4. Average out-of-sample results to estimate real-world performance

If a strategy performs well in-sample but poorly out-of-sample, it is overfit.

## Fold structure

```mermaid
gantt
    title Walk-Forward Folds
    dateFormat  YYYY-MM
    axisFormat  %Y-%m

    section Fold 1
    Train     :t1, 2024-01, 3M
    Test      :test1, after t1, 1M

    section Fold 2
    Train     :t2, 2024-02, 3M
    Test      :test2, after t2, 1M

    section Fold 3
    Train     :t3, 2024-03, 3M
    Test      :test3, after t3, 1M

    section Fold 4
    Train     :t4, 2024-04, 3M
    Test      :test4, after t4, 1M
```

Each fold consists of:

- **Training period**: used for parameter optimization (e.g., 3 months)
- **Test period**: used for out-of-sample evaluation (e.g., 1 month)
- **Step size**: how far the window slides between folds (e.g., 1 month)

## Walk-forward in Polybot

The walk-forward validation is implemented in the `polybot-backtest` crate and integrated with the grid/random search optimizer for parameter tuning.

### Configuration

Walk-forward parameters are configured via the optimizer:

- `train_months`: length of each training window
- `test_months`: length of each test window
- `step_months`: slide distance between folds
- Search method: grid search or random search for parameter combinations per fold

### Running walk-forward

```bash
# Run walk-forward validation via the backtest binary
cargo run -p polybot-backtest -- --walk-forward --config config/paper.toml
```

## Interpreting results

### Healthy strategy

| Fold | In-Sample Sharpe | Out-of-Sample Sharpe |
|------|-----------------|---------------------|
| 1 | 2.1 | 1.8 |
| 2 | 1.9 | 1.5 |
| 3 | 2.3 | 1.7 |
| 4 | 2.0 | 1.6 |

The out-of-sample Sharpe is consistently positive and close to the in-sample value. This strategy generalizes well.

### Overfit strategy

| Fold | In-Sample Sharpe | Out-of-Sample Sharpe |
|------|-----------------|---------------------|
| 1 | 3.5 | -0.2 |
| 2 | 4.1 | 0.1 |
| 3 | 3.8 | -0.5 |
| 4 | 3.2 | 0.3 |

Very high in-sample performance but near-zero or negative out-of-sample. The optimizer is finding parameters that fit noise rather than signal.

## Overfitting prevention

Beyond walk-forward, Polybot uses several techniques to prevent overfitting:

### Minimum trade count

Strategies need a minimum number of trades in each fold before results are considered meaningful. A strategy that trades once and wins has a 100% win rate but tells you nothing about future performance.

### Parameter stability

If the optimal parameters vary wildly between folds (e.g., `spread_bps = 20` in fold 1 but `spread_bps = 200` in fold 2), the strategy's edge is likely spurious. Stable parameters across folds indicate a robust edge.

### Out-of-sample degradation ratio

```
degradation = 1 - (oos_sharpe / is_sharpe)
```

A degradation ratio above 0.5 (more than 50% of in-sample performance lost out-of-sample) is a warning sign. Below 0.3 is healthy.

### Deflated Sharpe ratio

The `polybot-backtest` crate computes the deflated Sharpe ratio, which adjusts for the number of parameter combinations tested. This provides a more honest assessment of whether a strategy's performance is statistically significant or a result of multiple testing.

### Drift monitoring

The PSI (Population Stability Index) and ADWIN drift monitors in `polybot-backtest` detect when the distribution of market data has shifted between training and test periods, which can explain out-of-sample degradation.

## Relationship to MetaController

Walk-forward results feed into the MetaController's allocation decisions:

- Strategies with consistently positive out-of-sample Sharpe get higher allocation
- The half-Kelly window (100-200 observations) acts as a natural walk-forward window during live trading
- The MetaController's rolling performance tracking is essentially online walk-forward

## Best practices

1. **Use enough data**: each training fold should contain at least 100 trades for statistical significance
2. **Test multiple step sizes**: verify that results are robust to different fold configurations
3. **Compare in-sample vs out-of-sample**: a large gap indicates overfitting
4. **Use realistic costs**: include fees, slippage, and latency in backtests
5. **Validate on recent data**: the final fold should use the most recent available data
