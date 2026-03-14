"""Run backtests on collected Polymarket data.

Usage:
  uv run python scripts/run_backtest.py                    # All strategies
  uv run python scripts/run_backtest.py --strategy sub_dollar
  uv run python scripts/run_backtest.py --strategy correlation
  uv run python scripts/run_backtest.py --walk-forward
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import polars as pl
import structlog

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
    CorrelationBacktester,
    SubDollarBacktester,
)

logger = structlog.get_logger()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
RESULTS_DIR = DATA_DIR / "backtest_results"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_markets_from_json(path: Path) -> pl.DataFrame:
    """Load market data from a JSON snapshot into a Polars DataFrame."""
    with open(path) as f:
        raw = json.load(f)

    rows = []
    for m in raw:
        rows.append({
            "market_id": m.get("market_id", ""),
            "question": m.get("question", ""),
            "yes_price": float(m.get("yes_price", 0.5)),
            "no_price": float(m.get("no_price", 0.5)),
            "volume": float(m.get("volume", 0)),
            "liquidity": float(m.get("liquidity", 0)),
            "category": m.get("category", ""),
            # For backtesting, we need resolution data.
            # In real data this comes from resolved markets.
            "resolved": m.get("resolved", False),
            "resolution": float(m.get("resolution", 0.0)),
        })

    return pl.DataFrame(rows)


def load_markets_from_parquet(path: Path) -> pl.DataFrame:
    """Load market data from a Parquet file (fast!)."""
    return pl.read_parquet(path)


def load_data() -> pl.DataFrame:
    """Load the best available market data."""
    # Prefer parquet
    parquet_files = sorted(DATA_DIR.glob("**/*.parquet"))
    if parquet_files:
        logger.info("loading_parquet", path=str(parquet_files[-1]))
        return load_markets_from_parquet(parquet_files[-1])

    # Fall back to JSON snapshots
    json_files = sorted(SNAPSHOTS_DIR.glob("markets_*.json"))
    if json_files:
        logger.info("loading_json", path=str(json_files[-1]))
        return load_markets_from_json(json_files[-1])

    logger.warning("no_data_found", searched=[str(DATA_DIR), str(SNAPSHOTS_DIR)])
    return pl.DataFrame()


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------


def print_result(name: str, result: object) -> None:
    """Pretty-print a BacktestResult."""
    print(f"\n{'='*60}")
    print(f"  Strategy: {name}")
    print(f"{'='*60}")
    print(f"  P&L:            {result.pnl}")
    print(f"  Sharpe:         {result.sharpe:.4f}")
    print(f"  Sortino:        {result.sortino:.4f}")
    print(f"  Max Drawdown:   {result.max_drawdown:.4f}")
    print(f"  Win Rate:       {result.win_rate:.4f}")
    print(f"  Profit Factor:  {result.profit_factor:.4f}")
    print(f"  Total Fees:     {result.total_fees}")
    if result.metadata:
        for k, v in result.metadata.items():
            print(f"  {k}: {v}")
    print(f"{'='*60}\n")


def save_results(results: dict[str, object]) -> None:
    """Save backtest results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    for name, result in results.items():
        out_path = RESULTS_DIR / f"{name}_{ts}.json"
        data = result.model_dump(mode="json")
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("results_saved", path=str(out_path))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Polymarket backtests")
    parser.add_argument(
        "--strategy",
        choices=["sub_dollar", "correlation", "all"],
        default="all",
        help="Strategy to backtest",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run walk-forward validation",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=10_000.0,
        help="Initial capital",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data file (parquet or json)",
    )
    args = parser.parse_args()

    # Load data
    t0 = time.perf_counter()
    if args.data:
        path = Path(args.data)
        if path.suffix == ".parquet":
            markets_df = load_markets_from_parquet(path)
        else:
            markets_df = load_markets_from_json(path)
    else:
        markets_df = load_data()

    load_time = time.perf_counter() - t0

    if markets_df.is_empty():
        print("No market data found. Run scripts/collect_market_data.py first.")
        print("Or provide a data file with --data <path>")
        sys.exit(1)

    print(f"Loaded {markets_df.height} markets in {load_time:.3f}s")

    # Ensure required columns
    if "resolved" not in markets_df.columns:
        markets_df = markets_df.with_columns(pl.lit(False).alias("resolved"))
    if "resolution" not in markets_df.columns:
        markets_df = markets_df.with_columns(pl.lit(0.0).alias("resolution"))

    results: dict[str, object] = {}

    # Run strategies
    strategies_to_run = (
        ["sub_dollar", "correlation"]
        if args.strategy == "all"
        else [args.strategy]
    )

    for strat_name in strategies_to_run:
        t1 = time.perf_counter()

        if strat_name == "sub_dollar":
            bt = SubDollarBacktester(initial_capital=args.capital)
            result = bt.run(markets_df)
        elif strat_name == "correlation":
            bt_corr = CorrelationBacktester(initial_capital=args.capital)
            result = bt_corr.run(markets_df)
        else:
            print(f"Unknown strategy: {strat_name}")
            continue

        elapsed = time.perf_counter() - t1
        print(f"  {strat_name} backtest completed in {elapsed:.3f}s")
        print_result(strat_name, result)
        results[strat_name] = result

    # Walk-forward if requested
    if args.walk_forward:
        print("\n--- Walk-Forward Validation ---")
        engine = BacktestEngine()
        # For walk-forward we need a VectorStrategy; use sub_dollar as example
        from python.backtest.engine import VectorStrategy

        class SimpleSubDollarVectorStrategy:
            def generate_signals(self, markets_df: pl.DataFrame) -> pl.DataFrame:
                if markets_df.is_empty():
                    return pl.DataFrame()
                opps = markets_df.filter(
                    (pl.col("yes_price") + pl.col("no_price") < 1.0)
                    & (pl.col("resolved") == True)  # noqa: E712
                )
                if opps.is_empty():
                    return pl.DataFrame()
                return opps.select(
                    pl.col("market_id"),
                    pl.lit("buy").alias("side"),
                    pl.col("yes_price").alias("price"),
                    pl.lit(1.0).alias("quantity"),
                    pl.col("resolution"),
                )

        wf_results = engine.walk_forward(
            SimpleSubDollarVectorStrategy(),
            markets_df,
            n_folds=5,
        )
        for i, wf in enumerate(wf_results):
            print(
                f"  Fold {i+1}: IS Sharpe={wf.in_sample_sharpe:.4f} "
                f"OOS Sharpe={wf.out_of_sample_sharpe:.4f} "
                f"train_pnl={wf.best_params.get('train_pnl', 0):.4f} "
                f"test_pnl={wf.best_params.get('test_pnl', 0):.4f}"
            )

    # Save results
    if results:
        save_results(results)

    total_time = time.perf_counter() - t0
    print(f"\nTotal time: {total_time:.3f}s")


if __name__ == "__main__":
    main()
