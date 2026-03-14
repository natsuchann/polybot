"""High-performance backtesting engine using Polars.

Design principles:
- Vectorized operations over row-by-row loops
- Polars LazyFrames for memory efficiency
- Batch processing across all markets simultaneously
- Sub-second backtesting for thousands of markets
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol

import polars as pl
import structlog

from python.backtest.fees import PolymarketFeeModel, vectorized_fee
from python.backtest.metrics import (
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from python.models import BacktestResult, WalkForwardResult

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a backtest run."""

    initial_capital: float = 10_000.0
    maker: bool = False
    strategy_name: str = "backtest"
    max_position_per_market: float = 100.0
    slippage_bps: int = 0


# ---------------------------------------------------------------------------
# Strategy protocol — strategies must produce a signal DataFrame
# ---------------------------------------------------------------------------


class VectorStrategy(Protocol):
    """Protocol for vectorized strategies.

    A strategy receives a Polars DataFrame of market data and returns
    a DataFrame of trade signals with columns:
      market_id, side ("buy"/"sell"), price, quantity
    """

    def generate_signals(self, markets_df: pl.DataFrame) -> pl.DataFrame:
        """Return trade signals for the given market snapshot."""
        ...


# ---------------------------------------------------------------------------
# Portfolio tracker — vectorized P&L / equity tracking
# ---------------------------------------------------------------------------


@dataclass
class PortfolioTracker:
    """Tracks positions and P&L using vectorized Polars operations."""

    initial_capital: float = 10_000.0

    def compute_trade_pnl(self, trades_df: pl.DataFrame) -> pl.DataFrame:
        """Add fee, net_cost, and pnl columns to a trades DataFrame.

        Expected input columns:
            market_id, side, price, quantity, resolution (0.0 or 1.0)

        The P&L for a sub-dollar arb trade (buy YES + buy NO) is:
            pnl = payout - cost_yes - cost_no - fee_yes - fee_no

        For a single-leg directional trade:
            buy:  pnl = resolution * quantity - price * quantity - fee
            sell: pnl = price * quantity - resolution * quantity - fee
        """
        if trades_df.is_empty():
            return trades_df.with_columns(
                pl.lit(0.0).alias("fee"),
                pl.lit(0.0).alias("net_cost"),
                pl.lit(0.0).alias("pnl"),
            )

        result = (
            trades_df.with_columns(
                # Vectorized fee: qty * 0.25 * p * (1 - p)^2
                vectorized_fee(
                    pl.col("price"),
                    pl.col("quantity"),
                ).alias("fee"),
            )
            .with_columns(
                # Net cost = price * quantity + fee  (for buys)
                (pl.col("price") * pl.col("quantity") + pl.col("fee")).alias("net_cost"),
            )
            .with_columns(
                # P&L depends on side
                pl.when(pl.col("side") == "buy")
                .then(
                    pl.col("resolution") * pl.col("quantity")
                    - pl.col("price") * pl.col("quantity")
                    - pl.col("fee")
                )
                .otherwise(
                    pl.col("price") * pl.col("quantity")
                    - pl.col("resolution") * pl.col("quantity")
                    - pl.col("fee")
                )
                .alias("pnl"),
            )
        )
        return result

    def build_equity_curve(self, trades_with_pnl: pl.DataFrame) -> pl.DataFrame:
        """Build an equity curve from trades with pnl column.

        Returns a DataFrame with columns: trade_idx, equity
        """
        if trades_with_pnl.is_empty():
            return pl.DataFrame(
                {
                    "trade_idx": [0],
                    "equity": [self.initial_capital],
                }
            )

        pnl_series = trades_with_pnl.get_column("pnl")
        cum_pnl = pnl_series.cum_sum()

        equity_values = [self.initial_capital] + [
            self.initial_capital + v for v in cum_pnl.to_list()
        ]
        return pl.DataFrame(
            {
                "trade_idx": list(range(len(equity_values))),
                "equity": equity_values,
            }
        )


# ---------------------------------------------------------------------------
# Sub-dollar backtester — vectorized scan of ALL resolved markets
# ---------------------------------------------------------------------------


class SubDollarBacktester:
    """Backtest sub-$1 arb across ALL resolved markets — fully vectorized.

    Scans every resolved market for YES + NO < $1.00 opportunities,
    calculates exact profit after Polymarket fees, reports hit rate,
    average profit, and total return.
    """

    def __init__(self, initial_capital: float = 10_000.0) -> None:
        self.initial_capital = initial_capital
        self.tracker = PortfolioTracker(initial_capital=initial_capital)

    def run(self, markets_df: pl.DataFrame) -> BacktestResult:
        """Run sub-dollar backtest on a DataFrame of market data.

        Expected columns:
            market_id: str
            yes_price: f64
            no_price: f64
            resolved: bool  (True if market has resolved)
            resolution: f64 (1.0 = YES won, 0.0 = NO won)
            question: str   (optional, for logging)
        """
        if markets_df.is_empty():
            return self._empty_result()

        # Filter to resolved markets only
        resolved = markets_df.filter(pl.col("resolved") == True)  # noqa: E712
        if resolved.is_empty():
            return self._empty_result()

        # Vectorized: find all sub-dollar opportunities
        # total_price = yes + no, arb exists when total < 1.0
        opps = (
            resolved.with_columns(
                (pl.col("yes_price") + pl.col("no_price")).alias("total_price"),
            )
            .with_columns(
                # Fee for buying YES side
                vectorized_fee(
                    pl.col("yes_price"),
                    pl.lit(1.0),
                ).alias("fee_yes"),
                # Fee for buying NO side
                vectorized_fee(
                    pl.col("no_price"),
                    pl.lit(1.0),
                ).alias("fee_no"),
            )
            .with_columns(
                # Total cost = yes_price + no_price + fee_yes + fee_no
                (
                    pl.col("yes_price") + pl.col("no_price") + pl.col("fee_yes") + pl.col("fee_no")
                ).alias("total_cost"),
            )
            .with_columns(
                # Profit = payout ($1) - total_cost
                (pl.lit(1.0) - pl.col("total_cost")).alias("profit"),
            )
        )

        # Only keep profitable opportunities
        profitable = opps.filter(pl.col("profit") > 0)

        if profitable.is_empty():
            return self._empty_result()

        # Compute aggregate statistics
        n_opps = profitable.height
        total_profit = profitable.get_column("profit").sum()
        avg_profit = profitable.get_column("profit").mean()
        total_fees = profitable.get_column("fee_yes").sum() + profitable.get_column("fee_no").sum()
        hit_rate = n_opps / resolved.height if resolved.height > 0 else 0.0

        # Build equity curve
        profits = profitable.get_column("profit").to_list()
        equity_curve = [self.initial_capital]
        running = self.initial_capital
        for p in profits:
            running += p
            equity_curve.append(running)

        returns = _equity_to_returns(equity_curve)

        result = BacktestResult(
            strategy="sub_dollar",
            pnl=Decimal(str(round(total_profit, 6))),
            sharpe=sharpe_ratio(returns),
            sortino=sortino_ratio(returns),
            max_drawdown=max_drawdown(equity_curve),
            win_rate=hit_rate,
            profit_factor=float("inf") if total_profit > 0 else 0.0,
            total_fees=Decimal(str(round(total_fees, 6))),
            equity_curve=equity_curve,
            metadata={
                "n_opportunities": n_opps,
                "n_markets_scanned": resolved.height,
                "avg_profit_per_trade": round(avg_profit, 6) if avg_profit else 0.0,
                "total_return_pct": round((total_profit / self.initial_capital) * 100, 4),
            },
        )

        logger.info(
            "sub_dollar_backtest.complete",
            n_opps=n_opps,
            total_profit=round(total_profit, 4),
            hit_rate=round(hit_rate, 4),
            markets_scanned=resolved.height,
        )

        return result

    def _empty_result(self) -> BacktestResult:
        return BacktestResult(
            strategy="sub_dollar",
            equity_curve=[self.initial_capital],
            metadata={"n_opportunities": 0, "n_markets_scanned": 0},
        )


# ---------------------------------------------------------------------------
# Correlation backtester — multi-leg arb across related markets
# ---------------------------------------------------------------------------


class CorrelationBacktester:
    """Backtest correlation / implication arb across related markets.

    Groups related markets (same event/category), finds logical pricing
    violations, and tracks multi-leg trades.
    """

    def __init__(self, initial_capital: float = 10_000.0) -> None:
        self.initial_capital = initial_capital

    def run(
        self,
        markets_df: pl.DataFrame,
        implications: list[tuple[str, str]] | None = None,
    ) -> BacktestResult:
        """Run correlation backtest.

        Expected columns:
            market_id, yes_price, no_price, category, resolved, resolution

        Args:
            markets_df: Market data.
            implications: List of (source_id, target_id) pairs where
                source resolving YES implies target resolves YES.
                If None, auto-detect from same-category markets.
        """
        if markets_df.is_empty():
            return self._empty_result()

        resolved = markets_df.filter(pl.col("resolved") == True)  # noqa: E712
        if resolved.is_empty():
            return self._empty_result()

        trades: list[dict[str, Any]] = []

        if implications:
            # Use explicit implication graph
            market_map = {row["market_id"]: row for row in resolved.to_dicts()}
            for source_id, target_id in implications:
                src = market_map.get(source_id)
                tgt = market_map.get(target_id)
                if src is None or tgt is None:
                    continue
                # Violation: source price > target price
                if src["yes_price"] > tgt["yes_price"]:
                    spread = src["yes_price"] - tgt["yes_price"]
                    fee_sell = _scalar_fee(src["yes_price"], 1.0)
                    fee_buy = _scalar_fee(tgt["yes_price"], 1.0)
                    profit = spread - fee_sell - fee_buy

                    # Determine actual resolution P&L
                    actual_pnl = tgt["resolution"] - src["resolution"] + spread - fee_sell - fee_buy
                    trades.append(
                        {
                            "source_id": source_id,
                            "target_id": target_id,
                            "spread": spread,
                            "fee": fee_sell + fee_buy,
                            "expected_profit": profit,
                            "actual_pnl": actual_pnl,
                        }
                    )
        else:
            # Auto-detect: within each category, compare all pairs
            if "category" not in resolved.columns:
                return self._empty_result()

            categories = resolved.filter(
                pl.col("category").is_not_null() & (pl.col("category") != "")
            )
            for cat in categories.get_column("category").unique().to_list():
                group = categories.filter(pl.col("category") == cat)
                if group.height < 2:
                    continue
                rows = group.to_dicts()
                for i in range(len(rows)):
                    for j in range(i + 1, len(rows)):
                        a, b = rows[i], rows[j]
                        if a["yes_price"] > b["yes_price"]:
                            src, tgt = a, b
                        else:
                            src, tgt = b, a
                        spread = src["yes_price"] - tgt["yes_price"]
                        if spread < 0.02:
                            continue
                        fee_s = _scalar_fee(src["yes_price"], 1.0)
                        fee_t = _scalar_fee(tgt["yes_price"], 1.0)
                        actual_pnl = tgt["resolution"] - src["resolution"] + spread - fee_s - fee_t
                        trades.append(
                            {
                                "source_id": src["market_id"],
                                "target_id": tgt["market_id"],
                                "spread": spread,
                                "fee": fee_s + fee_t,
                                "expected_profit": spread - fee_s - fee_t,
                                "actual_pnl": actual_pnl,
                            }
                        )

        if not trades:
            return self._empty_result()

        trades_df = pl.DataFrame(trades)
        total_pnl = trades_df.get_column("actual_pnl").sum()
        total_fees = trades_df.get_column("fee").sum()
        n_wins = trades_df.filter(pl.col("actual_pnl") > 0).height
        win_rate_val = n_wins / len(trades) if trades else 0.0

        # Equity curve
        pnls = trades_df.get_column("actual_pnl").to_list()
        equity_curve = [self.initial_capital]
        running = self.initial_capital
        for p in pnls:
            running += p
            equity_curve.append(running)

        returns = _equity_to_returns(equity_curve)

        result = BacktestResult(
            strategy="correlation",
            pnl=Decimal(str(round(total_pnl, 6))),
            sharpe=sharpe_ratio(returns),
            sortino=sortino_ratio(returns),
            max_drawdown=max_drawdown(equity_curve),
            win_rate=win_rate_val,
            total_fees=Decimal(str(round(total_fees, 6))),
            equity_curve=equity_curve,
            metadata={
                "n_trades": len(trades),
                "n_wins": n_wins,
                "avg_spread": round(trades_df.get_column("spread").mean(), 6),
            },
        )

        logger.info(
            "correlation_backtest.complete",
            n_trades=len(trades),
            total_pnl=round(total_pnl, 4),
            win_rate=round(win_rate_val, 4),
        )
        return result

    def _empty_result(self) -> BacktestResult:
        return BacktestResult(
            strategy="correlation",
            equity_curve=[self.initial_capital],
            metadata={"n_trades": 0},
        )


# ---------------------------------------------------------------------------
# Main backtest engine
# ---------------------------------------------------------------------------


class BacktestEngine:
    """High-performance backtesting engine using Polars.

    Processes market data across ALL markets simultaneously using
    vectorized operations. Supports walk-forward validation.
    """

    def __init__(self) -> None:
        self._fee_model = PolymarketFeeModel()

    def run(
        self,
        strategy: VectorStrategy,
        markets_df: pl.DataFrame,
        config: BacktestConfig | None = None,
    ) -> BacktestResult:
        """Run a strategy across all markets and return results.

        Args:
            strategy: A VectorStrategy that produces trade signals.
            markets_df: DataFrame with market data (all markets).
            config: Backtest configuration.

        Returns:
            BacktestResult with full equity curve and metrics.
        """
        cfg = config or BacktestConfig()
        tracker = PortfolioTracker(initial_capital=cfg.initial_capital)

        # Generate signals for all markets at once
        signals = strategy.generate_signals(markets_df)

        if signals.is_empty():
            return BacktestResult(
                strategy=cfg.strategy_name,
                equity_curve=[cfg.initial_capital],
            )

        # Ensure resolution column exists
        if "resolution" not in signals.columns:
            if "resolution" in markets_df.columns:
                signals = signals.join(
                    markets_df.select("market_id", "resolution"),
                    on="market_id",
                    how="left",
                )
            else:
                signals = signals.with_columns(pl.lit(0.0).alias("resolution"))

        # Compute P&L for each trade
        trades_with_pnl = tracker.compute_trade_pnl(signals)

        # Build equity curve
        equity_df = tracker.build_equity_curve(trades_with_pnl)
        equity_list = equity_df.get_column("equity").to_list()

        # Compute returns
        returns = _equity_to_returns(equity_list)

        # Aggregate results
        total_pnl = trades_with_pnl.get_column("pnl").sum()
        total_fees = trades_with_pnl.get_column("fee").sum()
        n_trades = trades_with_pnl.height
        n_wins = trades_with_pnl.filter(pl.col("pnl") > 0).height
        wr = n_wins / n_trades if n_trades > 0 else 0.0

        # Profit factor
        gross_profit = trades_with_pnl.filter(pl.col("pnl") > 0).get_column("pnl").sum()
        gross_loss = abs(trades_with_pnl.filter(pl.col("pnl") < 0).get_column("pnl").sum())
        pf = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )

        result = BacktestResult(
            strategy=cfg.strategy_name,
            pnl=Decimal(str(round(total_pnl, 6))),
            sharpe=sharpe_ratio(returns),
            sortino=sortino_ratio(returns),
            max_drawdown=max_drawdown(equity_list),
            win_rate=wr,
            profit_factor=pf,
            total_fees=Decimal(str(round(total_fees, 6))),
            equity_curve=equity_list,
            metadata={
                "n_trades": n_trades,
                "n_wins": n_wins,
                "n_markets": markets_df.height,
            },
        )

        logger.info(
            "backtest.complete",
            strategy=cfg.strategy_name,
            n_trades=n_trades,
            pnl=round(total_pnl, 4),
            sharpe=round(result.sharpe, 4),
        )

        return result

    def run_all_strategies(
        self,
        strategies: dict[str, VectorStrategy],
        markets_df: pl.DataFrame,
        config: BacktestConfig | None = None,
    ) -> dict[str, BacktestResult]:
        """Run multiple strategies and return results keyed by name."""
        results: dict[str, BacktestResult] = {}
        for name, strategy in strategies.items():
            cfg = BacktestConfig(
                initial_capital=(config or BacktestConfig()).initial_capital,
                maker=(config or BacktestConfig()).maker,
                strategy_name=name,
            )
            results[name] = self.run(strategy, markets_df, cfg)
        return results

    def walk_forward(
        self,
        strategy: VectorStrategy,
        markets_df: pl.DataFrame,
        train_pct: float = 0.7,
        n_folds: int = 5,
        config: BacktestConfig | None = None,
    ) -> list[WalkForwardResult]:
        """Walk-forward validation with expanding training window.

        Splits markets into n_folds contiguous blocks. For each fold,
        the training set expands by one block and the test set is the
        next block.

        Requires a 'timestamp' column in markets_df for ordering.
        If not present, uses row order.
        """
        cfg = config or BacktestConfig()

        # Sort by timestamp if available
        if "timestamp" in markets_df.columns:
            sorted_df = markets_df.sort("timestamp")
        else:
            sorted_df = markets_df

        n_rows = sorted_df.height
        fold_size = n_rows // (n_folds + 1)
        if fold_size < 1:
            return []

        results: list[WalkForwardResult] = []
        now = datetime.now(tz=__import__("datetime").timezone.utc)

        for i in range(1, n_folds + 1):
            train_end = i * fold_size
            test_start = train_end
            test_end = min(test_start + fold_size, n_rows)

            if test_end <= test_start:
                break

            train_data = sorted_df.slice(0, train_end)
            test_data = sorted_df.slice(test_start, test_end - test_start)

            # Run on train set
            train_result = self.run(strategy, train_data, cfg)
            # Run on test set
            test_result = self.run(strategy, test_data, cfg)

            results.append(
                WalkForwardResult(
                    train_start=now,
                    train_end=now,
                    test_start=now,
                    test_end=now,
                    in_sample_sharpe=train_result.sharpe,
                    out_of_sample_sharpe=test_result.sharpe,
                    best_params={
                        "fold": i,
                        "train_size": train_data.height,
                        "test_size": test_data.height,
                        "train_pnl": float(train_result.pnl),
                        "test_pnl": float(test_result.pnl),
                    },
                )
            )

        logger.info(
            "walk_forward.complete",
            n_folds=len(results),
            avg_oos_sharpe=round(
                sum(r.out_of_sample_sharpe for r in results) / max(len(results), 1),
                4,
            ),
        )

        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _equity_to_returns(curve: Sequence[float]) -> list[float]:
    """Convert an equity curve to period returns."""
    if len(curve) < 2:
        return []
    returns = []
    for i in range(1, len(curve)):
        prev = curve[i - 1]
        if prev == 0:
            returns.append(0.0)
        else:
            returns.append((curve[i] - prev) / prev)
    return returns


def _scalar_fee(price: float, quantity: float) -> float:
    """Compute Polymarket fee for a single trade (scalar version)."""
    return quantity * 0.25 * price * (1.0 - price) ** 2
