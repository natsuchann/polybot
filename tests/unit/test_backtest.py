"""Tests for the high-performance backtesting engine.

Verifies:
- Vectorized fee calculations match scalar Decimal-based calculations
- P&L tracking matches manual calculation
- Walk-forward splits are correct
- Sub-dollar arb detection works on resolved markets
- Correlation arb detection works
- Equity curve is monotonically derived from trades
- Edge cases: empty data, single market, all-loss scenario
"""

from __future__ import annotations

from decimal import Decimal
from datetime import datetime

import polars as pl
import pytest

from python.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
    CorrelationBacktester,
    PortfolioTracker,
    SubDollarBacktester,
    VectorStrategy,
    _equity_to_returns,
    _scalar_fee,
)
from python.backtest.fees import PolymarketFeeModel, vectorized_fee
from python.backtest.metrics import (
    max_drawdown,
    max_drawdown_pl,
    sharpe_ratio,
    sharpe_ratio_pl,
    sortino_ratio,
    sortino_ratio_pl,
    win_rate_pl,
    profit_factor_pl,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_markets_df(
    markets: list[dict],
) -> pl.DataFrame:
    """Build a markets DataFrame from a list of dicts."""
    return pl.DataFrame(markets)


def _simple_markets(n: int = 10, arb_fraction: float = 0.3) -> pl.DataFrame:
    """Generate synthetic market data with some sub-dollar arbs."""
    rows = []
    for i in range(n):
        if i < int(n * arb_fraction):
            # Sub-dollar arb: YES + NO well under 1.0
            yes_p = 0.30 + (i % 5) * 0.02
            no_p = 0.30 + (i % 3) * 0.02
        else:
            yes_p = 0.50 + (i % 5) * 0.05
            no_p = 1.0 - yes_p + 0.02  # slightly over $1
        rows.append({
            "market_id": f"mkt-{i}",
            "question": f"Test market {i}",
            "yes_price": yes_p,
            "no_price": no_p,
            "volume": 1000.0 * (i + 1),
            "liquidity": 500.0 * (i + 1),
            "category": f"cat-{i % 3}",
            "resolved": True,
            "resolution": 1.0 if i % 2 == 0 else 0.0,
        })
    return pl.DataFrame(rows)


class DummyVectorStrategy:
    """A simple strategy for testing: buys all markets below 0.5."""

    def generate_signals(self, markets_df: pl.DataFrame) -> pl.DataFrame:
        if markets_df.is_empty():
            return pl.DataFrame()
        buys = markets_df.filter(pl.col("yes_price") < 0.5)
        if buys.is_empty():
            return pl.DataFrame()
        return buys.select(
            pl.col("market_id"),
            pl.lit("buy").alias("side"),
            pl.col("yes_price").alias("price"),
            pl.lit(1.0).alias("quantity"),
            pl.col("resolution"),
        )


# ===========================================================================
# Fee calculation tests
# ===========================================================================


class TestVectorizedFees:
    """Verify vectorized Polars fee matches scalar Decimal fee."""

    def test_vectorized_matches_scalar_at_50_cents(self) -> None:
        """fee at p=0.50: qty * 0.25 * 0.5 * 0.25 = qty * 0.03125"""
        price = 0.50
        qty = 100.0
        scalar = float(
            PolymarketFeeModel.calculate_fee(
                Decimal(str(price)), Decimal(str(qty))
            )
        )
        df = pl.DataFrame({"price": [price], "quantity": [qty]})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        vec_fee = result["fee"][0]
        assert abs(vec_fee - scalar) < 1e-5

    def test_vectorized_matches_scalar_at_90_cents(self) -> None:
        price = 0.90
        qty = 100.0
        scalar = float(
            PolymarketFeeModel.calculate_fee(
                Decimal(str(price)), Decimal(str(qty))
            )
        )
        df = pl.DataFrame({"price": [price], "quantity": [qty]})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        vec_fee = result["fee"][0]
        assert abs(vec_fee - scalar) < 1e-5

    def test_vectorized_matches_scalar_at_10_cents(self) -> None:
        price = 0.10
        qty = 100.0
        scalar = float(
            PolymarketFeeModel.calculate_fee(
                Decimal(str(price)), Decimal(str(qty))
            )
        )
        df = pl.DataFrame({"price": [price], "quantity": [qty]})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        vec_fee = result["fee"][0]
        assert abs(vec_fee - scalar) < 1e-5

    def test_vectorized_batch(self) -> None:
        """Compute fees for many rows at once — the whole point of vectorization."""
        prices = [0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 0.99]
        qtys = [1.0] * len(prices)
        df = pl.DataFrame({"price": prices, "quantity": qtys})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        fees = result["fee"].to_list()
        for p, computed in zip(prices, fees):
            expected = float(
                PolymarketFeeModel.calculate_fee(Decimal(str(p)), Decimal("1"))
            )
            assert abs(computed - expected) < 1e-5, f"Mismatch at p={p}"

    def test_fee_with_literal_quantity(self) -> None:
        """vectorized_fee accepts a float literal for quantity."""
        df = pl.DataFrame({"price": [0.50]})
        result = df.select(
            vectorized_fee(pl.col("price"), 10.0).alias("fee")
        )
        expected = 10.0 * 0.25 * 0.50 * (1 - 0.50) ** 2
        assert abs(result["fee"][0] - expected) < 1e-8

    def test_zero_price_zero_fee(self) -> None:
        df = pl.DataFrame({"price": [0.0], "quantity": [100.0]})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        assert result["fee"][0] == 0.0

    def test_price_one_zero_fee(self) -> None:
        """At p=1.0, (1-p)^2 = 0, so fee = 0."""
        df = pl.DataFrame({"price": [1.0], "quantity": [100.0]})
        result = df.select(
            vectorized_fee(pl.col("price"), pl.col("quantity")).alias("fee")
        )
        assert result["fee"][0] == 0.0


class TestScalarFee:
    """Test the _scalar_fee helper used in correlation backtester."""

    def test_matches_decimal_model(self) -> None:
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            scalar = _scalar_fee(p, 1.0)
            decimal_val = float(
                PolymarketFeeModel.calculate_fee(Decimal(str(p)), Decimal("1"))
            )
            assert abs(scalar - decimal_val) < 1e-5


# ===========================================================================
# P&L tracking tests
# ===========================================================================


class TestPortfolioTracker:
    """Verify vectorized P&L computation."""

    def test_buy_trade_pnl_win(self) -> None:
        """Buy at 0.40, market resolves YES (1.0) -> profit."""
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": ["mkt-1"],
            "side": ["buy"],
            "price": [0.40],
            "quantity": [10.0],
            "resolution": [1.0],
        })
        result = tracker.compute_trade_pnl(trades)
        pnl = result["pnl"][0]
        fee = result["fee"][0]
        # pnl = resolution * qty - price * qty - fee
        #     = 1.0 * 10 - 0.40 * 10 - fee = 6.0 - fee
        expected_fee = 10.0 * 0.25 * 0.40 * (1 - 0.40) ** 2
        expected_pnl = 10.0 - 4.0 - expected_fee
        assert abs(pnl - expected_pnl) < 1e-6
        assert abs(fee - expected_fee) < 1e-6

    def test_buy_trade_pnl_loss(self) -> None:
        """Buy at 0.60, market resolves NO (0.0) -> loss."""
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": ["mkt-1"],
            "side": ["buy"],
            "price": [0.60],
            "quantity": [10.0],
            "resolution": [0.0],
        })
        result = tracker.compute_trade_pnl(trades)
        pnl = result["pnl"][0]
        # pnl = 0.0 * 10 - 0.60 * 10 - fee = -6.0 - fee
        expected_fee = 10.0 * 0.25 * 0.60 * (1 - 0.60) ** 2
        expected_pnl = 0.0 - 6.0 - expected_fee
        assert abs(pnl - expected_pnl) < 1e-6

    def test_sell_trade_pnl(self) -> None:
        """Sell at 0.70, resolves NO (0.0) -> profit for seller."""
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": ["mkt-1"],
            "side": ["sell"],
            "price": [0.70],
            "quantity": [10.0],
            "resolution": [0.0],
        })
        result = tracker.compute_trade_pnl(trades)
        pnl = result["pnl"][0]
        # sell pnl = price * qty - resolution * qty - fee
        #          = 7.0 - 0.0 - fee
        expected_fee = 10.0 * 0.25 * 0.70 * (1 - 0.70) ** 2
        expected_pnl = 7.0 - 0.0 - expected_fee
        assert abs(pnl - expected_pnl) < 1e-6

    def test_multiple_trades_pnl(self) -> None:
        """Multiple trades, verify each row independently."""
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": ["mkt-1", "mkt-2", "mkt-3"],
            "side": ["buy", "buy", "sell"],
            "price": [0.30, 0.80, 0.60],
            "quantity": [5.0, 5.0, 5.0],
            "resolution": [1.0, 0.0, 0.0],
        })
        result = tracker.compute_trade_pnl(trades)
        for i in range(3):
            p = trades["price"][i]
            q = trades["quantity"][i]
            r = trades["resolution"][i]
            fee = q * 0.25 * p * (1 - p) ** 2
            if trades["side"][i] == "buy":
                expected = r * q - p * q - fee
            else:
                expected = p * q - r * q - fee
            assert abs(result["pnl"][i] - expected) < 1e-6

    def test_empty_trades(self) -> None:
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": pl.Series([], dtype=pl.Utf8),
            "side": pl.Series([], dtype=pl.Utf8),
            "price": pl.Series([], dtype=pl.Float64),
            "quantity": pl.Series([], dtype=pl.Float64),
            "resolution": pl.Series([], dtype=pl.Float64),
        })
        result = tracker.compute_trade_pnl(trades)
        assert result.height == 0
        assert "pnl" in result.columns

    def test_equity_curve_from_trades(self) -> None:
        """Equity curve starts at initial capital, accumulates P&L."""
        tracker = PortfolioTracker(initial_capital=1000.0)
        trades = pl.DataFrame({
            "market_id": ["a", "b"],
            "side": ["buy", "buy"],
            "price": [0.30, 0.50],
            "quantity": [1.0, 1.0],
            "resolution": [1.0, 1.0],
        })
        with_pnl = tracker.compute_trade_pnl(trades)
        curve = tracker.build_equity_curve(with_pnl)
        equities = curve["equity"].to_list()
        # First value = initial capital
        assert equities[0] == 1000.0
        # Each subsequent = prev + pnl[i]
        pnls = with_pnl["pnl"].to_list()
        assert abs(equities[1] - (1000.0 + pnls[0])) < 1e-6
        assert abs(equities[2] - (1000.0 + pnls[0] + pnls[1])) < 1e-6

    def test_equity_curve_empty(self) -> None:
        tracker = PortfolioTracker(initial_capital=5000.0)
        empty = pl.DataFrame({
            "market_id": pl.Series([], dtype=pl.Utf8),
            "side": pl.Series([], dtype=pl.Utf8),
            "price": pl.Series([], dtype=pl.Float64),
            "quantity": pl.Series([], dtype=pl.Float64),
            "resolution": pl.Series([], dtype=pl.Float64),
        })
        with_pnl = tracker.compute_trade_pnl(empty)
        curve = tracker.build_equity_curve(with_pnl)
        assert curve["equity"][0] == 5000.0
        assert curve.height == 1


# ===========================================================================
# Sub-dollar backtester tests
# ===========================================================================


class TestSubDollarBacktester:
    """Test sub-dollar arb detection on resolved markets."""

    def test_detects_profitable_arbs(self) -> None:
        """Markets with YES+NO < 1.0 should be detected."""
        markets = _make_markets_df([
            {
                "market_id": "arb-1",
                "question": "Arb market",
                "yes_price": 0.30,
                "no_price": 0.30,
                "resolved": True,
                "resolution": 1.0,
            },
            {
                "market_id": "no-arb",
                "question": "No arb",
                "yes_price": 0.55,
                "no_price": 0.50,
                "resolved": True,
                "resolution": 0.0,
            },
        ])
        bt = SubDollarBacktester(initial_capital=10_000.0)
        result = bt.run(markets)
        assert result.metadata["n_opportunities"] >= 1
        assert float(result.pnl) > 0

    def test_no_arbs_when_total_over_dollar(self) -> None:
        markets = _make_markets_df([
            {
                "market_id": "mkt-1",
                "question": "Over dollar",
                "yes_price": 0.55,
                "no_price": 0.50,
                "resolved": True,
                "resolution": 1.0,
            },
        ])
        bt = SubDollarBacktester()
        result = bt.run(markets)
        assert result.metadata["n_opportunities"] == 0

    def test_empty_data(self) -> None:
        bt = SubDollarBacktester()
        result = bt.run(pl.DataFrame())
        assert float(result.pnl) == 0
        assert result.metadata["n_opportunities"] == 0

    def test_unresolved_markets_ignored(self) -> None:
        """Only resolved markets should be backtested."""
        markets = _make_markets_df([
            {
                "market_id": "mkt-1",
                "question": "Active market",
                "yes_price": 0.30,
                "no_price": 0.30,
                "resolved": False,
                "resolution": 0.0,
            },
        ])
        bt = SubDollarBacktester()
        result = bt.run(markets)
        assert result.metadata["n_opportunities"] == 0

    def test_profit_accounts_for_fees(self) -> None:
        """Profit should be strictly less than raw spread due to fees."""
        markets = _make_markets_df([
            {
                "market_id": "mkt-1",
                "question": "Fee test",
                "yes_price": 0.30,
                "no_price": 0.30,
                "resolved": True,
                "resolution": 1.0,
            },
        ])
        bt = SubDollarBacktester(initial_capital=10_000.0)
        result = bt.run(markets)
        raw_spread = 1.0 - 0.30 - 0.30  # 0.40
        assert float(result.pnl) < raw_spread
        assert float(result.pnl) > 0
        assert float(result.total_fees) > 0

    def test_many_markets(self) -> None:
        """Run on a larger dataset to verify vectorization handles scale."""
        markets = _simple_markets(n=100, arb_fraction=0.2)
        bt = SubDollarBacktester()
        result = bt.run(markets)
        assert result.metadata["n_markets_scanned"] == 100
        assert len(result.equity_curve) >= 1

    def test_equity_curve_starts_at_initial_capital(self) -> None:
        markets = _simple_markets(n=20, arb_fraction=0.5)
        bt = SubDollarBacktester(initial_capital=5000.0)
        result = bt.run(markets)
        assert result.equity_curve[0] == 5000.0

    def test_all_markets_at_exact_dollar(self) -> None:
        """YES + NO = exactly 1.0 should yield no arbs (no profit margin)."""
        markets = _make_markets_df([
            {
                "market_id": f"mkt-{i}",
                "question": f"Exact dollar {i}",
                "yes_price": 0.50,
                "no_price": 0.50,
                "resolved": True,
                "resolution": 1.0,
            }
            for i in range(5)
        ])
        bt = SubDollarBacktester()
        result = bt.run(markets)
        # At p=0.5, YES+NO=1.0 and fees make it unprofitable
        assert result.metadata["n_opportunities"] == 0


# ===========================================================================
# Correlation backtester tests
# ===========================================================================


class TestCorrelationBacktester:
    """Test correlation / implication arb detection."""

    def test_detects_implication_violation(self) -> None:
        """If A implies B but price(A) > price(B), that is a violation."""
        markets = _make_markets_df([
            {
                "market_id": "strong-claim",
                "question": "Team wins division",
                "yes_price": 0.70,
                "no_price": 0.30,
                "category": "sports",
                "resolved": True,
                "resolution": 1.0,
            },
            {
                "market_id": "weak-claim",
                "question": "Team makes playoffs",
                "yes_price": 0.50,
                "no_price": 0.50,
                "category": "sports",
                "resolved": True,
                "resolution": 1.0,
            },
        ])
        bt = CorrelationBacktester()
        result = bt.run(
            markets,
            implications=[("strong-claim", "weak-claim")],
        )
        assert result.metadata["n_trades"] == 1

    def test_no_violation_when_prices_consistent(self) -> None:
        markets = _make_markets_df([
            {
                "market_id": "strong",
                "question": "Wins division",
                "yes_price": 0.40,
                "no_price": 0.60,
                "category": "sports",
                "resolved": True,
                "resolution": 0.0,
            },
            {
                "market_id": "weak",
                "question": "Makes playoffs",
                "yes_price": 0.60,
                "no_price": 0.40,
                "category": "sports",
                "resolved": True,
                "resolution": 1.0,
            },
        ])
        bt = CorrelationBacktester()
        result = bt.run(
            markets,
            implications=[("strong", "weak")],
        )
        assert result.metadata["n_trades"] == 0

    def test_auto_detect_category_pairs(self) -> None:
        """Without explicit implications, detect within-category spreads."""
        markets = _make_markets_df([
            {
                "market_id": "a",
                "question": "A",
                "yes_price": 0.80,
                "no_price": 0.20,
                "category": "politics",
                "resolved": True,
                "resolution": 1.0,
            },
            {
                "market_id": "b",
                "question": "B",
                "yes_price": 0.40,
                "no_price": 0.60,
                "category": "politics",
                "resolved": True,
                "resolution": 0.0,
            },
        ])
        bt = CorrelationBacktester()
        result = bt.run(markets)
        # Spread = 0.80 - 0.40 = 0.40 > 0.02 threshold
        assert result.metadata["n_trades"] >= 1

    def test_empty_data(self) -> None:
        bt = CorrelationBacktester()
        result = bt.run(pl.DataFrame())
        assert result.metadata["n_trades"] == 0

    def test_single_market_no_pairs(self) -> None:
        """One market cannot form a pair."""
        markets = _make_markets_df([
            {
                "market_id": "solo",
                "question": "Solo",
                "yes_price": 0.50,
                "no_price": 0.50,
                "category": "crypto",
                "resolved": True,
                "resolution": 1.0,
            },
        ])
        bt = CorrelationBacktester()
        result = bt.run(markets)
        assert result.metadata["n_trades"] == 0


# ===========================================================================
# BacktestEngine tests
# ===========================================================================


class TestBacktestEngine:
    """Test the main BacktestEngine with VectorStrategy protocol."""

    def test_run_with_dummy_strategy(self) -> None:
        engine = BacktestEngine()
        markets = _simple_markets(n=20, arb_fraction=0.5)
        strategy = DummyVectorStrategy()
        result = engine.run(strategy, markets)
        assert result.strategy == "backtest"
        assert len(result.equity_curve) >= 1

    def test_run_empty_data(self) -> None:
        engine = BacktestEngine()
        strategy = DummyVectorStrategy()
        result = engine.run(strategy, pl.DataFrame())
        assert float(result.pnl) == 0

    def test_run_no_signals(self) -> None:
        """Strategy that produces no signals should return flat equity."""
        class NoSignals:
            def generate_signals(self, markets_df: pl.DataFrame) -> pl.DataFrame:
                return pl.DataFrame()

        engine = BacktestEngine()
        markets = _simple_markets(n=10)
        result = engine.run(NoSignals(), markets)
        assert result.equity_curve == [10_000.0]
        assert float(result.pnl) == 0

    def test_run_all_strategies(self) -> None:
        engine = BacktestEngine()
        markets = _simple_markets(n=20, arb_fraction=0.5)
        strategies = {
            "strat_a": DummyVectorStrategy(),
            "strat_b": DummyVectorStrategy(),
        }
        results = engine.run_all_strategies(strategies, markets)
        assert "strat_a" in results
        assert "strat_b" in results
        assert results["strat_a"].strategy == "strat_a"
        assert results["strat_b"].strategy == "strat_b"

    def test_custom_config(self) -> None:
        engine = BacktestEngine()
        markets = _simple_markets(n=10, arb_fraction=0.5)
        cfg = BacktestConfig(
            initial_capital=50_000.0,
            strategy_name="custom_test",
        )
        result = engine.run(DummyVectorStrategy(), markets, cfg)
        assert result.strategy == "custom_test"
        assert result.equity_curve[0] == 50_000.0

    def test_all_loss_scenario(self) -> None:
        """Strategy that always loses: buy at high price, resolve to 0."""
        class AlwaysLose:
            def generate_signals(self, markets_df: pl.DataFrame) -> pl.DataFrame:
                if markets_df.is_empty():
                    return pl.DataFrame()
                return markets_df.head(5).select(
                    pl.col("market_id"),
                    pl.lit("buy").alias("side"),
                    pl.lit(0.90).alias("price"),
                    pl.lit(10.0).alias("quantity"),
                    pl.lit(0.0).alias("resolution"),
                )

        engine = BacktestEngine()
        markets = _simple_markets(n=10)
        result = engine.run(AlwaysLose(), markets)
        assert float(result.pnl) < 0
        assert result.max_drawdown > 0

    def test_pnl_matches_equity_curve(self) -> None:
        """Total P&L should equal final equity - initial capital."""
        engine = BacktestEngine()
        markets = _simple_markets(n=20, arb_fraction=0.5)
        cfg = BacktestConfig(initial_capital=10_000.0)
        result = engine.run(DummyVectorStrategy(), markets, cfg)
        if len(result.equity_curve) > 1:
            pnl_from_curve = result.equity_curve[-1] - result.equity_curve[0]
            assert abs(float(result.pnl) - pnl_from_curve) < 1e-4


# ===========================================================================
# Walk-forward tests
# ===========================================================================


class TestWalkForward:
    """Verify walk-forward splits."""

    def test_walk_forward_produces_folds(self) -> None:
        engine = BacktestEngine()
        markets = _simple_markets(n=60, arb_fraction=0.5)
        results = engine.walk_forward(
            DummyVectorStrategy(), markets, n_folds=5
        )
        assert len(results) > 0
        assert len(results) <= 5

    def test_walk_forward_fold_sizes(self) -> None:
        engine = BacktestEngine()
        markets = _simple_markets(n=60, arb_fraction=0.5)
        results = engine.walk_forward(
            DummyVectorStrategy(), markets, n_folds=5
        )
        for wf in results:
            assert wf.best_params["train_size"] > 0
            assert wf.best_params["test_size"] > 0

    def test_walk_forward_expanding_window(self) -> None:
        """Training set should grow with each fold."""
        engine = BacktestEngine()
        markets = _simple_markets(n=60, arb_fraction=0.5)
        results = engine.walk_forward(
            DummyVectorStrategy(), markets, n_folds=4
        )
        if len(results) >= 2:
            train_sizes = [r.best_params["train_size"] for r in results]
            for i in range(1, len(train_sizes)):
                assert train_sizes[i] > train_sizes[i - 1]

    def test_walk_forward_too_few_rows(self) -> None:
        """With very few rows, walk_forward should return empty."""
        engine = BacktestEngine()
        markets = _simple_markets(n=3, arb_fraction=1.0)
        results = engine.walk_forward(
            DummyVectorStrategy(), markets, n_folds=5
        )
        assert results == []

    def test_walk_forward_empty_data(self) -> None:
        engine = BacktestEngine()
        results = engine.walk_forward(
            DummyVectorStrategy(), pl.DataFrame(), n_folds=5
        )
        assert results == []


# ===========================================================================
# Metrics tests (Polars-native)
# ===========================================================================


class TestPolarsMetrics:
    """Test Polars-native metric functions."""

    def test_sharpe_ratio_pl_matches_numpy(self) -> None:
        returns = [0.01, -0.005, 0.02, -0.01, 0.015, 0.005, -0.003]
        np_sharpe = sharpe_ratio(returns)
        pl_sharpe = sharpe_ratio_pl(pl.Series(returns))
        assert abs(np_sharpe - pl_sharpe) < 0.5  # same ballpark

    def test_sortino_ratio_pl_matches_numpy(self) -> None:
        returns = [0.01, -0.005, 0.02, -0.01, 0.015, 0.005, -0.003]
        np_val = sortino_ratio(returns)
        pl_val = sortino_ratio_pl(pl.Series(returns))
        assert abs(np_val - pl_val) < 0.5

    def test_max_drawdown_pl_matches_list(self) -> None:
        equity = [100.0, 105.0, 103.0, 108.0, 95.0, 100.0]
        list_dd = max_drawdown(equity)
        pl_dd = max_drawdown_pl(pl.Series(equity))
        assert abs(list_dd - pl_dd) < 1e-6

    def test_max_drawdown_pl_flat(self) -> None:
        equity = [100.0, 100.0, 100.0]
        assert max_drawdown_pl(pl.Series(equity)) == 0.0

    def test_max_drawdown_pl_monotonic_up(self) -> None:
        equity = [100.0, 110.0, 120.0, 130.0]
        assert max_drawdown_pl(pl.Series(equity)) == 0.0

    def test_win_rate_pl(self) -> None:
        pnl = pl.Series([1.0, -0.5, 2.0, -1.0, 0.5])
        wr = win_rate_pl(pnl)
        assert abs(wr - 3.0 / 5.0) < 1e-6

    def test_profit_factor_pl(self) -> None:
        pnl = pl.Series([1.0, -0.5, 2.0, -1.0, 0.5])
        pf = profit_factor_pl(pnl)
        gross_profit = 1.0 + 2.0 + 0.5
        gross_loss = 0.5 + 1.0
        assert abs(pf - gross_profit / gross_loss) < 1e-6

    def test_sharpe_empty(self) -> None:
        assert sharpe_ratio_pl(pl.Series([], dtype=pl.Float64)) == 0.0

    def test_sortino_empty(self) -> None:
        assert sortino_ratio_pl(pl.Series([], dtype=pl.Float64)) == 0.0

    def test_drawdown_empty(self) -> None:
        assert max_drawdown_pl(pl.Series([100.0])) == 0.0

    def test_win_rate_empty(self) -> None:
        assert win_rate_pl(pl.Series([], dtype=pl.Float64)) == 0.0

    def test_profit_factor_no_losses(self) -> None:
        pnl = pl.Series([1.0, 2.0, 3.0])
        assert profit_factor_pl(pnl) == float("inf")


# ===========================================================================
# Equity-to-returns helper
# ===========================================================================


class TestEquityToReturns:
    def test_basic(self) -> None:
        curve = [100.0, 110.0, 105.0]
        returns = _equity_to_returns(curve)
        assert len(returns) == 2
        assert abs(returns[0] - 0.10) < 1e-6
        assert abs(returns[1] - (-5.0 / 110.0)) < 1e-6

    def test_empty(self) -> None:
        assert _equity_to_returns([]) == []

    def test_single(self) -> None:
        assert _equity_to_returns([100.0]) == []

    def test_zero_in_curve(self) -> None:
        """Zero equity should produce 0.0 return, not division error."""
        returns = _equity_to_returns([0.0, 100.0])
        assert returns[0] == 0.0
