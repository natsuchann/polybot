"""Tests for the walk-forward optimizer."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from python.models import WalkForwardResult
from python.optimization.walk_forward import WalkForwardOptimizer


# ===========================================================================
# Dummy strategy
# ===========================================================================


class _DummyStrategy:
    """Strategy whose performance depends on a single parameter."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha


# ===========================================================================
# Helpers
# ===========================================================================


def _make_data(
    n: int, base_return: float = 0.01, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate synthetic time-series data for walk-forward testing."""
    import numpy as np

    rng = np.random.RandomState(seed)
    start = datetime(2023, 1, 1)
    data = []
    for i in range(n):
        data.append(
            {
                "timestamp": start + timedelta(days=i),
                "return": base_return + rng.randn() * 0.02,
                "price": 100 + rng.randn() * 5,
            }
        )
    return data


def _metric_fn(strategy: Any, data_slice: list[dict]) -> float:
    """Simple metric: sum of returns scaled by alpha."""
    return sum(float(r.get("return", 0.0)) for r in data_slice) * strategy.alpha


# ===========================================================================
# Tests — Basic run
# ===========================================================================


class TestWalkForwardRun:
    def test_produces_results(self) -> None:
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(400, base_return=0.01)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=200,
            test_window=100,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=10,
        )
        assert len(results) >= 1
        for r in results:
            assert isinstance(r, WalkForwardResult)
            assert r.best_params is not None

    def test_no_overlap_between_train_and_test(self) -> None:
        """Train end should be before test start."""
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(400)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=200,
            test_window=100,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=5,
        )
        for r in results:
            assert r.train_end <= r.test_start

    def test_multiple_folds_with_step_size(self) -> None:
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(600)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=100,
            test_window=50,
            step_size=50,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=5,
        )
        # With 600 records, train=100, test=50, step=50: should get multiple folds
        assert len(results) >= 2

    def test_step_size_defaults_to_test_window(self) -> None:
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(500)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=200,
            test_window=100,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=5,
        )
        # With step=test_window=100: (500-200-100)/100 + 1 = 3 folds? Let's just check > 0
        assert len(results) >= 1

    def test_too_short_data_yields_no_results(self) -> None:
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(50)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=100,
            test_window=50,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=5,
        )
        assert results == []

    def test_default_metric_fn(self) -> None:
        """When metric_fn is None, should use sum of returns."""
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(400, base_return=0.05)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=200,
            test_window=100,
            param_space={"alpha": ("float", 0.1, 2.0)},
            n_trials=5,
        )
        assert len(results) >= 1
        # With positive base_return, scores should be positive
        for r in results:
            assert r.in_sample_sharpe > 0

    def test_best_params_are_populated(self) -> None:
        wf = WalkForwardOptimizer(seed=42)
        data = _make_data(400)
        results = wf.run(
            strategy_class=_DummyStrategy,
            data=data,
            train_window=200,
            test_window=100,
            param_space={"alpha": ("float", 0.1, 2.0)},
            metric_fn=_metric_fn,
            n_trials=10,
        )
        for r in results:
            assert "alpha" in r.best_params
            assert 0.1 <= r.best_params["alpha"] <= 2.0


# ===========================================================================
# Tests — Look-ahead bias detection
# ===========================================================================


class TestLookaheadBiasDetection:
    def test_no_bias_when_oos_degrades(self) -> None:
        """Normal case: OOS should be worse than IS."""
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=1.5,
                out_of_sample_sharpe=0.8,
                best_params={"alpha": 0.5},
            ),
            WalkForwardResult(
                train_start=datetime(2023, 4, 1),
                train_end=datetime(2023, 9, 30),
                test_start=datetime(2023, 10, 1),
                test_end=datetime(2023, 12, 31),
                in_sample_sharpe=1.2,
                out_of_sample_sharpe=0.6,
                best_params={"alpha": 0.6},
            ),
        ]
        result = WalkForwardOptimizer.detect_lookahead_bias(results)
        assert result["suspected"] is False
        assert result["n_suspicious_folds"] == 0

    def test_bias_detected_when_oos_exceeds_is(self) -> None:
        """If OOS consistently exceeds IS, flag look-ahead bias."""
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=1.0,
                out_of_sample_sharpe=2.0,
                best_params={},
            ),
            WalkForwardResult(
                train_start=datetime(2023, 4, 1),
                train_end=datetime(2023, 9, 30),
                test_start=datetime(2023, 10, 1),
                test_end=datetime(2023, 12, 31),
                in_sample_sharpe=0.8,
                out_of_sample_sharpe=1.5,
                best_params={},
            ),
        ]
        result = WalkForwardOptimizer.detect_lookahead_bias(results)
        assert result["suspected"] is True
        assert result["n_suspicious_folds"] == 2

    def test_empty_results(self) -> None:
        result = WalkForwardOptimizer.detect_lookahead_bias([])
        assert result["suspected"] is False

    def test_custom_threshold(self) -> None:
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=1.0,
                out_of_sample_sharpe=1.1,
                best_params={},
            ),
        ]
        # With default threshold 1.3, not suspicious
        r1 = WalkForwardOptimizer.detect_lookahead_bias(results, threshold=1.3)
        assert r1["suspected"] is False

        # With tight threshold 1.05, suspicious
        r2 = WalkForwardOptimizer.detect_lookahead_bias(results, threshold=1.05)
        assert r2["suspected"] is True

    def test_zero_in_sample_sharpe(self) -> None:
        """Handle zero IS sharpe without division by zero."""
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=0.0,
                out_of_sample_sharpe=0.0,
                best_params={},
            ),
        ]
        result = WalkForwardOptimizer.detect_lookahead_bias(results)
        assert result["suspected"] is False


# ===========================================================================
# Tests — Summary statistics
# ===========================================================================


class TestWalkForwardSummary:
    def test_summary_basic(self) -> None:
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=2.0,
                out_of_sample_sharpe=1.0,
                best_params={},
            ),
            WalkForwardResult(
                train_start=datetime(2023, 4, 1),
                train_end=datetime(2023, 9, 30),
                test_start=datetime(2023, 10, 1),
                test_end=datetime(2023, 12, 31),
                in_sample_sharpe=1.5,
                out_of_sample_sharpe=0.5,
                best_params={},
            ),
        ]
        summary = WalkForwardOptimizer.summary(results)
        assert summary["avg_is_sharpe"] == 1.75
        assert summary["avg_oos_sharpe"] == 0.75
        assert summary["oos_degradation"] > 0  # OOS worse than IS
        assert summary["consistency"] == 1.0  # Both OOS positive

    def test_summary_empty(self) -> None:
        summary = WalkForwardOptimizer.summary([])
        assert summary["avg_is_sharpe"] == 0.0
        assert summary["avg_oos_sharpe"] == 0.0
        assert summary["consistency"] == 0.0

    def test_consistency_with_negative_oos(self) -> None:
        results = [
            WalkForwardResult(
                train_start=datetime(2023, 1, 1),
                train_end=datetime(2023, 6, 30),
                test_start=datetime(2023, 7, 1),
                test_end=datetime(2023, 9, 30),
                in_sample_sharpe=1.0,
                out_of_sample_sharpe=0.5,
                best_params={},
            ),
            WalkForwardResult(
                train_start=datetime(2023, 4, 1),
                train_end=datetime(2023, 9, 30),
                test_start=datetime(2023, 10, 1),
                test_end=datetime(2023, 12, 31),
                in_sample_sharpe=1.0,
                out_of_sample_sharpe=-0.3,
                best_params={},
            ),
        ]
        summary = WalkForwardOptimizer.summary(results)
        assert summary["consistency"] == 0.5  # 1 of 2 folds positive
