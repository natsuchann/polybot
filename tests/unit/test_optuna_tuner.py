"""Tests for the Optuna-based hyperparameter tuner."""

from __future__ import annotations

from typing import Any

from python.models import BestParams
from python.optimization.optuna_tuner import (
    STRATEGY_SPACES,
    OptunaTuner,
    get_strategy_space,
)

# ===========================================================================
# Dummy strategy for testing
# ===========================================================================


class _DummyStrategy:
    """A simple strategy whose backtest returns a score based on params."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.5) -> None:
        self.alpha = alpha
        self.beta = beta

    def backtest(self, data: Any) -> float:
        # Score peaks at alpha=0.7, beta=0.3
        return -(self.alpha - 0.7) ** 2 - (self.beta - 0.3) ** 2 + 1.0


class _NoBacktestStrategy:
    """Strategy without a backtest method."""

    def __init__(self, x: float = 0.0) -> None:
        self.x = x


# ===========================================================================
# Tests — Basic optimization
# ===========================================================================


class TestBasicOptimization:
    def test_optimize_with_default_objective(self) -> None:
        tuner = OptunaTuner(seed=42)
        space = {
            "alpha": ("float", 0.0, 1.0),
            "beta": ("float", 0.0, 1.0),
        }
        result = tuner.optimize(
            _DummyStrategy,
            data=None,
            n_trials=50,
            param_space=space,
        )
        assert isinstance(result, BestParams)
        assert result.n_trials == 50
        assert "alpha" in result.params
        assert "beta" in result.params
        # Optimal is alpha=0.7, beta=0.3 → score ~1.0
        assert result.score > 0.5

    def test_optimize_with_custom_objective(self) -> None:
        tuner = OptunaTuner(seed=42)

        def custom_obj(trial: Any, strategy_class: type, data: Any) -> float:
            x = trial.suggest_float("x", -5.0, 5.0)
            return -(x - 2.0) ** 2  # Maximum at x=2

        result = tuner.optimize(
            _DummyStrategy,
            data=None,
            n_trials=50,
            objective_fn=custom_obj,
        )
        assert isinstance(result, BestParams)
        assert "x" in result.params
        # Should be near 2.0
        assert abs(result.params["x"] - 2.0) < 1.0

    def test_optimize_no_backtest_method(self) -> None:
        """Strategy without backtest should return 0.0 score."""
        tuner = OptunaTuner(seed=42)
        space = {"x": ("float", 0.0, 1.0)}
        result = tuner.optimize(
            _NoBacktestStrategy,
            data=None,
            n_trials=5,
            param_space=space,
        )
        assert result.score == 0.0

    def test_optimize_integer_param(self) -> None:
        tuner = OptunaTuner(seed=42)

        def obj(trial: Any, cls: type, data: Any) -> float:
            n = trial.suggest_int("n", 1, 10)
            return -abs(n - 5)

        result = tuner.optimize(
            _DummyStrategy, data=None, n_trials=20, objective_fn=obj
        )
        assert isinstance(result.params["n"], int)

    def test_optimize_categorical_param(self) -> None:
        tuner = OptunaTuner(seed=42)
        space = {
            "mode": ("categorical", ["fast", "slow", "balanced"]),
        }

        class CatStrategy:
            def __init__(self, mode: str = "fast") -> None:
                self.mode = mode

            def backtest(self, data: Any) -> float:
                return {"fast": 0.5, "slow": 0.3, "balanced": 0.9}[self.mode]

        result = tuner.optimize(CatStrategy, data=None, n_trials=30, param_space=space)
        assert result.params["mode"] in ["fast", "slow", "balanced"]


# ===========================================================================
# Tests — Strategy-specific search spaces
# ===========================================================================


class TestStrategySpaces:
    def test_known_strategy_space(self) -> None:
        space = get_strategy_space("MarketMakerStrategy")
        assert "base_spread_bps" in space
        assert "inventory_skew_factor" in space
        assert "imbalance_skew_factor" in space

    def test_unknown_strategy_returns_empty(self) -> None:
        space = get_strategy_space("NonExistentStrategy")
        assert space == {}

    def test_subdollar_strategy_space(self) -> None:
        space = get_strategy_space("SubDollarStrategy")
        assert "default_fee_rate_bps" in space

    def test_all_spaces_are_valid(self) -> None:
        for _name, space in STRATEGY_SPACES.items():
            for param_name, spec in space.items():
                assert isinstance(param_name, str)
                assert isinstance(spec, tuple)
                assert spec[0] in ("float", "int", "categorical", "loguniform")


# ===========================================================================
# Tests — optimize_strategy convenience method
# ===========================================================================


class TestOptimizeStrategy:
    def test_optimize_known_strategy(self) -> None:
        """Should work for known strategies using the registry."""
        tuner = OptunaTuner(seed=42)

        # Use a custom objective to avoid needing real data
        def obj(trial: Any, cls: type, data: Any) -> float:
            bps = trial.suggest_int("base_spread_bps", 50, 500)
            inv = trial.suggest_float("inventory_skew_factor", 0.1, 1.0)
            imb = trial.suggest_float("imbalance_skew_factor", 0.1, 1.0)
            return -(bps - 200) ** 2 * 0.001 - (inv - 0.5) ** 2 - (imb - 0.5) ** 2

        result = tuner.optimize_strategy(
            "MarketMakerStrategy",
            data=None,
            n_trials=20,
            objective_fn=obj,
        )
        assert isinstance(result, BestParams)
        assert result.n_trials == 20

    def test_optimize_unknown_strategy_raises(self) -> None:
        tuner = OptunaTuner(seed=42)
        import pytest

        with pytest.raises(ValueError, match="Unknown strategy"):
            tuner.optimize_strategy("BogusStrategy", data=None, n_trials=5)


# ===========================================================================
# Tests — TOML conversion
# ===========================================================================


class TestTomlConversion:
    def test_basic_conversion(self) -> None:
        tuner = OptunaTuner()
        best = BestParams(
            params={"alpha": 0.7, "beta": 3, "mode": "fast"},
            score=1.5,
            n_trials=100,
        )
        toml = tuner.best_params_to_toml(best)
        assert toml["alpha"] == 0.7
        assert toml["beta"] == 3
        assert toml["mode"] == "fast"
        assert toml["_score"] == 1.5
        assert toml["_n_trials"] == 100

    def test_non_serializable_converted_to_string(self) -> None:
        tuner = OptunaTuner()
        best = BestParams(
            params={"weird": [1, 2, 3]},
            score=0.0,
            n_trials=1,
        )
        toml = tuner.best_params_to_toml(best)
        assert isinstance(toml["weird"], str)


# ===========================================================================
# Tests — Direction
# ===========================================================================


class TestDirection:
    def test_minimize_direction(self) -> None:
        tuner = OptunaTuner(direction="minimize", seed=42)

        def obj(trial: Any, cls: type, data: Any) -> float:
            x = trial.suggest_float("x", 0.0, 10.0)
            return (x - 3.0) ** 2  # Minimum at x=3

        result = tuner.optimize(
            _DummyStrategy, data=None, n_trials=30, objective_fn=obj
        )
        # Score should be near 0 (minimum)
        assert result.score < 2.0

    def test_maximize_is_default(self) -> None:
        tuner = OptunaTuner()
        assert tuner.direction == "maximize"


# ===========================================================================
# Tests — _suggest helper
# ===========================================================================


class TestSuggest:
    def test_loguniform(self) -> None:
        tuner = OptunaTuner(seed=42)

        def obj(trial: Any, cls: type, data: Any) -> float:
            lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
            return -abs(lr - 0.001)

        result = tuner.optimize(
            _DummyStrategy, data=None, n_trials=20, objective_fn=obj
        )
        assert "lr" in result.params
        assert 1e-5 <= result.params["lr"] <= 1e-1

    def test_resolve_space_uses_strategy_name(self) -> None:
        space = OptunaTuner._resolve_space(type("MarketMakerStrategy", (), {}))
        assert "base_spread_bps" in space

    def test_resolve_space_falls_back_to_default(self) -> None:
        space = OptunaTuner._resolve_space(type("UnknownStrat", (), {}))
        # Should fall back to default space
        assert "base_spread_bps" in space
