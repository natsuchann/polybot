"""Optuna-based hyperparameter tuner with TPE sampler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from python.models import BestParams

if TYPE_CHECKING:
    from collections.abc import Callable

logger = structlog.get_logger()


class OptunaTuner:
    """TPE (Tree-structured Parzen Estimator) hyperparameter search
    powered by Optuna.

    Usage::

        tuner = OptunaTuner()
        best = tuner.optimize(MyStrategy, data, n_trials=500)
    """

    def __init__(
        self,
        direction: str = "maximize",
        seed: int = 42,
    ) -> None:
        self.direction = direction
        self.seed = seed

    def optimize(
        self,
        strategy_class: type[Any],
        data: Any,
        n_trials: int = 500,
        param_space: dict[str, Any] | None = None,
        objective_fn: Callable[..., float] | None = None,
    ) -> BestParams:
        """Run TPE optimisation.

        Args:
            strategy_class: The strategy class to instantiate each trial.
            data: Data passed to the objective function / backtest.
            n_trials: Number of Optuna trials.
            param_space: Optional dict describing the search space.
                Keys are param names, values are tuples like
                ``("float", low, high)`` or ``("int", low, high)``
                or ``("categorical", [choices])``.
            objective_fn: Optional custom objective.  Signature:
                ``(trial, strategy_class, data) -> float``.
                If not provided, a default objective is created that
                instantiates the strategy with suggested params and
                calls ``strategy.backtest(data)`` expecting a float
                return (Sharpe or similar).
        """
        import optuna  # type: ignore[import-untyped]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction=self.direction, sampler=sampler)

        if objective_fn is not None:
            study.optimize(
                lambda trial: objective_fn(trial, strategy_class, data),
                n_trials=n_trials,
            )
        else:
            space = param_space or self._default_space()

            def _objective(trial: Any) -> float:
                params = self._suggest(trial, space)
                strategy = strategy_class(**params)
                result = strategy.backtest(data) if hasattr(strategy, "backtest") else 0.0
                return float(result)

            study.optimize(_objective, n_trials=n_trials)

        best = BestParams(
            params=study.best_params,
            score=study.best_value,
            n_trials=n_trials,
        )
        logger.info(
            "optuna.complete",
            best_score=round(best.score, 6),
            n_trials=n_trials,
            best_params=best.params,
        )
        return best

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _suggest(trial: Any, space: dict[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, spec in space.items():
            kind = spec[0]
            if kind == "float":
                params[name] = trial.suggest_float(name, spec[1], spec[2])
            elif kind == "int":
                params[name] = trial.suggest_int(name, spec[1], spec[2])
            elif kind == "categorical":
                params[name] = trial.suggest_categorical(name, spec[1])
            elif kind == "loguniform":
                params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        return params

    @staticmethod
    def _default_space() -> dict[str, Any]:
        return {
            "base_spread_bps": ("int", 50, 500),
            "inventory_skew_factor": ("float", 0.1, 1.0),
            "imbalance_skew_factor": ("float", 0.1, 1.0),
        }
