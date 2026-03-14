"""Optuna-based hyperparameter tuner with TPE sampler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from python.models import BestParams

if TYPE_CHECKING:
    from collections.abc import Callable

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Strategy-specific search spaces
# ---------------------------------------------------------------------------

STRATEGY_SPACES: dict[str, dict[str, Any]] = {
    "SubDollarStrategy": {
        "default_fee_rate_bps": ("int", 100, 400),
    },
    "CorrelationStrategy": {},
    "MarketMakerStrategy": {
        "base_spread_bps": ("int", 50, 500),
        "inventory_skew_factor": ("float", 0.1, 1.0),
        "imbalance_skew_factor": ("float", 0.1, 1.0),
    },
}


def get_strategy_space(strategy_name: str) -> dict[str, Any]:
    """Return the search space for a known strategy, or the default space."""
    return STRATEGY_SPACES.get(strategy_name, {})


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
            space = param_space or self._resolve_space(strategy_class)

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

    def optimize_strategy(
        self,
        strategy_name: str,
        data: Any,
        n_trials: int = 100,
        objective_fn: Callable[..., float] | None = None,
    ) -> BestParams:
        """Optimise a strategy by name using its predefined search space.

        This is a convenience method that looks up the strategy class and
        its search space from the registry.

        Args:
            strategy_name: Name of the strategy (e.g. "MarketMakerStrategy").
            data: Data for the objective function / backtest.
            n_trials: Number of Optuna trials.
            objective_fn: Optional custom objective.

        Returns:
            BestParams with optimal parameters and score.
        """
        strategy_class = _resolve_strategy_class(strategy_name)
        space = get_strategy_space(strategy_name)
        if not space:
            space = self._default_space()

        return self.optimize(
            strategy_class=strategy_class,
            data=data,
            n_trials=n_trials,
            param_space=space,
            objective_fn=objective_fn,
        )

    def best_params_to_toml(self, best: BestParams) -> dict[str, Any]:
        """Convert BestParams to a TOML-compatible dict.

        Ensures all values are TOML-serializable types
        (str, int, float, bool).
        """
        toml_dict: dict[str, Any] = {}
        for key, value in best.params.items():
            if isinstance(value, (int, float, str, bool)):
                toml_dict[key] = value
            else:
                toml_dict[key] = str(value)
        toml_dict["_score"] = best.score
        toml_dict["_n_trials"] = best.n_trials
        return toml_dict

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

    @staticmethod
    def _resolve_space(strategy_class: type[Any]) -> dict[str, Any]:
        """Look up the search space for a strategy class."""
        name = strategy_class.__name__
        space = get_strategy_space(name)
        if space:
            return space
        return OptunaTuner._default_space()


def _resolve_strategy_class(name: str) -> type[Any]:
    """Resolve a strategy class by name from the strategy package."""
    # Import lazily to avoid circular imports
    import python.strategy as strat_pkg

    cls = getattr(strat_pkg, name, None)
    if cls is None:
        raise ValueError(f"Unknown strategy: {name!r}")
    return cls
