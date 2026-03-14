"""Walk-forward optimisation with rolling windows."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

import structlog

from python.models import WalkForwardResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = structlog.get_logger()


class WalkForwardOptimizer:
    """Rolling-window optimisation.

    The data is split into overlapping (train, test) windows that advance
    by *step_size*.  For each window the strategy is optimised on the
    training set, then evaluated on the test set.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def run(
        self,
        strategy_class: type[Any],
        data: Sequence[dict[str, Any]],
        train_window: int = 252,
        test_window: int = 63,
        step_size: int | None = None,
        param_space: dict[str, Any] | None = None,
        metric_fn: Callable[..., float] | None = None,
    ) -> list[WalkForwardResult]:
        """Execute a walk-forward optimisation.

        Args:
            strategy_class: Strategy class to instantiate.
            data: Chronologically ordered records (list of dicts with at
                least ``timestamp`` and ``return`` keys).
            train_window: Number of records in the training window.
            test_window: Number of records in the test window.
            step_size: How far to advance the window each iteration.
                Defaults to *test_window*.
            param_space: Param space dict passed to the tuner.
            metric_fn: ``(strategy, data_slice) -> float`` scorer.
                Defaults to ``sum(r["return"] for r in data_slice)``.
        """
        import optuna  # type: ignore[import-untyped]

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        if step_size is None:
            step_size = test_window

        if metric_fn is None:

            def metric_fn(strategy: Any, slice_: Sequence[dict]) -> float:  # type: ignore[misc]
                return sum(float(r.get("return", 0.0)) for r in slice_)

        results: list[WalkForwardResult] = []
        idx = 0

        while idx + train_window + test_window <= len(data):
            train_slice = data[idx : idx + train_window]
            test_slice = data[idx + train_window : idx + train_window + test_window]

            train_start = _get_ts(train_slice[0])
            train_end = _get_ts(train_slice[-1])
            test_start = _get_ts(test_slice[0])
            test_end = _get_ts(test_slice[-1])

            # --- In-sample optimisation ---
            space = param_space or {
                "base_spread_bps": ("int", 50, 500),
                "inventory_skew_factor": ("float", 0.1, 1.0),
            }
            sampler = optuna.samplers.TPESampler(seed=self.seed)
            study = optuna.create_study(direction="maximize", sampler=sampler)

            def _objective(
                trial: Any, ts: Sequence[dict] = train_slice, space: dict = space
            ) -> float:
                params = _suggest(trial, space)
                strat = strategy_class(**params)
                return metric_fn(strat, ts)  # type: ignore[misc]

            study.optimize(_objective, n_trials=100, show_progress_bar=False)

            best_params = study.best_params
            in_sample_score = study.best_value

            # --- Out-of-sample evaluation ---
            strat = strategy_class(**best_params)
            oos_score = metric_fn(strat, test_slice)  # type: ignore[misc]

            results.append(
                WalkForwardResult(
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    in_sample_sharpe=float(in_sample_score),
                    out_of_sample_sharpe=float(oos_score),
                    best_params=best_params,
                )
            )
            logger.info(
                "walk_forward.fold",
                fold=len(results),
                is_sharpe=round(in_sample_score, 4),
                oos_sharpe=round(oos_score, 4),
            )
            idx += step_size

        logger.info("walk_forward.complete", folds=len(results))
        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_ts(record: dict[str, Any]) -> datetime:
    ts = record.get("timestamp")
    if isinstance(ts, datetime):
        return ts
    return datetime.utcnow()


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
