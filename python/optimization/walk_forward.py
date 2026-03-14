"""Walk-forward optimisation with rolling windows."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog

from python.models import WalkForwardResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = structlog.get_logger()

# Maximum acceptable ratio of OOS/IS performance before flagging look-ahead bias.
# If OOS performance is *better* than IS by more than this margin, something is wrong.
_LOOKAHEAD_THRESHOLD = 1.3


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
        n_trials: int = 100,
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
            n_trials: Number of Optuna trials per fold.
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

            study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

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

    @staticmethod
    def detect_lookahead_bias(
        results: list[WalkForwardResult],
        threshold: float = _LOOKAHEAD_THRESHOLD,
    ) -> dict[str, Any]:
        """Detect potential look-ahead bias in walk-forward results.

        Look-ahead bias is suspected when out-of-sample performance
        consistently matches or exceeds in-sample performance, which
        suggests future data is leaking into training.

        Args:
            results: List of WalkForwardResult from a walk-forward run.
            threshold: If the OOS/IS ratio exceeds this value on average
                across folds, flag potential bias.

        Returns:
            Dict with keys:
              - suspected: bool indicating if bias is suspected
              - avg_oos_is_ratio: average OOS/IS ratio across folds
              - n_suspicious_folds: count of folds where OOS > IS
              - message: human-readable explanation
        """
        if not results:
            return {
                "suspected": False,
                "avg_oos_is_ratio": 0.0,
                "n_suspicious_folds": 0,
                "message": "No results to analyze.",
            }

        ratios: list[float] = []
        n_suspicious = 0

        for r in results:
            if r.in_sample_sharpe != 0:
                ratio = r.out_of_sample_sharpe / r.in_sample_sharpe
            elif r.out_of_sample_sharpe > 0:
                ratio = float("inf")
            else:
                ratio = 1.0

            ratios.append(ratio)
            if ratio > threshold:
                n_suspicious += 1

        avg_ratio = float(np.mean(ratios)) if ratios else 0.0
        suspected = n_suspicious > len(results) / 2

        if suspected:
            msg = (
                f"LOOK-AHEAD BIAS SUSPECTED: {n_suspicious}/{len(results)} folds "
                f"have OOS/IS ratio > {threshold:.1f} (avg ratio: {avg_ratio:.2f}). "
                f"Out-of-sample performance should generally degrade vs in-sample."
            )
            logger.warning("walk_forward.lookahead_bias", message=msg)
        else:
            msg = (
                f"No look-ahead bias detected: {n_suspicious}/{len(results)} folds "
                f"flagged (avg OOS/IS ratio: {avg_ratio:.2f})."
            )

        return {
            "suspected": suspected,
            "avg_oos_is_ratio": round(avg_ratio, 4),
            "n_suspicious_folds": n_suspicious,
            "message": msg,
        }

    @staticmethod
    def summary(results: list[WalkForwardResult]) -> dict[str, float]:
        """Compute summary statistics from walk-forward results.

        Returns:
            Dict with avg_is_sharpe, avg_oos_sharpe, oos_degradation,
            and consistency (fraction of folds where OOS is positive).
        """
        if not results:
            return {
                "avg_is_sharpe": 0.0,
                "avg_oos_sharpe": 0.0,
                "oos_degradation": 0.0,
                "consistency": 0.0,
            }

        is_sharpes = [r.in_sample_sharpe for r in results]
        oos_sharpes = [r.out_of_sample_sharpe for r in results]

        avg_is = float(np.mean(is_sharpes))
        avg_oos = float(np.mean(oos_sharpes))
        degradation = (avg_is - avg_oos) / abs(avg_is) if avg_is != 0 else 0.0
        consistency = sum(1 for s in oos_sharpes if s > 0) / len(oos_sharpes)

        return {
            "avg_is_sharpe": round(avg_is, 4),
            "avg_oos_sharpe": round(avg_oos, 4),
            "oos_degradation": round(degradation, 4),
            "consistency": round(consistency, 4),
        }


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
