"""Monte Carlo simulation and walk-forward validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import structlog
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = structlog.get_logger()


class MCResult(BaseModel):
    """Summary of a Monte Carlo simulation."""

    mean_final_equity: float = 0.0
    median_final_equity: float = 0.0
    std_final_equity: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    prob_profit: float = 0.0
    worst_drawdown: float = 0.0
    best_equity: float = 0.0
    worst_equity: float = 0.0


class MonteCarloSimulator:
    """Run *N* simulations by resampling historical returns to build
    confidence intervals around strategy performance.
    """

    def __init__(
        self,
        n_simulations: int = 1000,
        confidence: float = 0.95,
        seed: int | None = 42,
    ) -> None:
        self.n_simulations = n_simulations
        self.confidence = confidence
        self._rng = np.random.default_rng(seed)

    def run(
        self,
        returns: Sequence[float],
        initial_equity: float = 10_000.0,
    ) -> MCResult:
        """Resample returns with replacement and simulate equity paths.

        Args:
            returns: Historical period returns.
            initial_equity: Starting capital.
        """
        arr = np.array(returns, dtype=np.float64)
        if len(arr) == 0:
            return MCResult()

        n_periods = len(arr)
        final_equities: list[float] = []
        worst_dd = 0.0

        for _ in range(self.n_simulations):
            sampled = self._rng.choice(arr, size=n_periods, replace=True)
            equity = initial_equity
            peak = equity
            path_dd = 0.0
            for r in sampled:
                equity *= 1 + r
                if equity > peak:
                    peak = equity
                dd = (peak - equity) / peak if peak > 0 else 0.0
                path_dd = max(path_dd, dd)
            final_equities.append(equity)
            worst_dd = max(worst_dd, path_dd)

        finals = np.array(final_equities)
        alpha = (1 - self.confidence) / 2

        result = MCResult(
            mean_final_equity=float(np.mean(finals)),
            median_final_equity=float(np.median(finals)),
            std_final_equity=float(np.std(finals)),
            ci_lower=float(np.quantile(finals, alpha)),
            ci_upper=float(np.quantile(finals, 1 - alpha)),
            prob_profit=float(np.mean(finals > initial_equity)),
            worst_drawdown=worst_dd,
            best_equity=float(np.max(finals)),
            worst_equity=float(np.min(finals)),
        )
        logger.info(
            "monte_carlo.complete",
            n_simulations=self.n_simulations,
            mean_equity=round(result.mean_final_equity, 2),
            prob_profit=round(result.prob_profit, 4),
        )
        return result

    def walk_forward(
        self,
        returns: Sequence[float],
        train_frac: float = 0.7,
        n_splits: int = 5,
        initial_equity: float = 10_000.0,
    ) -> list[MCResult]:
        """Rolling walk-forward Monte Carlo validation.

        Splits the return series into *n_splits* consecutive folds.  For
        each fold the training set grows by one fold and the test set is
        the next fold.  Monte Carlo simulation is run on each test fold.
        """
        arr = np.array(returns, dtype=np.float64)
        fold_size = len(arr) // (n_splits + 1)
        if fold_size < 2:
            return []

        results: list[MCResult] = []
        for i in range(1, n_splits + 1):
            test_start = i * fold_size
            test_end = test_start + fold_size
            if test_end > len(arr):
                break
            test_returns = arr[test_start:test_end]
            mc = self.run(test_returns.tolist(), initial_equity)
            results.append(mc)

        logger.info("monte_carlo.walk_forward_complete", splits=len(results))
        return results
