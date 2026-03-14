"""Meta-controller — allocates capital across strategies using half-Kelly sizing."""

from __future__ import annotations

import math
from collections import defaultdict

import structlog

logger = structlog.get_logger()

_DEFAULT_WINDOW = 100


class MetaController:
    """Allocates capital across strategies based on their trailing performance.

    Uses half-Kelly criterion on a rolling window of each strategy's P&L
    to decide what fraction of capital each strategy should receive.
    """

    def __init__(self, window: int = _DEFAULT_WINDOW, max_allocation: float = 0.40) -> None:
        self.window = window
        self.max_allocation = max_allocation
        self._history: dict[str, list[float]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_performance(self, strategy: str, pnl: float) -> None:
        """Record a P&L observation for *strategy*."""
        self._history[strategy].append(pnl)
        # Keep only the trailing window
        if len(self._history[strategy]) > self.window:
            self._history[strategy] = self._history[strategy][-self.window :]

    def allocate(self, strategy_metrics: dict[str, dict] | None = None) -> dict[str, float]:
        """Return target allocation fractions that sum to <= 1.0.

        If *strategy_metrics* is provided it should map strategy names to
        dicts with optional keys ``win_rate``, ``avg_win``, ``avg_loss``
        for direct Kelly computation.  Otherwise the trailing P&L window
        is used.
        """
        raw_kelly: dict[str, float] = {}

        for name, history in self._history.items():
            if len(history) < 5:
                raw_kelly[name] = 0.0
                continue

            # Derive win_rate, avg_win, avg_loss from history
            wins = [p for p in history if p > 0]
            losses = [p for p in history if p <= 0]
            win_rate = len(wins) / len(history) if history else 0.0
            avg_win = sum(wins) / len(wins) if wins else 0.0
            avg_loss = abs(sum(losses) / len(losses)) if losses else 1.0

            raw_kelly[name] = self._half_kelly(win_rate, avg_win, avg_loss)

        # Override with explicit metrics if provided
        if strategy_metrics:
            for name, m in strategy_metrics.items():
                wr = m.get("win_rate", 0.0)
                aw = m.get("avg_win", 0.0)
                al = m.get("avg_loss", 1.0)
                raw_kelly[name] = self._half_kelly(wr, aw, al)

        # Normalise so the total allocation does not exceed 1.0
        total = sum(max(0.0, k) for k in raw_kelly.values())
        allocations: dict[str, float] = {}
        for name, k in raw_kelly.items():
            frac = max(0.0, k)
            if total > 1.0:
                frac = frac / total
            frac = min(frac, self.max_allocation)
            allocations[name] = round(frac, 6)

        logger.info(
            "meta_controller.allocate",
            allocations=allocations,
            total=round(sum(allocations.values()), 4),
        )
        return allocations

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _half_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Compute half-Kelly fraction.

        f* = 0.5 * (p / loss_ratio - q / 1)
           where p = win_rate, q = 1 - p, loss_ratio = avg_loss / avg_win
        """
        if avg_win <= 0 or avg_loss <= 0 or win_rate <= 0:
            return 0.0
        q = 1.0 - win_rate
        b = avg_win / avg_loss  # odds ratio
        kelly = (win_rate * b - q) / b
        half = kelly / 2.0
        return max(0.0, half)
