"""Exposure management — per-strategy and total exposure tracking."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

import structlog

logger = structlog.get_logger()


class ExposureManager:
    """Tracks dollar exposure per strategy and enforces limits.

    * Per-strategy limit: prevents any single strategy from taking on
      too much risk.
    * Total limit: hard cap on the aggregate exposure across all
      strategies.
    """

    def __init__(
        self,
        per_strategy_limit: Decimal = Decimal("5000"),
        total_limit: Decimal = Decimal("20000"),
    ) -> None:
        self.per_strategy_limit = per_strategy_limit
        self.total_limit = total_limit
        self._exposure: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def can_trade(self, strategy: str, amount: Decimal) -> bool:
        """Check whether adding *amount* to *strategy* would breach limits."""
        new_strategy_exp = self._exposure[strategy] + amount
        new_total = self.get_total() + amount

        if new_strategy_exp > self.per_strategy_limit:
            logger.warning(
                "exposure.strategy_limit",
                strategy=strategy,
                current=str(self._exposure[strategy]),
                requested=str(amount),
                limit=str(self.per_strategy_limit),
            )
            return False

        if new_total > self.total_limit:
            logger.warning(
                "exposure.total_limit",
                current_total=str(self.get_total()),
                requested=str(amount),
                limit=str(self.total_limit),
            )
            return False

        return True

    def update(self, strategy: str, amount: Decimal) -> None:
        """Adjust the exposure for *strategy* by *amount*.

        Use a negative *amount* when closing / reducing a position.
        """
        self._exposure[strategy] += amount
        # Clamp to zero — exposure shouldn't go negative
        if self._exposure[strategy] < 0:
            self._exposure[strategy] = Decimal("0")

        logger.debug(
            "exposure.update",
            strategy=strategy,
            delta=str(amount),
            new_exposure=str(self._exposure[strategy]),
            total=str(self.get_total()),
        )

    def get_total(self) -> Decimal:
        """Return the aggregate exposure across all strategies."""
        return sum(self._exposure.values(), Decimal("0"))

    def get_strategy_exposure(self, strategy: str) -> Decimal:
        return self._exposure[strategy]

    def get_all(self) -> dict[str, Decimal]:
        return dict(self._exposure)

    def reset(self, strategy: str | None = None) -> None:
        """Reset exposure for a single strategy or all strategies."""
        if strategy:
            self._exposure[strategy] = Decimal("0")
        else:
            self._exposure.clear()
        logger.info("exposure.reset", strategy=strategy or "all")
