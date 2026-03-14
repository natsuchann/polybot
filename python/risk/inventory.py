"""Inventory manager for market-making strategies."""

from __future__ import annotations

from decimal import Decimal

import structlog

from python.models import Side

logger = structlog.get_logger()

# Thresholds match the market-maker strategy
_WARN_RATIO = 0.25
_WIDEN_RATIO = 0.30
_FORCE_REDUCE_RATIO = 0.40


class InventoryManager:
    """Tracks one-sided inventory for market making and emits warnings
    when thresholds are breached.
    """

    def __init__(self, max_inventory: Decimal = Decimal("1000")) -> None:
        self.max_inventory = max_inventory
        self._long: Decimal = Decimal("0")
        self._short: Decimal = Decimal("0")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, side: Side, quantity: Decimal) -> None:
        """Record a fill on the given *side*.

        BUY increases long inventory; SELL increases short inventory.
        """
        if side == Side.BUY:
            self._long += quantity
        else:
            self._short += quantity

        net = self.net_position
        ratio = self.get_ratio()

        logger.debug(
            "inventory.update",
            side=side.value,
            quantity=str(quantity),
            long=str(self._long),
            short=str(self._short),
            net=str(net),
            ratio=round(ratio, 4),
        )

        if ratio >= _FORCE_REDUCE_RATIO:
            logger.error("inventory.force_reduce", ratio=round(ratio, 4))
        elif ratio >= _WIDEN_RATIO:
            logger.warning("inventory.widen", ratio=round(ratio, 4))
        elif ratio >= _WARN_RATIO:
            logger.info("inventory.warn", ratio=round(ratio, 4))

    def get_ratio(self) -> float:
        """Return the absolute net position as a fraction of max inventory."""
        if self.max_inventory == 0:
            return 0.0
        return float(abs(self.net_position) / self.max_inventory)

    def should_widen(self) -> bool:
        """Return ``True`` if the market maker should widen its spread."""
        return self.get_ratio() >= _WIDEN_RATIO

    def should_force_reduce(self) -> bool:
        """Return ``True`` if inventory is critical and must be reduced."""
        return self.get_ratio() >= _FORCE_REDUCE_RATIO

    @property
    def net_position(self) -> Decimal:
        return self._long - self._short

    @property
    def long_position(self) -> Decimal:
        return self._long

    @property
    def short_position(self) -> Decimal:
        return self._short

    def reset(self) -> None:
        self._long = Decimal("0")
        self._short = Decimal("0")
        logger.info("inventory.reset")
