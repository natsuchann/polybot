"""Position reconciliation — compares local state vs API positions."""

from __future__ import annotations

from decimal import Decimal

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger()


class Discrepancy(BaseModel):
    """A single mismatch between local and API position state."""

    market_id: str
    local_qty: Decimal = Decimal("0")
    api_qty: Decimal = Decimal("0")
    difference: Decimal = Decimal("0")


class ReconciliationResult(BaseModel):
    """Full result of a reconciliation run."""

    discrepancies: list[Discrepancy] = Field(default_factory=list)
    matched: int = 0
    local_only: int = 0
    api_only: int = 0

    @property
    def is_clean(self) -> bool:
        return len(self.discrepancies) == 0


class PositionReconciler:
    """Compares local position state vs what the Polymarket API reports.

    Usage::

        reconciler = PositionReconciler()
        result = reconciler.reconcile(local_positions, api_positions)
        for d in result.discrepancies:
            print(d)
    """

    def reconcile(
        self,
        local_positions: dict[str, Decimal],
        api_positions: dict[str, Decimal],
    ) -> ReconciliationResult:
        """Compare *local_positions* and *api_positions* and return discrepancies.

        Both dicts map ``market_id`` to a quantity (signed Decimal).
        """
        all_markets = set(local_positions.keys()) | set(api_positions.keys())
        discrepancies: list[Discrepancy] = []
        matched = 0
        local_only = 0
        api_only = 0

        for market_id in sorted(all_markets):
            local_qty = local_positions.get(market_id, Decimal("0"))
            api_qty = api_positions.get(market_id, Decimal("0"))
            diff = local_qty - api_qty

            in_local = market_id in local_positions
            in_api = market_id in api_positions

            if diff != Decimal("0"):
                discrepancies.append(
                    Discrepancy(
                        market_id=market_id,
                        local_qty=local_qty,
                        api_qty=api_qty,
                        difference=diff,
                    )
                )
                if in_local and not in_api:
                    local_only += 1
                    logger.warning(
                        "reconciliation.local_only",
                        market_id=market_id,
                        local_qty=str(local_qty),
                    )
                elif in_api and not in_local:
                    api_only += 1
                    logger.warning(
                        "reconciliation.api_only",
                        market_id=market_id,
                        api_qty=str(api_qty),
                    )
                else:
                    logger.warning(
                        "reconciliation.quantity_mismatch",
                        market_id=market_id,
                        local_qty=str(local_qty),
                        api_qty=str(api_qty),
                        difference=str(diff),
                    )
            else:
                matched += 1

        result = ReconciliationResult(
            discrepancies=discrepancies,
            matched=matched,
            local_only=local_only,
            api_only=api_only,
        )

        logger.info(
            "reconciliation.complete",
            matched=matched,
            discrepancies=len(discrepancies),
            local_only=local_only,
            api_only=api_only,
        )
        return result
