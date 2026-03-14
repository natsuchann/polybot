"""Circuit breaker — halts trading after consecutive losses or drawdown."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from python.models import CircuitAction

logger = structlog.get_logger()


class CircuitBreakerConfig:
    """Thresholds for the circuit breaker."""

    def __init__(
        self,
        max_consecutive_losses: int = 5,
        daily_loss_limit: Decimal = Decimal("-500"),
        weekly_loss_limit: Decimal = Decimal("-2000"),
        pause_after_losses: int = 3,
        halt_after_losses: int = 5,
        shutdown_daily_limit: Decimal = Decimal("-1000"),
    ) -> None:
        self.max_consecutive_losses = max_consecutive_losses
        self.daily_loss_limit = daily_loss_limit
        self.weekly_loss_limit = weekly_loss_limit
        self.pause_after_losses = pause_after_losses
        self.halt_after_losses = halt_after_losses
        self.shutdown_daily_limit = shutdown_daily_limit


class CircuitBreaker:
    """Tracks consecutive losses, daily P&L, and weekly P&L.

    After each trade result the ``check`` method returns one of:

    * ``CONTINUE`` — keep trading
    * ``PAUSE`` — pause briefly (e.g. skip next round)
    * ``HALT`` — stop for the day
    * ``SHUTDOWN`` — kill all activity immediately
    """

    def __init__(self, config: CircuitBreakerConfig | None = None) -> None:
        self.config = config or CircuitBreakerConfig()
        self._consecutive_losses: int = 0
        self._daily_pnl: Decimal = Decimal("0")
        self._weekly_pnl: Decimal = Decimal("0")
        self._total_trades: int = 0
        self._halted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check(self, trade_pnl: Decimal) -> CircuitAction:
        """Record a trade result and return the appropriate action."""
        if self._halted:
            return CircuitAction.HALT

        self._total_trades += 1
        self._daily_pnl += trade_pnl
        self._weekly_pnl += trade_pnl

        if trade_pnl < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

        action = self._evaluate()

        logger.info(
            "circuit_breaker.check",
            pnl=str(trade_pnl),
            daily=str(self._daily_pnl),
            weekly=str(self._weekly_pnl),
            consec_losses=self._consecutive_losses,
            action=action.value,
        )
        return action

    def force_halt(
        self,
        *,
        positions: dict[str, Any] | None = None,
        reason: str = "manual",
    ) -> None:
        """Immediately enter HALT state regardless of current metrics.

        Parameters
        ----------
        positions:
            Optional snapshot of current positions to log alongside the halt event.
        reason:
            Human-readable reason for the forced halt.
        """
        self._halted = True
        logger.error(
            "circuit_breaker.force_halt",
            reason=reason,
            daily_pnl=str(self._daily_pnl),
            weekly_pnl=str(self._weekly_pnl),
            consec_losses=self._consecutive_losses,
            positions=positions,
        )

    @property
    def is_halted(self) -> bool:
        """Return ``True`` if the circuit breaker has been force-halted."""
        return self._halted

    def reset(self) -> None:
        """Reset all counters (e.g. at the start of a new day)."""
        self._consecutive_losses = 0
        self._daily_pnl = Decimal("0")
        self._total_trades = 0
        self._halted = False
        logger.info("circuit_breaker.reset")

    def reset_weekly(self) -> None:
        """Reset the weekly P&L counter."""
        self._weekly_pnl = Decimal("0")
        logger.info("circuit_breaker.reset_weekly")

    @property
    def daily_pnl(self) -> Decimal:
        return self._daily_pnl

    @property
    def weekly_pnl(self) -> Decimal:
        return self._weekly_pnl

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    # ------------------------------------------------------------------
    # Internal evaluation
    # ------------------------------------------------------------------

    def _evaluate(self) -> CircuitAction:
        cfg = self.config

        # Shutdown conditions
        if self._daily_pnl <= cfg.shutdown_daily_limit:
            logger.error(
                "circuit_breaker.shutdown",
                reason="daily_loss_limit_exceeded",
                daily_pnl=str(self._daily_pnl),
            )
            return CircuitAction.SHUTDOWN

        if self._weekly_pnl <= cfg.weekly_loss_limit:
            logger.error(
                "circuit_breaker.shutdown",
                reason="weekly_loss_limit_exceeded",
                weekly_pnl=str(self._weekly_pnl),
            )
            return CircuitAction.SHUTDOWN

        # Halt conditions
        if self._consecutive_losses >= cfg.halt_after_losses:
            logger.warning(
                "circuit_breaker.halt",
                reason="consecutive_losses",
                count=self._consecutive_losses,
            )
            return CircuitAction.HALT

        if self._daily_pnl <= cfg.daily_loss_limit:
            logger.warning(
                "circuit_breaker.halt",
                reason="daily_loss_limit",
                daily_pnl=str(self._daily_pnl),
            )
            return CircuitAction.HALT

        # Pause conditions
        if self._consecutive_losses >= cfg.pause_after_losses:
            logger.info(
                "circuit_breaker.pause",
                reason="consecutive_losses",
                count=self._consecutive_losses,
            )
            return CircuitAction.PAUSE

        return CircuitAction.CONTINUE
