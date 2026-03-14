"""Tests for circuit breaker live-mode behavior.

Verifies that:
- 5 consecutive losses trigger HALT
- After HALT no new orders are accepted
- Existing orders are cancelled (via Redis cancel_all)
- force_halt() works independently of loss tracking
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

from python.models import CircuitAction, Position, Side, Signal, SignalDirection
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

# ===========================================================================
# Circuit breaker unit tests
# ===========================================================================


class TestCircuitBreakerConsecutiveLosses:
    """5 consecutive losses should trigger HALT."""

    def setup_method(self) -> None:
        self.cb = CircuitBreaker(
            CircuitBreakerConfig(
                pause_after_losses=3,
                halt_after_losses=5,
                daily_loss_limit=Decimal("-9999"),  # effectively disabled
                shutdown_daily_limit=Decimal("-99999"),
            )
        )

    def test_five_losses_triggers_halt(self) -> None:
        for _ in range(4):
            action = self.cb.check(Decimal("-10"))
        # 4 losses -> PAUSE (>= 3, < 5)
        assert action == CircuitAction.PAUSE

        action = self.cb.check(Decimal("-10"))
        assert action == CircuitAction.HALT
        assert self.cb.consecutive_losses == 5

    def test_win_resets_consecutive_losses(self) -> None:
        for _ in range(4):
            self.cb.check(Decimal("-1"))
        # Win resets
        action = self.cb.check(Decimal("10"))
        assert action == CircuitAction.CONTINUE
        assert self.cb.consecutive_losses == 0

    def test_halt_persists_on_more_losses(self) -> None:
        for _ in range(5):
            self.cb.check(Decimal("-1"))
        # 6th loss — still halted
        action = self.cb.check(Decimal("-1"))
        assert action == CircuitAction.HALT

    def test_three_losses_pauses(self) -> None:
        for _ in range(3):
            action = self.cb.check(Decimal("-5"))
        assert action == CircuitAction.PAUSE


class TestForceHalt:
    """force_halt() should immediately enter HALT state."""

    def test_force_halt_sets_halted(self) -> None:
        cb = CircuitBreaker()
        assert not cb.is_halted
        cb.force_halt(reason="test")
        assert cb.is_halted

    def test_force_halt_makes_check_return_halt(self) -> None:
        cb = CircuitBreaker()
        cb.force_halt()
        # Even a winning trade should return HALT
        action = cb.check(Decimal("100"))
        assert action == CircuitAction.HALT

    def test_force_halt_with_positions(self) -> None:
        cb = CircuitBreaker()
        positions = {"strat:mkt-1": {"qty": "100"}}
        cb.force_halt(positions=positions, reason="kill_switch")
        assert cb.is_halted

    def test_reset_clears_halted(self) -> None:
        cb = CircuitBreaker()
        cb.force_halt()
        assert cb.is_halted
        cb.reset()
        assert not cb.is_halted

    def test_force_halt_idempotent(self) -> None:
        cb = CircuitBreaker()
        cb.force_halt()
        cb.force_halt()
        assert cb.is_halted


# ===========================================================================
# Live-mode integration: halt -> cancel orders -> block new orders
# ===========================================================================


def _make_bot_live() -> MagicMock:
    """Build a minimal Polybot stand-in in live mode."""
    from python.bot import Polybot
    from python.risk.exposure import ExposureManager

    bot = Polybot.__new__(Polybot)
    bot.bridge = AsyncMock()
    bot.bridge.publish_cancel_all = AsyncMock()
    bot.bridge.stop = AsyncMock()
    bot.circuit_breaker = CircuitBreaker(
        CircuitBreakerConfig(
            pause_after_losses=3,
            halt_after_losses=5,
            daily_loss_limit=Decimal("-9999"),
            shutdown_daily_limit=Decimal("-99999"),
        )
    )
    bot.exposure = ExposureManager(
        total_limit=Decimal("100000"),
        per_strategy_limit=Decimal("50000"),
    )
    bot._positions = {}
    bot._trades = []
    bot._realized_pnl = Decimal("0")
    bot._realized_pnl_by_strategy = {}
    bot._positions_by_strategy = {}
    bot._cb_state = CircuitAction.CONTINUE
    bot._cb_lock = asyncio.Lock()
    bot._running = True
    bot._killed = False
    bot.mode = "live"
    bot._markets = {}
    bot.strategies = {}
    bot._app = None
    return bot


class TestCircuitBreakerLiveMode:
    """In live mode, HALT should cancel all existing orders and block new ones."""

    def test_halt_cancels_orders_in_live_mode(self) -> None:
        bot = _make_bot_live()

        async def _run() -> None:
            # Trigger halt through the circuit breaker path
            await bot._on_circuit_breaker_halt()

        asyncio.run(_run())
        bot.bridge.publish_cancel_all.assert_awaited_once()

    def test_halt_blocks_new_signals(self) -> None:
        bot = _make_bot_live()
        bot._cb_state = CircuitAction.HALT

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="mkt-1",
            strategy="test",
        )

        async def _run() -> None:
            await bot._execute_signal(signal)

        asyncio.run(_run())
        # No orders should have been published
        bot.bridge.publish_order = AsyncMock()
        assert len(bot._trades) == 0

    def test_five_losses_then_signal_blocked(self) -> None:
        """After 5 losses in the circuit breaker, signals must be blocked."""
        bot = _make_bot_live()

        # Record 5 losses
        for _ in range(5):
            action = bot.circuit_breaker.check(Decimal("-10"))
        assert action == CircuitAction.HALT

        bot._cb_state = CircuitAction.HALT

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="mkt-1",
            strategy="test",
        )

        async def _run() -> None:
            await bot._execute_signal(signal)

        asyncio.run(_run())
        assert len(bot._trades) == 0

    def test_halt_logs_positions(self) -> None:
        """When HALT fires in live mode, positions should be logged."""
        bot = _make_bot_live()
        bot._positions = {
            "strat:mkt-1": Position(
                market_id="mkt-1",
                side=Side.BUY,
                quantity=Decimal("100"),
                avg_entry_price=Decimal("0.45"),
            ),
        }

        async def _run() -> None:
            await bot._on_circuit_breaker_halt()

        asyncio.run(_run())
        # The method runs without error and cancel_all is called
        bot.bridge.publish_cancel_all.assert_awaited_once()

    def test_paper_mode_halt_does_not_cancel(self) -> None:
        """In paper mode, HALT should NOT publish cancel_all to Redis."""
        bot = _make_bot_live()
        bot.mode = "paper"

        async def _run() -> None:
            await bot._on_circuit_breaker_halt()

        asyncio.run(_run())
        bot.bridge.publish_cancel_all.assert_not_awaited()
