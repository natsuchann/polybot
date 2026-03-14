"""Tests for the kill switch functionality in Polybot."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

from python.models import CircuitAction, Position, Side

# ---------------------------------------------------------------------------
# Helpers — build a minimal Polybot-like object without config files / Redis
# ---------------------------------------------------------------------------


def _make_bot() -> MagicMock:
    """Build a lightweight Polybot stand-in with the real kill() method wired in."""
    from python.bot import Polybot
    from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

    bot = Polybot.__new__(Polybot)
    bot.bridge = AsyncMock()
    bot.bridge.publish_cancel_all = AsyncMock()
    bot.bridge.stop = AsyncMock()
    bot.circuit_breaker = CircuitBreaker(CircuitBreakerConfig())
    bot.exposure = MagicMock()
    bot._positions = {}
    bot._trades = []
    bot._realized_pnl = Decimal("0")
    bot._realized_pnl_by_strategy = {}
    bot._positions_by_strategy = {}
    bot._cb_state = CircuitAction.CONTINUE
    bot._cb_lock = asyncio.Lock()
    bot._running = True
    bot._killed = False
    bot.mode = "paper"
    bot._markets = {}
    bot.strategies = {}
    bot._app = None
    return bot


# ===========================================================================
# Tests
# ===========================================================================


class TestKillSwitch:
    """Kill switch should: cancel all orders, log positions, set SHUTDOWN, stop bot."""

    def test_kill_cancels_all_orders(self) -> None:
        bot = _make_bot()
        asyncio.run(bot.kill())
        bot.bridge.publish_cancel_all.assert_awaited_once()

    def test_kill_sets_shutdown_state(self) -> None:
        bot = _make_bot()
        asyncio.run(bot.kill())
        assert bot._cb_state == CircuitAction.SHUTDOWN

    def test_kill_stops_bot(self) -> None:
        bot = _make_bot()
        asyncio.run(bot.kill())
        assert bot._running is False

    def test_kill_logs_positions(self) -> None:
        """Positions should be captured at kill time (tested via circuit_breaker.force_halt)."""
        bot = _make_bot()
        bot._positions = {
            "strat:mkt-1": Position(
                market_id="mkt-1",
                side=Side.BUY,
                quantity=Decimal("50"),
                avg_entry_price=Decimal("0.40"),
                unrealized_pnl=Decimal("5"),
            ),
            "strat:mkt-2": Position(
                market_id="mkt-2",
                side=Side.SELL,
                quantity=Decimal("30"),
                avg_entry_price=Decimal("0.60"),
                unrealized_pnl=Decimal("-2"),
            ),
        }
        asyncio.run(bot.kill())
        # Circuit breaker should have been force-halted with positions
        assert bot.circuit_breaker.is_halted

    def test_kill_is_idempotent(self) -> None:
        """Calling kill() twice should not double-publish cancel_all."""
        bot = _make_bot()
        asyncio.run(bot.kill())
        asyncio.run(bot.kill())
        bot.bridge.publish_cancel_all.assert_awaited_once()

    def test_kill_with_no_positions(self) -> None:
        """Kill should work gracefully even when there are no open positions."""
        bot = _make_bot()
        bot._positions = {}
        asyncio.run(bot.kill())
        assert bot._cb_state == CircuitAction.SHUTDOWN
        bot.bridge.publish_cancel_all.assert_awaited_once()

    def test_kill_tolerates_cancel_error(self) -> None:
        """If publish_cancel_all raises, kill should still complete."""
        bot = _make_bot()
        bot.bridge.publish_cancel_all = AsyncMock(side_effect=RuntimeError("redis down"))
        # Should not raise
        asyncio.run(bot.kill())
        assert bot._cb_state == CircuitAction.SHUTDOWN
        assert bot._running is False


class TestKillEndpoint:
    """The /kill HTTP endpoint should trigger the kill switch."""

    def test_kill_handler_returns_activated(self) -> None:
        from aiohttp.test_utils import make_mocked_request

        bot = _make_bot()

        async def _run() -> dict:
            resp = await bot._kill_handler(make_mocked_request("POST", "/kill"))
            import orjson

            return orjson.loads(resp.body)

        result = asyncio.run(_run())
        assert result["status"] == "kill_switch_activated"
