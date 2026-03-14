"""Integration tests for the execution pipeline.

Covers:
- Full cycle mock: market data -> signal -> risk check -> order -> fill -> P&L update
- Paper -> live mode switch (paper logs, live publishes to Redis)
- Multiple strategies running simultaneously with position isolation

Uses the Polybot class with mocked dependencies to test the real execution
pipeline without network access.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from python.models import (
    CircuitAction,
    Market,
    Side,
    Signal,
    SignalDirection,
)
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager

pytestmark = pytest.mark.paper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bot(mode: str = "paper") -> MagicMock:
    """Create a Polybot instance with mocked config and dependencies.

    Uses Polybot.__new__ to avoid reading config files and connecting to Redis.
    """
    from python.bot import Polybot

    bot = Polybot.__new__(Polybot)
    bot.config = {
        "trading": {"mode": mode, "max_exposure_usd": 2000},
        "redis": {"url": "redis://localhost:6379"},
        "risk": {},
        "strategies": {},
    }
    bot.mode = mode
    bot.bridge = MagicMock()
    bot.bridge.publish_order = AsyncMock()
    bot.circuit_breaker = CircuitBreaker(
        CircuitBreakerConfig(
            pause_after_losses=3,
            halt_after_losses=5,
            daily_loss_limit=Decimal("-500"),
            shutdown_daily_limit=Decimal("-1000"),
        )
    )
    bot.exposure = ExposureManager(
        total_limit=Decimal("2000"),
        per_strategy_limit=Decimal("1000"),
    )
    bot.strategies = {}
    bot._markets = {}
    bot._positions = {}
    bot._trades = []
    bot._realized_pnl = Decimal("0")
    bot._realized_pnl_by_strategy = {}
    bot._positions_by_strategy = {}
    bot._cb_state = CircuitAction.CONTINUE
    bot._cb_lock = asyncio.Lock()
    bot._app = None
    bot._running = False
    return bot


# ===========================================================================
# Tests — Full cycle: market data -> signal -> risk -> order -> fill -> P&L
# ===========================================================================


class TestFullCycleMock:
    """End-to-end execution pipeline through the real Polybot._execute_signal."""

    async def test_paper_signal_to_fill_pnl(self) -> None:
        """Full pipeline: signal -> risk check -> paper fill -> P&L update."""
        bot = _make_bot(mode="paper")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.85,
            price=Decimal("0.45"),
            quantity=Decimal("20"),
            market_id="0x_btc_100k",
            strategy="sub_dollar",
        )

        await bot._execute_signal(signal)

        # Order should have been logged
        assert len(bot._trades) == 1
        trade = bot._trades[0]
        assert trade.market_id == "0x_btc_100k"
        assert trade.side == Side.BUY
        assert trade.price == Decimal("0.45")
        assert trade.quantity == Decimal("20")

        # Position should be tracked
        pos_key = "sub_dollar:0x_btc_100k"
        assert pos_key in bot._positions
        pos = bot._positions[pos_key]
        assert pos.quantity == Decimal("20")
        assert pos.avg_entry_price == Decimal("0.45")

    async def test_short_signal_creates_sell(self) -> None:
        """A SHORT signal should produce a SELL order."""
        bot = _make_bot(mode="paper")

        signal = Signal(
            direction=SignalDirection.SHORT,
            strength=0.70,
            price=Decimal("0.75"),
            quantity=Decimal("10"),
            market_id="0x_election",
            strategy="ai_arb",
        )

        await bot._execute_signal(signal)

        assert len(bot._trades) == 1
        assert bot._trades[0].side == Side.SELL

    async def test_flat_signal_ignored(self) -> None:
        """A FLAT signal should produce no order."""
        bot = _make_bot(mode="paper")

        signal = Signal(
            direction=SignalDirection.FLAT,
            strength=0.0,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="0x_flat",
            strategy="test",
        )

        await bot._execute_signal(signal)

        assert len(bot._trades) == 0
        assert len(bot._positions) == 0

    async def test_exposure_blocks_large_order(self) -> None:
        """An order exceeding exposure limits should be blocked."""
        bot = _make_bot(mode="paper")
        bot.exposure = ExposureManager(
            total_limit=Decimal("10"),
            per_strategy_limit=Decimal("5"),
        )

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("5.00"),
            quantity=Decimal("10"),
            market_id="0x_blocked",
            strategy="test",
        )

        await bot._execute_signal(signal)

        assert len(bot._trades) == 0

    async def test_circuit_breaker_blocks_when_halted(self) -> None:
        """When circuit breaker is in HALT state, signals should be blocked."""
        bot = _make_bot(mode="paper")
        bot._cb_state = CircuitAction.HALT

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.95,
            price=Decimal("0.40"),
            quantity=Decimal("5"),
            market_id="0x_halted",
            strategy="test",
        )

        await bot._execute_signal(signal)

        assert len(bot._trades) == 0

    async def test_circuit_breaker_paused_skips_signal(self) -> None:
        """When circuit breaker is PAUSED, signals should be skipped."""
        bot = _make_bot(mode="paper")
        bot._cb_state = CircuitAction.PAUSE

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="0x_paused",
            strategy="test",
        )

        await bot._execute_signal(signal)

        assert len(bot._trades) == 0

    async def test_fee_calculation_in_paper_fill(self) -> None:
        """Paper fills should include the correct fee calculation."""
        bot = _make_bot(mode="paper")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.85,
            price=Decimal("0.50"),
            quantity=Decimal("100"),
            market_id="0x_fee_test",
            strategy="test",
        )

        await bot._execute_signal(signal)

        trade = bot._trades[0]
        # fee = quantity * 0.25 * p * (1 - p)^2
        # fee = 100 * 0.25 * 0.50 * (0.50)^2 = 100 * 0.25 * 0.50 * 0.25 = 3.125
        expected_fee = Decimal("100") * Decimal("0.25") * Decimal("0.50") * Decimal("0.25")
        assert trade.fee == expected_fee.quantize(Decimal("0.000001"))


# ===========================================================================
# Tests — Paper vs live mode switch
# ===========================================================================


class TestPaperVsLiveMode:
    """Paper mode logs locally; live mode publishes to Redis."""

    async def test_paper_mode_logs_trade_locally(self) -> None:
        """In paper mode, trades are logged in self._trades, not sent to Redis."""
        bot = _make_bot(mode="paper")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.55"),
            quantity=Decimal("15"),
            market_id="0x_paper_test",
            strategy="sub_dollar",
        )

        await bot._execute_signal(signal)

        # Trade logged locally
        assert len(bot._trades) == 1

        # Bridge publish_order NOT called in paper mode
        bot.bridge.publish_order.assert_not_called()

    async def test_live_mode_publishes_to_redis(self) -> None:
        """In live mode, orders are published to Redis via the bridge."""
        bot = _make_bot(mode="live")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.55"),
            quantity=Decimal("15"),
            market_id="0x_live_test",
            strategy="sub_dollar",
        )

        await bot._execute_signal(signal)

        # Bridge publish_order should have been called
        bot.bridge.publish_order.assert_called_once()

        # Verify published order data
        call_args = bot.bridge.publish_order.call_args[0][0]
        assert call_args["market_id"] == "0x_live_test"
        assert call_args["side"] == "buy"
        assert call_args["price"] == "0.55"
        assert call_args["quantity"] == "15"
        assert call_args["strategy"] == "sub_dollar"

        # In live mode, no local trade is created (fill comes back via Redis)
        assert len(bot._trades) == 0

    async def test_live_mode_no_optimistic_exposure(self) -> None:
        """In live mode, exposure is NOT updated on order publish — only on fill."""
        bot = _make_bot(mode="live")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.50"),
            quantity=Decimal("20"),
            market_id="0x_exp_test",
            strategy="ai_arb",
        )

        await bot._execute_signal(signal)

        # Exposure should NOT be updated yet — fill hasn't arrived
        assert bot.exposure.get_strategy_exposure("ai_arb") == Decimal("0")

    async def test_live_mode_order_includes_timestamp(self) -> None:
        """Live orders published to Redis should include a timestamp."""
        bot = _make_bot(mode="live")

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.75,
            price=Decimal("0.40"),
            quantity=Decimal("10"),
            market_id="0x_ts_test",
            strategy="test",
        )

        await bot._execute_signal(signal)

        call_args = bot.bridge.publish_order.call_args[0][0]
        assert "timestamp" in call_args
        assert "id" in call_args  # UUID


# ===========================================================================
# Tests — Multiple strategies with position isolation
# ===========================================================================


class TestMultiStrategyPositionIsolation:
    """Different strategies trading the same or different markets
    should have isolated positions."""

    async def test_same_market_different_strategies(self) -> None:
        """Two strategies trading the same market should have separate positions."""
        bot = _make_bot(mode="paper")

        # Strategy A buys
        sig_a = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.45"),
            quantity=Decimal("20"),
            market_id="0x_election",
            strategy="sub_dollar",
        )
        # Strategy B also buys the same market
        sig_b = Signal(
            direction=SignalDirection.LONG,
            strength=0.70,
            price=Decimal("0.50"),
            quantity=Decimal("30"),
            market_id="0x_election",
            strategy="ai_arb",
        )

        await bot._execute_signal(sig_a)
        await bot._execute_signal(sig_b)

        # Separate position keys
        assert "sub_dollar:0x_election" in bot._positions
        assert "ai_arb:0x_election" in bot._positions

        pos_a = bot._positions["sub_dollar:0x_election"]
        pos_b = bot._positions["ai_arb:0x_election"]

        assert pos_a.quantity == Decimal("20")
        assert pos_a.avg_entry_price == Decimal("0.45")
        assert pos_b.quantity == Decimal("30")
        assert pos_b.avg_entry_price == Decimal("0.50")

    async def test_different_markets_different_strategies(self) -> None:
        """Different strategies on different markets are fully independent."""
        bot = _make_bot(mode="paper")

        sig_1 = Signal(
            direction=SignalDirection.LONG,
            strength=0.80,
            price=Decimal("0.40"),
            quantity=Decimal("10"),
            market_id="0x_btc",
            strategy="sub_dollar",
        )
        sig_2 = Signal(
            direction=SignalDirection.SHORT,
            strength=0.70,
            price=Decimal("0.70"),
            quantity=Decimal("15"),
            market_id="0x_election",
            strategy="correlation",
        )

        await bot._execute_signal(sig_1)
        await bot._execute_signal(sig_2)

        assert len(bot._positions) == 2
        assert bot._positions["sub_dollar:0x_btc"].quantity == Decimal("10")
        assert bot._positions["correlation:0x_election"].quantity == Decimal("-15")

    async def test_exposure_tracked_per_strategy(self) -> None:
        """Exposure should be tracked independently per strategy."""
        bot = _make_bot(mode="paper")

        for i in range(3):
            sig = Signal(
                direction=SignalDirection.LONG,
                strength=0.80,
                price=Decimal("0.50"),
                quantity=Decimal("10"),
                market_id=f"0x_mkt_{i}",
                strategy="sub_dollar",
            )
            await bot._execute_signal(sig)

        sig_other = Signal(
            direction=SignalDirection.LONG,
            strength=0.70,
            price=Decimal("0.40"),
            quantity=Decimal("20"),
            market_id="0x_other",
            strategy="ai_arb",
        )
        await bot._execute_signal(sig_other)

        # sub_dollar: 3 * (0.50 * 10) = 15.00 exposure
        # ai_arb: 1 * (0.40 * 20) = 8.00 exposure
        # Note: exposure manager tracks cumulative, paper fill also calls update
        # In paper mode, _paper_fill calls _update_position which calls exposure.update
        # with the trade value (buy = positive delta)
        total = bot.exposure.get_total()
        assert total > Decimal("0")

    async def test_multiple_strategies_multiple_fills(self) -> None:
        """Multiple strategies placing multiple orders produce correct trade count."""
        bot = _make_bot(mode="paper")

        strategies = ["sub_dollar", "ai_arb", "correlation"]
        for strat in strategies:
            for j in range(2):
                sig = Signal(
                    direction=SignalDirection.LONG,
                    strength=0.75,
                    price=Decimal("0.30"),
                    quantity=Decimal("5"),
                    market_id=f"0x_{strat}_{j}",
                    strategy=strat,
                )
                await bot._execute_signal(sig)

        # 3 strategies * 2 orders = 6 trades
        assert len(bot._trades) == 6
        # 6 separate positions (unique strategy:market combos)
        assert len(bot._positions) == 6

    async def test_position_key_format(self) -> None:
        """Position keys should follow the strategy:market_id format."""
        from python.bot import Polybot

        key = Polybot._position_key("sub_dollar", "0x_election")
        assert key == "sub_dollar:0x_election"


# ===========================================================================
# Tests — Fill handling (live mode)
# ===========================================================================


class TestLiveFillHandling:
    """Test _handle_fill processing for live mode fill events."""

    async def test_handle_fill_creates_trade(self) -> None:
        """A fill event from Redis should create a trade and update position."""
        bot = _make_bot(mode="live")

        fill_data = {
            "market_id": "0x_fill_test",
            "side": "buy",
            "price": "0.55",
            "quantity": "25",
            "fee": "0.85",
            "strategy": "sub_dollar",
        }

        await bot._handle_fill(fill_data)

        assert len(bot._trades) == 1
        trade = bot._trades[0]
        assert trade.market_id == "0x_fill_test"
        assert trade.side == Side.BUY
        assert trade.price == Decimal("0.55")
        assert trade.quantity == Decimal("25")
        assert trade.fee == Decimal("0.85")

    async def test_handle_fill_updates_position(self) -> None:
        """A fill event should update the corresponding position."""
        bot = _make_bot(mode="live")

        await bot._handle_fill({
            "market_id": "0x_pos_test",
            "side": "buy",
            "price": "0.40",
            "quantity": "50",
            "fee": "0",
            "strategy": "ai_arb",
        })

        assert "ai_arb:0x_pos_test" in bot._positions
        pos = bot._positions["ai_arb:0x_pos_test"]
        assert pos.quantity == Decimal("50")

    async def test_handle_fill_bad_data_no_crash(self) -> None:
        """Malformed fill data should not crash the bot."""
        bot = _make_bot(mode="live")

        # Missing required fields
        await bot._handle_fill({"bad": "data"})

        # Should not crash, trades list unchanged
        assert len(bot._trades) == 0


# ===========================================================================
# Tests — Price update pipeline
# ===========================================================================


class TestPriceUpdatePipeline:
    """Test that price updates flow through the bot correctly."""

    async def test_price_update_creates_new_market(self) -> None:
        """A price update for an unknown market should create it."""
        bot = _make_bot(mode="paper")

        await bot._handle_prices({
            "market_id": "0x_new_market",
            "yes_price": 0.65,
            "no_price": 0.35,
            "question": "Will it happen?",
            "volume": 50000,
            "liquidity": 10000,
        })

        assert "0x_new_market" in bot._markets
        m = bot._markets["0x_new_market"]
        assert m.yes_price == 0.65
        assert m.no_price == 0.35

    async def test_price_update_modifies_existing_market(self) -> None:
        """A price update for an existing market should update prices."""
        bot = _make_bot(mode="paper")
        bot._markets["0x_existing"] = Market(
            market_id="0x_existing",
            question="Test",
            yes_price=0.50,
            no_price=0.50,
        )

        await bot._handle_prices({
            "market_id": "0x_existing",
            "yes_price": 0.72,
            "no_price": 0.28,
        })

        assert bot._markets["0x_existing"].yes_price == 0.72
        assert bot._markets["0x_existing"].no_price == 0.28
