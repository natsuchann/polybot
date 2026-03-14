"""Tests for bot orchestration, signal execution, position tracking, and paper fills."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import MagicMock, patch

from python.models import (
    CircuitAction,
    Market,
    Order,
    OrderType,
    Position,
    Side,
    Signal,
    SignalDirection,
    Trade,
)
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager

# ---------------------------------------------------------------------------
# Helpers — lightweight bot-like orchestrator for unit-testable logic
# ---------------------------------------------------------------------------


class _PaperOrderLog:
    """Collects paper orders for assertion."""

    def __init__(self) -> None:
        self.orders: list[Order] = []

    def log(self, order: Order) -> None:
        self.orders.append(order)


class _Orchestrator:
    """Minimal orchestration extracted from Polybot for unit testing.

    Mirrors the signal → risk check → paper order → P&L update flow
    without requiring Redis, HTTP, or config files.
    """

    def __init__(
        self,
        circuit_breaker: CircuitBreaker | None = None,
        exposure: ExposureManager | None = None,
    ) -> None:
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.exposure = exposure or ExposureManager(
            total_limit=Decimal("2000"),
            per_strategy_limit=Decimal("1000"),
        )
        self.paper_log = _PaperOrderLog()
        self.positions: dict[str, Position] = {}
        self.pnl = Decimal("0")
        self._cb_state: CircuitAction = CircuitAction.CONTINUE

    def record_trade_pnl(self, pnl: Decimal) -> CircuitAction:
        """Record a trade result and update circuit breaker state."""
        action = self.circuit_breaker.check(pnl)
        self._cb_state = action
        return action

    def execute_signal(self, signal: Signal) -> Order | None:
        """Signal → risk check → paper order → P&L update."""
        amount = signal.price * signal.quantity
        if not self.exposure.can_trade(signal.strategy, amount):
            return None

        # Block if circuit breaker is in halt/shutdown state
        if self._cb_state in (CircuitAction.HALT, CircuitAction.SHUTDOWN):
            return None

        order = Order(
            market_id=signal.market_id,
            side=Side.BUY if signal.direction == SignalDirection.LONG else Side.SELL,
            price=signal.price,
            quantity=signal.quantity,
            order_type=OrderType.LIMIT,
            strategy=signal.strategy,
        )
        self.paper_log.log(order)
        self.exposure.update(signal.strategy, amount)

        # Update position tracking
        self._update_position(order)
        return order

    def _update_position(self, order: Order) -> None:
        pos = self.positions.get(order.market_id)
        if pos is None:
            pos = Position(
                market_id=order.market_id,
                side=order.side,
                quantity=order.quantity,
                avg_entry_price=order.price,
            )
            self.positions[order.market_id] = pos
        else:
            # Simple average-in
            old_value = pos.avg_entry_price * pos.quantity
            new_value = order.price * order.quantity
            total_qty = pos.quantity + order.quantity
            if total_qty > 0:
                pos.avg_entry_price = (old_value + new_value) / total_qty
            pos.quantity = total_qty

    def update_unrealized_pnl(self, market_id: str, current_price: Decimal) -> Decimal:
        pos = self.positions.get(market_id)
        if pos is None:
            return Decimal("0")
        if pos.side == Side.BUY:
            pos.unrealized_pnl = (current_price - pos.avg_entry_price) * pos.quantity
        else:
            pos.unrealized_pnl = (pos.avg_entry_price - current_price) * pos.quantity
        return pos.unrealized_pnl

    def simulate_fill(self, order: Order, fill_price: Decimal) -> Trade:
        """Simulate a paper fill and update realized P&L."""
        trade = Trade(
            market_id=order.market_id,
            side=order.side,
            price=fill_price,
            quantity=order.quantity,
            strategy=order.strategy,
        )
        # Simplified P&L: difference between order price and fill
        if order.side == Side.BUY:
            self.pnl += (fill_price - order.price) * order.quantity
        else:
            self.pnl += (order.price - fill_price) * order.quantity
        return trade


# ===========================================================================
# Tests — Bot orchestration
# ===========================================================================


class TestBotOrchestration:
    """Test that strategies receive signals and paper orders are logged."""

    def setup_method(self) -> None:
        self.orch = _Orchestrator()

    def test_signal_produces_paper_order(self) -> None:
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.45"),
            quantity=Decimal("10"),
            market_id="btc-yes",
            strategy="sub_dollar",
        )
        order = self.orch.execute_signal(signal)
        assert order is not None
        assert order.side == Side.BUY
        assert order.market_id == "btc-yes"
        assert len(self.orch.paper_log.orders) == 1

    def test_short_signal_produces_sell_order(self) -> None:
        signal = Signal(
            direction=SignalDirection.SHORT,
            strength=0.7,
            price=Decimal("0.60"),
            quantity=Decimal("5"),
            market_id="eth-no",
            strategy="ai_arb",
        )
        order = self.orch.execute_signal(signal)
        assert order is not None
        assert order.side == Side.SELL

    def test_multiple_signals_all_logged(self) -> None:
        for i in range(5):
            signal = Signal(
                direction=SignalDirection.LONG,
                strength=0.5,
                price=Decimal("0.40"),
                quantity=Decimal("2"),
                market_id=f"mkt-{i}",
                strategy="test",
            )
            self.orch.execute_signal(signal)
        assert len(self.orch.paper_log.orders) == 5


# ===========================================================================
# Tests — _execute_signal flow
# ===========================================================================


class TestExecuteSignal:
    """Signal → risk check → paper order → P&L update."""

    def test_risk_check_blocks_over_limit(self) -> None:
        orch = _Orchestrator(
            exposure=ExposureManager(
                total_limit=Decimal("10"),
                per_strategy_limit=Decimal("5"),
            ),
        )
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("3.00"),
            quantity=Decimal("5"),
            market_id="mkt-1",
            strategy="strat_a",
        )
        # 3.00 * 5 = 15 > total limit 10
        order = orch.execute_signal(signal)
        assert order is None
        assert len(orch.paper_log.orders) == 0

    def test_per_strategy_limit_blocks(self) -> None:
        orch = _Orchestrator(
            exposure=ExposureManager(
                total_limit=Decimal("10000"),
                per_strategy_limit=Decimal("10"),
            ),
        )
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("5.00"),
            quantity=Decimal("3"),
            market_id="mkt-1",
            strategy="strat_a",
        )
        # 5.00 * 3 = 15 > per-strategy limit 10
        order = orch.execute_signal(signal)
        assert order is None

    def test_circuit_breaker_halts_trading(self) -> None:
        cb = CircuitBreaker(
            CircuitBreakerConfig(
                halt_after_losses=2,
                daily_loss_limit=Decimal("-500"),
                shutdown_daily_limit=Decimal("-1000"),
            )
        )
        orch = _Orchestrator(circuit_breaker=cb)
        # Trigger halt via consecutive losses through record_trade_pnl
        orch.record_trade_pnl(Decimal("-10"))
        orch.record_trade_pnl(Decimal("-10"))

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("0.50"),
            quantity=Decimal("1"),
            market_id="mkt-1",
            strategy="test",
        )
        order = orch.execute_signal(signal)
        assert order is None

    def test_successful_execution_updates_exposure(self) -> None:
        orch = _Orchestrator()
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="mkt-1",
            strategy="strat_a",
        )
        orch.execute_signal(signal)
        assert orch.exposure.get_strategy_exposure("strat_a") == Decimal("5.00")


# ===========================================================================
# Tests — Position tracking
# ===========================================================================


class TestPositionTracking:
    """Open position, update price, check unrealized P&L."""

    def setup_method(self) -> None:
        self.orch = _Orchestrator()

    def test_open_position_tracked(self) -> None:
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.40"),
            quantity=Decimal("100"),
            market_id="election-yes",
            strategy="ai_arb",
        )
        self.orch.execute_signal(signal)
        assert "election-yes" in self.orch.positions
        pos = self.orch.positions["election-yes"]
        assert pos.quantity == Decimal("100")
        assert pos.avg_entry_price == Decimal("0.40")

    def test_unrealized_pnl_long_profit(self) -> None:
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.40"),
            quantity=Decimal("100"),
            market_id="mkt-1",
            strategy="test",
        )
        self.orch.execute_signal(signal)
        pnl = self.orch.update_unrealized_pnl("mkt-1", Decimal("0.55"))
        # (0.55 - 0.40) * 100 = 15.00
        assert pnl == Decimal("15.00")

    def test_unrealized_pnl_long_loss(self) -> None:
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.5,
            price=Decimal("0.60"),
            quantity=Decimal("50"),
            market_id="mkt-2",
            strategy="test",
        )
        self.orch.execute_signal(signal)
        pnl = self.orch.update_unrealized_pnl("mkt-2", Decimal("0.45"))
        # (0.45 - 0.60) * 50 = -7.50
        assert pnl == Decimal("-7.50")

    def test_unrealized_pnl_no_position(self) -> None:
        pnl = self.orch.update_unrealized_pnl("nonexistent", Decimal("0.50"))
        assert pnl == Decimal("0")

    def test_average_in_position(self) -> None:
        """Two buys at different prices should average the entry."""
        for price in [Decimal("0.40"), Decimal("0.60")]:
            signal = Signal(
                direction=SignalDirection.LONG,
                strength=0.5,
                price=price,
                quantity=Decimal("50"),
                market_id="mkt-avg",
                strategy="test",
            )
            self.orch.execute_signal(signal)
        pos = self.orch.positions["mkt-avg"]
        assert pos.quantity == Decimal("100")
        # (0.40*50 + 0.60*50) / 100 = 0.50
        assert pos.avg_entry_price == Decimal("0.50")


# ===========================================================================
# Tests — Paper fill simulation
# ===========================================================================


class TestPaperFillSimulation:
    def setup_method(self) -> None:
        self.orch = _Orchestrator()

    def test_fill_produces_trade(self) -> None:
        order = Order(
            market_id="mkt-1",
            side=Side.BUY,
            price=Decimal("0.45"),
            quantity=Decimal("10"),
            strategy="test",
        )
        trade = self.orch.simulate_fill(order, fill_price=Decimal("0.45"))
        assert trade.market_id == "mkt-1"
        assert trade.side == Side.BUY
        assert trade.quantity == Decimal("10")

    def test_fill_updates_pnl_buy(self) -> None:
        order = Order(
            market_id="mkt-1",
            side=Side.BUY,
            price=Decimal("0.40"),
            quantity=Decimal("100"),
            strategy="test",
        )
        # Fill at better price -> profit
        self.orch.simulate_fill(order, fill_price=Decimal("0.50"))
        # (0.50 - 0.40) * 100 = 10
        assert self.orch.pnl == Decimal("10.00")

    def test_fill_updates_pnl_sell(self) -> None:
        order = Order(
            market_id="mkt-1",
            side=Side.SELL,
            price=Decimal("0.60"),
            quantity=Decimal("100"),
            strategy="test",
        )
        # Sold at 0.60, fill at 0.50 -> profit
        self.orch.simulate_fill(order, fill_price=Decimal("0.50"))
        # (0.60 - 0.50) * 100 = 10
        assert self.orch.pnl == Decimal("10.00")

    def test_multiple_fills_accumulate_pnl(self) -> None:
        orders = [
            Order(
                market_id="mkt-1",
                side=Side.BUY,
                price=Decimal("0.40"),
                quantity=Decimal("10"),
                strategy="test",
            ),
            Order(
                market_id="mkt-2",
                side=Side.BUY,
                price=Decimal("0.50"),
                quantity=Decimal("10"),
                strategy="test",
            ),
        ]
        self.orch.simulate_fill(orders[0], fill_price=Decimal("0.50"))  # +1.0
        self.orch.simulate_fill(orders[1], fill_price=Decimal("0.45"))  # -0.5
        assert self.orch.pnl == Decimal("0.50")

    def test_fill_at_order_price_zero_pnl(self) -> None:
        order = Order(
            market_id="mkt-1",
            side=Side.BUY,
            price=Decimal("0.50"),
            quantity=Decimal("100"),
            strategy="test",
        )
        self.orch.simulate_fill(order, fill_price=Decimal("0.50"))
        assert self.orch.pnl == Decimal("0")


# ===========================================================================
# Tests — Polybot class (integration-level with mocks)
# ===========================================================================


class TestPolybotInit:
    """Test Polybot initialization with mocked dependencies."""

    @patch("python.bot.load_dotenv")
    @patch(
        "builtins.open",
        new_callable=lambda: lambda: MagicMock(
            __enter__=MagicMock(
                return_value=MagicMock(
                    read=MagicMock(return_value=b"")
                )
            ),
            __exit__=MagicMock(return_value=False),
        ),
    )
    @patch("python.bot.tomllib.load")
    def test_strategies_loaded_from_config(
        self, mock_toml: MagicMock, mock_open: MagicMock, mock_dotenv: MagicMock
    ) -> None:
        mock_toml.return_value = {
            "trading": {"mode": "paper", "max_exposure_usd": 100},
            "redis": {"url": "redis://localhost:6379"},
            "risk": {},
            "strategies": {
                "sub_dollar": {"enabled": True},
                "late_window": {"enabled": True},
                "market_maker": {"enabled": False},
                "correlation": {"enabled": False},
            },
        }
        from python.bot import Polybot

        bot = Polybot.__new__(Polybot)
        bot.config = mock_toml.return_value
        bot._markets = {}
        bot._running = False
        bot.strategies = {}
        bot.bridge = MagicMock()
        bot.circuit_breaker = CircuitBreaker()
        bot.exposure = ExposureManager()
        bot._init_strategies()

        assert "sub_dollar" in bot.strategies
        assert "late_window" in bot.strategies
        assert "market_maker" not in bot.strategies

    def test_handle_prices_updates_market(self) -> None:
        """_handle_prices should update the internal market map."""
        from python.bot import Polybot

        bot = Polybot.__new__(Polybot)
        bot._markets = {
            "test-mkt": Market(
                market_id="test-mkt",
                question="Test",
                yes_price=0.50,
                no_price=0.50,
            )
        }
        bot.strategies = {}
        bot._positions = {}
        bot._trades = []
        bot._realized_pnl = Decimal("0")
        bot._realized_pnl_by_strategy = {}
        bot._positions_by_strategy = {}
        bot._cb_state = CircuitAction.CONTINUE
        bot._cb_lock = asyncio.Lock()
        bot.circuit_breaker = CircuitBreaker()
        bot.exposure = ExposureManager()
        bot.mode = "paper"

        asyncio.run(
            bot._handle_prices(
                {"market_id": "test-mkt", "yes_price": 0.65, "no_price": 0.35}
            )
        )
        assert bot._markets["test-mkt"].yes_price == 0.65
        assert bot._markets["test-mkt"].no_price == 0.35
