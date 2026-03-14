"""End-to-end paper trade integration test.

Flow: market data → strategy signal → risk check → paper order → P&L update.

Uses mock dependencies to test the full pipeline without real market data
or live trading.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from python.models import (
    CircuitAction,
    EnsembleResult,
    Market,
    Order,
    Position,
    Side,
    Signal,
    SignalDirection,
    Trade,
)
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager
from python.strategy.ai_arb import AIArbStrategy
from python.strategy.meta_controller import MetaController
from python.strategy.sub_dollar import SubDollarStrategy

pytestmark = pytest.mark.paper


# ---------------------------------------------------------------------------
# Paper execution engine (test harness)
# ---------------------------------------------------------------------------


class PaperExecutionEngine:
    """Simplified paper execution engine for integration testing.

    Combines strategy signals, risk checks, order logging, and P&L tracking
    into one testable flow.
    """

    def __init__(self) -> None:
        self.circuit_breaker = CircuitBreaker(
            CircuitBreakerConfig(
                pause_after_losses=3,
                halt_after_losses=5,
                daily_loss_limit=Decimal("-200"),
                shutdown_daily_limit=Decimal("-500"),
            )
        )
        self.exposure = ExposureManager(
            total_limit=Decimal("2000"),
            per_strategy_limit=Decimal("500"),
        )
        self.meta = MetaController(window=50, max_allocation=0.40)
        self.orders: list[Order] = []
        self.trades: list[Trade] = []
        self.positions: dict[str, Position] = {}
        self.total_pnl = Decimal("0")

    def execute_signal(self, signal: Signal) -> Order | None:
        """Full pipeline: risk check → paper order → position update."""
        amount = signal.price * signal.quantity

        # Risk check 1: exposure limits
        if not self.exposure.can_trade(signal.strategy, amount):
            return None

        # Risk check 2: circuit breaker
        cb_action = self.circuit_breaker.check(Decimal("0"))
        if cb_action in (CircuitAction.HALT, CircuitAction.SHUTDOWN):
            return None

        # Create paper order
        order = Order(
            market_id=signal.market_id,
            side=Side.BUY if signal.direction == SignalDirection.LONG else Side.SELL,
            price=signal.price,
            quantity=signal.quantity,
            strategy=signal.strategy,
        )
        self.orders.append(order)
        self.exposure.update(signal.strategy, amount)

        # Update position
        self._update_position(order)
        return order

    def simulate_fill(self, order: Order, fill_price: Decimal) -> Trade:
        """Simulate a fill and update P&L."""
        trade = Trade(
            market_id=order.market_id,
            side=order.side,
            price=fill_price,
            quantity=order.quantity,
            strategy=order.strategy,
        )
        self.trades.append(trade)

        # Compute P&L
        if order.side == Side.BUY:
            pnl = (fill_price - order.price) * order.quantity
        else:
            pnl = (order.price - fill_price) * order.quantity

        self.total_pnl += pnl
        self.meta.update_performance(order.strategy, float(pnl))
        self.circuit_breaker.check(pnl)

        return trade

    def _update_position(self, order: Order) -> None:
        pos = self.positions.get(order.market_id)
        if pos is None:
            self.positions[order.market_id] = Position(
                market_id=order.market_id,
                side=order.side,
                quantity=order.quantity,
                avg_entry_price=order.price,
            )
        else:
            old_val = pos.avg_entry_price * pos.quantity
            new_val = order.price * order.quantity
            total = pos.quantity + order.quantity
            if total > 0:
                pos.avg_entry_price = (old_val + new_val) / total
            pos.quantity = total


# ===========================================================================
# Tests — Full pipeline: market data → signal → risk → order → P&L
# ===========================================================================


class TestPaperExecutionPipeline:
    """End-to-end paper trading flow."""

    def setup_method(self) -> None:
        self.engine = PaperExecutionEngine()

    def test_full_flow_sub_dollar_arb(self, sample_markets: list[Market]) -> None:
        """Sub-dollar strategy detects arb → signal → order → fill → P&L."""
        strategy = SubDollarStrategy()
        arb_market = sample_markets[4]  # yes=0.30, no=0.30 → arb

        opps = strategy.scan([arb_market])
        assert len(opps) >= 1

        # Convert arb opportunity to signal
        opps[0]
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("0.30"),
            quantity=Decimal("10"),
            market_id=arb_market.market_id,
            strategy="sub_dollar",
        )

        order = self.engine.execute_signal(signal)
        assert order is not None
        assert order.strategy == "sub_dollar"
        assert len(self.engine.orders) == 1

        # Simulate fill at market resolving YES (= $1.00)
        trade = self.engine.simulate_fill(order, fill_price=Decimal("1.00"))
        assert trade.side == Side.BUY
        assert self.engine.total_pnl > 0

    async def test_full_flow_ai_arb(self, sample_markets: list[Market]) -> None:
        """AI arb: ensemble → prediction → signal → order → fill."""
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=EnsembleResult(
                probabilities={"groq": 0.72, "ollama": 0.68},
                weighted_median=0.70,
                confidence=0.85,
                disagreement=0.05,
            )
        )

        strategy = AIArbStrategy(
            ensemble=mock_ensemble,
            min_edge=0.15,
            order_size=Decimal("20"),
        )

        market = sample_markets[0]  # yes=0.62
        prediction = await strategy.analyze_market(market, "Strong polling data")
        strategy.should_trade(prediction, market.yes_price)

        # Edge = 0.70 - 0.62 = 0.08 < 0.15 → no signal with this market
        # Use a market where the edge is large enough
        cheap_market = sample_markets[2]  # yes=0.30
        prediction2 = await strategy.analyze_market(cheap_market, "Fed context")
        signal2 = strategy.should_trade(prediction2, cheap_market.yes_price)

        # Edge = 0.70 - 0.30 = 0.40 > 0.15 → signal
        assert signal2 is not None
        assert signal2.direction == SignalDirection.LONG

        order = self.engine.execute_signal(signal2)
        assert order is not None
        assert len(self.engine.orders) == 1

    def test_risk_blocks_over_exposure(self) -> None:
        """Signal blocked when total exposure exceeds limit."""
        # Fill up exposure
        self.engine.exposure.update("test", Decimal("1900"))

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.50"),
            quantity=Decimal("300"),
            market_id="mkt-blocked",
            strategy="test",
        )
        order = self.engine.execute_signal(signal)
        assert order is None
        assert len(self.engine.orders) == 0

    def test_circuit_breaker_halts_after_losses(self) -> None:
        """After enough consecutive losses, circuit breaker halts new orders."""
        # Trigger halt: 5+ consecutive losses
        for _ in range(6):
            self.engine.circuit_breaker.check(Decimal("-50"))

        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.9,
            price=Decimal("0.40"),
            quantity=Decimal("10"),
            market_id="mkt-halted",
            strategy="test",
        )
        order = self.engine.execute_signal(signal)
        assert order is None

    def test_position_tracking_through_pipeline(self) -> None:
        """Verify position is correctly tracked after signal execution."""
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.7,
            price=Decimal("0.45"),
            quantity=Decimal("100"),
            market_id="election-yes",
            strategy="ai_arb",
        )
        self.engine.execute_signal(signal)

        pos = self.engine.positions["election-yes"]
        assert pos.quantity == Decimal("100")
        assert pos.avg_entry_price == Decimal("0.45")

    def test_pnl_accumulates_across_trades(self) -> None:
        """Multiple fills accumulate P&L correctly."""
        signals = [
            Signal(
                direction=SignalDirection.LONG,
                strength=0.8,
                price=Decimal("0.40"),
                quantity=Decimal("10"),
                market_id=f"mkt-{i}",
                strategy="test",
            )
            for i in range(3)
        ]

        for sig in signals:
            order = self.engine.execute_signal(sig)
            if order:
                # Market resolves YES → fill at 1.00
                self.engine.simulate_fill(order, Decimal("1.00"))

        # Each: (1.00 - 0.40) * 10 = 6.00, three trades = 18.00
        assert self.engine.total_pnl == Decimal("18.00")
        assert len(self.engine.trades) == 3

    def test_meta_controller_receives_pnl_updates(self) -> None:
        """P&L from fills should flow to the meta-controller."""
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
            market_id="mkt-meta",
            strategy="strat_a",
        )
        order = self.engine.execute_signal(signal)
        assert order is not None

        self.engine.simulate_fill(order, Decimal("0.60"))
        assert len(self.engine.meta._history["strat_a"]) > 0


# ===========================================================================
# Tests — Multi-strategy portfolio simulation
# ===========================================================================


class TestMultiStrategyPaper:
    def test_two_strategies_independent_positions(self) -> None:
        engine = PaperExecutionEngine()

        sig_a = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            price=Decimal("0.40"),
            quantity=Decimal("20"),
            market_id="mkt-a",
            strategy="sub_dollar",
        )
        sig_b = Signal(
            direction=SignalDirection.SHORT,
            strength=0.6,
            price=Decimal("0.70"),
            quantity=Decimal("15"),
            market_id="mkt-b",
            strategy="ai_arb",
        )

        order_a = engine.execute_signal(sig_a)
        order_b = engine.execute_signal(sig_b)

        assert order_a is not None
        assert order_b is not None
        assert order_a.side == Side.BUY
        assert order_b.side == Side.SELL

        # Independent exposure tracking
        assert engine.exposure.get_strategy_exposure("sub_dollar") > 0
        assert engine.exposure.get_strategy_exposure("ai_arb") > 0

    def test_per_strategy_exposure_limit(self) -> None:
        """Each strategy has its own exposure limit."""
        engine = PaperExecutionEngine()

        # Fill up sub_dollar exposure
        for i in range(10):
            sig = Signal(
                direction=SignalDirection.LONG,
                strength=0.5,
                price=Decimal("10"),
                quantity=Decimal("5"),
                market_id=f"mkt-sd-{i}",
                strategy="sub_dollar",
            )
            engine.execute_signal(sig)

        # sub_dollar should now be at limit (10 * 50 = 500)
        blocked = Signal(
            direction=SignalDirection.LONG,
            strength=0.5,
            price=Decimal("10"),
            quantity=Decimal("5"),
            market_id="mkt-sd-blocked",
            strategy="sub_dollar",
        )
        assert engine.execute_signal(blocked) is None

        # But ai_arb should still be able to trade
        free = Signal(
            direction=SignalDirection.LONG,
            strength=0.5,
            price=Decimal("10"),
            quantity=Decimal("5"),
            market_id="mkt-ai-0",
            strategy="ai_arb",
        )
        assert engine.execute_signal(free) is not None
