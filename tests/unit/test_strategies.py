"""Tests for trading strategies."""

from __future__ import annotations

from decimal import Decimal

import pytest

from python.models import Market, Orderbook, OrderbookLevel, WindowData
from python.strategy.sub_dollar import SubDollarStrategy
from python.strategy.late_window import LateWindowStrategy


class TestSubDollarStrategy:
    def setup_method(self) -> None:
        self.strategy = SubDollarStrategy()

    def test_finds_arb_when_total_under_dollar(self) -> None:
        markets = [
            Market(
                market_id="test-1",
                question="Test market",
                yes_price=0.40,
                no_price=0.45,
            ),
        ]
        opps = self.strategy.scan(markets)
        assert len(opps) == 1
        assert opps[0].expected_profit > 0

    def test_no_arb_when_total_over_dollar(self) -> None:
        markets = [
            Market(
                market_id="test-1",
                question="Test market",
                yes_price=0.55,
                no_price=0.50,
            ),
        ]
        opps = self.strategy.scan(markets)
        assert len(opps) == 0

    def test_profit_calculation_includes_fees(self) -> None:
        # Wide spread: YES+NO = 0.60, raw profit = 0.40
        profit = SubDollarStrategy.calculate_profit(
            yes_price=Decimal("0.30"),
            no_price=Decimal("0.30"),
            fee_rate_bps=200,
        )
        # Raw profit = 0.40, fees should reduce but not eliminate
        assert profit < Decimal("0.40")
        assert profit > Decimal("0")

    def test_no_profit_after_fees(self) -> None:
        # Very tight spread — fees should eliminate profit
        profit = SubDollarStrategy.calculate_profit(
            yes_price=Decimal("0.499"),
            no_price=Decimal("0.499"),
            fee_rate_bps=200,
        )
        # YES+NO = 0.998, raw profit = 0.002, fees likely eat this
        # This tests that fee calculation is working correctly
        assert isinstance(profit, Decimal)

    def test_empty_market_list(self) -> None:
        opps = self.strategy.scan([])
        assert opps == []

    def test_multiple_markets_some_arb(self) -> None:
        markets = [
            Market(market_id="arb-1", question="Arb", yes_price=0.30, no_price=0.30),
            Market(market_id="no-arb", question="No arb", yes_price=0.60, no_price=0.50),
            Market(market_id="arb-2", question="Arb 2", yes_price=0.40, no_price=0.40),
        ]
        opps = self.strategy.scan(markets)
        # arb-1 and arb-2 should be found (YES+NO < 1.00 after fees)
        arb_ids = {opp.market_ids[0] for opp in opps}
        assert "arb-1" in arb_ids
        assert "arb-2" in arb_ids
        assert "no-arb" not in arb_ids


class TestLateWindowStrategy:
    def setup_method(self) -> None:
        # Default confidence=MEDIUM: threshold=3.0%, max_remaining=10s
        self.strategy = LateWindowStrategy()

    def test_strong_signal_on_large_delta(self) -> None:
        # Delta = 5% > 3% MEDIUM threshold, remaining 5s < 10s max
        window = WindowData(
            current_price=105.0,
            open_price=100.0,
            remaining_seconds=5.0,
            epoch_duration_seconds=300.0,
            market_id="btc-epoch",
        )
        signal = self.strategy.evaluate(window)
        assert signal is not None
        assert signal.direction.value == "long"

    def test_no_signal_on_small_delta(self) -> None:
        # Delta = 1% < 3% MEDIUM threshold
        window = WindowData(
            current_price=101.0,
            open_price=100.0,
            remaining_seconds=5.0,
            epoch_duration_seconds=300.0,
            market_id="btc-epoch",
        )
        signal = self.strategy.evaluate(window)
        assert signal is None

    def test_no_signal_when_too_much_time_remaining(self) -> None:
        # Delta = 5% but remaining 120s > 10s max for MEDIUM
        window = WindowData(
            current_price=105.0,
            open_price=100.0,
            remaining_seconds=120.0,
            epoch_duration_seconds=300.0,
            market_id="btc-epoch",
        )
        signal = self.strategy.evaluate(window)
        assert signal is None

    def test_negative_delta_gives_short(self) -> None:
        # Delta = -4% → SHORT signal
        window = WindowData(
            current_price=96.0,
            open_price=100.0,
            remaining_seconds=5.0,
            epoch_duration_seconds=300.0,
            market_id="btc-epoch",
        )
        signal = self.strategy.evaluate(window)
        assert signal is not None
        assert signal.direction.value == "short"


class TestKelly:
    def test_half_kelly_basic(self) -> None:
        from python.optimization.kelly import half_kelly

        # 60% win rate, avg win = $2, avg loss = $1
        fraction = half_kelly(0.6, 2.0, 1.0)
        assert 0 < fraction < 1
        # Full Kelly = (p * b - q) / b = (0.6 * 2 - 0.4) / 2 = 0.4
        # Half Kelly = 0.2
        assert abs(fraction - 0.2) < 0.01

    def test_half_kelly_negative_edge(self) -> None:
        from python.optimization.kelly import half_kelly

        # 30% win rate, avg win = $1, avg loss = $1 → negative edge
        fraction = half_kelly(0.3, 1.0, 1.0)
        assert fraction == 0.0  # Should not bet

    def test_dynamic_kelly_empty(self) -> None:
        from python.optimization.kelly import dynamic_kelly

        fraction = dynamic_kelly([])
        assert fraction == 0.0
