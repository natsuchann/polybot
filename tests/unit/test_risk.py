"""Tests for risk management components."""

from __future__ import annotations

from decimal import Decimal

import pytest

from python.models import CircuitAction, Side
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager
from python.risk.inventory import InventoryManager


class TestCircuitBreaker:
    def setup_method(self) -> None:
        self.cb = CircuitBreaker(
            CircuitBreakerConfig(
                pause_after_losses=3,
                halt_after_losses=5,
                daily_loss_limit=Decimal("-150"),
                shutdown_daily_limit=Decimal("-500"),
            )
        )

    def test_continue_on_win(self) -> None:
        result = self.cb.check(Decimal("10"))
        assert result == CircuitAction.CONTINUE

    def test_pause_on_consecutive_losses(self) -> None:
        self.cb.check(Decimal("-5"))
        self.cb.check(Decimal("-5"))
        result = self.cb.check(Decimal("-5"))
        assert result == CircuitAction.PAUSE

    def test_reset_consecutive_on_win(self) -> None:
        self.cb.check(Decimal("-5"))
        self.cb.check(Decimal("-5"))
        self.cb.check(Decimal("10"))  # Win resets counter
        result = self.cb.check(Decimal("-5"))
        assert result == CircuitAction.CONTINUE

    def test_halt_on_daily_loss(self) -> None:
        result = self.cb.check(Decimal("-160"))
        assert result == CircuitAction.HALT

    def test_shutdown_on_extreme_loss(self) -> None:
        result = self.cb.check(Decimal("-600"))
        assert result == CircuitAction.SHUTDOWN


class TestExposureManager:
    def setup_method(self) -> None:
        self.em = ExposureManager(
            total_limit=Decimal("2000"),
            per_strategy_limit=Decimal("1000"),
        )

    def test_can_trade_within_limits(self) -> None:
        assert self.em.can_trade("strategy_a", Decimal("50"))

    def test_cannot_exceed_total(self) -> None:
        self.em.update("strategy_a", Decimal("1900"))
        assert not self.em.can_trade("strategy_b", Decimal("200"))

    def test_tracks_per_strategy(self) -> None:
        self.em.update("strategy_a", Decimal("100"))
        self.em.update("strategy_b", Decimal("200"))
        assert self.em.get_total() == Decimal("300")

    def test_cannot_exceed_strategy_limit(self) -> None:
        self.em.update("strategy_a", Decimal("900"))
        assert not self.em.can_trade("strategy_a", Decimal("200"))


class TestInventoryManager:
    def setup_method(self) -> None:
        self.im = InventoryManager(max_inventory=Decimal("100"))

    def test_balanced_inventory(self) -> None:
        self.im.update(Side.BUY, Decimal("50"))
        self.im.update(Side.SELL, Decimal("50"))
        assert not self.im.should_widen()
        assert not self.im.should_force_reduce()

    def test_should_widen_at_warn_level(self) -> None:
        # Net = 35, ratio = 35/100 = 0.35 >= 0.30 (widen threshold)
        self.im.update(Side.BUY, Decimal("35"))
        assert self.im.should_widen()

    def test_force_reduce_at_limit(self) -> None:
        # Net = 45, ratio = 45/100 = 0.45 >= 0.40 (force reduce)
        self.im.update(Side.BUY, Decimal("45"))
        assert self.im.should_force_reduce()
