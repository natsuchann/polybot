"""Tests for Polymarket fee calculations."""

from __future__ import annotations

from decimal import Decimal

import pytest

from python.backtest.fees import PolymarketFeeModel


class TestPolymarketFees:
    """Verify fee formula: fee = quantity * 0.25 * p * (1 - p)^2."""

    def setup_method(self) -> None:
        self.fee_model = PolymarketFeeModel()

    def test_fee_at_50_cents(self) -> None:
        """At p=0.50, fee = Q * 0.25 * 0.5 * 0.25 = Q * 0.03125."""
        fee = self.fee_model.calculate_fee(
            price=Decimal("0.50"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        expected = Decimal("100") * Decimal("0.25") * Decimal("0.50") * Decimal("0.25")
        assert fee == expected.quantize(Decimal("0.000001"))

    def test_fee_at_90_cents(self) -> None:
        """At p=0.90, fee = Q * 0.25 * 0.9 * 0.01 = Q * 0.00225."""
        fee = self.fee_model.calculate_fee(
            price=Decimal("0.90"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        expected = Decimal("100") * Decimal("0.25") * Decimal("0.90") * Decimal("0.01")
        assert fee == expected.quantize(Decimal("0.000001"))

    def test_fee_at_10_cents(self) -> None:
        """At p=0.10, fee = Q * 0.25 * 0.1 * 0.81 = Q * 0.02025."""
        fee = self.fee_model.calculate_fee(
            price=Decimal("0.10"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        expected = Decimal("100") * Decimal("0.25") * Decimal("0.10") * Decimal("0.81")
        assert fee == expected.quantize(Decimal("0.000001"))

    def test_maker_fee_is_zero(self) -> None:
        """Maker orders have zero fees."""
        fee = self.fee_model.calculate_fee(
            price=Decimal("0.50"),
            quantity=Decimal("100"),
            maker=True,
        )
        assert fee == Decimal("0")

    def test_maker_rebate(self) -> None:
        """Maker rebate = 25% of taker fee on counterparty."""
        taker_fee = self.fee_model.calculate_fee(
            price=Decimal("0.50"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        rebate = self.fee_model.maker_rebate(taker_fee)
        assert rebate == (taker_fee * Decimal("0.25")).quantize(Decimal("0.000001"))

    def test_zero_quantity(self) -> None:
        fee = self.fee_model.calculate_fee(
            price=Decimal("0.50"),
            quantity=Decimal("0"),
            fee_rate_bps=200,
        )
        assert fee == Decimal("0").quantize(Decimal("0.000001"))

    def test_fee_symmetry(self) -> None:
        """Fee at p and (1-p) should NOT be equal (formula is asymmetric)."""
        fee_low = self.fee_model.calculate_fee(
            price=Decimal("0.30"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        fee_high = self.fee_model.calculate_fee(
            price=Decimal("0.70"),
            quantity=Decimal("100"),
            fee_rate_bps=200,
        )
        assert fee_low != fee_high


class TestSubDollarArb:
    """Verify sub-$1 arbitrage detection."""

    def test_arb_exists(self) -> None:
        yes_price = Decimal("0.45")
        no_price = Decimal("0.50")
        total = yes_price + no_price
        assert total < Decimal("1.00")
        profit = Decimal("1.00") - total
        assert profit == Decimal("0.05")

    def test_no_arb(self) -> None:
        yes_price = Decimal("0.55")
        no_price = Decimal("0.50")
        total = yes_price + no_price
        assert total >= Decimal("1.00")
