"""Tests for position reconciliation."""

from __future__ import annotations

from decimal import Decimal

from python.risk.reconciliation import PositionReconciler, ReconciliationResult


class TestPositionReconciler:
    """Compare local positions vs API positions and detect discrepancies."""

    def setup_method(self) -> None:
        self.reconciler = PositionReconciler()

    # --- Matching ---

    def test_perfect_match(self) -> None:
        local = {"mkt-1": Decimal("100"), "mkt-2": Decimal("50")}
        api = {"mkt-1": Decimal("100"), "mkt-2": Decimal("50")}
        result = self.reconciler.reconcile(local, api)
        assert result.is_clean
        assert result.matched == 2
        assert len(result.discrepancies) == 0

    def test_empty_both_sides(self) -> None:
        result = self.reconciler.reconcile({}, {})
        assert result.is_clean
        assert result.matched == 0

    def test_single_market_match(self) -> None:
        local = {"mkt-1": Decimal("10")}
        api = {"mkt-1": Decimal("10")}
        result = self.reconciler.reconcile(local, api)
        assert result.is_clean
        assert result.matched == 1

    # --- Quantity mismatches ---

    def test_quantity_mismatch_detected(self) -> None:
        local = {"mkt-1": Decimal("100")}
        api = {"mkt-1": Decimal("80")}
        result = self.reconciler.reconcile(local, api)
        assert not result.is_clean
        assert len(result.discrepancies) == 1
        d = result.discrepancies[0]
        assert d.market_id == "mkt-1"
        assert d.local_qty == Decimal("100")
        assert d.api_qty == Decimal("80")
        assert d.difference == Decimal("20")

    def test_negative_difference(self) -> None:
        """API has more than local."""
        local = {"mkt-1": Decimal("30")}
        api = {"mkt-1": Decimal("50")}
        result = self.reconciler.reconcile(local, api)
        d = result.discrepancies[0]
        assert d.difference == Decimal("-20")

    def test_multiple_mismatches(self) -> None:
        local = {"mkt-1": Decimal("100"), "mkt-2": Decimal("50")}
        api = {"mkt-1": Decimal("90"), "mkt-2": Decimal("60")}
        result = self.reconciler.reconcile(local, api)
        assert len(result.discrepancies) == 2
        assert result.matched == 0

    # --- Missing positions ---

    def test_local_only_position(self) -> None:
        """Position exists locally but not on the API."""
        local = {"mkt-1": Decimal("100")}
        api: dict[str, Decimal] = {}
        result = self.reconciler.reconcile(local, api)
        assert len(result.discrepancies) == 1
        assert result.local_only == 1
        d = result.discrepancies[0]
        assert d.market_id == "mkt-1"
        assert d.local_qty == Decimal("100")
        assert d.api_qty == Decimal("0")

    def test_api_only_position(self) -> None:
        """Position exists on API but not locally."""
        local: dict[str, Decimal] = {}
        api = {"mkt-1": Decimal("75")}
        result = self.reconciler.reconcile(local, api)
        assert len(result.discrepancies) == 1
        assert result.api_only == 1
        d = result.discrepancies[0]
        assert d.market_id == "mkt-1"
        assert d.local_qty == Decimal("0")
        assert d.api_qty == Decimal("75")

    def test_mixed_match_and_discrepancy(self) -> None:
        """Some positions match, some don't, some are missing."""
        local = {
            "mkt-1": Decimal("100"),  # match
            "mkt-2": Decimal("50"),   # mismatch
            "mkt-3": Decimal("25"),   # local only
        }
        api = {
            "mkt-1": Decimal("100"),  # match
            "mkt-2": Decimal("60"),   # mismatch
            "mkt-4": Decimal("30"),   # api only
        }
        result = self.reconciler.reconcile(local, api)
        assert result.matched == 1
        assert result.local_only == 1
        assert result.api_only == 1
        assert len(result.discrepancies) == 3  # mkt-2, mkt-3, mkt-4

    # --- Edge cases ---

    def test_zero_quantity_treated_as_match(self) -> None:
        """Both sides have zero — no discrepancy."""
        local = {"mkt-1": Decimal("0")}
        api = {"mkt-1": Decimal("0")}
        result = self.reconciler.reconcile(local, api)
        assert result.is_clean

    def test_negative_quantities(self) -> None:
        """Short positions (negative qty) are handled correctly."""
        local = {"mkt-1": Decimal("-50")}
        api = {"mkt-1": Decimal("-50")}
        result = self.reconciler.reconcile(local, api)
        assert result.is_clean

    def test_negative_quantity_mismatch(self) -> None:
        local = {"mkt-1": Decimal("-50")}
        api = {"mkt-1": Decimal("-30")}
        result = self.reconciler.reconcile(local, api)
        d = result.discrepancies[0]
        assert d.difference == Decimal("-20")


class TestReconciliationResult:
    """Test the ReconciliationResult model properties."""

    def test_is_clean_true(self) -> None:
        r = ReconciliationResult(discrepancies=[], matched=3)
        assert r.is_clean

    def test_is_clean_false(self) -> None:
        from python.risk.reconciliation import Discrepancy

        r = ReconciliationResult(
            discrepancies=[
                Discrepancy(
                    market_id="x",
                    local_qty=Decimal("1"),
                    api_qty=Decimal("2"),
                    difference=Decimal("-1"),
                )
            ],
        )
        assert not r.is_clean
