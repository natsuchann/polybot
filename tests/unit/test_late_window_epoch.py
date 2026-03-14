"""Tests for late-window strategy epoch tracking and window filtering."""

from __future__ import annotations

import time
from decimal import Decimal

import pytest

from python.models import ConfidenceLevel, WindowData
from python.strategy.late_window import EpochRecord, LateWindowStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _window(
    market_id: str = "btc-epoch",
    current_price: float = 105.0,
    open_price: float = 100.0,
    remaining_seconds: float = 5.0,
) -> WindowData:
    return WindowData(
        current_price=current_price,
        open_price=open_price,
        remaining_seconds=remaining_seconds,
        epoch_duration_seconds=300.0,
        market_id=market_id,
    )


# ===========================================================================
# Tests — Epoch tracking
# ===========================================================================


class TestEpochTracking:
    def test_update_epoch_stores_close_time(self) -> None:
        s = LateWindowStrategy()
        close = time.time() + 60.0
        s.update_epoch("m1", close)
        assert s._epochs["m1"] == close

    def test_update_epoch_overwrites(self) -> None:
        s = LateWindowStrategy()
        s.update_epoch("m1", 1000.0)
        s.update_epoch("m1", 2000.0)
        assert s._epochs["m1"] == 2000.0

    def test_get_remaining_seconds(self) -> None:
        s = LateWindowStrategy()
        now = 1000.0
        s.update_epoch("m1", 1010.0)
        remaining = s.get_remaining_seconds("m1", now=now)
        assert remaining == pytest.approx(10.0)

    def test_get_remaining_seconds_clamps_to_zero(self) -> None:
        s = LateWindowStrategy()
        now = 2000.0
        s.update_epoch("m1", 1000.0)  # already past
        remaining = s.get_remaining_seconds("m1", now=now)
        assert remaining == 0.0

    def test_get_remaining_seconds_unknown_market(self) -> None:
        s = LateWindowStrategy()
        assert s.get_remaining_seconds("unknown") is None


class TestEpochHistory:
    def test_history_records_updates(self) -> None:
        s = LateWindowStrategy(history_len=10)
        s.update_epoch("m1", 1000.0)
        s.update_epoch("m2", 2000.0)
        s.update_epoch("m1", 3000.0)

        history = s.get_epoch_history()
        assert len(history) == 3
        assert all(isinstance(r, EpochRecord) for r in history)

    def test_history_filtered_by_market(self) -> None:
        s = LateWindowStrategy()
        s.update_epoch("m1", 1000.0)
        s.update_epoch("m2", 2000.0)
        s.update_epoch("m1", 3000.0)

        m1_hist = s.get_epoch_history(market_id="m1")
        assert len(m1_hist) == 2
        assert all(r.market_id == "m1" for r in m1_hist)

    def test_history_respects_maxlen(self) -> None:
        s = LateWindowStrategy(history_len=3)
        for i in range(5):
            s.update_epoch("m1", float(i * 100))

        history = s.get_epoch_history()
        assert len(history) == 3
        # Should keep the last 3
        assert history[0].close_time == 200.0
        assert history[-1].close_time == 400.0

    def test_empty_history(self) -> None:
        s = LateWindowStrategy()
        assert s.get_epoch_history() == []
        assert s.get_epoch_history(market_id="m1") == []


# ===========================================================================
# Tests — Window filtering (is_in_window)
# ===========================================================================


class TestIsInWindow:
    def test_inside_window(self) -> None:
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        # MEDIUM max_remaining = 10s
        now = 1000.0
        s.update_epoch("m1", now + 8.0)  # 8s remaining
        assert s.is_in_window("m1", now=now) is True

    def test_outside_window(self) -> None:
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        now = 1000.0
        s.update_epoch("m1", now + 60.0)  # 60s remaining > 10s
        assert s.is_in_window("m1", now=now) is False

    def test_unknown_market_defaults_true(self) -> None:
        s = LateWindowStrategy()
        assert s.is_in_window("unknown") is True

    def test_custom_window_seconds(self) -> None:
        s = LateWindowStrategy(window_seconds=30.0)
        now = 1000.0
        s.update_epoch("m1", now + 25.0)
        assert s.is_in_window("m1", now=now) is True
        s.update_epoch("m1", now + 35.0)
        assert s.is_in_window("m1", now=now) is False

    def test_epoch_already_past(self) -> None:
        s = LateWindowStrategy()
        now = 2000.0
        s.update_epoch("m1", 1000.0)
        assert s.is_in_window("m1", now=now) is True  # remaining=0 <= max


# ===========================================================================
# Tests — evaluate with epoch gating
# ===========================================================================


class TestEvaluateWithEpoch:
    def test_signal_when_in_window(self) -> None:
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        now = 1000.0
        s.update_epoch("btc-epoch", now + 5.0)  # 5s remaining, inside window

        window = _window(remaining_seconds=5.0)
        signal = s.evaluate(window)
        assert signal is not None
        assert signal.direction.value == "long"

    def test_no_signal_when_outside_window(self) -> None:
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        now = time.time()
        s.update_epoch("btc-epoch", now + 120.0)  # 120s remaining, outside

        # WindowData says 5s remaining but epoch tracker says 120s
        window = _window(remaining_seconds=5.0)
        signal = s.evaluate(window)
        assert signal is None

    def test_signal_without_epoch_data(self) -> None:
        """When no epoch data is registered, fall back to WindowData."""
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        window = _window(remaining_seconds=5.0)
        signal = s.evaluate(window)
        # Should still produce a signal based on WindowData alone
        assert signal is not None

    def test_no_signal_with_epoch_but_small_delta(self) -> None:
        s = LateWindowStrategy(confidence=ConfidenceLevel.MEDIUM)
        now = 1000.0
        s.update_epoch("btc-epoch", now + 5.0)

        # Small delta: 1% < 3% threshold
        window = _window(current_price=101.0, remaining_seconds=5.0)
        signal = s.evaluate(window)
        assert signal is None


# ===========================================================================
# Tests — original evaluate behavior preserved
# ===========================================================================


class TestEvaluateOriginal:
    """Ensure original LateWindowStrategy behaviour is preserved."""

    def setup_method(self) -> None:
        self.strategy = LateWindowStrategy()

    def test_strong_signal_on_large_delta(self) -> None:
        window = _window(current_price=105.0, open_price=100.0, remaining_seconds=5.0)
        signal = self.strategy.evaluate(window)
        assert signal is not None
        assert signal.direction.value == "long"

    def test_no_signal_on_small_delta(self) -> None:
        window = _window(current_price=101.0, remaining_seconds=5.0)
        signal = self.strategy.evaluate(window)
        assert signal is None

    def test_no_signal_when_too_much_time(self) -> None:
        window = _window(remaining_seconds=120.0)
        signal = self.strategy.evaluate(window)
        assert signal is None

    def test_negative_delta_gives_short(self) -> None:
        window = _window(current_price=96.0, open_price=100.0, remaining_seconds=5.0)
        signal = self.strategy.evaluate(window)
        assert signal is not None
        assert signal.direction.value == "short"

    def test_zero_open_price_returns_none(self) -> None:
        window = _window(open_price=0.0)
        signal = self.strategy.evaluate(window)
        assert signal is None

    def test_entry_price_calculation(self) -> None:
        price = self.strategy.calculate_entry_price(5.0, 5.0)
        assert Decimal("0.01") <= price <= Decimal("0.99")
