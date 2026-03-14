"""Tests for python.data.bars — dollar bar and volume bar construction."""

from __future__ import annotations

from datetime import datetime, UTC
from decimal import Decimal

import pandas as pd
import pytest

from python.data.bars import dollar_bars, volume_bars
from python.models import Side, Trade


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_trade(
    price: float,
    quantity: float,
    side: Side = Side.BUY,
    ts: datetime | None = None,
) -> Trade:
    """Create a Trade instance for testing."""
    return Trade(
        market_id="test_market",
        side=side,
        price=Decimal(str(price)),
        quantity=Decimal(str(quantity)),
        timestamp=ts or datetime.now(UTC),
    )


def _make_trades(price_qty_pairs: list[tuple[float, float]]) -> list[Trade]:
    """Build a list of trades from (price, quantity) pairs."""
    return [_make_trade(p, q) for p, q in price_qty_pairs]


# ---------------------------------------------------------------------------
# Dollar bars
# ---------------------------------------------------------------------------


class TestDollarBars:
    """Tests for dollar_bars()."""

    def test_empty_trades_returns_empty_dataframe(self) -> None:
        """No trades should yield an empty DataFrame with correct columns."""
        df = dollar_bars([], threshold=1000.0)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert "open" in df.columns
        assert "dollar_volume" in df.columns

    def test_single_trade_below_threshold(self) -> None:
        """A single trade below the threshold should create one partial bar."""
        trades = [_make_trade(10.0, 5.0)]  # dollar = 50
        df = dollar_bars(trades, threshold=1000.0)
        assert len(df) == 1
        assert df.iloc[0]["open"] == pytest.approx(10.0)
        assert df.iloc[0]["close"] == pytest.approx(10.0)
        assert df.iloc[0]["dollar_volume"] == pytest.approx(50.0)

    def test_accumulates_until_threshold(self) -> None:
        """Bars should close when cumulative dollar volume reaches the threshold."""
        # Each trade: price=100, qty=10 → dollar=1000
        # Threshold=2500 → first bar at 3 trades (3000), second partial at trade 4
        trades = _make_trades([(100, 10)] * 4)
        df = dollar_bars(trades, threshold=2500.0)

        assert len(df) == 2
        # First bar: 3 trades, dollar_volume = 3000
        assert df.iloc[0]["dollar_volume"] == pytest.approx(3000.0)
        assert df.iloc[0]["volume"] == pytest.approx(30.0)
        # Second bar: 1 trade partial, dollar_volume = 1000
        assert df.iloc[1]["dollar_volume"] == pytest.approx(1000.0)

    def test_exact_threshold(self) -> None:
        """When dollar volume exactly equals threshold, bar should close."""
        # 2 trades of price=50, qty=10 → dollar=500 each → cumulative 1000
        trades = _make_trades([(50, 10), (50, 10)])
        df = dollar_bars(trades, threshold=1000.0)

        # Exactly at threshold → one complete bar, no partial
        assert len(df) == 1
        assert df.iloc[0]["dollar_volume"] == pytest.approx(1000.0)

    def test_ohlc_values(self) -> None:
        """OHLC values within a bar should reflect price extremes."""
        trades = _make_trades([(10, 100), (15, 100), (8, 100), (12, 100)])
        # Total dollar: 10*100 + 15*100 + 8*100 + 12*100 = 4500
        df = dollar_bars(trades, threshold=5000.0)

        assert len(df) == 1  # all in one partial bar
        assert df.iloc[0]["open"] == pytest.approx(10.0)
        assert df.iloc[0]["high"] == pytest.approx(15.0)
        assert df.iloc[0]["low"] == pytest.approx(8.0)
        assert df.iloc[0]["close"] == pytest.approx(12.0)

    def test_multiple_complete_bars(self) -> None:
        """Multiple complete bars should each have correct OHLCV."""
        # 6 trades, price=100, qty=10 → each dollar=1000
        # threshold=2000 → bars at trades [0,1], [2,3], [4,5]
        trades = _make_trades([(100, 10)] * 6)
        df = dollar_bars(trades, threshold=2000.0)

        assert len(df) == 3
        for i in range(3):
            assert df.iloc[i]["dollar_volume"] == pytest.approx(2000.0)
            assert df.iloc[i]["volume"] == pytest.approx(20.0)
            assert df.iloc[i]["open"] == pytest.approx(100.0)
            assert df.iloc[i]["close"] == pytest.approx(100.0)

    def test_varying_prices(self) -> None:
        """Dollar bars with varying prices should compute correct dollar volume."""
        trades = _make_trades([(10, 1), (20, 1), (30, 1)])
        # dollar values: 10, 20, 30 → cumulative: 10, 30, 60
        df = dollar_bars(trades, threshold=25.0)

        assert len(df) == 2
        # First bar closes at trade 2 (cumulative 30 >= 25)
        assert df.iloc[0]["dollar_volume"] == pytest.approx(30.0)
        assert df.iloc[0]["open"] == pytest.approx(10.0)
        assert df.iloc[0]["close"] == pytest.approx(20.0)
        # Second bar is partial (trade 3, dollar=30)
        assert df.iloc[1]["dollar_volume"] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Volume bars
# ---------------------------------------------------------------------------


class TestVolumeBars:
    """Tests for volume_bars()."""

    def test_empty_trades_returns_empty_dataframe(self) -> None:
        """No trades should yield an empty DataFrame with correct columns."""
        df = volume_bars([], threshold=100.0)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert "open" in df.columns
        assert "volume" in df.columns
        # volume_bars does not have a dollar_volume column
        assert "dollar_volume" not in df.columns

    def test_single_trade_below_threshold(self) -> None:
        """A single trade below the volume threshold produces one partial bar."""
        trades = [_make_trade(50.0, 3.0)]
        df = volume_bars(trades, threshold=100.0)

        assert len(df) == 1
        assert df.iloc[0]["volume"] == pytest.approx(3.0)
        assert df.iloc[0]["open"] == pytest.approx(50.0)
        assert df.iloc[0]["close"] == pytest.approx(50.0)

    def test_accumulates_until_volume_threshold(self) -> None:
        """Bars should close when cumulative volume reaches threshold."""
        # 5 trades, qty=20 each → cumulative 20, 40, 60, 80, 100
        # threshold=50 → first bar at trade 3 (60 >= 50), second at trade 5 or 6
        trades = _make_trades([(10, 20)] * 5)
        df = volume_bars(trades, threshold=50.0)

        assert len(df) == 2
        # First bar: 3 trades, volume=60
        assert df.iloc[0]["volume"] == pytest.approx(60.0)
        # Second bar: 2 trades, volume=40 (partial)
        assert df.iloc[1]["volume"] == pytest.approx(40.0)

    def test_exact_volume_threshold(self) -> None:
        """When volume exactly equals threshold, bar should close."""
        # 2 trades, qty=25 each → cumulative 50
        trades = _make_trades([(10, 25), (10, 25)])
        df = volume_bars(trades, threshold=50.0)

        assert len(df) == 1
        assert df.iloc[0]["volume"] == pytest.approx(50.0)

    def test_ohlc_values(self) -> None:
        """OHLC values within a bar should reflect price extremes."""
        trades = _make_trades([(5, 10), (12, 10), (3, 10), (8, 10)])
        df = volume_bars(trades, threshold=500.0)  # all in one bar

        assert len(df) == 1
        assert df.iloc[0]["open"] == pytest.approx(5.0)
        assert df.iloc[0]["high"] == pytest.approx(12.0)
        assert df.iloc[0]["low"] == pytest.approx(3.0)
        assert df.iloc[0]["close"] == pytest.approx(8.0)

    def test_multiple_complete_volume_bars(self) -> None:
        """Multiple volume bars should accumulate correctly."""
        # 6 trades, qty=10 each → 60 total
        # threshold=20 → bars: [0,1] (20), [2,3] (20), [4,5] (20)
        trades = _make_trades([(100, 10)] * 6)
        df = volume_bars(trades, threshold=20.0)

        assert len(df) == 3
        for i in range(3):
            assert df.iloc[i]["volume"] == pytest.approx(20.0)

    def test_zero_quantity_trade(self) -> None:
        """Zero-quantity trades should be handled (no progress toward threshold)."""
        trades = _make_trades([(10, 0), (10, 0), (10, 50)])
        df = volume_bars(trades, threshold=30.0)

        # Cumulative: 0, 0, 50 → one complete bar (50 >= 30)
        assert len(df) == 1
        assert df.iloc[0]["volume"] == pytest.approx(50.0)

    def test_single_trade_above_threshold(self) -> None:
        """A single trade with volume >= threshold should produce one bar."""
        trades = [_make_trade(10.0, 200.0)]
        df = volume_bars(trades, threshold=100.0)

        assert len(df) == 1
        assert df.iloc[0]["volume"] == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# Cross-cutting edge cases
# ---------------------------------------------------------------------------


class TestBarEdgeCases:
    """Edge cases shared by both bar types."""

    def test_dollar_bars_with_sell_side(self) -> None:
        """Side should not affect bar aggregation (it is recorded but not used)."""
        trades = [
            _make_trade(100, 10, side=Side.SELL),
            _make_trade(100, 10, side=Side.BUY),
        ]
        df = dollar_bars(trades, threshold=1500.0)

        assert len(df) == 1  # partial bar
        assert df.iloc[0]["dollar_volume"] == pytest.approx(2000.0)

    def test_volume_bars_preserves_timestamp(self) -> None:
        """Each bar's timestamp should be the first trade in that bar.

        After the threshold is hit the reset sets bar_start to the
        *closing* trade's timestamp, so the next bar inherits it until
        a new trade arrives.  Use three trades to verify clearly.
        """
        ts1 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        ts2 = datetime(2026, 1, 1, 1, 0, 0, tzinfo=UTC)
        ts3 = datetime(2026, 1, 1, 2, 0, 0, tzinfo=UTC)
        trades = [
            _make_trade(10, 30, ts=ts1),
            _make_trade(10, 30, ts=ts2),  # cumulative 60 >= 50 → bar closes
            _make_trade(10, 30, ts=ts3),  # new partial bar
        ]
        df = volume_bars(trades, threshold=50.0)

        assert len(df) == 2
        # First bar started at ts1
        assert df.iloc[0]["timestamp"] == ts1
        # Second bar started from ts2 (the trade that triggered reset)
        assert df.iloc[1]["timestamp"] == ts2

    def test_dollar_bars_preserves_timestamp(self) -> None:
        """Dollar bar timestamps should correspond to the bar's first trade.

        The reset uses the closing trade's timestamp as bar_start for
        the next bar, so we need three trades to test cleanly.
        """
        ts1 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        ts2 = datetime(2026, 1, 1, 1, 0, 0, tzinfo=UTC)
        ts3 = datetime(2026, 1, 1, 2, 0, 0, tzinfo=UTC)
        trades = [
            _make_trade(100, 5, ts=ts1),   # dollar 500
            _make_trade(100, 6, ts=ts2),   # dollar 600 → cumulative 1100 >= 1000
            _make_trade(100, 3, ts=ts3),   # new partial bar
        ]
        df = dollar_bars(trades, threshold=1000.0)

        assert len(df) == 2
        # First bar started at ts1
        assert df.iloc[0]["timestamp"] == ts1
        # Second bar started from ts2 (the trade that triggered reset)
        assert df.iloc[1]["timestamp"] == ts2
