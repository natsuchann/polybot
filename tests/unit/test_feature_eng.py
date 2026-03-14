"""Tests for feature engineering functions — covers all builders."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np

from python.data.feature_eng import (
    build_feature_vector,
    garman_klass_volatility,
    kyle_lambda,
    momentum,
    orderbook_imbalance,
    spread_features,
    time_to_expiry_features,
    volatility_features,
    vpin,
    vwap,
)
from python.models import OHLC, OrderbookLevel, Side, Trade


# ===========================================================================
# Helpers
# ===========================================================================


def _make_trades(
    n: int = 20,
    base_price: float = 0.50,
    base_qty: float = 100.0,
) -> list[Trade]:
    """Generate a list of synthetic trades."""
    trades = []
    for i in range(n):
        side = Side.BUY if i % 2 == 0 else Side.SELL
        trades.append(
            Trade(
                market_id="test-market",
                side=side,
                price=Decimal(str(round(base_price + (i - n / 2) * 0.001, 4))),
                quantity=Decimal(str(base_qty)),
                timestamp=datetime(2023, 1, 1) + timedelta(minutes=i),
            )
        )
    return trades


def _make_orderbook(
    bid_price: float = 0.49,
    ask_price: float = 0.51,
    n_levels: int = 5,
) -> tuple[list[OrderbookLevel], list[OrderbookLevel]]:
    bids = [
        OrderbookLevel(
            price=Decimal(str(round(bid_price - i * 0.01, 4))),
            quantity=Decimal("100"),
        )
        for i in range(n_levels)
    ]
    asks = [
        OrderbookLevel(
            price=Decimal(str(round(ask_price + i * 0.01, 4))),
            quantity=Decimal("100"),
        )
        for i in range(n_levels)
    ]
    return bids, asks


# ===========================================================================
# Tests — VWAP
# ===========================================================================


class TestVWAP:
    def test_basic_vwap(self) -> None:
        trades = [
            Trade(market_id="m", side=Side.BUY, price=Decimal("10"), quantity=Decimal("100")),
            Trade(market_id="m", side=Side.SELL, price=Decimal("12"), quantity=Decimal("200")),
        ]
        result = vwap(trades)
        # VWAP = (10*100 + 12*200) / (100+200) = (1000 + 2400) / 300 = 11.333...
        expected = (10 * 100 + 12 * 200) / 300
        assert abs(result - expected) < 1e-6

    def test_empty_trades(self) -> None:
        assert vwap([]) == 0.0

    def test_single_trade(self) -> None:
        trades = [
            Trade(market_id="m", side=Side.BUY, price=Decimal("50"), quantity=Decimal("10")),
        ]
        assert vwap(trades) == 50.0

    def test_zero_quantity(self) -> None:
        trades = [
            Trade(market_id="m", side=Side.BUY, price=Decimal("50"), quantity=Decimal("0")),
        ]
        assert vwap(trades) == 0.0

    def test_vwap_weighted_by_volume(self) -> None:
        """Trades with larger volume should dominate the VWAP."""
        trades = [
            Trade(market_id="m", side=Side.BUY, price=Decimal("10"), quantity=Decimal("1")),
            Trade(market_id="m", side=Side.SELL, price=Decimal("20"), quantity=Decimal("1000")),
        ]
        result = vwap(trades)
        # Should be very close to 20 since the big trade dominates
        assert result > 19.0


# ===========================================================================
# Tests — Spread features
# ===========================================================================


class TestSpreadFeatures:
    def test_basic_spread(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.49"), quantity=Decimal("100"))]
        asks = [OrderbookLevel(price=Decimal("0.51"), quantity=Decimal("100"))]
        result = spread_features(bids, asks)
        assert abs(result["spread_abs"] - 0.02) < 1e-6
        assert abs(result["mid_price"] - 0.50) < 1e-6
        assert result["spread_pct"] > 0

    def test_empty_book(self) -> None:
        result = spread_features([], [])
        assert result["spread_abs"] == 0.0
        assert result["spread_pct"] == 0.0
        assert result["mid_price"] == 0.0

    def test_empty_asks(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.50"), quantity=Decimal("100"))]
        result = spread_features(bids, [])
        assert result["spread_abs"] == 0.0

    def test_empty_bids(self) -> None:
        asks = [OrderbookLevel(price=Decimal("0.51"), quantity=Decimal("100"))]
        result = spread_features([], asks)
        assert result["spread_abs"] == 0.0

    def test_tight_spread(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.500"), quantity=Decimal("100"))]
        asks = [OrderbookLevel(price=Decimal("0.501"), quantity=Decimal("100"))]
        result = spread_features(bids, asks)
        assert result["spread_abs"] < 0.01
        assert result["spread_pct"] < 0.01

    def test_wide_spread(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.30"), quantity=Decimal("100"))]
        asks = [OrderbookLevel(price=Decimal("0.70"), quantity=Decimal("100"))]
        result = spread_features(bids, asks)
        assert abs(result["spread_abs"] - 0.40) < 1e-6
        assert result["spread_pct"] > 0.5


# ===========================================================================
# Tests — Volatility features
# ===========================================================================


class TestVolatilityFeatures:
    def test_constant_prices_zero_vol(self) -> None:
        prices = [100.0] * 30
        result = volatility_features(prices, windows=[5, 10])
        assert result["vol_5"] == 0.0
        assert result["vol_10"] == 0.0

    def test_trending_prices_positive_vol(self) -> None:
        np.random.seed(42)
        prices = list(np.cumsum(np.random.randn(50)) + 100)
        # Ensure all positive
        prices = [max(p, 1.0) for p in prices]
        result = volatility_features(prices, windows=[5, 10, 20])
        assert result["vol_5"] > 0
        assert result["vol_10"] > 0
        assert result["vol_20"] > 0

    def test_insufficient_data(self) -> None:
        prices = [100.0, 101.0]
        result = volatility_features(prices, windows=[5, 10])
        assert result["vol_5"] == 0.0
        assert result["vol_10"] == 0.0

    def test_single_price(self) -> None:
        result = volatility_features([100.0], windows=[5])
        assert result["vol_5"] == 0.0

    def test_empty_prices(self) -> None:
        result = volatility_features([], windows=[5])
        assert result["vol_5"] == 0.0

    def test_default_windows(self) -> None:
        prices = list(range(1, 30))
        prices = [float(p) for p in prices]
        result = volatility_features(prices)
        assert "vol_5" in result
        assert "vol_10" in result
        assert "vol_20" in result

    def test_higher_vol_with_more_noise(self) -> None:
        """More volatile prices should yield higher vol."""
        np.random.seed(42)
        calm_prices = [100 + 0.01 * np.random.randn() for _ in range(50)]
        wild_prices = [100 + 5.0 * np.random.randn() for _ in range(50)]
        # Ensure all positive
        calm_prices = [max(p, 1.0) for p in calm_prices]
        wild_prices = [max(p, 1.0) for p in wild_prices]

        calm = volatility_features(calm_prices, windows=[10])
        wild = volatility_features(wild_prices, windows=[10])
        assert wild["vol_10"] > calm["vol_10"]


# ===========================================================================
# Tests — VPIN (already exists but add coverage)
# ===========================================================================


class TestVPIN:
    def test_all_buys_high_vpin(self) -> None:
        trades = [
            Trade(
                market_id="m",
                side=Side.BUY,
                price=Decimal("0.50"),
                quantity=Decimal("500"),
            )
            for _ in range(5)
        ]
        result = vpin(trades, bucket_size=500)
        assert result > 0.5

    def test_balanced_flow_low_vpin(self) -> None:
        trades = []
        for i in range(20):
            trades.append(
                Trade(
                    market_id="m",
                    side=Side.BUY if i % 2 == 0 else Side.SELL,
                    price=Decimal("0.50"),
                    quantity=Decimal("100"),
                )
            )
        result = vpin(trades, bucket_size=200)
        assert result < 0.5

    def test_empty(self) -> None:
        assert vpin([]) == 0.0


# ===========================================================================
# Tests — Kyle's lambda
# ===========================================================================


class TestKyleLambda:
    def test_insufficient_data(self) -> None:
        trades = _make_trades(2)
        assert kyle_lambda(trades, window=50) == 0.0

    def test_returns_float(self) -> None:
        trades = _make_trades(60)
        result = kyle_lambda(trades, window=50)
        assert isinstance(result, float)


# ===========================================================================
# Tests — Garman-Klass volatility (existing but ensure coverage)
# ===========================================================================


class TestGarmanKlass:
    def test_empty_ohlc(self) -> None:
        assert garman_klass_volatility([]) == 0.0

    def test_single_bar(self) -> None:
        bar = OHLC(
            timestamp=datetime(2023, 1, 1),
            open=100.0,
            high=105.0,
            low=95.0,
            close=102.0,
        )
        vol = garman_klass_volatility([bar])
        assert vol > 0

    def test_flat_bar_zero_vol(self) -> None:
        """When H=L=O=C, vol should be 0."""
        bar = OHLC(
            timestamp=datetime(2023, 1, 1),
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
        )
        vol = garman_klass_volatility([bar])
        assert vol == 0.0


# ===========================================================================
# Tests — build_feature_vector
# ===========================================================================


class TestBuildFeatureVector:
    def test_returns_all_keys(self) -> None:
        trades = _make_trades(60)
        bids, asks = _make_orderbook()
        prices = [float(t.price) for t in trades]

        features = build_feature_vector(trades, bids, asks, prices)

        assert "obi" in features
        assert "vpin" in features
        assert "kyle_lambda" in features
        assert "vwap" in features
        assert "spread_abs" in features
        assert "spread_pct" in features
        assert "mid_price" in features
        assert "mom_5" in features
        assert "vol_5" in features

    def test_with_expiry(self) -> None:
        trades = _make_trades(60)
        bids, asks = _make_orderbook()
        prices = [float(t.price) for t in trades]
        expiry = datetime.utcnow() + timedelta(hours=1)

        features = build_feature_vector(trades, bids, asks, prices, expiry_time=expiry)
        assert "tau" in features
        assert "inv_tau" in features

    def test_without_expiry(self) -> None:
        trades = _make_trades(60)
        bids, asks = _make_orderbook()
        prices = [float(t.price) for t in trades]

        features = build_feature_vector(trades, bids, asks, prices)
        assert "tau" not in features

    def test_empty_inputs(self) -> None:
        features = build_feature_vector([], [], [], [])
        assert features["obi"] == 0.0
        assert features["vpin"] == 0.0
        assert features["vwap"] == 0.0
        assert features["spread_abs"] == 0.0
