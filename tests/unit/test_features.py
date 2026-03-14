"""Tests for feature engineering functions."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from python.models import OrderbookLevel
from python.data.feature_eng import (
    orderbook_imbalance,
    time_to_expiry_features,
    momentum,
)


class TestOrderbookImbalance:
    def test_balanced_book(self) -> None:
        bids = [
            OrderbookLevel(price="0.50", quantity="100"),
            OrderbookLevel(price="0.49", quantity="100"),
        ]
        asks = [
            OrderbookLevel(price="0.51", quantity="100"),
            OrderbookLevel(price="0.52", quantity="100"),
        ]
        obi = orderbook_imbalance(bids, asks, depth=2)
        assert abs(obi) < 0.01

    def test_bid_heavy(self) -> None:
        bids = [
            OrderbookLevel(price="0.50", quantity="500"),
            OrderbookLevel(price="0.49", quantity="500"),
        ]
        asks = [
            OrderbookLevel(price="0.51", quantity="100"),
            OrderbookLevel(price="0.52", quantity="100"),
        ]
        obi = orderbook_imbalance(bids, asks, depth=2)
        assert obi > 0

    def test_ask_heavy(self) -> None:
        bids = [
            OrderbookLevel(price="0.50", quantity="100"),
            OrderbookLevel(price="0.49", quantity="100"),
        ]
        asks = [
            OrderbookLevel(price="0.51", quantity="500"),
            OrderbookLevel(price="0.52", quantity="500"),
        ]
        obi = orderbook_imbalance(bids, asks, depth=2)
        assert obi < 0

    def test_empty_book(self) -> None:
        obi = orderbook_imbalance([], [], depth=2)
        assert obi == 0.0


class TestTimeToExpiryFeatures:
    def test_future_expiry(self) -> None:
        expiry = datetime.utcnow() + timedelta(hours=1)
        features = time_to_expiry_features(expiry)
        assert features["tau"] > 0
        assert features["tau_sq"] > 0
        assert features["inv_tau"] > 0

    def test_very_near_expiry(self) -> None:
        expiry = datetime.utcnow() + timedelta(seconds=1)
        features = time_to_expiry_features(expiry)
        assert features["tau"] > 0
        assert features["inv_tau"] > 0


class TestMomentum:
    def test_positive_momentum(self) -> None:
        prices = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        result = momentum(prices, periods=[5])
        assert result["mom_5"] > 0

    def test_negative_momentum(self) -> None:
        prices = [105.0, 104.0, 103.0, 102.0, 101.0, 100.0]
        result = momentum(prices, periods=[5])
        assert result["mom_5"] < 0

    def test_insufficient_data(self) -> None:
        prices = [100.0, 101.0]
        result = momentum(prices, periods=[5])
        assert result["mom_5"] == 0.0
