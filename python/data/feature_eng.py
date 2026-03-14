"""Feature engineering functions for microstructure and market signals."""

from __future__ import annotations

import math
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence

    from python.models import OHLC, OrderbookLevel, Trade

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Orderbook imbalance
# ---------------------------------------------------------------------------


def orderbook_imbalance(
    bids: Sequence[OrderbookLevel],
    asks: Sequence[OrderbookLevel],
    depth: int = 5,
) -> float:
    """Compute orderbook imbalance in [-1, 1].

    Positive values indicate more buying pressure.
    """
    bid_vol = sum(float(b.quantity) for b in bids[:depth])
    ask_vol = sum(float(a.quantity) for a in asks[:depth])
    total = bid_vol + ask_vol
    if total == 0:
        return 0.0
    return (bid_vol - ask_vol) / total


# ---------------------------------------------------------------------------
# VPIN (Volume-synchronised Probability of Informed Trading)
# ---------------------------------------------------------------------------


def vpin(trades: Sequence[Trade], bucket_size: float = 1000.0) -> float:
    """Estimate VPIN from a sequence of trades.

    Trades are partitioned into volume buckets of size *bucket_size*.
    Within each bucket the absolute buy-sell imbalance is measured.
    VPIN is the rolling mean of those imbalances.
    """
    if not trades:
        return 0.0

    buckets: list[float] = []
    buy_vol = 0.0
    sell_vol = 0.0
    bucket_vol = 0.0

    for t in trades:
        qty = float(t.quantity)
        if t.side.value == "buy":
            buy_vol += qty
        else:
            sell_vol += qty
        bucket_vol += qty

        if bucket_vol >= bucket_size:
            imbalance = abs(buy_vol - sell_vol) / bucket_vol if bucket_vol > 0 else 0.0
            buckets.append(imbalance)
            buy_vol = 0.0
            sell_vol = 0.0
            bucket_vol = 0.0

    if not buckets:
        total_vol = buy_vol + sell_vol
        return abs(buy_vol - sell_vol) / total_vol if total_vol > 0 else 0.0

    return float(np.mean(buckets))


# ---------------------------------------------------------------------------
# Kyle's lambda (price-impact coefficient)
# ---------------------------------------------------------------------------


def kyle_lambda(trades: Sequence[Trade], window: int = 50) -> float:
    """Estimate Kyle's lambda via OLS regression of price changes on
    signed order flow within a trailing *window*.

    Lambda = Cov(dP, OFsigned) / Var(OFsigned)
    """
    if len(trades) < max(window, 3):
        return 0.0

    recent = list(trades[-window:])
    price_changes: list[float] = []
    signed_flow: list[float] = []

    for i in range(1, len(recent)):
        dp = float(recent[i].price) - float(recent[i - 1].price)
        sign = 1.0 if recent[i].side.value == "buy" else -1.0
        sf = sign * float(recent[i].quantity)
        price_changes.append(dp)
        signed_flow.append(sf)

    arr_dp = np.array(price_changes)
    arr_sf = np.array(signed_flow)
    var_sf = float(np.var(arr_sf))
    if var_sf == 0:
        return 0.0
    cov = float(np.cov(arr_dp, arr_sf)[0, 1])
    return cov / var_sf


# ---------------------------------------------------------------------------
# Time-to-expiry features
# ---------------------------------------------------------------------------


def time_to_expiry_features(expiry_time: datetime) -> dict[str, float]:
    """Compute derived features from the time remaining to expiry.

    Returns tau (years), tau^2, log(tau), 1/tau.
    """
    now = datetime.utcnow()
    delta = (expiry_time - now).total_seconds()
    tau = max(delta / (365.25 * 86400), 1e-8)  # in years, floor at ~0

    return {
        "tau": tau,
        "tau_sq": tau**2,
        "log_tau": math.log(tau) if tau > 0 else -20.0,
        "inv_tau": 1.0 / tau if tau > 1e-8 else 1e8,
    }


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------


def momentum(prices: Sequence[float], periods: list[int] | None = None) -> dict[str, float]:
    """Compute simple return momentum over multiple look-back periods.

    Returns a dict like ``{"mom_5": 0.02, "mom_10": -0.01, ...}``.
    """
    if periods is None:
        periods = [5, 10, 20]
    arr = np.array(prices, dtype=np.float64)
    result: dict[str, float] = {}
    for p in periods:
        if len(arr) <= p or arr[-p - 1] == 0:
            result[f"mom_{p}"] = 0.0
        else:
            result[f"mom_{p}"] = float((arr[-1] - arr[-p - 1]) / arr[-p - 1])
    return result


# ---------------------------------------------------------------------------
# Garman-Klass volatility
# ---------------------------------------------------------------------------


def garman_klass_volatility(ohlc: Sequence[OHLC]) -> float:
    """Garman-Klass volatility estimator using OHLC data.

    sigma^2 = 0.5 * (log(H/L))^2 - (2*ln2 - 1) * (log(C/O))^2
    """
    if not ohlc:
        return 0.0

    var_sum = 0.0
    n = 0
    for bar in ohlc:
        if bar.low <= 0 or bar.open <= 0:
            continue
        hl = math.log(bar.high / bar.low)
        co = math.log(bar.close / bar.open)
        var_sum += 0.5 * hl**2 - (2 * math.log(2) - 1) * co**2
        n += 1

    if n == 0:
        return 0.0
    return math.sqrt(var_sum / n)
