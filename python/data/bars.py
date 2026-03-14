"""Alternative bar construction — dollar bars and volume bars."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence

    from python.models import Trade

logger = structlog.get_logger()


def _trades_to_records(trades: Sequence[Trade]) -> list[dict]:
    return [
        {
            "timestamp": t.timestamp,
            "price": float(t.price),
            "quantity": float(t.quantity),
            "dollar": float(t.price) * float(t.quantity),
            "side": t.side.value,
        }
        for t in trades
    ]


def dollar_bars(trades: Sequence[Trade], threshold: float = 10_000.0) -> pd.DataFrame:
    """Construct bars sampled every *threshold* dollars of notional volume.

    Each bar contains OHLCV fields plus a ``dollar_volume`` column.
    """
    records = _trades_to_records(trades)
    if not records:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume", "dollar_volume"]
        )

    bars: list[dict] = []
    cum_dollar = 0.0
    cum_vol = 0.0
    open_price = records[0]["price"]
    high_price = open_price
    low_price = open_price
    close_price = open_price
    bar_start = records[0]["timestamp"]

    for rec in records:
        price = rec["price"]
        qty = rec["quantity"]
        dollar = rec["dollar"]

        cum_dollar += dollar
        cum_vol += qty
        high_price = max(high_price, price)
        low_price = min(low_price, price)
        close_price = price

        if cum_dollar >= threshold:
            bars.append(
                {
                    "timestamp": bar_start,
                    "open": open_price,
                    "high": high_price,
                    "low": low_price,
                    "close": close_price,
                    "volume": cum_vol,
                    "dollar_volume": cum_dollar,
                }
            )
            # Reset
            cum_dollar = 0.0
            cum_vol = 0.0
            open_price = price
            high_price = price
            low_price = price
            bar_start = rec["timestamp"]

    # Flush remaining partial bar
    if cum_dollar > 0:
        bars.append(
            {
                "timestamp": bar_start,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": cum_vol,
                "dollar_volume": cum_dollar,
            }
        )

    df = pd.DataFrame(bars)
    logger.info("bars.dollar_bars", count=len(df), threshold=threshold)
    return df


def volume_bars(trades: Sequence[Trade], threshold: float = 500.0) -> pd.DataFrame:
    """Construct bars sampled every *threshold* units of volume.

    Each bar contains OHLCV fields.
    """
    records = _trades_to_records(trades)
    if not records:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    bars: list[dict] = []
    cum_vol = 0.0
    open_price = records[0]["price"]
    high_price = open_price
    low_price = open_price
    close_price = open_price
    bar_start = records[0]["timestamp"]

    for rec in records:
        price = rec["price"]
        qty = rec["quantity"]

        cum_vol += qty
        high_price = max(high_price, price)
        low_price = min(low_price, price)
        close_price = price

        if cum_vol >= threshold:
            bars.append(
                {
                    "timestamp": bar_start,
                    "open": open_price,
                    "high": high_price,
                    "low": low_price,
                    "close": close_price,
                    "volume": cum_vol,
                }
            )
            cum_vol = 0.0
            open_price = price
            high_price = price
            low_price = price
            bar_start = rec["timestamp"]

    if cum_vol > 0:
        bars.append(
            {
                "timestamp": bar_start,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": cum_vol,
            }
        )

    df = pd.DataFrame(bars)
    logger.info("bars.volume_bars", count=len(df), threshold=threshold)
    return df
