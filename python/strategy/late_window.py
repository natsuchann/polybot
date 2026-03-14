"""Late-window strategy — trade in the final seconds of an epoch when delta exceeds threshold."""

from __future__ import annotations

import time
from collections import deque
from decimal import Decimal

import structlog

from python.models import (
    ConfidenceLevel,
    Signal,
    SignalDirection,
    WindowData,
)

logger = structlog.get_logger()

# Thresholds (percentage delta) by confidence level
_THRESHOLDS: dict[ConfidenceLevel, float] = {
    ConfidenceLevel.LOW: 5.0,
    ConfidenceLevel.MEDIUM: 3.0,
    ConfidenceLevel.HIGH: 2.0,
    ConfidenceLevel.VERY_HIGH: 1.0,
}

# Maximum remaining seconds to act in each confidence tier
_MAX_REMAINING: dict[ConfidenceLevel, float] = {
    ConfidenceLevel.LOW: 5.0,
    ConfidenceLevel.MEDIUM: 10.0,
    ConfidenceLevel.HIGH: 15.0,
    ConfidenceLevel.VERY_HIGH: 20.0,
}

# Strength mapping per confidence level
_STRENGTH: dict[ConfidenceLevel, float] = {
    ConfidenceLevel.LOW: 0.3,
    ConfidenceLevel.MEDIUM: 0.5,
    ConfidenceLevel.HIGH: 0.75,
    ConfidenceLevel.VERY_HIGH: 0.95,
}

# Default epoch history length for pattern detection
_DEFAULT_HISTORY_LEN = 100


class EpochRecord:
    """A single epoch record for pattern detection."""

    __slots__ = ("market_id", "close_time", "recorded_at")

    def __init__(self, market_id: str, close_time: float, recorded_at: float) -> None:
        self.market_id = market_id
        self.close_time = close_time
        self.recorded_at = recorded_at


class LateWindowStrategy:
    """Monitors window_delta and places maker orders on the winning side
    when delta exceeds a threshold in the final seconds of an epoch.

    Different confidence levels map to different delta thresholds and time
    windows.

    Epoch tracking:
        Call ``update_epoch`` with WebSocket close-time data to keep track
        of when each market's current epoch closes.  ``evaluate`` will
        check the epoch tracker and only fire signals within the
        configured window before close.
    """

    def __init__(
        self,
        confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
        order_size: Decimal = Decimal("10"),
        price_offset_bps: int = 50,
        window_seconds: float | None = None,
        history_len: int = _DEFAULT_HISTORY_LEN,
    ) -> None:
        self.confidence = confidence
        self.order_size = order_size
        self.price_offset_bps = price_offset_bps
        # If a window_seconds override is given it replaces the tier-based max_remaining
        self._window_seconds = window_seconds
        # Epoch state: market_id -> close_time (unix timestamp)
        self._epochs: dict[str, float] = {}
        # History ring-buffer for pattern detection
        self._epoch_history: deque[EpochRecord] = deque(maxlen=history_len)

    # ------------------------------------------------------------------
    # Epoch tracking
    # ------------------------------------------------------------------

    def update_epoch(self, market_id: str, close_time: float) -> None:
        """Register or update the close time for a market's current epoch.

        ``close_time`` is a Unix timestamp (seconds since epoch).
        """
        self._epochs[market_id] = close_time
        self._epoch_history.append(
            EpochRecord(
                market_id=market_id,
                close_time=close_time,
                recorded_at=time.time(),
            )
        )
        logger.debug(
            "late_window.epoch_update",
            market_id=market_id,
            close_time=close_time,
        )

    def get_remaining_seconds(self, market_id: str, now: float | None = None) -> float | None:
        """Return seconds remaining until the epoch closes for *market_id*.

        Returns ``None`` if no epoch data has been registered for the market.
        """
        close_time = self._epochs.get(market_id)
        if close_time is None:
            return None
        if now is None:
            now = time.time()
        return max(0.0, close_time - now)

    def get_epoch_history(self, market_id: str | None = None) -> list[EpochRecord]:
        """Return epoch history, optionally filtered by *market_id*."""
        if market_id is None:
            return list(self._epoch_history)
        return [r for r in self._epoch_history if r.market_id == market_id]

    def is_in_window(self, market_id: str, now: float | None = None) -> bool:
        """Check whether *market_id* is inside the late-window firing zone."""
        remaining = self.get_remaining_seconds(market_id, now=now)
        if remaining is None:
            # No epoch data — cannot determine, default to True so the
            # pure-WindowData path still works.
            return True
        max_remaining = self._window_seconds or _MAX_REMAINING[self.confidence]
        return remaining <= max_remaining

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, window_data: WindowData) -> Signal | None:
        """Return a Signal if the late-window condition is met, else None.

        When epoch tracking is active the signal is suppressed if the
        market is not within the configured window before close.
        """
        if window_data.open_price == 0:
            return None

        # Gate on epoch tracker when data is available
        if (
            window_data.market_id
            and window_data.market_id in self._epochs
            and not self.is_in_window(window_data.market_id)
        ):
                logger.debug(
                    "late_window.outside_window",
                    market_id=window_data.market_id,
                )
                return None

        delta = (
            (window_data.current_price - window_data.open_price) / window_data.open_price * 100.0
        )
        abs_delta = abs(delta)

        threshold = _THRESHOLDS[self.confidence]
        max_remaining = self._window_seconds or _MAX_REMAINING[self.confidence]

        if abs_delta < threshold:
            return None
        if window_data.remaining_seconds > max_remaining:
            return None

        direction = SignalDirection.LONG if delta > 0 else SignalDirection.SHORT
        entry = self.calculate_entry_price(delta, window_data.remaining_seconds)

        signal = Signal(
            direction=direction,
            strength=_STRENGTH[self.confidence],
            price=entry,
            quantity=self.order_size,
            market_id=window_data.market_id,
            strategy="late_window",
            confidence=self.confidence,
            metadata={
                "delta": round(delta, 4),
                "remaining_seconds": window_data.remaining_seconds,
            },
        )
        logger.info(
            "late_window.signal",
            direction=direction.value,
            delta=round(delta, 4),
            remaining=window_data.remaining_seconds,
            entry=str(entry),
            confidence=self.confidence.value,
        )
        return signal

    def calculate_entry_price(self, delta: float, remaining_seconds: float) -> Decimal:
        """Compute an aggressive-but-maker entry price.

        The entry is closer to the current price when:
        * the delta is larger (higher confidence in direction)
        * fewer seconds remain (urgency)
        """
        # Base: represent the delta as a probability-like price in (0, 1)
        base = 0.50 + (delta / 200.0)  # crude linear map
        base = max(0.01, min(base, 0.99))

        # Urgency adjustment: tighter price as time runs out
        urgency = max(0.0, 1.0 - remaining_seconds / 30.0)
        offset = self.price_offset_bps / 10_000.0 * (1.0 - urgency * 0.8)

        entry = (base - offset) if delta > 0 else (base + offset)

        entry = max(0.01, min(entry, 0.99))
        return Decimal(str(round(entry, 4)))
