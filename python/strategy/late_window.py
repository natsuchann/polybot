"""Late-window strategy — trade in the final seconds of an epoch when delta exceeds threshold."""

from __future__ import annotations

from decimal import Decimal

import structlog

from python.models import (
    ConfidenceLevel,
    Order,
    OrderType,
    Side,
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


class LateWindowStrategy:
    """Monitors window_delta and places maker orders on the winning side
    when delta exceeds a threshold in the final seconds of an epoch.

    Different confidence levels map to different delta thresholds and time
    windows.
    """

    def __init__(
        self,
        confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
        order_size: Decimal = Decimal("10"),
        price_offset_bps: int = 50,
    ) -> None:
        self.confidence = confidence
        self.order_size = order_size
        self.price_offset_bps = price_offset_bps

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, window_data: WindowData) -> Signal | None:
        """Return a Signal if the late-window condition is met, else None."""
        if window_data.open_price == 0:
            return None

        delta = (window_data.current_price - window_data.open_price) / window_data.open_price * 100.0
        abs_delta = abs(delta)

        threshold = _THRESHOLDS[self.confidence]
        max_remaining = _MAX_REMAINING[self.confidence]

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

        if delta > 0:
            entry = base - offset  # bid slightly below current
        else:
            entry = base + offset  # ask slightly above current

        entry = max(0.01, min(entry, 0.99))
        return Decimal(str(round(entry, 4)))
