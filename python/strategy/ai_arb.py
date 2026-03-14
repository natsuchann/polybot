"""AI arbitrage strategy — uses an LLM ensemble to estimate true probability."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import structlog

from python.models import (
    AIPrediction,
    ConfidenceLevel,
    Market,
    Signal,
    SignalDirection,
)

if TYPE_CHECKING:
    from python.strategy.llm_ensemble import LLMEnsemble

logger = structlog.get_logger()

_MIN_EDGE = 0.15  # 15 percentage-point divergence


class AIArbStrategy:
    """Compares LLM-derived probability with the market price and trades
    when the divergence exceeds *min_edge*.
    """

    def __init__(
        self,
        ensemble: object | None = None,
        min_edge: float = _MIN_EDGE,
        order_size: Decimal = Decimal("10"),
    ) -> None:
        # ``ensemble`` is expected to be an ``LLMEnsemble`` instance.
        # Kept loosely typed to avoid a hard circular import.
        self.ensemble = ensemble
        self.min_edge = min_edge
        self.order_size = order_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def analyze_market(self, market: Market, news_context: str) -> AIPrediction:
        """Query the LLM ensemble and return an ``AIPrediction``."""
        if self.ensemble is None:
            raise RuntimeError("LLMEnsemble not configured")

        ensemble: LLMEnsemble = self.ensemble  # type: ignore[assignment]
        result = await ensemble.get_probability(
            question=market.question,
            context=news_context,
            current_odds=market.yes_price,
        )

        prediction = AIPrediction(
            probability=result.weighted_median,
            confidence=result.confidence,
            reasoning=f"Ensemble disagreement: {result.disagreement:.3f}",
            sources=list(result.probabilities.keys()),
        )
        logger.info(
            "ai_arb.prediction",
            market_id=market.market_id,
            prob=round(prediction.probability, 4),
            confidence=round(prediction.confidence, 4),
        )
        return prediction

    def should_trade(self, prediction: AIPrediction, market_price: float) -> Signal | None:
        """Decide whether the divergence justifies a trade.

        Returns a ``Signal`` if edge >= *min_edge*, else ``None``.
        """
        edge = prediction.probability - market_price  # positive ⇒ market is cheap

        if abs(edge) < self.min_edge:
            logger.debug(
                "ai_arb.no_edge",
                edge=round(edge, 4),
                min_edge=self.min_edge,
            )
            return None

        direction = SignalDirection.LONG if edge > 0 else SignalDirection.SHORT
        price = Decimal(str(round(market_price, 4)))

        # Map confidence to a ConfidenceLevel
        if prediction.confidence >= 0.8:
            conf = ConfidenceLevel.VERY_HIGH
        elif prediction.confidence >= 0.6:
            conf = ConfidenceLevel.HIGH
        elif prediction.confidence >= 0.4:
            conf = ConfidenceLevel.MEDIUM
        else:
            conf = ConfidenceLevel.LOW

        signal = Signal(
            direction=direction,
            strength=min(1.0, abs(edge)),
            price=price,
            quantity=self.order_size,
            strategy="ai_arb",
            confidence=conf,
            metadata={
                "edge": round(edge, 4),
                "ai_prob": round(prediction.probability, 4),
                "market_price": round(market_price, 4),
            },
        )
        logger.info(
            "ai_arb.signal",
            direction=direction.value,
            edge=round(edge, 4),
            confidence=conf.value,
        )
        return signal
