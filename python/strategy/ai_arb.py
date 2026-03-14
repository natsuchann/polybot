"""AI arbitrage strategy — uses an LLM ensemble to estimate true probability."""

from __future__ import annotations

import asyncio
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
_BATCH_CONCURRENCY = 5  # max concurrent LLM calls in batch mode


class AIArbStrategy:
    """Compares LLM-derived probability with the market price and trades
    when the divergence exceeds *min_edge*.
    """

    def __init__(
        self,
        ensemble: object | None = None,
        min_edge: float = _MIN_EDGE,
        order_size: Decimal = Decimal("10"),
        batch_concurrency: int = _BATCH_CONCURRENCY,
    ) -> None:
        # ``ensemble`` is expected to be an ``LLMEnsemble`` instance.
        # Kept loosely typed to avoid a hard circular import.
        self.ensemble = ensemble
        self.min_edge = min_edge
        self.order_size = order_size
        self.batch_concurrency = batch_concurrency

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_market_question(market: Market) -> str:
        """Format a market question with rich context for the LLM prompt."""
        parts = [market.question]
        if market.category:
            parts.append(f"Category: {market.category}")
        parts.append(f"Current YES price: {market.yes_price:.2f}")
        parts.append(f"Current NO price: {market.no_price:.2f}")
        if market.volume > 0:
            parts.append(f"Volume: ${market.volume:,.0f}")
        if market.liquidity > 0:
            parts.append(f"Liquidity: ${market.liquidity:,.0f}")
        if market.expiry is not None:
            parts.append(f"Expiry: {market.expiry.isoformat()}")
        return "\n".join(parts)

    @staticmethod
    def _format_context(market: Market, news_context: str) -> str:
        """Build the context string sent to the LLM, including market metadata."""
        sections: list[str] = []
        if market.metadata.get("description"):
            sections.append(f"Market description: {market.metadata['description']}")
        if news_context:
            sections.append(news_context)
        implied = market.yes_price
        sections.append(
            f"Market-implied probability: {implied:.1%} "
            f"(YES={market.yes_price:.2f}, NO={market.no_price:.2f})"
        )
        return "\n\n".join(sections)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def analyze_market(self, market: Market, news_context: str = "") -> AIPrediction:
        """Query the LLM ensemble and return an ``AIPrediction``.

        The market question is formatted with rich context (price, volume,
        category) and the description / news are passed as LLM context.
        """
        if self.ensemble is None:
            raise RuntimeError("LLMEnsemble not configured")

        ensemble: LLMEnsemble = self.ensemble  # type: ignore[assignment]

        question = self._format_market_question(market)
        context = self._format_context(market, news_context)

        result = await ensemble.get_probability(
            question=question,
            context=context,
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

    async def analyze_markets(
        self,
        markets: list[Market],
        news_context: str = "",
    ) -> dict[str, AIPrediction]:
        """Analyse multiple markets concurrently with bounded concurrency.

        Returns a mapping of ``market_id`` to ``AIPrediction``.  Markets
        that fail are logged and omitted from the result.
        """
        semaphore = asyncio.Semaphore(self.batch_concurrency)

        async def _analyse_one(market: Market) -> tuple[str, AIPrediction | None]:
            async with semaphore:
                try:
                    pred = await self.analyze_market(market, news_context)
                    return market.market_id, pred
                except Exception:
                    logger.exception(
                        "ai_arb.batch_error", market_id=market.market_id
                    )
                    return market.market_id, None

        tasks = [_analyse_one(m) for m in markets]
        results = await asyncio.gather(*tasks)

        predictions: dict[str, AIPrediction] = {}
        for market_id, pred in results:
            if pred is not None:
                predictions[market_id] = pred

        logger.info(
            "ai_arb.batch_complete",
            requested=len(markets),
            succeeded=len(predictions),
        )
        return predictions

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
