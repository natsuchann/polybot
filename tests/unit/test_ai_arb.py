"""Tests for the AI arbitrage strategy.

Mocks the LLM ensemble to test edge detection and signal generation
without real LLM calls.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from python.models import (
    AIPrediction,
    ConfidenceLevel,
    EnsembleResult,
    Market,
    SignalDirection,
)
from python.strategy.ai_arb import AIArbStrategy

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _market(
    market_id: str = "election-2024",
    question: str = "Will candidate X win?",
    yes_price: float = 0.45,
    no_price: float = 0.55,
) -> Market:
    return Market(
        market_id=market_id,
        question=question,
        yes_price=yes_price,
        no_price=no_price,
        volume=100_000.0,
        liquidity=50_000.0,
    )


def _ensemble_result(
    weighted_median: float = 0.65,
    confidence: float = 0.80,
    disagreement: float = 0.10,
    providers: dict[str, float] | None = None,
) -> EnsembleResult:
    return EnsembleResult(
        probabilities=providers or {"groq": 0.63, "ollama": 0.67},
        weighted_median=weighted_median,
        confidence=confidence,
        disagreement=disagreement,
    )


# ===========================================================================
# Tests — Edge detection and signal generation
# ===========================================================================


class TestEdgeDetection:
    """Test should_trade logic: when edge > min_edge, produce signal."""

    def setup_method(self) -> None:
        self.strategy = AIArbStrategy(min_edge=0.15, order_size=Decimal("10"))

    def test_large_edge_long_signal(self) -> None:
        """AI prob 0.65 vs market 0.45 → edge +0.20 → LONG signal."""
        prediction = AIPrediction(probability=0.65, confidence=0.80)
        signal = self.strategy.should_trade(prediction, market_price=0.45)

        assert signal is not None
        assert signal.direction == SignalDirection.LONG
        assert signal.strategy == "ai_arb"
        assert signal.metadata["edge"] == pytest.approx(0.20, abs=0.01)

    def test_large_edge_short_signal(self) -> None:
        """AI prob 0.30 vs market 0.55 → edge -0.25 → SHORT signal."""
        prediction = AIPrediction(probability=0.30, confidence=0.70)
        signal = self.strategy.should_trade(prediction, market_price=0.55)

        assert signal is not None
        assert signal.direction == SignalDirection.SHORT

    def test_edge_too_small_no_signal(self) -> None:
        """AI prob 0.50 vs market 0.45 → edge +0.05 < min_edge 0.15."""
        prediction = AIPrediction(probability=0.50, confidence=0.90)
        signal = self.strategy.should_trade(prediction, market_price=0.45)

        assert signal is None

    def test_edge_above_threshold(self) -> None:
        """Edge clearly above min_edge should produce a signal."""
        prediction = AIPrediction(probability=0.70, confidence=0.70)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        # edge = 0.20, which is > min_edge=0.15
        assert signal is not None

    def test_edge_just_below_threshold(self) -> None:
        """Edge just below min_edge should NOT produce a signal."""
        prediction = AIPrediction(probability=0.594, confidence=0.70)
        signal = self.strategy.should_trade(prediction, market_price=0.45)
        # edge = 0.144, which is < min_edge=0.15
        assert signal is None

    def test_zero_edge(self) -> None:
        """AI prob equals market price → zero edge → no signal."""
        prediction = AIPrediction(probability=0.50, confidence=0.99)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is None


# ===========================================================================
# Tests — Signal metadata and properties
# ===========================================================================


class TestSignalProperties:
    def setup_method(self) -> None:
        self.strategy = AIArbStrategy(min_edge=0.10, order_size=Decimal("25"))

    def test_signal_strength_equals_edge(self) -> None:
        """Strength equals min(1.0, abs(edge))."""
        prediction = AIPrediction(probability=0.90, confidence=0.90)
        signal = self.strategy.should_trade(prediction, market_price=0.10)
        assert signal is not None
        # edge = 0.80, min(1.0, 0.80) = 0.80
        assert signal.strength == pytest.approx(0.80, abs=0.01)

    def test_signal_order_size(self) -> None:
        prediction = AIPrediction(probability=0.70, confidence=0.80)
        signal = self.strategy.should_trade(prediction, market_price=0.45)
        assert signal is not None
        assert signal.quantity == Decimal("25")

    def test_signal_metadata_contains_edge_and_prices(self) -> None:
        prediction = AIPrediction(probability=0.75, confidence=0.85)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is not None
        assert "edge" in signal.metadata
        assert "ai_prob" in signal.metadata
        assert "market_price" in signal.metadata
        assert signal.metadata["ai_prob"] == pytest.approx(0.75, abs=0.01)
        assert signal.metadata["market_price"] == pytest.approx(0.50, abs=0.01)


# ===========================================================================
# Tests — Confidence level mapping
# ===========================================================================


class TestConfidenceMapping:
    def setup_method(self) -> None:
        self.strategy = AIArbStrategy(min_edge=0.05, order_size=Decimal("10"))

    def test_very_high_confidence(self) -> None:
        prediction = AIPrediction(probability=0.80, confidence=0.85)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is not None
        assert signal.confidence == ConfidenceLevel.VERY_HIGH

    def test_high_confidence(self) -> None:
        prediction = AIPrediction(probability=0.80, confidence=0.65)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is not None
        assert signal.confidence == ConfidenceLevel.HIGH

    def test_medium_confidence(self) -> None:
        prediction = AIPrediction(probability=0.80, confidence=0.45)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is not None
        assert signal.confidence == ConfidenceLevel.MEDIUM

    def test_low_confidence(self) -> None:
        prediction = AIPrediction(probability=0.80, confidence=0.20)
        signal = self.strategy.should_trade(prediction, market_price=0.50)
        assert signal is not None
        assert signal.confidence == ConfidenceLevel.LOW


# ===========================================================================
# Tests — analyze_market with mocked ensemble
# ===========================================================================


class TestAnalyzeMarket:
    async def test_analyze_market_returns_prediction(self) -> None:
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=_ensemble_result(weighted_median=0.68, confidence=0.75)
        )

        strategy = AIArbStrategy(ensemble=mock_ensemble, min_edge=0.15)
        market = _market(yes_price=0.45)
        prediction = await strategy.analyze_market(market, news_context="Recent polls show...")

        assert isinstance(prediction, AIPrediction)
        assert prediction.probability == pytest.approx(0.68)
        assert prediction.confidence == pytest.approx(0.75)
        assert "groq" in prediction.sources
        assert "ollama" in prediction.sources

    async def test_analyze_market_passes_correct_question(self) -> None:
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=_ensemble_result()
        )

        strategy = AIArbStrategy(ensemble=mock_ensemble)
        market = _market(question="Will it rain tomorrow?", yes_price=0.30)
        await strategy.analyze_market(market, news_context="Weather forecast")

        call_args = mock_ensemble.get_probability.call_args
        # Question is now formatted with market context
        assert "Will it rain tomorrow?" in call_args.kwargs["question"]
        assert call_args.kwargs["current_odds"] == 0.30

    async def test_analyze_market_no_ensemble_raises(self) -> None:
        strategy = AIArbStrategy(ensemble=None)
        market = _market()
        with pytest.raises(RuntimeError, match="LLMEnsemble not configured"):
            await strategy.analyze_market(market, "")


# ===========================================================================
# Tests — End-to-end: analyze → should_trade
# ===========================================================================


class TestEndToEnd:
    async def test_full_flow_with_signal(self) -> None:
        """analyze_market → should_trade, expect a LONG signal."""
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=_ensemble_result(weighted_median=0.72, confidence=0.85)
        )

        strategy = AIArbStrategy(
            ensemble=mock_ensemble, min_edge=0.15, order_size=Decimal("50")
        )
        market = _market(yes_price=0.45)
        prediction = await strategy.analyze_market(market, "Strong polling data")
        signal = strategy.should_trade(prediction, market_price=market.yes_price)

        assert signal is not None
        assert signal.direction == SignalDirection.LONG
        assert signal.quantity == Decimal("50")
        # edge = 0.72 - 0.45 = 0.27 > 0.15
        assert signal.metadata["edge"] == pytest.approx(0.27, abs=0.01)

    async def test_full_flow_no_signal(self) -> None:
        """analyze_market → should_trade, edge too small → None."""
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=_ensemble_result(weighted_median=0.50, confidence=0.90)
        )

        strategy = AIArbStrategy(
            ensemble=mock_ensemble, min_edge=0.15, order_size=Decimal("10")
        )
        market = _market(yes_price=0.45)
        prediction = await strategy.analyze_market(market, "Neutral news")
        signal = strategy.should_trade(prediction, market_price=market.yes_price)

        assert signal is None
