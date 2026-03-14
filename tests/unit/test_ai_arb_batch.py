"""Tests for AI arb strategy enhancements — prompt formatting and batch analysis."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from python.models import AIPrediction, EnsembleResult, Market
from python.strategy.ai_arb import AIArbStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _market(
    market_id: str = "election-2024",
    question: str = "Will candidate X win?",
    yes_price: float = 0.45,
    no_price: float = 0.55,
    category: str = "",
    volume: float = 100_000.0,
    liquidity: float = 50_000.0,
    expiry: datetime | None = None,
    description: str = "",
) -> Market:
    meta = {}
    if description:
        meta["description"] = description
    return Market(
        market_id=market_id,
        question=question,
        yes_price=yes_price,
        no_price=no_price,
        volume=volume,
        liquidity=liquidity,
        category=category,
        expiry=expiry,
        metadata=meta,
    )


def _ensemble_result(
    weighted_median: float = 0.65,
    confidence: float = 0.80,
    disagreement: float = 0.10,
) -> EnsembleResult:
    return EnsembleResult(
        probabilities={"groq": 0.63, "ollama": 0.67},
        weighted_median=weighted_median,
        confidence=confidence,
        disagreement=disagreement,
    )


# ===========================================================================
# Tests — Prompt formatting
# ===========================================================================


class TestFormatMarketQuestion:
    def test_includes_question_text(self) -> None:
        m = _market(question="Will BTC hit 100k?")
        formatted = AIArbStrategy._format_market_question(m)
        assert "Will BTC hit 100k?" in formatted

    def test_includes_prices(self) -> None:
        m = _market(yes_price=0.45, no_price=0.55)
        formatted = AIArbStrategy._format_market_question(m)
        assert "0.45" in formatted
        assert "0.55" in formatted

    def test_includes_category_when_present(self) -> None:
        m = _market(category="politics")
        formatted = AIArbStrategy._format_market_question(m)
        assert "Category: politics" in formatted

    def test_excludes_category_when_empty(self) -> None:
        m = _market(category="")
        formatted = AIArbStrategy._format_market_question(m)
        assert "Category:" not in formatted

    def test_includes_volume(self) -> None:
        m = _market(volume=250_000.0)
        formatted = AIArbStrategy._format_market_question(m)
        assert "Volume:" in formatted
        assert "250,000" in formatted

    def test_excludes_volume_when_zero(self) -> None:
        m = _market(volume=0.0)
        formatted = AIArbStrategy._format_market_question(m)
        assert "Volume:" not in formatted

    def test_includes_expiry_when_set(self) -> None:
        exp = datetime(2025, 11, 5, 12, 0, 0)
        m = _market(expiry=exp)
        formatted = AIArbStrategy._format_market_question(m)
        assert "Expiry:" in formatted
        assert "2025-11-05" in formatted

    def test_excludes_expiry_when_none(self) -> None:
        m = _market(expiry=None)
        formatted = AIArbStrategy._format_market_question(m)
        assert "Expiry:" not in formatted


class TestFormatContext:
    def test_includes_news_context(self) -> None:
        m = _market()
        ctx = AIArbStrategy._format_context(m, "Breaking: polls shift")
        assert "Breaking: polls shift" in ctx

    def test_includes_description_when_in_metadata(self) -> None:
        m = _market(description="This market resolves YES if...")
        ctx = AIArbStrategy._format_context(m, "")
        assert "This market resolves YES if..." in ctx

    def test_includes_implied_probability(self) -> None:
        m = _market(yes_price=0.45, no_price=0.55)
        ctx = AIArbStrategy._format_context(m, "")
        assert "Market-implied probability:" in ctx
        assert "YES=0.45" in ctx

    def test_empty_news_context_excluded(self) -> None:
        m = _market()
        ctx = AIArbStrategy._format_context(m, "")
        # Should still have implied probability but no empty section
        assert "Market-implied probability:" in ctx


# ===========================================================================
# Tests — analyze_market formatting wiring
# ===========================================================================


class TestAnalyzeMarketFormatting:
    async def test_passes_formatted_question_to_ensemble(self) -> None:
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(return_value=_ensemble_result())

        strategy = AIArbStrategy(ensemble=mock_ensemble)
        m = _market(
            question="Will X happen?",
            category="crypto",
            volume=500_000.0,
            yes_price=0.60,
            no_price=0.40,
        )
        await strategy.analyze_market(m, "Big news")

        call_args = mock_ensemble.get_probability.call_args
        question = call_args.kwargs["question"]
        assert "Will X happen?" in question
        assert "Category: crypto" in question
        assert "0.60" in question

    async def test_passes_formatted_context_to_ensemble(self) -> None:
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(return_value=_ensemble_result())

        strategy = AIArbStrategy(ensemble=mock_ensemble)
        m = _market(
            yes_price=0.55,
            no_price=0.45,
            description="Resolves YES if GDP grows",
        )
        await strategy.analyze_market(m, "GDP report pending")

        call_args = mock_ensemble.get_probability.call_args
        context = call_args.kwargs["context"]
        assert "Resolves YES if GDP grows" in context
        assert "GDP report pending" in context
        assert "Market-implied probability:" in context


# ===========================================================================
# Tests — Batch analysis
# ===========================================================================


class TestAnalyzeMarkets:
    async def test_batch_returns_all_predictions(self) -> None:
        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(
            return_value=_ensemble_result(weighted_median=0.60, confidence=0.80)
        )

        strategy = AIArbStrategy(ensemble=mock_ensemble, batch_concurrency=3)
        markets = [
            _market(market_id="m1", question="Q1?"),
            _market(market_id="m2", question="Q2?"),
            _market(market_id="m3", question="Q3?"),
        ]
        results = await strategy.analyze_markets(markets)

        assert len(results) == 3
        assert "m1" in results
        assert "m2" in results
        assert "m3" in results
        for pred in results.values():
            assert isinstance(pred, AIPrediction)

    async def test_batch_handles_partial_failure(self) -> None:
        call_count = 0

        async def _mock_get_probability(**kwargs: object) -> EnsembleResult:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("LLM provider down")
            return _ensemble_result()

        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(side_effect=_mock_get_probability)

        strategy = AIArbStrategy(ensemble=mock_ensemble, batch_concurrency=1)
        markets = [
            _market(market_id="ok-1"),
            _market(market_id="fail"),
            _market(market_id="ok-2"),
        ]
        results = await strategy.analyze_markets(markets)

        assert len(results) == 2
        assert "ok-1" in results
        assert "fail" not in results
        assert "ok-2" in results

    async def test_batch_empty_list(self) -> None:
        mock_ensemble = MagicMock()
        strategy = AIArbStrategy(ensemble=mock_ensemble)
        results = await strategy.analyze_markets([])
        assert results == {}

    async def test_batch_no_ensemble_all_fail(self) -> None:
        strategy = AIArbStrategy(ensemble=None)
        markets = [_market(market_id="m1")]
        results = await strategy.analyze_markets(markets)
        assert results == {}

    async def test_batch_respects_concurrency(self) -> None:
        """Verify that the semaphore bounds concurrency."""
        import asyncio

        concurrent = 0
        max_concurrent = 0
        lock = asyncio.Lock()

        original_result = _ensemble_result()

        async def _mock(**kwargs: object) -> EnsembleResult:
            nonlocal concurrent, max_concurrent
            async with lock:
                concurrent += 1
                max_concurrent = max(max_concurrent, concurrent)
            await asyncio.sleep(0.01)
            async with lock:
                concurrent -= 1
            return original_result

        mock_ensemble = MagicMock()
        mock_ensemble.get_probability = AsyncMock(side_effect=_mock)

        strategy = AIArbStrategy(
            ensemble=mock_ensemble, batch_concurrency=2
        )
        markets = [_market(market_id=f"m{i}") for i in range(6)]
        results = await strategy.analyze_markets(markets)

        assert len(results) == 6
        assert max_concurrent <= 2
