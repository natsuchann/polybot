"""Tests for the LLM ensemble — provider fallback, temperature scaling, confidence aggregation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from python.models import EnsembleResult
from python.strategy.llm_ensemble import (
    _TEMPERATURE_SCALE,
    LLMEnsemble,
    _LLMProvider,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ensemble(weights: dict[str, float] | None = None) -> LLMEnsemble:
    """Build an ensemble with FinBERT disabled (avoids heavy model load)."""
    return LLMEnsemble(
        groq_api_key="test-key",
        cerebras_api_key="test-key",
        enable_finbert=False,
        weights=weights,
    )


# ===========================================================================
# Tests — _parse_probability
# ===========================================================================


class TestParseProbability:
    """Test the regex extraction of PROBABILITY: 0.XX from LLM text."""

    def test_standard_format(self) -> None:
        text = "After analysis...\nPROBABILITY: 0.72"
        result = _LLMProvider._parse_probability(text)
        assert result == pytest.approx(0.72)

    def test_case_insensitive(self) -> None:
        text = "probability: 0.65"
        result = _LLMProvider._parse_probability(text)
        assert result == pytest.approx(0.65)

    def test_with_extra_whitespace(self) -> None:
        text = "PROBABILITY:   0.85"
        result = _LLMProvider._parse_probability(text)
        assert result == pytest.approx(0.85)

    def test_fallback_to_last_float(self) -> None:
        """When PROBABILITY: line is missing, grab the last 0.XX float."""
        text = "I estimate 0.45 chance of this, revised to 0.62"
        result = _LLMProvider._parse_probability(text)
        assert result == pytest.approx(0.62)

    def test_no_probability_found(self) -> None:
        text = "I cannot determine the answer."
        result = _LLMProvider._parse_probability(text)
        assert result is None

    def test_clamps_to_0_1(self) -> None:
        """Values outside [0, 1] from the PROBABILITY: line should be clamped."""
        text = "PROBABILITY: 0.00"
        result = _LLMProvider._parse_probability(text)
        assert result == 0.0

    def test_probability_in_reasoning_with_final_answer(self) -> None:
        text = (
            "Factor 1: 0.30 base rate\n"
            "Factor 2: +0.15 from recent news\n"
            "PROBABILITY: 0.45"
        )
        result = _LLMProvider._parse_probability(text)
        assert result == pytest.approx(0.45)


# ===========================================================================
# Tests — Temperature scaling
# ===========================================================================


class TestTemperatureScaling:
    def test_scaling_moves_toward_base(self) -> None:
        """Temperature > 1 should shrink extreme probabilities toward 0.5."""
        raw = 0.90
        base = 0.50
        scaled = LLMEnsemble._temperature_scale(raw, base, t=_TEMPERATURE_SCALE)
        # Should move closer to 0.5 than the raw value
        assert abs(scaled - 0.5) < abs(raw - 0.5)

    def test_scaling_at_extreme_low(self) -> None:
        raw = 0.10
        base = 0.50
        scaled = LLMEnsemble._temperature_scale(raw, base, t=_TEMPERATURE_SCALE)
        assert 0.0 < scaled < raw + 0.05  # Should stay near but moderated

    def test_scaling_preserves_direction(self) -> None:
        """If raw > 0.5, scaled should also be > 0.5."""
        scaled = LLMEnsemble._temperature_scale(0.80, 0.50, t=_TEMPERATURE_SCALE)
        assert scaled > 0.5

    def test_scaling_identity_at_50_percent(self) -> None:
        """At p=0.5, logit is 0, so temperature scaling should keep it near 0.5."""
        scaled = LLMEnsemble._temperature_scale(0.5, 0.5, t=_TEMPERATURE_SCALE)
        assert scaled == pytest.approx(0.5, abs=0.01)

    def test_scaling_boundary_zero(self) -> None:
        assert LLMEnsemble._temperature_scale(0.0, 0.5) == 0.0

    def test_scaling_boundary_one(self) -> None:
        assert LLMEnsemble._temperature_scale(1.0, 0.5) == 1.0

    def test_higher_temperature_more_compression(self) -> None:
        """Higher T should compress probabilities more toward 0.5."""
        raw = 0.85
        low_t = LLMEnsemble._temperature_scale(raw, 0.5, t=1.0)
        high_t = LLMEnsemble._temperature_scale(raw, 0.5, t=2.0)
        assert abs(high_t - 0.5) < abs(low_t - 0.5)


# ===========================================================================
# Tests — Disagreement
# ===========================================================================


class TestDisagreement:
    def test_zero_disagreement_all_agree(self) -> None:
        probs = {"groq": 0.65, "ollama": 0.65, "cerebras": 0.65}
        assert LLMEnsemble._disagreement(probs) == pytest.approx(0.0)

    def test_high_disagreement(self) -> None:
        probs = {"groq": 0.10, "ollama": 0.90}
        d = LLMEnsemble._disagreement(probs)
        assert d > 0.3

    def test_single_provider_zero_disagreement(self) -> None:
        probs = {"groq": 0.55}
        assert LLMEnsemble._disagreement(probs) == 0.0


# ===========================================================================
# Tests — Weighted median
# ===========================================================================


class TestWeightedMedian:
    def test_basic_median(self) -> None:
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})
        probs = {"groq": 0.60, "ollama": 0.40, "cerebras": 0.50}
        wm = ens._weighted_median(probs)
        # Sorted by prob: ollama=0.40, cerebras=0.50, groq=0.60
        # Cumulative: 0.3, 0.5, 1.0; half = 0.5 → cerebras (0.50)
        assert wm == pytest.approx(0.50, abs=0.01)

    def test_single_provider(self) -> None:
        ens = _make_ensemble(weights={"groq": 1.0})
        probs = {"groq": 0.73}
        wm = ens._weighted_median(probs)
        assert wm == pytest.approx(0.73)

    def test_equal_weights(self) -> None:
        ens = _make_ensemble(weights={"a": 0.33, "b": 0.33, "c": 0.34})
        probs = {"a": 0.20, "b": 0.50, "c": 0.80}
        wm = ens._weighted_median(probs)
        # Cumulative: 0.33, 0.66 >= 0.5 → b (0.50)
        assert wm == pytest.approx(0.50, abs=0.01)


# ===========================================================================
# Tests — Provider fallback (Groq timeout → Ollama)
# ===========================================================================


class TestProviderFallback:
    """Mock the OpenAI client to simulate provider failures."""

    async def test_groq_fails_ollama_returns(self) -> None:
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        # Override providers with controlled mocks
        groq_mock = AsyncMock(side_effect=TimeoutError("Groq timeout"))
        ollama_mock = AsyncMock(return_value=0.65)
        cerebras_mock = AsyncMock(side_effect=ConnectionError("Cerebras down"))

        for p in ens._providers:
            if p.name == "groq":
                p.query = groq_mock
            elif p.name == "ollama":
                p.query = ollama_mock
            elif p.name == "cerebras":
                p.query = cerebras_mock

        result = await ens.get_probability("Will X happen?", "Context", 0.50)

        assert isinstance(result, EnsembleResult)
        assert "ollama" in result.probabilities
        assert "groq" not in result.probabilities
        assert result.confidence > 0

    async def test_all_providers_succeed(self) -> None:
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        for p in ens._providers:
            p.query = AsyncMock(return_value=0.60)

        result = await ens.get_probability("Test?", "Context", 0.50)

        assert len(result.probabilities) == 3
        assert result.confidence > 0
        # Low disagreement when all return same value
        assert result.disagreement < 0.05

    async def test_all_providers_fail_gracefully(self) -> None:
        ens = _make_ensemble()

        for p in ens._providers:
            p.query = AsyncMock(side_effect=Exception("Provider down"))

        result = await ens.get_probability("Test?", "No context", 0.50)

        assert isinstance(result, EnsembleResult)
        assert result.probabilities == {}
        assert result.weighted_median == 0.50  # Falls back to current_odds
        assert result.confidence == 0.0
        assert result.disagreement == 1.0

    async def test_partial_failure_still_returns_result(self) -> None:
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers_by_name = {p.name: p for p in ens._providers}
        providers_by_name["groq"].query = AsyncMock(return_value=0.70)
        providers_by_name["ollama"].query = AsyncMock(return_value=None)  # Returns None
        providers_by_name["cerebras"].query = AsyncMock(return_value=0.65)

        result = await ens.get_probability("Q?", "Context", 0.50)

        assert "groq" in result.probabilities
        assert "ollama" not in result.probabilities
        assert "cerebras" in result.probabilities
        assert len(result.probabilities) == 2


# ===========================================================================
# Tests — Confidence aggregation
# ===========================================================================


class TestConfidenceAggregation:
    async def test_high_agreement_high_confidence(self) -> None:
        ens = _make_ensemble()

        for p in ens._providers:
            p.query = AsyncMock(return_value=0.70)

        result = await ens.get_probability("Test?", "Context", 0.50)

        # All return very close values → low disagreement → high confidence
        assert result.confidence > 0.9

    async def test_high_disagreement_low_confidence(self) -> None:
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        values = {"groq": 0.10, "ollama": 0.90, "cerebras": 0.50}
        for p in ens._providers:
            p.query = AsyncMock(return_value=values.get(p.name, 0.50))

        result = await ens.get_probability("Test?", "Context", 0.50)

        # Wide spread → high disagreement → low confidence
        assert result.confidence < 0.8
        assert result.disagreement > 0.1


# ===========================================================================
# Tests — _LLMProvider.query
# ===========================================================================


class TestLLMProviderQuery:
    async def test_successful_query(self) -> None:
        """Mock the OpenAI client and verify the full query → parse path."""
        provider = _LLMProvider(
            name="test",
            base_url="http://localhost:11434/v1",
            model="test-model",
            api_key="test-key",
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="Analysis...\nPROBABILITY: 0.72"))
        ]

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client.return_value = instance

            result = await provider.query("Will X?", "Context", 0.50)

        assert result == pytest.approx(0.72)

    async def test_query_returns_none_on_exception(self) -> None:
        provider = _LLMProvider(
            name="failing",
            base_url="http://bad-url",
            model="bad-model",
        )

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(
                side_effect=ConnectionError("Unreachable")
            )
            mock_client.return_value = instance

            result = await provider.query("Q?", "Context", 0.50)

        assert result is None

    async def test_query_returns_none_on_unparseable_response(self) -> None:
        provider = _LLMProvider(
            name="gibberish",
            base_url="http://localhost:11434/v1",
            model="test",
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="I don't know the answer."))
        ]

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client.return_value = instance

            result = await provider.query("Q?", "Context", 0.50)

        assert result is None
