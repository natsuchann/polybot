"""Tests for LLM ensemble provider fallback, ordering, and timeout handling.

Covers scenarios not in test_llm_ensemble.py:
- Groq unreachable (timeout/connection error) → Ollama fallback activates
- Cerebras connectivity check
- All providers fail → ensemble returns None gracefully
- Provider ordering is respected (Groq first, then Ollama, then Cerebras)
- Timeout handling — slow provider skipped, fast fallback used
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from python.models import EnsembleResult
from python.strategy.llm_ensemble import (
    _PROVIDER_CONFIGS,
    LLMEnsemble,
    _LLMProvider,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ensemble(weights: dict[str, float] | None = None) -> LLMEnsemble:
    """Build an ensemble with FinBERT disabled (avoids heavy model load)."""
    return LLMEnsemble(
        groq_api_key="test-groq-key",
        cerebras_api_key="test-cerebras-key",
        enable_finbert=False,
        weights=weights,
    )


# ===========================================================================
# Tests — Groq unreachable → Ollama fallback
# ===========================================================================


class TestGroqUnreachableFallback:
    """When Groq is unreachable, Ollama should provide the result."""

    async def test_groq_timeout_ollama_returns_probability(self) -> None:
        """Simulated Groq timeout → Ollama fallback activates and returns a result."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(side_effect=TimeoutError("Groq timeout"))
        providers["ollama"].query = AsyncMock(return_value=0.58)
        providers["cerebras"].query = AsyncMock(side_effect=ConnectionError("Cerebras down"))

        result = await ens.get_probability(
            "Will BTC exceed $100k by December?",
            "Recent bullish momentum in crypto markets",
            0.45,
        )

        assert isinstance(result, EnsembleResult)
        assert "ollama" in result.probabilities
        assert "groq" not in result.probabilities
        assert "cerebras" not in result.probabilities
        assert result.weighted_median > 0.0
        assert result.confidence > 0.0

    async def test_groq_connection_refused_ollama_returns(self) -> None:
        """Groq ConnectionError → Ollama fallback."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(
            side_effect=ConnectionRefusedError("Connection refused by Groq")
        )
        providers["ollama"].query = AsyncMock(return_value=0.72)
        providers["cerebras"].query = AsyncMock(return_value=0.68)

        result = await ens.get_probability("Test question?", "Context", 0.50)

        assert "groq" not in result.probabilities
        assert "ollama" in result.probabilities
        assert "cerebras" in result.probabilities
        assert len(result.probabilities) == 2

    async def test_groq_returns_none_ollama_used(self) -> None:
        """Groq returns None (unparseable response) → excluded from result."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(return_value=None)
        providers["ollama"].query = AsyncMock(return_value=0.55)
        providers["cerebras"].query = AsyncMock(return_value=0.60)

        result = await ens.get_probability("Test?", "Context", 0.50)

        assert "groq" not in result.probabilities
        assert "ollama" in result.probabilities
        assert "cerebras" in result.probabilities


# ===========================================================================
# Tests — Cerebras connectivity check
# ===========================================================================


class TestCerebrasConnectivity:
    """Verify Cerebras provider is correctly configured and handles errors."""

    def test_cerebras_provider_in_ensemble(self) -> None:
        """Cerebras should be present in the provider list with correct config."""
        ens = _make_ensemble()
        provider_names = [p.name for p in ens._providers]
        assert "cerebras" in provider_names

    def test_cerebras_config_correct(self) -> None:
        """Cerebras provider should use the correct base_url and model."""
        assert "cerebras" in _PROVIDER_CONFIGS
        cfg = _PROVIDER_CONFIGS["cerebras"]
        assert "cerebras" in cfg["base_url"]
        assert cfg["model"] == "llama3.1-8b"

    def test_cerebras_api_key_passed(self) -> None:
        """Cerebras should receive the API key from the ensemble constructor."""
        ens = LLMEnsemble(
            cerebras_api_key="my-cerebras-key",
            enable_finbert=False,
        )
        cerebras = [p for p in ens._providers if p.name == "cerebras"]
        assert len(cerebras) == 1
        assert cerebras[0].api_key == "my-cerebras-key"

    async def test_cerebras_unreachable_returns_none(self) -> None:
        """When Cerebras is unreachable, its query should return None."""
        provider = _LLMProvider(
            name="cerebras",
            base_url="https://api.cerebras.ai/v1",
            model="llama3.1-8b",
            api_key="test-key",
        )

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(
                side_effect=ConnectionError("Cerebras unreachable")
            )
            mock_client.return_value = instance

            result = await provider.query("Test?", "Context", 0.50)

        assert result is None

    async def test_cerebras_succeeds_with_valid_response(self) -> None:
        """Cerebras returns a valid probability from a well-formed response."""
        provider = _LLMProvider(
            name="cerebras",
            base_url="https://api.cerebras.ai/v1",
            model="llama3.1-8b",
            api_key="test-key",
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content="Factors: strong polling.\nPROBABILITY: 0.68"
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client.return_value = instance

            result = await provider.query(
                "Will candidate X win?", "Strong polling data", 0.50
            )

        assert result == pytest.approx(0.68)


# ===========================================================================
# Tests — All providers fail → graceful degradation
# ===========================================================================


class TestAllProvidersFail:
    """When every provider fails, the ensemble should return a safe default."""

    async def test_all_timeout(self) -> None:
        """All providers time out → result uses current_odds as fallback."""
        ens = _make_ensemble()
        for p in ens._providers:
            p.query = AsyncMock(side_effect=TimeoutError("Timeout"))

        result = await ens.get_probability("Test?", "No context", 0.42)

        assert result.probabilities == {}
        assert result.weighted_median == pytest.approx(0.42)
        assert result.confidence == 0.0
        assert result.disagreement == 1.0

    async def test_all_connection_error(self) -> None:
        """All providers return ConnectionError → graceful None."""
        ens = _make_ensemble()
        for p in ens._providers:
            p.query = AsyncMock(side_effect=ConnectionError("Unreachable"))

        result = await ens.get_probability("Q?", "Context", 0.55)

        assert result.probabilities == {}
        assert result.weighted_median == pytest.approx(0.55)
        assert result.confidence == 0.0

    async def test_all_return_none(self) -> None:
        """All providers return None (unparseable) → graceful degradation."""
        ens = _make_ensemble()
        for p in ens._providers:
            p.query = AsyncMock(return_value=None)

        result = await ens.get_probability("Q?", "Context", 0.60)

        assert result.probabilities == {}
        assert result.weighted_median == pytest.approx(0.60)
        assert result.confidence == 0.0

    async def test_mixed_failure_modes(self) -> None:
        """One timeout, one ConnectionError, one returns None → all fail."""
        ens = _make_ensemble()
        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(side_effect=TimeoutError())
        providers["ollama"].query = AsyncMock(side_effect=ConnectionError())
        providers["cerebras"].query = AsyncMock(return_value=None)

        result = await ens.get_probability("Q?", "Context", 0.33)

        assert result.probabilities == {}
        assert result.weighted_median == pytest.approx(0.33)


# ===========================================================================
# Tests — Provider ordering is respected
# ===========================================================================


class TestProviderOrdering:
    """Verify providers are queried in the correct order: Groq, Ollama, Cerebras."""

    def test_provider_order_in_configs(self) -> None:
        """_PROVIDER_CONFIGS should list groq, ollama, cerebras in that order."""
        names = list(_PROVIDER_CONFIGS.keys())
        assert names == ["groq", "ollama", "cerebras"]

    def test_ensemble_provider_order(self) -> None:
        """LLMEnsemble (without FinBERT) should have providers in config order."""
        ens = _make_ensemble()
        provider_names = [p.name for p in ens._providers]
        assert provider_names == ["groq", "ollama", "cerebras"]

    def test_ensemble_with_finbert_appends_last(self) -> None:
        """FinBERT should be appended after the LLM providers."""
        ens = LLMEnsemble(
            groq_api_key="key",
            cerebras_api_key="key",
            enable_finbert=True,
        )
        provider_names = [p.name for p in ens._providers]
        assert provider_names[:3] == ["groq", "ollama", "cerebras"]
        assert provider_names[3] == "finbert"

    async def test_all_queried_concurrently(self) -> None:
        """All providers should be queried via asyncio.gather (concurrent)."""
        ens = _make_ensemble()
        call_order: list[str] = []

        async def _track_call(name: str, _q: str, _c: str, _o: float) -> float:
            call_order.append(name)
            return 0.60

        for p in ens._providers:
            name = p.name

            async def _make_tracker(_q: str, _c: str, _o: float, n: str = name) -> float:
                call_order.append(n)
                return 0.60

            p.query = _make_tracker

        await ens.get_probability("Test?", "Context", 0.50)

        # All three should have been called
        assert "groq" in call_order
        assert "ollama" in call_order
        assert "cerebras" in call_order
        assert len(call_order) == 3

    async def test_first_available_provider_result_used(self) -> None:
        """When only Groq succeeds, its result should be in the output."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(return_value=0.75)
        providers["ollama"].query = AsyncMock(return_value=None)
        providers["cerebras"].query = AsyncMock(return_value=None)

        result = await ens.get_probability("Q?", "Context", 0.50)

        assert "groq" in result.probabilities
        assert len(result.probabilities) == 1


# ===========================================================================
# Tests — Timeout handling: slow provider skipped, fast fallback used
# ===========================================================================


class TestTimeoutHandling:
    """Verify that slow providers don't block the ensemble result."""

    async def test_slow_provider_exception_handled(self) -> None:
        """A provider that raises TimeoutError is excluded from results."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        providers = {p.name: p for p in ens._providers}

        # Groq raises timeout
        providers["groq"].query = AsyncMock(side_effect=TimeoutError("Slow"))
        # Ollama returns quickly
        providers["ollama"].query = AsyncMock(return_value=0.62)
        # Cerebras returns quickly
        providers["cerebras"].query = AsyncMock(return_value=0.58)

        result = await ens.get_probability(
            "Will the Fed cut rates?",
            "Recent CPI data suggests cooling inflation",
            0.30,
        )

        assert "groq" not in result.probabilities
        assert "ollama" in result.probabilities
        assert "cerebras" in result.probabilities
        assert result.confidence > 0.0

    async def test_exception_from_gather_handled(self) -> None:
        """asyncio.gather with return_exceptions captures exceptions without crashing."""
        ens = _make_ensemble()

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(side_effect=RuntimeError("Unexpected error"))
        providers["ollama"].query = AsyncMock(return_value=0.50)
        providers["cerebras"].query = AsyncMock(
            side_effect=OSError("Network unreachable")
        )

        result = await ens.get_probability("Q?", "Context", 0.50)

        # Only Ollama should contribute
        assert "ollama" in result.probabilities
        assert len(result.probabilities) == 1

    async def test_slow_provider_does_not_affect_fast_results(self) -> None:
        """Even if one provider is slow (but eventually succeeds via gather),
        the result still includes it since gather waits for all."""
        ens = _make_ensemble(weights={"groq": 0.5, "ollama": 0.3, "cerebras": 0.2})

        async def _slow_groq(_q: str, _c: str, _o: float) -> float:
            await asyncio.sleep(0.05)  # 50ms delay (simulated slow)
            return 0.70

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = _slow_groq
        providers["ollama"].query = AsyncMock(return_value=0.65)
        providers["cerebras"].query = AsyncMock(return_value=0.68)

        result = await ens.get_probability("Q?", "Context", 0.50)

        # All three should be present since gather waits for all
        assert len(result.probabilities) == 3
        assert "groq" in result.probabilities

    async def test_provider_query_returns_none_on_api_error(self) -> None:
        """_LLMProvider.query catches exceptions and returns None."""
        provider = _LLMProvider(
            name="test",
            base_url="http://localhost:11434/v1",
            model="test-model",
        )

        with patch("openai.AsyncOpenAI") as mock_client:
            instance = AsyncMock()
            instance.chat.completions.create = AsyncMock(
                side_effect=TimeoutError("API timeout")
            )
            mock_client.return_value = instance

            result = await provider.query("Q?", "Context", 0.50)

        assert result is None


# ===========================================================================
# Tests — Weight configuration
# ===========================================================================


class TestWeightConfiguration:
    """Verify that custom weights propagate correctly."""

    def test_default_weights(self) -> None:
        ens = _make_ensemble()
        assert "groq" in ens.weights
        assert "ollama" in ens.weights

    def test_custom_weights_override(self) -> None:
        custom = {"groq": 0.7, "ollama": 0.2, "cerebras": 0.1}
        ens = _make_ensemble(weights=custom)
        assert ens.weights["groq"] == 0.7
        assert ens.weights["ollama"] == 0.2
        assert ens.weights["cerebras"] == 0.1

    async def test_single_provider_with_full_weight(self) -> None:
        """When only one provider succeeds, weighted_median equals its value."""
        ens = _make_ensemble(weights={"groq": 1.0, "ollama": 0.0, "cerebras": 0.0})

        providers = {p.name: p for p in ens._providers}
        providers["groq"].query = AsyncMock(return_value=0.82)
        providers["ollama"].query = AsyncMock(return_value=None)
        providers["cerebras"].query = AsyncMock(return_value=None)

        result = await ens.get_probability("Q?", "Context", 0.50)

        # Only Groq contributes — temperature-scaled result
        assert len(result.probabilities) == 1
        assert result.weighted_median > 0.0
