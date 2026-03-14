"""Unified LLM ensemble — queries multiple providers and aggregates probabilities."""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any

import structlog

from python.models import EnsembleResult

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Provider configs
# ---------------------------------------------------------------------------

_PROVIDER_CONFIGS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "mistral",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "model": "llama3.1-8b",
    },
}

_WEIGHTS: dict[str, float] = {
    "groq": 0.50,
    "ollama": 0.30,
    "finbert": 0.20,
}

_TEMPERATURE_SCALE = 1.15

# Chain-of-thought prompt template
_COT_PROMPT = """\
You are a superforecaster. Think step-by-step.

Question: {question}

Relevant context / recent news:
{context}

The current market-implied probability is {current_odds:.1%}.

Instructions:
1. List the 3-5 most important factors.
2. For each factor, estimate its directional impact on the probability.
3. Combine into a final calibrated probability (0.00 – 1.00).
4. Report ONLY the final probability on the last line in the format: PROBABILITY: 0.XX
"""


# ---------------------------------------------------------------------------
# Provider base
# ---------------------------------------------------------------------------


class _LLMProvider:
    """Wraps an OpenAI-compatible chat endpoint."""

    def __init__(self, name: str, base_url: str, model: str, api_key: str = "not-needed") -> None:
        self.name = name
        self.base_url = base_url
        self.model = model
        self.api_key = api_key

    async def query(self, question: str, context: str, current_odds: float) -> float | None:
        """Send the chain-of-thought prompt and parse probability from the response."""
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)
            prompt = _COT_PROMPT.format(
                question=question,
                context=context,
                current_odds=current_odds,
            )
            response = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=_TEMPERATURE_SCALE,
                max_tokens=1024,
            )
            text = response.choices[0].message.content or ""
            return self._parse_probability(text)
        except Exception:
            logger.exception("llm_provider.error", provider=self.name)
            return None

    @staticmethod
    def _parse_probability(text: str) -> float | None:
        """Extract the PROBABILITY: 0.XX line."""
        match = re.search(r"PROBABILITY:\s*(0\.\d+)", text, re.IGNORECASE)
        if match:
            val = float(match.group(1))
            return max(0.0, min(1.0, val))
        # Fallback: grab the last float between 0 and 1 on any line
        floats = re.findall(r"\b(0\.\d+)\b", text)
        if floats:
            val = float(floats[-1])
            if 0.0 <= val <= 1.0:
                return val
        return None


class _FinBERTProvider:
    """Runs FinBERT sentiment analysis locally and maps sentiment to a probability."""

    name = "finbert"

    def __init__(self) -> None:
        self._pipeline: Any | None = None

    def _load(self) -> Any:
        if self._pipeline is None:
            from transformers import pipeline  # type: ignore[import-untyped]

            self._pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
            )
        return self._pipeline

    async def query(self, question: str, context: str, current_odds: float) -> float | None:
        try:
            pipe = self._load()
            text = f"{question} {context}"[:512]
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, pipe, text)
            if not result:
                return None

            label = result[0]["label"].lower()
            score = result[0]["score"]

            if label == "positive":
                return min(1.0, current_odds + score * 0.2)
            elif label == "negative":
                return max(0.0, current_odds - score * 0.2)
            return current_odds  # neutral
        except Exception:
            logger.exception("finbert.error")
            return None


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


class LLMEnsemble:
    """Unified interface that queries Groq, Ollama, Cerebras, and FinBERT
    then aggregates their probability estimates.
    """

    def __init__(
        self,
        groq_api_key: str = "",
        cerebras_api_key: str = "",
        enable_finbert: bool = True,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.weights = weights or dict(_WEIGHTS)
        self._providers: list[Any] = []

        for name, cfg in _PROVIDER_CONFIGS.items():
            api_key = "not-needed"
            if name == "groq":
                api_key = groq_api_key or "not-needed"
            elif name == "cerebras":
                api_key = cerebras_api_key or "not-needed"
            self._providers.append(
                _LLMProvider(
                    name=name, base_url=cfg["base_url"], model=cfg["model"], api_key=api_key
                )
            )

        if enable_finbert:
            self._providers.append(_FinBERTProvider())

    async def get_probability(
        self,
        question: str,
        context: str,
        current_odds: float,
    ) -> EnsembleResult:
        """Query all providers concurrently and return an aggregated result."""
        tasks = [p.query(question, context, current_odds) for p in self._providers]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        probabilities: dict[str, float] = {}
        for provider, result in zip(self._providers, raw_results, strict=False):
            name = provider.name
            if isinstance(result, BaseException) or result is None:
                logger.warning("ensemble.provider_failed", provider=name)
                continue
            # Temperature-scale the raw probability
            scaled = self._temperature_scale(result, current_odds)
            probabilities[name] = scaled

        if not probabilities:
            logger.error("ensemble.all_failed")
            return EnsembleResult(
                probabilities={},
                weighted_median=current_odds,
                confidence=0.0,
                disagreement=1.0,
            )

        wm = self._weighted_median(probabilities)
        disagreement = self._disagreement(probabilities)
        confidence = max(0.0, 1.0 - disagreement)

        logger.info(
            "ensemble.result",
            probabilities=probabilities,
            weighted_median=round(wm, 4),
            confidence=round(confidence, 4),
            disagreement=round(disagreement, 4),
        )
        return EnsembleResult(
            probabilities=probabilities,
            weighted_median=wm,
            confidence=confidence,
            disagreement=disagreement,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _temperature_scale(prob: float, base: float, t: float = _TEMPERATURE_SCALE) -> float:
        """Apply temperature scaling: softmax-like adjustment toward the base."""
        if prob <= 0 or prob >= 1:
            return prob
        logit = math.log(prob / (1 - prob))
        scaled_logit = logit / t
        scaled = 1.0 / (1.0 + math.exp(-scaled_logit))
        return max(0.0, min(1.0, scaled))

    def _weighted_median(self, probs: dict[str, float]) -> float:
        """Compute a weighted median of the provider probabilities."""
        items = sorted(probs.items(), key=lambda kv: kv[1])
        total_weight = sum(self.weights.get(name, 0.1) for name, _ in items)
        cumulative = 0.0
        for name, prob in items:
            w = self.weights.get(name, 0.1)
            cumulative += w
            if cumulative >= total_weight / 2:
                return prob
        return items[-1][1] if items else 0.5

    @staticmethod
    def _disagreement(probs: dict[str, float]) -> float:
        """Standard deviation of probabilities as a measure of disagreement."""
        if len(probs) < 2:
            return 0.0
        vals = list(probs.values())
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        return math.sqrt(variance)
