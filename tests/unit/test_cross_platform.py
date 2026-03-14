"""Tests for cross-platform arbitrage strategy — matching, arb detection, signals, Kalshi client."""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from python.models import (
    ArbOpportunity,
    Market,
    MatchedMarket,
    SignalDirection,
)
from python.strategy.cross_platform import (
    CrossPlatformStrategy,
    KalshiClient,
    _text_similarity,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _poly_market(
    market_id: str = "pm-election",
    question: str = "Will candidate X win the 2024 election?",
    yes_price: float = 0.55,
    no_price: float = 0.45,
) -> Market:
    return Market(
        market_id=market_id,
        question=question,
        yes_price=yes_price,
        no_price=no_price,
        platform="polymarket",
    )


def _kalshi_market(
    market_id: str = "k-election",
    question: str = "Will candidate X win the 2024 election?",
    yes_price: float = 0.60,
    no_price: float = 0.40,
) -> Market:
    return Market(
        market_id=market_id,
        question=question,
        yes_price=yes_price,
        no_price=no_price,
        platform="kalshi",
    )


def _matched(
    poly_yes: float = 0.55,
    kalshi_yes: float = 0.70,
    similarity: float = 0.90,
) -> MatchedMarket:
    return MatchedMarket(
        polymarket=_poly_market(yes_price=poly_yes),
        kalshi=_kalshi_market(yes_price=kalshi_yes),
        similarity=similarity,
    )


# ===========================================================================
# Tests — text similarity
# ===========================================================================


class TestTextSimilarity:
    def test_identical_strings(self) -> None:
        assert _text_similarity("hello world", "hello world") == 1.0

    def test_no_overlap(self) -> None:
        assert _text_similarity("cat dog", "fish bird") == 0.0

    def test_partial_overlap(self) -> None:
        sim = _text_similarity(
            "Will candidate X win the election?",
            "Will candidate X win the presidential election?",
        )
        assert 0.5 < sim < 1.0

    def test_empty_string(self) -> None:
        assert _text_similarity("", "hello") == 0.0
        assert _text_similarity("hello", "") == 0.0

    def test_case_insensitive(self) -> None:
        assert _text_similarity("Hello World", "hello world") == 1.0


# ===========================================================================
# Tests — Market matching
# ===========================================================================


class TestMatchMarkets:
    async def test_matches_identical_questions(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.5)
        strategy.load_markets(
            polymarket=[_poly_market()],
            kalshi=[_kalshi_market()],
        )
        matched = await strategy.match_markets()
        assert len(matched) == 1
        assert matched[0].similarity == 1.0

    async def test_no_match_below_threshold(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.9)
        strategy.load_markets(
            polymarket=[_poly_market(question="Will it rain tomorrow?")],
            kalshi=[_kalshi_market(question="GDP growth above 3%?")],
        )
        matched = await strategy.match_markets()
        assert len(matched) == 0

    async def test_partial_match(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.4)
        strategy.load_markets(
            polymarket=[_poly_market(question="Will the Fed raise rates in June?")],
            kalshi=[_kalshi_market(question="Will the Fed raise interest rates in June 2025?")],
        )
        matched = await strategy.match_markets()
        assert len(matched) == 1
        assert matched[0].similarity >= 0.4

    async def test_empty_markets(self) -> None:
        strategy = CrossPlatformStrategy()
        strategy.load_markets(polymarket=[], kalshi=[])
        matched = await strategy.match_markets()
        assert matched == []

    async def test_multiple_matches(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.5)
        strategy.load_markets(
            polymarket=[
                _poly_market(market_id="pm-1", question="Will X happen?"),
                _poly_market(market_id="pm-2", question="Will Y happen?"),
            ],
            kalshi=[
                _kalshi_market(market_id="k-1", question="Will X happen?"),
                _kalshi_market(market_id="k-2", question="Will Y happen?"),
            ],
        )
        matched = await strategy.match_markets()
        assert len(matched) == 2


# ===========================================================================
# Tests — Arbitrage detection
# ===========================================================================


class TestFindArb:
    def test_arb_exists_when_cost_under_one(self) -> None:
        strategy = CrossPlatformStrategy(min_profit=Decimal("0.01"))
        # cost_1 = 0.40 + (1 - 0.70) = 0.70
        # cost_2 = (1 - 0.40) + 0.70 = 1.30
        # best_cost = 0.70, profit = 0.30
        m = _matched(poly_yes=0.40, kalshi_yes=0.70)
        arb = strategy.find_arb(m)
        assert arb is not None
        assert isinstance(arb, ArbOpportunity)
        assert arb.expected_profit > Decimal("0")
        assert len(arb.legs) == 2

    def test_no_arb_when_cost_over_one(self) -> None:
        strategy = CrossPlatformStrategy(min_profit=Decimal("0.01"))
        # cost_1 = 0.50 + (1 - 0.50) = 1.00
        m = _matched(poly_yes=0.50, kalshi_yes=0.50)
        arb = strategy.find_arb(m)
        assert arb is None

    def test_no_arb_marginal(self) -> None:
        strategy = CrossPlatformStrategy(min_profit=Decimal("0.05"))
        # cost_1 = 0.45 + (1 - 0.60) = 0.85 → profit 0.15
        # but with min_profit = 0.05, should still find it
        m = _matched(poly_yes=0.45, kalshi_yes=0.60)
        arb = strategy.find_arb(m)
        # profit = 0.15 >= 0.05 → arb found
        assert arb is not None

    def test_arb_legs_correct_side(self) -> None:
        strategy = CrossPlatformStrategy()
        m = _matched(poly_yes=0.30, kalshi_yes=0.80)
        arb = strategy.find_arb(m)
        assert arb is not None
        platforms = {leg.metadata["platform"] for leg in arb.legs}
        assert "polymarket" in platforms
        assert "kalshi" in platforms


# ===========================================================================
# Tests — Signal generation
# ===========================================================================


class TestGenerateSignal:
    def test_signal_on_large_divergence(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.05)
        m = _matched(poly_yes=0.60, kalshi_yes=0.45)
        signal = strategy.generate_signal(m)
        assert signal is not None
        assert signal.strategy == "cross_platform"
        assert signal.metadata["divergence"] == pytest.approx(0.15, abs=0.01)

    def test_no_signal_on_small_divergence(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.10)
        m = _matched(poly_yes=0.50, kalshi_yes=0.48)
        signal = strategy.generate_signal(m)
        assert signal is None

    def test_signal_direction_when_poly_higher(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.05)
        m = _matched(poly_yes=0.70, kalshi_yes=0.55)
        signal = strategy.generate_signal(m)
        assert signal is not None
        # Poly is expensive → short the poly side
        assert signal.direction == SignalDirection.SHORT

    def test_signal_direction_when_kalshi_higher(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.05)
        m = _matched(poly_yes=0.40, kalshi_yes=0.55)
        signal = strategy.generate_signal(m)
        assert signal is not None
        assert signal.direction == SignalDirection.LONG

    def test_signal_strength_scales_with_divergence(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.05)
        small = _matched(poly_yes=0.50, kalshi_yes=0.44)
        large = _matched(poly_yes=0.50, kalshi_yes=0.30)
        sig_small = strategy.generate_signal(small)
        sig_large = strategy.generate_signal(large)
        assert sig_small is not None
        assert sig_large is not None
        assert sig_large.strength > sig_small.strength

    def test_signal_metadata_has_prices(self) -> None:
        strategy = CrossPlatformStrategy(min_divergence=0.05)
        m = _matched(poly_yes=0.55, kalshi_yes=0.45)
        signal = strategy.generate_signal(m)
        assert signal is not None
        assert "poly_yes" in signal.metadata
        assert "kalshi_yes" in signal.metadata
        assert "divergence" in signal.metadata
        assert "similarity" in signal.metadata


# ===========================================================================
# Tests — scan_all
# ===========================================================================


class TestScanAll:
    async def test_scan_all_returns_signals(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.5, min_divergence=0.05)
        strategy.load_markets(
            polymarket=[_poly_market(yes_price=0.60)],
            kalshi=[_kalshi_market(yes_price=0.40)],
        )
        signals = await strategy.scan_all()
        assert len(signals) >= 1

    async def test_scan_all_no_signals_when_prices_aligned(self) -> None:
        strategy = CrossPlatformStrategy(match_threshold=0.5, min_divergence=0.10)
        strategy.load_markets(
            polymarket=[_poly_market(yes_price=0.50)],
            kalshi=[_kalshi_market(yes_price=0.50)],
        )
        signals = await strategy.scan_all()
        assert signals == []


# ===========================================================================
# Tests — KalshiClient
# ===========================================================================


class TestKalshiClient:
    def test_list_markets_parses_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "markets": [
                {
                    "ticker": "k-btc-100k",
                    "title": "Will BTC hit 100k?",
                    "yes_ask": 55,
                    "no_ask": 48,
                    "volume": 10000,
                    "category": "crypto",
                },
                {
                    "ticker": "k-rain",
                    "title": "Will it rain?",
                    "yes_ask": 30,
                    "no_ask": 72,
                    "volume": 5000,
                    "category": "weather",
                },
            ]
        }
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        kalshi = KalshiClient(http_client=mock_client)
        markets = kalshi.list_markets(limit=10)

        assert len(markets) == 2
        assert markets[0].market_id == "k-btc-100k"
        assert markets[0].yes_price == pytest.approx(0.55)
        assert markets[0].platform == "kalshi"
        assert markets[1].category == "weather"

    def test_list_markets_empty_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"markets": []}
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        kalshi = KalshiClient(http_client=mock_client)
        markets = kalshi.list_markets()
        assert markets == []

    def test_get_market_single(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "market": {
                "ticker": "k-test",
                "title": "Test market",
                "yes_ask": 65,
                "no_ask": 38,
                "volume": 2000,
                "category": "test",
            }
        }
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        kalshi = KalshiClient(http_client=mock_client)
        market = kalshi.get_market("k-test")

        assert market is not None
        assert market.market_id == "k-test"
        assert market.yes_price == pytest.approx(0.65)
        assert market.platform == "kalshi"

    def test_get_market_error_returns_none(self) -> None:
        mock_client = MagicMock()
        mock_client.get.side_effect = Exception("Connection error")

        kalshi = KalshiClient(http_client=mock_client)
        result = kalshi.get_market("bad-ticker")
        assert result is None

    def test_list_markets_handles_null_prices(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "markets": [
                {
                    "ticker": "k-null",
                    "title": "No price",
                    "yes_ask": None,
                    "no_ask": None,
                    "volume": 0,
                    "category": "",
                },
            ]
        }
        mock_resp.raise_for_status = MagicMock()

        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        kalshi = KalshiClient(http_client=mock_client)
        markets = kalshi.list_markets()
        assert len(markets) == 1
        assert markets[0].yes_price == 0.0
        assert markets[0].no_price == 0.0


# ===========================================================================
# Tests — fetch_kalshi_markets
# ===========================================================================


class TestFetchKalshiMarkets:
    async def test_fetch_populates_kalshi_markets(self) -> None:
        mock_kalshi = MagicMock()
        mock_kalshi.list_markets.return_value = [
            _kalshi_market(market_id="k1"),
            _kalshi_market(market_id="k2"),
        ]

        strategy = CrossPlatformStrategy(kalshi_client=mock_kalshi)
        markets = await strategy.fetch_kalshi_markets(limit=50)

        assert len(markets) == 2
        assert strategy._kalshi_markets == markets

    async def test_fetch_without_client_returns_empty(self) -> None:
        strategy = CrossPlatformStrategy(kalshi_client=None)
        markets = await strategy.fetch_kalshi_markets()
        assert markets == []

    async def test_fetch_handles_error(self) -> None:
        mock_kalshi = MagicMock()
        mock_kalshi.list_markets.side_effect = Exception("API error")

        strategy = CrossPlatformStrategy(kalshi_client=mock_kalshi)
        markets = await strategy.fetch_kalshi_markets()
        assert markets == []
