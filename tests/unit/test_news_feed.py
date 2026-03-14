"""Tests for the RSS news feed aggregator — caching, rate limiting, scoring."""

from __future__ import annotations

import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from python.models import Market, NewsItem
from python.data.news_feed import (
    NewsFeedAggregator,
    _extract_keywords,
    _parse_feed,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _news_item(
    title: str = "Breaking News",
    summary: str = "Something happened",
    source: str = "Reuters Top News",
    relevance_score: float = 0.0,
) -> NewsItem:
    return NewsItem(
        title=title,
        summary=summary,
        source=source,
        published=datetime.utcnow(),
        relevance_score=relevance_score,
    )


def _market(
    question: str = "Will the Fed raise interest rates?",
) -> Market:
    return Market(
        market_id="fed-rates",
        question=question,
        yes_price=0.60,
        no_price=0.40,
    )


# ===========================================================================
# Tests — keyword extraction
# ===========================================================================


class TestExtractKeywords:
    def test_removes_stop_words(self) -> None:
        kw = _extract_keywords("the cat is on the mat")
        assert "the" not in kw
        assert "is" not in kw
        assert "cat" in kw
        assert "mat" in kw

    def test_removes_short_words(self) -> None:
        kw = _extract_keywords("a b cd efg")
        assert "a" not in kw
        assert "b" not in kw
        assert "cd" not in kw
        assert "efg" in kw

    def test_lowercases(self) -> None:
        kw = _extract_keywords("Bitcoin Ethereum")
        assert "bitcoin" in kw
        assert "ethereum" in kw

    def test_empty_string(self) -> None:
        assert _extract_keywords("") == set()

    def test_all_stop_words(self) -> None:
        kw = _extract_keywords("the is a an")
        assert kw == set()


# ===========================================================================
# Tests — _parse_feed
# ===========================================================================


class TestParseFeed:
    def test_parse_with_mock_feedparser(self) -> None:
        mock_entry = MagicMock()
        mock_entry.get.side_effect = lambda key, default="": {
            "title": "Test Title",
            "summary": "Test Summary",
            "link": "https://example.com",
        }.get(key, default)
        mock_entry.published_parsed = None

        mock_feed = MagicMock()
        mock_feed.entries = [mock_entry]

        with patch("feedparser.parse", return_value=mock_feed):
            items = _parse_feed("https://example.com/rss", "TestSource")

        assert len(items) == 1
        assert items[0].title == "Test Title"
        assert items[0].source == "TestSource"

    def test_parse_empty_feed(self) -> None:
        mock_feed = MagicMock()
        mock_feed.entries = []

        with patch("feedparser.parse", return_value=mock_feed):
            items = _parse_feed("https://example.com/rss", "TestSource")

        assert items == []

    def test_parse_handles_exception(self) -> None:
        with patch("feedparser.parse", side_effect=Exception("Parse error")):
            items = _parse_feed("https://bad-url.com", "BadSource")
        assert items == []


# ===========================================================================
# Tests — Aggregator caching
# ===========================================================================


class TestCaching:
    def test_cache_valid_returns_true_when_fresh(self) -> None:
        agg = NewsFeedAggregator(cache_ttl=60.0)
        agg._cache = [_news_item()]
        agg._cache_time = time.monotonic()
        assert agg._is_cache_valid() is True

    def test_cache_valid_returns_false_when_stale(self) -> None:
        agg = NewsFeedAggregator(cache_ttl=1.0)
        agg._cache = [_news_item()]
        agg._cache_time = time.monotonic() - 10.0
        assert agg._is_cache_valid() is False

    def test_cache_valid_returns_false_when_empty(self) -> None:
        agg = NewsFeedAggregator()
        assert agg._is_cache_valid() is False

    async def test_fetch_latest_uses_cache(self) -> None:
        agg = NewsFeedAggregator(cache_ttl=300.0)
        cached_items = [_news_item(title="Cached")]
        agg._cache = cached_items
        agg._cache_time = time.monotonic()

        result = await agg.fetch_latest()
        assert result == cached_items

    async def test_fetch_latest_refreshes_stale_cache(self) -> None:
        feeds = [{"name": "Test", "url": "https://test.com/rss", "category": "test"}]
        agg = NewsFeedAggregator(feeds=feeds, cache_ttl=0.0, min_fetch_interval=0.0)

        mock_feed = MagicMock()
        mock_feed.entries = []

        with patch("feedparser.parse", return_value=mock_feed):
            result = await agg.fetch_latest()
        assert result == []


# ===========================================================================
# Tests — Rate limiting
# ===========================================================================


class TestRateLimiting:
    def test_should_fetch_when_never_fetched(self) -> None:
        agg = NewsFeedAggregator(min_fetch_interval=60.0)
        assert agg._should_fetch_feed("https://test.com") is True

    def test_should_not_fetch_when_recent(self) -> None:
        agg = NewsFeedAggregator(min_fetch_interval=60.0)
        agg._last_fetch["https://test.com"] = time.monotonic()
        assert agg._should_fetch_feed("https://test.com") is False

    def test_should_fetch_after_interval(self) -> None:
        agg = NewsFeedAggregator(min_fetch_interval=1.0)
        agg._last_fetch["https://test.com"] = time.monotonic() - 5.0
        assert agg._should_fetch_feed("https://test.com") is True


# ===========================================================================
# Tests — Category filtering
# ===========================================================================


class TestCategoryFiltering:
    async def test_fetch_latest_with_category_filter(self) -> None:
        feeds = [
            {"name": "Politics Feed", "url": "https://test.com/politics", "category": "politics"},
            {"name": "Business Feed", "url": "https://test.com/business", "category": "business"},
        ]
        agg = NewsFeedAggregator(feeds=feeds, cache_ttl=0.0, min_fetch_interval=0.0)

        call_urls: list[str] = []

        def mock_parse(url: str, source: str) -> list[NewsItem]:
            call_urls.append(url)
            return [_news_item(title=f"From {source}", source=source)]

        with patch("python.data.news_feed._parse_feed", side_effect=mock_parse):
            result = await agg.fetch_latest(categories=["politics"])

        # Only the politics feed should have been fetched
        assert len(call_urls) == 1
        assert "politics" in call_urls[0]


# ===========================================================================
# Tests — Relevance scoring
# ===========================================================================


class TestRelevanceScoring:
    def test_score_returns_relevant_items(self) -> None:
        items = [
            _news_item(title="Fed raises interest rates", summary="The Federal Reserve..."),
            _news_item(title="Sports update", summary="Football scores"),
        ]
        market = _market(question="Will the Fed raise interest rates?")

        scored = NewsFeedAggregator._score(items, market)
        assert len(scored) >= 1
        assert scored[0].title == "Fed raises interest rates"
        assert scored[0].relevance_score > 0

    def test_score_empty_items(self) -> None:
        market = _market()
        scored = NewsFeedAggregator._score([], market)
        assert scored == []

    def test_score_no_overlap(self) -> None:
        items = [_news_item(title="Cats and dogs", summary="Pet news")]
        market = _market(question="Will the Fed raise interest rates?")
        scored = NewsFeedAggregator._score(items, market)
        assert scored == []

    def test_get_relevant_uses_cache(self) -> None:
        agg = NewsFeedAggregator()
        agg._cache = [
            _news_item(title="Fed raises rates today", summary="Interest rate hike"),
            _news_item(title="Sports scores", summary="Football"),
        ]
        market = _market(question="Will the Fed raise interest rates?")
        relevant = agg.get_relevant(market)
        assert len(relevant) >= 1

    def test_score_relevance_public_api(self) -> None:
        agg = NewsFeedAggregator()
        items = [
            _news_item(title="Bitcoin hits new high", summary="Crypto markets rally"),
        ]
        market = _market(question="Will Bitcoin hit 100k?")
        scored = agg.score_relevance(items, market)
        # "bitcoin" and "hit" overlap
        assert len(scored) >= 1


# ===========================================================================
# Tests — extract_keywords public method
# ===========================================================================


class TestExtractKeywordsMethod:
    def test_extract_keywords_public(self) -> None:
        kw = NewsFeedAggregator.extract_keywords("The Federal Reserve decision")
        assert "federal" in kw
        assert "reserve" in kw
        assert "decision" in kw
        assert "the" not in kw
