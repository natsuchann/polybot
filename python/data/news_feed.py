"""RSS-based news feed aggregator with caching and rate limiting."""

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import datetime

import structlog

from python.models import Market, NewsItem

logger = structlog.get_logger()

_DEFAULT_FEEDS: list[dict[str, str]] = [
    {
        "name": "Reuters Top News",
        "url": "https://feeds.reuters.com/reuters/topNews",
        "category": "general",
    },
    {
        "name": "Reuters Business",
        "url": "https://feeds.reuters.com/reuters/businessNews",
        "category": "business",
    },
    {
        "name": "AP Top News",
        "url": "https://rss.app/feeds/v1.1/ts4Gzy6xdLhSvj3p.xml",
        "category": "general",
    },
    {
        "name": "Reuters Politics",
        "url": "https://feeds.reuters.com/Reuters/PoliticsNews",
        "category": "politics",
    },
]

# Minimum seconds between fetches (rate limiting)
_MIN_FETCH_INTERVAL = 60.0
# Default cache TTL in seconds
_DEFAULT_CACHE_TTL = 300.0


def _extract_keywords(text: str) -> set[str]:
    """Extract keywords from text, filtering common stop words."""
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "out", "off", "over",
        "under", "again", "further", "then", "once", "and", "but", "or",
        "nor", "not", "so", "yet", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "only", "own", "same", "than", "too",
        "very", "just", "because", "about", "this", "that", "these", "those",
        "it", "its", "he", "she", "they", "them", "his", "her", "their",
        "what", "which", "who", "whom", "when", "where", "why", "how", "all",
        "if",
    }
    words = set(text.lower().split())
    return {w for w in words if len(w) > 2 and w not in stop_words}


def _parse_feed(url: str, source: str) -> list[NewsItem]:
    """Synchronously parse a single RSS feed."""
    try:
        import feedparser  # type: ignore[import-untyped]

        feed = feedparser.parse(url)
        items: list[NewsItem] = []
        for entry in feed.entries[:50]:
            published = datetime.utcnow()
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                with contextlib.suppress(Exception):
                    published = datetime(*entry.published_parsed[:6])
            items.append(
                NewsItem(
                    title=entry.get("title", ""),
                    summary=entry.get("summary", ""),
                    url=entry.get("link", ""),
                    source=source,
                    published=published,
                )
            )
        return items
    except ImportError:
        logger.error("news_feed.missing_dependency", pkg="feedparser")
        return []
    except Exception:
        logger.exception("news_feed.parse_error", url=url)
        return []


class NewsFeedAggregator:
    """Aggregates news items from multiple RSS feeds.

    Features:
    * Category-based filtering (only fetch feeds matching requested categories)
    * In-memory cache with configurable TTL
    * Rate-limited fetching (min interval between requests to same feed)
    * Keyword extraction and relevance scoring against markets
    """

    def __init__(
        self,
        feeds: list[dict[str, str]] | None = None,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
        min_fetch_interval: float = _MIN_FETCH_INTERVAL,
    ) -> None:
        self.feeds = feeds or list(_DEFAULT_FEEDS)
        self.cache_ttl = cache_ttl
        self.min_fetch_interval = min_fetch_interval

        # Cache: list of items + timestamp of last fetch
        self._cache: list[NewsItem] = []
        self._cache_time: float = 0.0
        # Per-feed last-fetch timestamps for rate limiting
        self._last_fetch: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Fetching
    # ------------------------------------------------------------------

    def _is_cache_valid(self) -> bool:
        return bool(self._cache) and (time.monotonic() - self._cache_time) < self.cache_ttl

    def _should_fetch_feed(self, feed_url: str) -> bool:
        """Return True if enough time has elapsed since the last fetch for this feed."""
        last = self._last_fetch.get(feed_url, 0.0)
        return (time.monotonic() - last) >= self.min_fetch_interval

    async def fetch_latest(
        self,
        categories: list[str] | None = None,
    ) -> list[NewsItem]:
        """Fetch latest items from configured feeds, optionally filtered by category.

        Results are cached; repeated calls within *cache_ttl* seconds
        return the cached items (filtered by category if given).
        """
        if self._is_cache_valid():
            items = self._cache
            if categories:
                items = self._filter_by_category(items, categories)
            return items

        selected_feeds = self.feeds
        if categories:
            cat_set = {c.lower() for c in categories}
            selected_feeds = [
                f for f in self.feeds if f.get("category", "").lower() in cat_set
            ]
            if not selected_feeds:
                selected_feeds = self.feeds  # fall back to all

        # Rate-limit: only fetch feeds that haven't been fetched recently
        to_fetch = [
            f for f in selected_feeds if self._should_fetch_feed(f["url"])
        ]

        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, _parse_feed, f["url"], f["name"])
            for f in to_fetch
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        now = time.monotonic()
        all_items: list[NewsItem] = []
        for feed, res in zip(to_fetch, results, strict=False):
            self._last_fetch[feed["url"]] = now
            if isinstance(res, list):
                all_items.extend(res)
            elif isinstance(res, BaseException):
                logger.warning("news_feed.fetch_error", error=str(res))

        # Merge with cached items from feeds we didn't re-fetch
        if self._cache and to_fetch != selected_feeds:
            fetched_sources = {f["name"] for f in to_fetch}
            for item in self._cache:
                if item.source not in fetched_sources:
                    all_items.append(item)

        # Sort by published date descending
        all_items.sort(key=lambda n: n.published, reverse=True)

        # Update cache
        self._cache = all_items
        self._cache_time = now

        logger.info("news_feed.fetched", total=len(all_items))

        if categories:
            return self._filter_by_category(all_items, categories)
        return all_items

    # ------------------------------------------------------------------
    # Relevance / scoring
    # ------------------------------------------------------------------

    def get_relevant(self, market: Market) -> list[NewsItem]:
        """Filter cached items by keyword relevance to a market question.

        Note: requires a prior call to ``fetch_latest`` to populate items.
        This is a quick synchronous helper that scores items by keyword
        overlap with the market question.
        """
        items = self._cache if self._cache else _collect_sync(self.feeds)
        return self._score(items, market)

    def score_relevance(
        self,
        items: list[NewsItem],
        market: Market,
    ) -> list[NewsItem]:
        """Public alias for ``_score`` — score and return top relevant items."""
        return self._score(items, market)

    @staticmethod
    def extract_keywords(text: str) -> set[str]:
        """Extract meaningful keywords from *text* (public helper)."""
        return _extract_keywords(text)

    @staticmethod
    def _score(items: list[NewsItem], market: Market) -> list[NewsItem]:
        tokens = _extract_keywords(market.question)
        if not tokens:
            # Fallback to simple split if keyword extraction yields nothing
            tokens = set(market.question.lower().split())
        scored: list[NewsItem] = []
        for item in items:
            combined = f"{item.title} {item.summary}".lower()
            overlap = sum(1 for t in tokens if t in combined)
            if overlap >= 2:
                item.relevance_score = overlap / max(len(tokens), 1)
                scored.append(item)
        scored.sort(key=lambda n: n.relevance_score, reverse=True)
        return scored[:20]

    @staticmethod
    def _filter_by_category(
        items: list[NewsItem],
        categories: list[str],
    ) -> list[NewsItem]:
        """Filter items by source category (matching feed name keywords)."""
        cat_lower = {c.lower() for c in categories}
        return [
            item
            for item in items
            if any(c in item.source.lower() for c in cat_lower)
        ]


def _collect_sync(feeds: list[dict[str, str]]) -> list[NewsItem]:
    """Synchronous helper used when no event loop is running."""
    all_items: list[NewsItem] = []
    for f in feeds:
        all_items.extend(_parse_feed(f["url"], f["name"]))
    return all_items
