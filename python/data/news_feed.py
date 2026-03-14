"""RSS-based news feed aggregator."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import structlog

from python.models import Market, NewsItem

logger = structlog.get_logger()

_DEFAULT_FEEDS: list[dict[str, str]] = [
    {"name": "Reuters Top News", "url": "https://feeds.reuters.com/reuters/topNews"},
    {"name": "Reuters Business", "url": "https://feeds.reuters.com/reuters/businessNews"},
    {"name": "AP Top News", "url": "https://rss.app/feeds/v1.1/ts4Gzy6xdLhSvj3p.xml"},
    {"name": "Reuters Politics", "url": "https://feeds.reuters.com/Reuters/PoliticsNews"},
]


def _parse_feed(url: str, source: str) -> list[NewsItem]:
    """Synchronously parse a single RSS feed."""
    try:
        import feedparser  # type: ignore[import-untyped]

        feed = feedparser.parse(url)
        items: list[NewsItem] = []
        for entry in feed.entries[:50]:
            published = datetime.utcnow()
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                try:
                    published = datetime(*entry.published_parsed[:6])
                except Exception:
                    pass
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
    """Aggregates news items from multiple RSS feeds."""

    def __init__(self, feeds: list[dict[str, str]] | None = None) -> None:
        self.feeds = feeds or list(_DEFAULT_FEEDS)

    async def fetch_latest(self) -> list[NewsItem]:
        """Fetch latest items from all configured feeds concurrently."""
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, _parse_feed, f["url"], f["name"])
            for f in self.feeds
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_items: list[NewsItem] = []
        for res in results:
            if isinstance(res, list):
                all_items.extend(res)
            elif isinstance(res, BaseException):
                logger.warning("news_feed.fetch_error", error=str(res))

        # Sort by published date descending
        all_items.sort(key=lambda n: n.published, reverse=True)
        logger.info("news_feed.fetched", total=len(all_items))
        return all_items

    def get_relevant(self, market: Market) -> list[NewsItem]:
        """Filter cached items by keyword relevance to a market question.

        Note: requires a prior call to ``fetch_latest`` to populate items.
        This is a quick synchronous helper that scores items by keyword
        overlap with the market question.
        """
        loop: asyncio.AbstractEventLoop | None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        # If we are already in an async context we run synchronously with cached data.
        # For simplicity, re-fetch synchronously.
        items = _collect_sync(self.feeds)
        return self._score(items, market)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _score(items: list[NewsItem], market: Market) -> list[NewsItem]:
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


def _collect_sync(feeds: list[dict[str, str]]) -> list[NewsItem]:
    """Synchronous helper used when no event loop is running."""
    all_items: list[NewsItem] = []
    for f in feeds:
        all_items.extend(_parse_feed(f["url"], f["name"]))
    return all_items
