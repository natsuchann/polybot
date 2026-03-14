"""Tests for python.data.collector — BulkCollector retry, pagination, DataFrame."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import polars as pl
import pytest

from python.data.collector import BulkCollector, GAMMA_BASE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_market_dict(
    cid: str = "cond1",
    question: str = "Will X happen?",
    volume: float = 1000.0,
    active: bool = True,
) -> dict:
    """Build a minimal raw market dict matching the Gamma API shape."""
    return {
        "conditionId": cid,
        "question": question,
        "outcomePrices": json.dumps(["0.65", "0.35"]),
        "clobTokenIds": ["tok_yes_1", "tok_no_1"],
        "volume": volume,
        "liquidity": 500.0,
        "active": active,
        "closed": False,
        "endDate": "2026-12-31",
        "slug": "will-x-happen",
        "feeRateBps": 200,
        "description": "A test market.",
        "tags": ["test"],
        "groupItemTitle": "Test",
    }


# ---------------------------------------------------------------------------
# Retry logic (_fetch_markets_page)
# ---------------------------------------------------------------------------


class TestRetryLogic:
    """Retry behaviour on HTTP failures."""

    @pytest.mark.asyncio
    async def test_retries_on_500_then_succeeds(self) -> None:
        """Should retry on 5xx and return the successful response."""
        collector = BulkCollector()
        market = _make_market_dict()

        call_count = 0

        async def mock_get(url, params=None):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                resp = httpx.Response(
                    status_code=500,
                    request=httpx.Request("GET", url),
                    text="Internal Server Error",
                )
                resp.raise_for_status()
            resp = httpx.Response(
                status_code=200,
                request=httpx.Request("GET", url),
                json=[market],
            )
            return resp

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=mock_get)

        result = await collector._fetch_markets_page({"limit": 100, "offset": 0})
        assert len(result) == 1
        assert result[0]["conditionId"] == "cond1"
        assert call_count == 3
        await collector.close()

    @pytest.mark.asyncio
    async def test_retries_on_429_rate_limit(self) -> None:
        """Should retry on 429 rate-limit responses."""
        collector = BulkCollector()
        market = _make_market_dict()

        call_count = 0

        async def mock_get(url, params=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                resp = httpx.Response(
                    status_code=429,
                    request=httpx.Request("GET", url),
                    text="Too Many Requests",
                )
                resp.raise_for_status()
            return httpx.Response(
                status_code=200,
                request=httpx.Request("GET", url),
                json=[market],
            )

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=mock_get)

        result = await collector._fetch_markets_page({"limit": 100, "offset": 0})
        assert len(result) == 1
        assert call_count == 2
        await collector.close()

    @pytest.mark.asyncio
    async def test_returns_empty_on_4xx_non_retryable(self) -> None:
        """Non-retryable 4xx (e.g. 404) should return [] without extra retries."""
        collector = BulkCollector()

        async def mock_get(url, params=None):
            resp = httpx.Response(
                status_code=404,
                request=httpx.Request("GET", url),
                text="Not Found",
            )
            resp.raise_for_status()

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=mock_get)

        result = await collector._fetch_markets_page({"limit": 100, "offset": 0})
        assert result == []
        await collector.close()


# ---------------------------------------------------------------------------
# Error logging on exhausted retries
# ---------------------------------------------------------------------------


class TestExhaustedRetries:
    """Verify behaviour when all retries are exhausted."""

    @pytest.mark.asyncio
    async def test_exhausted_retries_returns_empty(self) -> None:
        """After all retries fail, _fetch_markets_page returns []."""
        collector = BulkCollector()

        async def mock_get(url, params=None):
            resp = httpx.Response(
                status_code=500,
                request=httpx.Request("GET", url),
                text="Server Error",
            )
            resp.raise_for_status()

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=mock_get)

        result = await collector._fetch_markets_page(
            {"limit": 100, "offset": 0}, retries=3
        )
        assert result == []
        assert collector._stats["errors"] >= 1
        await collector.close()

    @pytest.mark.asyncio
    async def test_generic_exception_retries_and_returns_empty(self) -> None:
        """A generic exception should retry and then return [] when exhausted."""
        collector = BulkCollector()

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=ConnectionError("boom"))

        result = await collector._fetch_markets_page(
            {"limit": 100, "offset": 0}, retries=2
        )
        assert result == []
        assert collector._stats["errors"] >= 1
        await collector.close()

    @pytest.mark.asyncio
    async def test_fetch_with_retry_exhausted(self) -> None:
        """_fetch_with_retry should increment error count when retries exhaust."""
        collector = BulkCollector()

        async def mock_get(url, params=None):
            resp = httpx.Response(
                status_code=503,
                request=httpx.Request("GET", url),
                text="Service Unavailable",
            )
            resp.raise_for_status()

        collector._client = AsyncMock()
        collector._client.get = AsyncMock(side_effect=mock_get)

        result = await collector._fetch_with_retry(
            "https://example.com/test",
            {"key": "val"},
            "test_label",
            retries=2,
        )
        assert result is None
        assert collector._stats["errors"] >= 1
        await collector.close()


# ---------------------------------------------------------------------------
# Pagination (fetch_all_markets)
# ---------------------------------------------------------------------------


class TestPagination:
    """Test that fetch_all_markets iterates through pages correctly."""

    @pytest.mark.asyncio
    async def test_multiple_pages(self) -> None:
        """fetch_all_markets should aggregate markets across multiple pages."""
        collector = BulkCollector()

        page1 = [_make_market_dict(cid=f"c{i}") for i in range(100)]
        page2 = [_make_market_dict(cid=f"c{i}") for i in range(100, 150)]

        call_count = 0

        async def mock_fetch_page(params, retries=3):
            nonlocal call_count
            call_count += 1
            offset = params.get("offset", 0)
            if params.get("active") == "true":
                if offset == 0:
                    return page1
                elif offset == 100:
                    return page2  # len < batch_size → ends loop
                return []
            # "closed" phase: no data
            return []

        collector._fetch_markets_page = AsyncMock(side_effect=mock_fetch_page)
        collector.save_latest_parquet = MagicMock(return_value=None)
        collector.save_parquet = MagicMock(return_value=None)

        df = await collector.fetch_all_markets()

        assert isinstance(df, pl.DataFrame)
        assert len(df) == 150
        assert collector._stats["markets"] == 150
        await collector.close()

    @pytest.mark.asyncio
    async def test_empty_pages_break_after_two(self) -> None:
        """Two consecutive empty pages should stop pagination for that phase."""
        collector = BulkCollector()

        call_count = 0

        async def mock_fetch_page(params, retries=3):
            nonlocal call_count
            call_count += 1
            offset = params.get("offset", 0)
            if params.get("active") == "true":
                if offset == 0:
                    return [_make_market_dict(cid="c1")]
                return []  # empty pages from offset 100 onwards
            return []

        collector._fetch_markets_page = AsyncMock(side_effect=mock_fetch_page)
        collector.save_latest_parquet = MagicMock(return_value=None)
        collector.save_parquet = MagicMock(return_value=None)

        df = await collector.fetch_all_markets()
        # Should get 1 market from the first page only
        assert len(df) == 1
        await collector.close()


# ---------------------------------------------------------------------------
# DataFrame construction (_markets_to_dataframe)
# ---------------------------------------------------------------------------


class TestMarketsToDataframe:
    """Test raw market dict → Polars DataFrame conversion."""

    def test_basic_conversion(self) -> None:
        collector = BulkCollector()
        markets = [_make_market_dict()]
        df = collector._markets_to_dataframe(markets)

        assert isinstance(df, pl.DataFrame)
        assert len(df) == 1
        assert df["condition_id"][0] == "cond1"
        assert df["question"][0] == "Will X happen?"
        assert df["yes_price"][0] == pytest.approx(0.65)
        assert df["no_price"][0] == pytest.approx(0.35)
        assert df["volume"][0] == pytest.approx(1000.0)
        assert df["yes_token_id"][0] == "tok_yes_1"
        assert df["no_token_id"][0] == "tok_no_1"
        assert df["active"][0] is True

    def test_missing_outcome_prices(self) -> None:
        """When outcomePrices is missing, prices should default to 0.5."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["outcomePrices"] = ""

        df = collector._markets_to_dataframe([m])
        assert df["yes_price"][0] == pytest.approx(0.5)
        assert df["no_price"][0] == pytest.approx(0.5)

    def test_invalid_outcome_prices_json(self) -> None:
        """Malformed JSON for outcomePrices should default to 0.5."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["outcomePrices"] = "not valid json"

        df = collector._markets_to_dataframe([m])
        assert df["yes_price"][0] == pytest.approx(0.5)
        assert df["no_price"][0] == pytest.approx(0.5)

    def test_empty_clob_token_ids(self) -> None:
        """Missing clobTokenIds should yield empty strings for token IDs."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["clobTokenIds"] = []

        df = collector._markets_to_dataframe([m])
        assert df["yes_token_id"][0] == ""
        assert df["no_token_id"][0] == ""

    def test_none_volume_defaults_to_zero(self) -> None:
        """None volume should be coerced to 0.0."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["volume"] = None

        df = collector._markets_to_dataframe([m])
        assert df["volume"][0] == pytest.approx(0.0)

    def test_empty_list_returns_empty_dataframe(self) -> None:
        """An empty list of markets should produce a zero-row DataFrame."""
        collector = BulkCollector()
        df = collector._markets_to_dataframe([])

        assert isinstance(df, pl.DataFrame)
        assert len(df) == 0

    def test_description_truncated_to_500(self) -> None:
        """Descriptions longer than 500 chars should be truncated."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["description"] = "x" * 1000

        df = collector._markets_to_dataframe([m])
        assert len(df["description"][0]) == 500

    def test_tags_serialized_as_json(self) -> None:
        """Tags list should be serialised to a JSON string."""
        collector = BulkCollector()
        m = _make_market_dict()
        m["tags"] = ["politics", "crypto"]

        df = collector._markets_to_dataframe([m])
        assert json.loads(df["tags"][0]) == ["politics", "crypto"]
