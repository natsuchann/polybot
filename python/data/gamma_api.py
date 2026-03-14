"""Polymarket Gamma API client for market discovery.

The Gamma API provides market metadata, categories, resolution criteria.
Free, no authentication required.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import structlog

from python.models import Market

logger = structlog.get_logger()

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"


class GammaClient:
    """Client for the Polymarket Gamma REST API."""

    def __init__(self, base_url: str = GAMMA_BASE_URL) -> None:
        self._base_url = base_url
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )

    async def get_markets(
        self,
        active: bool = True,
        closed: bool = False,
        limit: int = 100,
        offset: int = 0,
        order: str = "volume",
    ) -> list[Market]:
        """Fetch markets with optional filters."""
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "order": order,
            "ascending": "false",
        }
        if active:
            params["active"] = "true"
        if closed:
            params["closed"] = "true"

        resp = await self._client.get("/markets", params=params)
        resp.raise_for_status()
        raw_markets = resp.json()

        markets: list[Market] = []
        for raw in raw_markets:
            m = self._parse_market(raw)
            if m is not None:
                markets.append(m)

        logger.info("gamma.get_markets", count=len(markets), active=active)
        return markets

    async def get_market(self, condition_id: str) -> Market | None:
        """Fetch a single market by condition ID."""
        resp = await self._client.get(f"/markets/{condition_id}")
        resp.raise_for_status()
        return self._parse_market(resp.json())

    async def get_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch events (groups of related markets)."""
        resp = await self._client.get("/events", params={"limit": limit})
        resp.raise_for_status()
        return resp.json()

    async def search_markets(self, query: str, limit: int = 20) -> list[Market]:
        """Search markets by keyword."""
        # Gamma API supports text search via the markets endpoint
        resp = await self._client.get(
            "/markets",
            params={"tag": query, "limit": limit, "active": "true"},
        )
        resp.raise_for_status()
        return [m for raw in resp.json() if (m := self._parse_market(raw)) is not None]

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market | None:
        try:
            # Extract prices from outcomes
            outcomes = raw.get("outcomePrices", "")
            if isinstance(outcomes, str) and outcomes:
                prices = json.loads(outcomes)
                yes_price = float(prices[0]) if prices else 0.5
                no_price = float(prices[1]) if len(prices) > 1 else 1.0 - yes_price
            else:
                yes_price = 0.5
                no_price = 0.5

            clob_token_ids = raw.get("clobTokenIds", [])

            return Market(
                market_id=raw.get("conditionId", raw.get("id", "")),
                question=raw.get("question", ""),
                yes_price=yes_price,
                no_price=no_price,
                volume=float(raw.get("volume", 0) or 0),
                liquidity=float(raw.get("liquidity", 0) or 0),
                category=raw.get("groupItemTitle", raw.get("category", "")),
                platform="polymarket",
                metadata={
                    "slug": raw.get("slug", ""),
                    "end_date": raw.get("endDate", ""),
                    "description": raw.get("description", ""),
                    "tags": raw.get("tags", []),
                    "fee_rate_bps": raw.get("feeRateBps", 0),
                    "token_ids": [
                        clob_token_ids[0] if len(clob_token_ids) > 0 else "",
                        clob_token_ids[1] if len(clob_token_ids) > 1 else "",
                    ],
                },
            )
        except Exception:
            logger.warning("gamma.parse_error", raw_keys=list(raw.keys()))
            return None
