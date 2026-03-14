"""Collect market data from Polymarket and store in ClickHouse."""

from __future__ import annotations

import asyncio
import os
import sys

import structlog
from dotenv import load_dotenv

# Add python/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from data.polymarket_api import PolymarketClient
from data.clickhouse_client import ClickHouseClient

logger = structlog.get_logger()

load_dotenv()


async def collect_markets(poly_client: PolymarketClient, ch_client: ClickHouseClient) -> None:
    """Fetch all active markets and store metadata."""
    logger.info("fetching_active_markets")
    markets = await poly_client.get_markets(active=True)
    logger.info("markets_fetched", count=len(markets))

    for market in markets:
        await ch_client.upsert_market_metadata(market)

    logger.info("market_metadata_stored", count=len(markets))


async def collect_orderbooks(
    poly_client: PolymarketClient,
    ch_client: ClickHouseClient,
    market_ids: list[str],
) -> None:
    """Snapshot orderbooks for active markets."""
    logger.info("collecting_orderbooks", count=len(market_ids))
    for market_id in market_ids:
        try:
            book = await poly_client.get_orderbook(market_id)
            await ch_client.insert_orderbook_snapshot(book)
        except Exception:
            logger.exception("orderbook_fetch_failed", market_id=market_id)

    logger.info("orderbooks_collected")


async def collect_trades(
    poly_client: PolymarketClient,
    ch_client: ClickHouseClient,
    market_ids: list[str],
) -> None:
    """Fetch recent trades for active markets."""
    logger.info("collecting_trades", count=len(market_ids))
    for market_id in market_ids:
        try:
            trades = await poly_client.get_trades(market_id, limit=100)
            if trades:
                await ch_client.insert_trades(trades)
        except Exception:
            logger.exception("trade_fetch_failed", market_id=market_id)

    logger.info("trades_collected")


async def main() -> None:
    logger.info("data_collection_starting")

    poly_client = PolymarketClient()
    ch_client = ClickHouseClient(
        url=os.getenv("CLICKHOUSE_URL", "http://localhost:8123"),
        database=os.getenv("CLICKHOUSE_DB", "polymarket"),
    )

    # Fetch markets
    await collect_markets(poly_client, ch_client)

    # Get active market IDs
    markets = await poly_client.get_markets(active=True)
    market_ids = [m.market_id for m in markets]

    # Collect orderbooks and trades
    await asyncio.gather(
        collect_orderbooks(poly_client, ch_client, market_ids),
        collect_trades(poly_client, ch_client, market_ids),
    )

    logger.info("data_collection_complete")


if __name__ == "__main__":
    asyncio.run(main())
