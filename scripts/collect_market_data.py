"""Collect market data from Polymarket and store locally."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import structlog
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.data.gamma_api import GammaClient

logger = structlog.get_logger()

load_dotenv()

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshots"


async def collect_markets() -> None:
    """Fetch all active markets and save to local JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    client = GammaClient()
    try:
        # Fetch markets sorted by volume
        all_markets: list = []
        offset = 0
        while True:
            batch = await client.get_markets(active=True, limit=100, offset=offset)
            if not batch:
                break
            all_markets.extend(batch)
            offset += 100
            if len(batch) < 100:
                break

        logger.info("collected_markets", total=len(all_markets))

        # Save to JSON
        from datetime import datetime
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_path = DATA_DIR / f"markets_{timestamp}.json"

        market_data = [m.model_dump(mode="json") for m in all_markets]
        with open(output_path, "w") as f:
            json.dump(market_data, f, indent=2, default=str)

        logger.info("markets_saved", path=str(output_path), count=len(all_markets))

        # Print summary by category
        categories: dict[str, int] = {}
        for m in all_markets:
            cat = m.category or "uncategorized"
            categories[cat] = categories.get(cat, 0) + 1

        for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:20]:
            logger.info("category", name=cat, count=count)

        # Find sub-dollar arb opportunities
        from python.strategy.sub_dollar import SubDollarStrategy
        arb = SubDollarStrategy()
        opps = arb.scan(all_markets)
        if opps:
            logger.info("sub_dollar_arbs_found", count=len(opps))
            for opp in opps[:5]:
                logger.info("arb", desc=opp.description, profit=str(opp.expected_profit))
        else:
            logger.info("no_sub_dollar_arbs")

    finally:
        await client.close()


async def main() -> None:
    logger.info("data_collection_starting")
    await collect_markets()
    logger.info("data_collection_complete")


if __name__ == "__main__":
    asyncio.run(main())
