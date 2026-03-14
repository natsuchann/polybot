"""Run comprehensive Polymarket data collection.

Usage: uv run python scripts/collect_all_data.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)

from python.data.collector import PARQUET_DIR, BulkCollector  # noqa: E402


async def main() -> None:
    collector = BulkCollector()
    try:
        start = time.monotonic()
        results = await collector.run_full_collection()
        elapsed = time.monotonic() - start

        print("\n" + "=" * 60)
        print("  COLLECTION COMPLETE")
        print("=" * 60)
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Markets: {len(results['markets'])}")
        orderbooks = results.get("orderbooks")
        if orderbooks is not None and len(orderbooks) > 0:
            print(f"  Orderbook entries: {len(orderbooks)}")
        trades = results.get("trades")
        if trades is not None and len(trades) > 0:
            print(f"  Trades: {len(trades)}")
        prices = results.get("prices")
        if prices is not None and len(prices) > 0:
            print(f"  Price points: {len(prices)}")
        print(f"  Errors: {collector.get_stats()['errors']}")
        print()

        # Show category breakdown
        markets = results["markets"]
        if len(markets) > 0:
            cats = markets.group_by("category").len().sort("len", descending=True)
            print("  Top categories:")
            for row in cats.iter_rows():
                if row[1] > 2:
                    print(f"    {row[0] or 'uncategorized'}: {row[1]} markets")

        # Show data files
        print(f"\n  Data saved to: {PARQUET_DIR}")
        if PARQUET_DIR.exists():
            for f in sorted(PARQUET_DIR.iterdir()):
                size_mb = f.stat().st_size / 1e6
                print(f"    {f.name}: {size_mb:.1f}MB")
        print()

    finally:
        await collector.close()


if __name__ == "__main__":
    asyncio.run(main())
