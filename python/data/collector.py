"""High-performance bulk data collector for ALL Polymarket markets.

Uses concurrent async requests with semaphore to avoid rate limiting.
Stores data in both ClickHouse (live queries) and Parquet (fast backtesting).
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import structlog
from dotenv import load_dotenv

logger = structlog.get_logger()

load_dotenv()

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PARQUET_DIR = DATA_DIR / "parquet"
SNAPSHOT_DIR = DATA_DIR / "snapshots"

# Concurrency limits to avoid rate limiting
MAX_CONCURRENT = 20
REQUEST_DELAY = 0.05  # 50ms between batches


class BulkCollector:
    """Collects ALL Polymarket data efficiently."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(max_connections=MAX_CONCURRENT, max_keepalive_connections=10),
            headers={"Accept": "application/json"},
        )
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self._stats: dict[str, int] = {"markets": 0, "orderbooks": 0, "trades": 0, "errors": 0}

    async def close(self) -> None:
        await self._client.aclose()

    # ---- Market Discovery (ALL markets) ----

    async def _fetch_markets_page(
        self, params: dict[str, Any], retries: int = 3
    ) -> list[dict[str, Any]]:
        """Fetch a single page of markets with retry logic."""
        for attempt in range(retries):
            try:
                resp = await self._client.get(f"{GAMMA_BASE}/markets", params=params)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                if attempt < retries - 1:
                    wait = 2**attempt
                    print(f"  Retry {attempt + 1}/{retries} after {wait}s: {e!r}")
                    await asyncio.sleep(wait)
                else:
                    print(
                        f"  Failed after {retries} retries at offset {params.get('offset')}: {e!r}"
                    )
                    return []

    async def fetch_all_markets(self) -> pl.DataFrame:
        """Fetch ALL active + closed markets from Gamma API with pagination."""
        all_markets: list[dict[str, Any]] = []

        for phase, filter_param in [("active", "active"), ("closed", "closed")]:
            offset = 0
            batch_size = 100
            empty_count = 0

            while True:
                batch = await self._fetch_markets_page(
                    {
                        "limit": batch_size,
                        "offset": offset,
                        filter_param: "true",
                        "order": "volume",
                        "ascending": "false",
                    }
                )

                if not batch:
                    empty_count += 1
                    if empty_count >= 2:
                        break
                    offset += batch_size
                    await asyncio.sleep(0.5)
                    continue

                empty_count = 0
                all_markets.extend(batch)
                offset += batch_size

                if offset % 5000 == 0:
                    print(f"  [{phase}] {offset} fetched, {len(all_markets)} total")

                if len(batch) < batch_size:
                    break
                await asyncio.sleep(REQUEST_DELAY)

            print(f"  {phase} phase done: {len(all_markets)} total markets")

        self._stats["markets"] = len(all_markets)
        print(f"Total markets fetched: {len(all_markets)}")

        # Save incrementally — don't lose data on later crash
        df = self._markets_to_dataframe(all_markets)
        self.save_latest_parquet(df, "markets")
        self.save_parquet(df, "markets")
        return df

    def _markets_to_dataframe(self, markets: list[dict[str, Any]]) -> pl.DataFrame:
        """Convert raw market dicts to a Polars DataFrame."""
        rows: list[dict[str, Any]] = []
        for m in markets:
            # Parse outcome prices
            prices_raw = m.get("outcomePrices", "")
            try:
                if isinstance(prices_raw, str) and prices_raw:
                    prices = json.loads(prices_raw)
                    yes_price = float(prices[0]) if prices else 0.5
                    no_price = float(prices[1]) if len(prices) > 1 else 1.0 - yes_price
                else:
                    yes_price = 0.5
                    no_price = 0.5
            except Exception:
                yes_price = 0.5
                no_price = 0.5

            # Parse token IDs
            clob_ids = m.get("clobTokenIds", [])
            yes_token = clob_ids[0] if clob_ids else ""
            no_token = clob_ids[1] if len(clob_ids) > 1 else ""

            rows.append(
                {
                    "condition_id": m.get("conditionId", m.get("id", "")),
                    "question": m.get("question", ""),
                    "category": m.get("groupItemTitle", m.get("category", "")),
                    "yes_price": yes_price,
                    "no_price": no_price,
                    "volume": float(m.get("volume", 0) or 0),
                    "liquidity": float(m.get("liquidity", 0) or 0),
                    "yes_token_id": yes_token,
                    "no_token_id": no_token,
                    "active": bool(m.get("active", False)),
                    "closed": bool(m.get("closed", False)),
                    "end_date": m.get("endDate", ""),
                    "slug": m.get("slug", ""),
                    "fee_rate_bps": int(m.get("feeRateBps", 0) or 0),
                    "description": (m.get("description", "") or "")[:500],
                    "tags": json.dumps(m.get("tags", [])),
                    "outcome": m.get("outcome", ""),
                    "resolved_price": float(m.get("resolvedPrice", -1) or -1),
                }
            )

        return pl.DataFrame(rows)

    # ---- Orderbook Collection (concurrent) ----

    async def fetch_orderbook(self, token_id: str) -> dict[str, Any] | None:
        """Fetch orderbook for a single token."""
        async with self._semaphore:
            try:
                resp = await self._client.get(
                    f"{CLOB_BASE}/book",
                    params={"token_id": token_id},
                )
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                self._stats["orderbooks"] += 1
                return {"token_id": token_id, **data}
            except Exception:
                self._stats["errors"] += 1
                return None

    async def fetch_all_orderbooks(self, token_ids: list[str]) -> pl.DataFrame:
        """Fetch orderbooks for all tokens concurrently."""
        logger.info("orderbooks.starting", count=len(token_ids))

        tasks = [self.fetch_orderbook(tid) for tid in token_ids]
        results = await asyncio.gather(*tasks)

        rows: list[dict[str, Any]] = []
        for r in results:
            if r is None:
                continue
            token_id = r.get("token_id", "")
            for bid in r.get("bids", []):
                rows.append(
                    {
                        "token_id": token_id,
                        "side": "bid",
                        "price": float(bid.get("price", 0)),
                        "size": float(bid.get("size", 0)),
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
            for ask in r.get("asks", []):
                rows.append(
                    {
                        "token_id": token_id,
                        "side": "ask",
                        "price": float(ask.get("price", 0)),
                        "size": float(ask.get("size", 0)),
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )

        logger.info("orderbooks.collected", entries=len(rows), errors=self._stats["errors"])
        return pl.DataFrame(rows) if rows else pl.DataFrame()

    # ---- Trade History (CLOB API) ----

    async def fetch_trades(self, token_id: str, limit: int = 500) -> list[dict[str, Any]]:
        """Fetch recent trades for a token."""
        async with self._semaphore:
            try:
                # The CLOB trades endpoint
                resp = await self._client.get(
                    f"{CLOB_BASE}/trades",
                    params={"token_id": token_id, "limit": limit},
                )
                resp.raise_for_status()
                trades = resp.json()
                self._stats["trades"] += len(trades) if isinstance(trades, list) else 0
                return trades if isinstance(trades, list) else []
            except Exception:
                self._stats["errors"] += 1
                return []

    async def fetch_all_trades(self, token_ids: list[str]) -> pl.DataFrame:
        """Fetch trades for all tokens concurrently."""
        logger.info("trades.starting", count=len(token_ids))

        # Process in batches to avoid overwhelming the API
        batch_size = 50
        all_rows: list[dict[str, Any]] = []

        for i in range(0, len(token_ids), batch_size):
            batch = token_ids[i : i + batch_size]
            tasks = [self.fetch_trades(tid) for tid in batch]
            results = await asyncio.gather(*tasks)

            for tid, trades in zip(batch, results, strict=True):
                for t in trades:
                    all_rows.append(
                        {
                            "token_id": tid,
                            "price": float(t.get("price", 0)),
                            "size": float(t.get("size", 0)),
                            "side": t.get("side", "unknown"),
                            "timestamp": t.get("match_time", t.get("timestamp", "")),
                            "fee": float(t.get("fee", 0)),
                            "maker": t.get("maker_address", "") != "",
                        }
                    )

            logger.info("trades.batch", batch=i // batch_size + 1, total_trades=len(all_rows))
            await asyncio.sleep(REQUEST_DELAY * 5)  # Slightly more delay for trades

        logger.info("trades.collected", total=len(all_rows))
        return pl.DataFrame(all_rows) if all_rows else pl.DataFrame()

    # ---- Price History (time series) ----

    async def fetch_price_history(self, token_id: str, fidelity: int = 60) -> list[dict[str, Any]]:
        """Fetch OHLC price history for a token.

        fidelity: candle size in minutes (1, 5, 15, 60, 1440)
        """
        async with self._semaphore:
            try:
                resp = await self._client.get(
                    f"{CLOB_BASE}/prices-history",
                    params={"market": token_id, "interval": "max", "fidelity": fidelity},
                )
                resp.raise_for_status()
                data = resp.json()
                return data.get("history", []) if isinstance(data, dict) else []
            except Exception:
                self._stats["errors"] += 1
                return []

    async def fetch_all_price_histories(
        self,
        token_ids: list[str],
        fidelity: int = 60,
    ) -> pl.DataFrame:
        """Fetch price history for all tokens."""
        logger.info("prices.starting", count=len(token_ids), fidelity=fidelity)

        batch_size = 30
        all_rows: list[dict[str, Any]] = []

        for i in range(0, len(token_ids), batch_size):
            batch = token_ids[i : i + batch_size]
            tasks = [self.fetch_price_history(tid, fidelity) for tid in batch]
            results = await asyncio.gather(*tasks)

            for tid, history in zip(batch, results, strict=True):
                for point in history:
                    all_rows.append(
                        {
                            "token_id": tid,
                            "timestamp": point.get("t", 0),
                            "price": float(point.get("p", 0)),
                        }
                    )

            if i % (batch_size * 5) == 0:
                logger.info("prices.progress", done=i, total=len(token_ids), rows=len(all_rows))
            await asyncio.sleep(REQUEST_DELAY * 3)

        logger.info("prices.collected", total=len(all_rows))
        return pl.DataFrame(all_rows) if all_rows else pl.DataFrame()

    # ---- Save to Parquet (fast reads for backtesting) ----

    def save_parquet(self, df: pl.DataFrame, name: str) -> Path:
        """Save a DataFrame to Parquet for fast backtesting reads."""
        PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = PARQUET_DIR / f"{name}_{ts}.parquet"
        df.write_parquet(path)
        logger.info(
            "parquet.saved",
            path=str(path),
            rows=len(df),
            size_mb=round(path.stat().st_size / 1e6, 2),
        )
        return path

    def save_latest_parquet(self, df: pl.DataFrame, name: str) -> Path:
        """Save as both timestamped and 'latest' for easy access."""
        PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        path = PARQUET_DIR / f"{name}_latest.parquet"
        df.write_parquet(path)
        logger.info("parquet.latest", path=str(path), rows=len(df))
        return path

    # ---- Full Collection Run ----

    async def run_full_collection(self) -> dict[str, pl.DataFrame]:
        """Run a complete data collection cycle.

        Returns dict of DataFrames: markets, orderbooks, trades, prices.
        All are also saved to Parquet.
        """
        start = time.monotonic()
        logger.info("collection.starting")

        # 1. Fetch all markets
        markets_df = await self.fetch_all_markets()
        self.save_latest_parquet(markets_df, "markets")
        self.save_parquet(markets_df, "markets")

        # Get token IDs for active markets with volume
        active = markets_df.filter((pl.col("active") == True) & (pl.col("volume") > 0))  # noqa: E712
        yes_tokens: list[str] = active["yes_token_id"].to_list()
        no_tokens: list[str] = active["no_token_id"].to_list()
        all_tokens = [t for t in yes_tokens + no_tokens if t]

        logger.info("collection.tokens", active_markets=len(active), tokens=len(all_tokens))

        # 2. Fetch orderbooks (only for top markets by volume to be practical)
        top_tokens = [t for t in yes_tokens[:200] + no_tokens[:200] if t]  # Top 200 markets
        orderbooks_df = await self.fetch_all_orderbooks(top_tokens)
        if len(orderbooks_df) > 0:
            self.save_latest_parquet(orderbooks_df, "orderbooks")

        # 3. Fetch trades for top markets
        trades_df = await self.fetch_all_trades(top_tokens[:100])  # Top 100 for trades
        if len(trades_df) > 0:
            self.save_latest_parquet(trades_df, "trades")

        # 4. Fetch price history for ALL markets (this is the big one for backtesting)
        prices_df = await self.fetch_all_price_histories(all_tokens)
        if len(prices_df) > 0:
            self.save_latest_parquet(prices_df, "prices")
            self.save_parquet(prices_df, "prices")

        elapsed = time.monotonic() - start
        logger.info(
            "collection.complete",
            elapsed_seconds=round(elapsed, 1),
            markets=len(markets_df),
            orderbook_entries=len(orderbooks_df) if len(orderbooks_df) > 0 else 0,
            trades=len(trades_df) if len(trades_df) > 0 else 0,
            price_points=len(prices_df) if len(prices_df) > 0 else 0,
            errors=self._stats["errors"],
        )

        return {
            "markets": markets_df,
            "orderbooks": orderbooks_df,
            "trades": trades_df,
            "prices": prices_df,
        }

    def get_stats(self) -> dict[str, int]:
        return dict(self._stats)
