"""Polymarket CLOB API wrapper with authentication and token ID resolution."""

from __future__ import annotations

import asyncio
import os
from decimal import Decimal
from functools import partial
from typing import Any

import structlog

from python.models import Market, Order, Orderbook, OrderbookLevel, Side, Trade

logger = structlog.get_logger()


class PolymarketClient:
    """Wrapper around the ``py-clob-client`` SDK.

    Supports three authentication levels:

    * **Level 0** — no credentials, read-only public endpoints.
    * **Level 1** — private key only, can sign orders.
    * **Level 2** — private key + API credentials, full access.

    When ``private_key`` is supplied (typically from ``POLYMARKET_PRIVATE_KEY``
    env var), the client will automatically derive or create L2 API
    credentials on first use.
    """

    def __init__(
        self,
        private_key: str = "",
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        host: str = "https://clob.polymarket.com",
        chain_id: int = 137,
    ) -> None:
        self.host = host
        self._chain_id = chain_id
        self._client: Any | None = None
        self._private_key = private_key or os.getenv("POLYMARKET_PRIVATE_KEY", "")
        self._api_key = api_key
        self._api_secret = api_secret
        self._api_passphrase = api_passphrase
        self._authenticated = False

        # Token ID cache: condition_id -> {"yes": token_id, "no": token_id}
        self._token_cache: dict[str, dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Client initialization & authentication
    # ------------------------------------------------------------------

    def _ensure_client(self) -> Any:
        """Lazy-initialise the CLOB client at L0 or L1."""
        if self._client is not None:
            return self._client
        try:
            from py_clob_client.client import ClobClient  # type: ignore[import-untyped]

            key = self._private_key if self._private_key else None
            self._client = ClobClient(
                self.host,
                key=key,
                chain_id=self._chain_id,
            )
            level = "L1" if key else "L0"
            logger.info("polymarket_api.client_init", level=level)
        except ImportError:
            logger.error("polymarket_api.missing_dependency", pkg="py-clob-client")
            raise
        return self._client

    def authenticate(self) -> None:
        """Derive or create L2 API credentials from the private key.

        This must be called before any L2 endpoint (placing orders, cancelling,
        etc.).  It is a no-op if credentials have already been set or if no
        private key is available.
        """
        if self._authenticated:
            return

        if self._api_key and self._api_secret and self._api_passphrase:
            # Credentials were supplied directly — inject them
            client = self._ensure_client()
            from py_clob_client.clob_types import ApiCreds  # type: ignore[import-untyped]

            creds = ApiCreds(
                api_key=self._api_key,
                api_secret=self._api_secret,
                api_passphrase=self._api_passphrase,
            )
            client.set_api_creds(creds)
            self._authenticated = True
            logger.info("polymarket_api.authenticated", method="direct_creds")
            return

        if not self._private_key:
            logger.warning("polymarket_api.no_private_key", msg="L2 auth unavailable")
            return

        client = self._ensure_client()
        try:
            creds = client.create_or_derive_api_creds()
            if creds is None:
                logger.error("polymarket_api.auth_failed", msg="create_or_derive returned None")
                return
            client.set_api_creds(creds)
            self._api_key = creds.api_key
            self._api_secret = creds.api_secret
            self._api_passphrase = creds.api_passphrase
            self._authenticated = True
            logger.info("polymarket_api.authenticated", method="derived")
        except Exception:
            logger.exception("polymarket_api.auth_error")

    @property
    def is_authenticated(self) -> bool:
        return self._authenticated

    # ------------------------------------------------------------------
    # Token ID resolution
    # ------------------------------------------------------------------

    def resolve_token_ids(self, condition_id: str) -> dict[str, str]:
        """Resolve a condition_id to YES and NO token IDs.

        Uses the CLOB ``get_market`` endpoint which returns token metadata
        for each outcome.  Results are cached.

        Returns a dict like ``{"yes": "<token_id>", "no": "<token_id>"}``.
        """
        if condition_id in self._token_cache:
            return self._token_cache[condition_id]

        client = self._ensure_client()
        raw = client.get_market(condition_id)

        tokens = self._extract_token_ids(raw)
        if tokens["yes"] or tokens["no"]:
            self._token_cache[condition_id] = tokens
            logger.info(
                "polymarket_api.tokens_resolved",
                condition_id=condition_id,
                yes_token=tokens["yes"][:12] + "..." if tokens["yes"] else "",
                no_token=tokens["no"][:12] + "..." if tokens["no"] else "",
            )
        else:
            logger.warning(
                "polymarket_api.tokens_not_found",
                condition_id=condition_id,
            )

        return tokens

    async def resolve_token_ids_async(self, condition_id: str) -> dict[str, str]:
        """Async wrapper around :meth:`resolve_token_ids`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.resolve_token_ids, condition_id)

    @staticmethod
    def _extract_token_ids(raw: Any) -> dict[str, str]:
        """Parse token IDs from a CLOB get_market response."""
        yes_token = ""
        no_token = ""

        if raw is None:
            return {"yes": yes_token, "no": no_token}

        if isinstance(raw, dict):
            # The CLOB API returns tokens in a list keyed by outcome
            tokens = raw.get("tokens", [])
            for tok in tokens:
                outcome = tok.get("outcome", "").upper()
                token_id = tok.get("token_id", "")
                if outcome == "YES":
                    yes_token = token_id
                elif outcome == "NO":
                    no_token = token_id

            # Fallback: some responses use clobTokenIds
            if not yes_token and not no_token:
                clob_ids = raw.get("clobTokenIds", [])
                if len(clob_ids) >= 1:
                    yes_token = clob_ids[0]
                if len(clob_ids) >= 2:
                    no_token = clob_ids[1]

        return {"yes": yes_token, "no": no_token}

    # ------------------------------------------------------------------
    # Markets
    # ------------------------------------------------------------------

    def get_markets(self, next_cursor: str = "") -> list[Market]:
        """Fetch available markets from the CLOB API."""
        client = self._ensure_client()
        resp = client.get_markets(next_cursor=next_cursor)

        # The API returns {"data": [...], "next_cursor": "..."} or a plain list
        raw_list = resp.get("data", resp) if isinstance(resp, dict) else resp
        if not isinstance(raw_list, list):
            raw_list = []

        markets: list[Market] = []
        for raw in raw_list:
            m = self._parse_market(raw)
            if m is not None:
                markets.append(m)
        logger.info("polymarket.get_markets", count=len(markets))
        return markets

    async def get_markets_async(self, next_cursor: str = "") -> list[Market]:
        """Async wrapper — runs the synchronous SDK call in an executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self.get_markets, next_cursor))

    def get_market(self, condition_id: str) -> Market | None:
        """Fetch a single market by its condition ID."""
        client = self._ensure_client()
        raw = client.get_market(condition_id)
        if raw is None:
            return None
        return self._parse_market(raw)

    async def get_market_async(self, condition_id: str) -> Market | None:
        """Async wrapper for :meth:`get_market`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.get_market, condition_id)

    # ------------------------------------------------------------------
    # Orderbook
    # ------------------------------------------------------------------

    def get_orderbook(self, token_id: str) -> Orderbook:
        """Fetch the current orderbook for a token."""
        client = self._ensure_client()
        raw = client.get_order_book(token_id)
        bids = [
            OrderbookLevel(price=Decimal(str(b["price"])), quantity=Decimal(str(b["size"])))
            for b in raw.get("bids", [])
        ]
        asks = [
            OrderbookLevel(price=Decimal(str(a["price"])), quantity=Decimal(str(a["size"])))
            for a in raw.get("asks", [])
        ]
        return Orderbook(market_id=token_id, bids=bids, asks=asks)

    async def get_orderbook_async(self, token_id: str) -> Orderbook:
        """Async wrapper for :meth:`get_orderbook`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.get_orderbook, token_id)

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    def get_trades(self, token_id: str, limit: int = 100) -> list[Trade]:
        """Fetch recent trades for a token."""
        client = self._ensure_client()
        raw = (
            client.get_trades(token_id=token_id, limit=limit)
            if hasattr(client, "get_trades")
            else []
        )
        trades: list[Trade] = []
        for t in raw:
            trades.append(
                Trade(
                    market_id=token_id,
                    side=Side.BUY if t.get("side", "buy") == "buy" else Side.SELL,
                    price=Decimal(str(t.get("price", 0))),
                    quantity=Decimal(str(t.get("size", 0))),
                )
            )
        return trades

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    def place_order(self, order: Order) -> dict[str, Any]:
        """Place a limit order via the CLOB API (requires L2 auth)."""
        self.authenticate()
        client = self._ensure_client()

        from py_clob_client.clob_types import OrderArgs  # type: ignore[import-untyped]
        from py_clob_client.order_builder.constants import BUY, SELL  # type: ignore[import-untyped]

        side = BUY if order.side == Side.BUY else SELL
        try:
            order_args = OrderArgs(
                token_id=order.market_id,
                price=float(order.price),
                size=float(order.quantity),
                side=side,
            )
            resp = client.create_and_post_order(order_args)
            logger.info(
                "polymarket.order_placed",
                market_id=order.market_id,
                side=order.side.value,
                price=str(order.price),
                qty=str(order.quantity),
            )
            return resp if isinstance(resp, dict) else {"status": "ok"}
        except Exception:
            logger.exception("polymarket.order_failed", market_id=order.market_id)
            raise

    async def place_order_async(self, order: Order) -> dict[str, Any]:
        """Async wrapper for :meth:`place_order`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.place_order, order)

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """Cancel an open order (requires L2 auth)."""
        self.authenticate()
        client = self._ensure_client()
        try:
            resp = client.cancel(order_id)
            logger.info("polymarket.order_cancelled", order_id=order_id)
            return resp if isinstance(resp, dict) else {"status": "cancelled"}
        except Exception:
            logger.exception("polymarket.cancel_failed", order_id=order_id)
            raise

    async def cancel_order_async(self, order_id: str) -> dict[str, Any]:
        """Async wrapper for :meth:`cancel_order`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.cancel_order, order_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market | None:
        try:
            # Extract prices — handle both CLOB and Gamma formats
            yes_price = 0.5
            no_price = 0.5

            if "tokens" in raw and isinstance(raw["tokens"], list):
                for tok in raw["tokens"]:
                    outcome = tok.get("outcome", "").upper()
                    price = float(tok.get("price", 0.5))
                    if outcome == "YES":
                        yes_price = price
                    elif outcome == "NO":
                        no_price = price
            elif "outcomePrices" in raw:
                prices = raw["outcomePrices"]
                if isinstance(prices, str):
                    import json

                    prices = json.loads(prices)
                if isinstance(prices, list) and len(prices) >= 1:
                    yes_price = float(prices[0])
                    no_price = float(prices[1]) if len(prices) > 1 else 1.0 - yes_price
                else:
                    # outcomePrices present but empty/invalid — reject
                    return None
            elif "yes_price" in raw:
                yes_price = float(raw["yes_price"])
                no_price = float(raw.get("no_price", 1.0 - yes_price))

            # Extract token IDs
            token_ids = ["", ""]
            if "tokens" in raw and isinstance(raw["tokens"], list):
                for tok in raw["tokens"]:
                    outcome = tok.get("outcome", "").upper()
                    tid = tok.get("token_id", "")
                    if outcome == "YES":
                        token_ids[0] = tid
                    elif outcome == "NO":
                        token_ids[1] = tid
            elif "clobTokenIds" in raw:
                clob_ids = raw["clobTokenIds"]
                if len(clob_ids) >= 1:
                    token_ids[0] = clob_ids[0]
                if len(clob_ids) >= 2:
                    token_ids[1] = clob_ids[1]

            return Market(
                market_id=str(raw.get("condition_id", raw.get("id", ""))),
                question=raw.get("question", ""),
                yes_price=yes_price,
                no_price=no_price,
                volume=float(raw.get("volume", 0) or 0),
                liquidity=float(raw.get("liquidity", 0) or 0),
                platform="polymarket",
                metadata={
                    "token_ids": token_ids,
                    "fee_rate_bps": raw.get("feeRateBps", 0),
                    "description": raw.get("description", ""),
                    "end_date": raw.get("end_date_iso", raw.get("endDate", "")),
                },
            )
        except Exception:
            logger.warning("polymarket.parse_error", raw_keys=list(raw.keys()))
            return None
