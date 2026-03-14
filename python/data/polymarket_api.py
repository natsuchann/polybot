"""Polymarket CLOB API wrapper."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from python.models import Market, Order, Orderbook, OrderbookLevel, Side, Trade

logger = structlog.get_logger()


class PolymarketClient:
    """Thin wrapper around the ``py-clob-client`` SDK.

    Provides a clean async-like interface (the underlying client is
    synchronous so we run it in the default executor where needed).
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        host: str = "https://clob.polymarket.com",
    ) -> None:
        self.host = host
        self._client: Any | None = None
        self._api_key = api_key
        self._api_secret = api_secret
        self._api_passphrase = api_passphrase

    def _ensure_client(self) -> Any:
        """Lazy-initialise the CLOB client."""
        if self._client is not None:
            return self._client
        try:
            from py_clob_client.client import ClobClient  # type: ignore[import-untyped]

            self._client = ClobClient(
                self.host,
                key=self._api_key,
                chain_id=137,  # Polygon
            )
        except ImportError:
            logger.error("polymarket_api.missing_dependency", pkg="py-clob-client")
            raise
        return self._client

    # ------------------------------------------------------------------
    # Markets
    # ------------------------------------------------------------------

    def get_markets(self, next_cursor: str = "") -> list[Market]:
        """Fetch available markets."""
        client = self._ensure_client()
        resp = client.get_markets(next_cursor=next_cursor)
        markets: list[Market] = []
        for raw in resp:  # resp is typically a list of dicts
            m = self._parse_market(raw)
            if m is not None:
                markets.append(m)
        logger.info("polymarket.get_markets", count=len(markets))
        return markets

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
        """Place a limit order via the CLOB API."""
        client = self._ensure_client()
        from py_clob_client.order_builder.constants import BUY, SELL  # type: ignore[import-untyped]

        side = BUY if order.side == Side.BUY else SELL
        try:
            resp = client.create_and_post_order(
                token_id=order.market_id,
                price=float(order.price),
                size=float(order.quantity),
                side=side,
            )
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

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """Cancel an open order."""
        client = self._ensure_client()
        try:
            resp = client.cancel(order_id)
            logger.info("polymarket.order_cancelled", order_id=order_id)
            return resp if isinstance(resp, dict) else {"status": "cancelled"}
        except Exception:
            logger.exception("polymarket.cancel_failed", order_id=order_id)
            raise

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market | None:
        try:
            return Market(
                market_id=str(raw.get("condition_id", raw.get("id", ""))),
                question=raw.get("question", ""),
                yes_price=float(raw.get("yes_price", raw.get("outcomePrices", [0.5])[0])),
                no_price=float(raw.get("no_price", 1 - float(raw.get("outcomePrices", [0.5])[0]))),
                volume=float(raw.get("volume", 0)),
                liquidity=float(raw.get("liquidity", 0)),
                platform="polymarket",
            )
        except Exception:
            logger.warning("polymarket.parse_error", raw_keys=list(raw.keys()))
            return None
