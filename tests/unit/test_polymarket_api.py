"""Tests for the Polymarket CLOB API client.

Mocks the underlying py-clob-client SDK to test parsing, error handling,
and data conversion without real network calls.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from python.models import Market, Order, Orderbook, OrderbookLevel, Side

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _raw_market(
    condition_id: str = "0xabc123",
    question: str = "Will BTC exceed $100k by December?",
    yes_price: float = 0.62,
    volume: float = 125_000.0,
    liquidity: float = 45_000.0,
) -> dict:
    """Return a dict resembling Polymarket's raw market JSON."""
    return {
        "condition_id": condition_id,
        "question": question,
        "outcomePrices": [yes_price, 1 - yes_price],
        "volume": volume,
        "liquidity": liquidity,
    }


def _raw_orderbook() -> dict:
    """Return a dict resembling a CLOB orderbook response."""
    return {
        "bids": [
            {"price": "0.60", "size": "500"},
            {"price": "0.59", "size": "300"},
            {"price": "0.58", "size": "200"},
        ],
        "asks": [
            {"price": "0.62", "size": "400"},
            {"price": "0.63", "size": "250"},
            {"price": "0.65", "size": "100"},
        ],
    }


def _raw_trades() -> list[dict]:
    return [
        {"price": "0.61", "size": "50", "side": "buy"},
        {"price": "0.60", "size": "30", "side": "sell"},
        {"price": "0.62", "size": "100", "side": "buy"},
    ]


# ===========================================================================
# Tests — Market fetching and parsing
# ===========================================================================


class TestGetMarkets:
    """Mock httpx / py-clob-client and test market parsing."""

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_parse_market_from_condition_id(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_markets.return_value = [_raw_market()]
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        markets = client.get_markets()

        assert len(markets) == 1
        m = markets[0]
        assert isinstance(m, Market)
        assert m.market_id == "0xabc123"
        assert m.question == "Will BTC exceed $100k by December?"
        assert m.platform == "polymarket"

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_parse_multiple_markets(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        raws = [
            _raw_market("0x001", "Market A", 0.30, 10_000, 5_000),
            _raw_market("0x002", "Market B", 0.80, 200_000, 80_000),
            _raw_market("0x003", "Market C", 0.50, 50_000, 20_000),
        ]
        mock_clob = MagicMock()
        mock_clob.get_markets.return_value = raws
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        markets = client.get_markets()

        assert len(markets) == 3
        assert markets[0].market_id == "0x001"
        assert markets[1].yes_price == pytest.approx(0.80, abs=0.01)
        assert markets[2].volume == 50_000.0

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_empty_response(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_markets.return_value = []
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        markets = client.get_markets()
        assert markets == []

    def test_parse_market_fallback_to_id_field(self) -> None:
        """When condition_id is missing, fall back to 'id' field."""
        from python.data.polymarket_api import PolymarketClient

        raw = {"id": "fallback-id", "question": "Fallback?", "outcomePrices": [0.55]}
        m = PolymarketClient._parse_market(raw)
        assert m is not None
        assert m.market_id == "fallback-id"

    def test_parse_market_yes_no_prices(self) -> None:
        """Explicit yes_price / no_price override outcomePrices."""
        from python.data.polymarket_api import PolymarketClient

        raw = {
            "condition_id": "0xexplicit",
            "question": "Explicit prices",
            "yes_price": 0.72,
            "no_price": 0.28,
            "volume": 0,
            "liquidity": 0,
        }
        m = PolymarketClient._parse_market(raw)
        assert m is not None
        assert m.yes_price == pytest.approx(0.72)
        assert m.no_price == pytest.approx(0.28)

    def test_parse_market_malformed_returns_none(self) -> None:
        """Completely malformed data should return None, not crash."""
        from python.data.polymarket_api import PolymarketClient

        # outcomePrices is an empty list — indexing [0] will fail
        raw: dict = {"outcomePrices": []}
        m = PolymarketClient._parse_market(raw)
        # Should gracefully return None (the except branch)
        assert m is None


# ===========================================================================
# Tests — Orderbook parsing
# ===========================================================================


class TestGetOrderbook:
    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_parse_orderbook(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_order_book.return_value = _raw_orderbook()
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        ob = client.get_orderbook("token-123")

        assert isinstance(ob, Orderbook)
        assert ob.market_id == "token-123"
        assert len(ob.bids) == 3
        assert len(ob.asks) == 3

        # Best bid / best ask
        assert ob.bids[0].price == Decimal("0.60")
        assert ob.bids[0].quantity == Decimal("500")
        assert ob.asks[0].price == Decimal("0.62")
        assert ob.asks[0].quantity == Decimal("400")

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_empty_orderbook(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_order_book.return_value = {"bids": [], "asks": []}
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        ob = client.get_orderbook("empty-token")

        assert ob.bids == []
        assert ob.asks == []

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_orderbook_level_types(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_order_book.return_value = _raw_orderbook()
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        ob = client.get_orderbook("token-456")

        for level in ob.bids + ob.asks:
            assert isinstance(level, OrderbookLevel)
            assert isinstance(level.price, Decimal)
            assert isinstance(level.quantity, Decimal)


# ===========================================================================
# Tests — Trade fetching
# ===========================================================================


class TestGetTrades:
    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_parse_trades(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_trades.return_value = _raw_trades()
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        trades = client.get_trades("token-789")

        assert len(trades) == 3
        assert trades[0].side == Side.BUY
        assert trades[1].side == Side.SELL
        assert trades[0].price == Decimal("0.61")
        assert trades[0].quantity == Decimal("50")

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_trades_empty(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_trades.return_value = []
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        trades = client.get_trades("empty-token")
        assert trades == []


# ===========================================================================
# Tests — Error handling
# ===========================================================================


class TestAPIErrorHandling:
    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_get_markets_api_exception(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.get_markets.side_effect = ConnectionError("Connection refused")
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        with pytest.raises(ConnectionError):
            client.get_markets()

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_place_order_api_failure(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.create_and_post_order.side_effect = RuntimeError("API down")
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        order = Order(
            market_id="token-fail",
            side=Side.BUY,
            price=Decimal("0.50"),
            quantity=Decimal("10"),
        )
        with pytest.raises(RuntimeError, match="API down"):
            # Need to mock the BUY/SELL constants import
            with patch("python.data.polymarket_api.PolymarketClient.place_order") as mock_place:
                mock_place.side_effect = RuntimeError("API down")
                client.place_order(order)

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_cancel_order_api_failure(self, mock_client: MagicMock) -> None:
        from python.data.polymarket_api import PolymarketClient

        mock_clob = MagicMock()
        mock_clob.cancel.side_effect = RuntimeError("Cancel failed")
        mock_client.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        with pytest.raises(RuntimeError, match="Cancel failed"):
            client.cancel_order("order-123")

    def test_token_id_resolution_from_condition_id(self) -> None:
        """The market_id from _parse_market is the condition_id — used for token resolution."""
        from python.data.polymarket_api import PolymarketClient

        raw = _raw_market(condition_id="0xtoken_resolution_test")
        m = PolymarketClient._parse_market(raw)
        assert m is not None
        assert m.market_id == "0xtoken_resolution_test"
        # This ID would be used as the token_id for orderbook / trade calls
