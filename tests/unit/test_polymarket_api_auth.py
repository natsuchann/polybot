"""Tests for Polymarket API authentication, token ID caching, and async order methods.

Covers scenarios not in test_polymarket_api.py:
- authenticate() with a mock private key creates API credentials
- Token ID resolution caching (second call returns cached result)
- Error handling when API returns invalid responses
- place_order_async() calls the right endpoint with correct data
- cancel_order_async() error handling
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from python.data.polymarket_api import PolymarketClient
from python.models import Order, Side

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_clob_client() -> MagicMock:
    """Create a mock ClobClient with standard methods."""
    mock = MagicMock()
    mock.create_or_derive_api_creds.return_value = MagicMock(
        api_key="derived-key-123",
        api_secret="derived-secret-456",
        api_passphrase="derived-pass-789",
    )
    mock.set_api_creds = MagicMock()
    return mock


def _mock_api_creds_class() -> MagicMock:
    """Create a mock ApiCreds class."""
    return MagicMock()


# ===========================================================================
# Tests — authenticate() with mock private key
# ===========================================================================


class TestAuthentication:
    """Test that authenticate() correctly derives or injects credentials."""

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_authenticate_derives_creds_from_private_key(
        self, mock_ensure: MagicMock
    ) -> None:
        """authenticate() with a private key should derive L2 API credentials."""
        mock_clob = _mock_clob_client()
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xdeadbeef1234567890")
        client._client = mock_clob
        client.authenticate()

        mock_clob.create_or_derive_api_creds.assert_called_once()
        mock_clob.set_api_creds.assert_called_once()
        assert client.is_authenticated is True
        assert client._api_key == "derived-key-123"
        assert client._api_secret == "derived-secret-456"
        assert client._api_passphrase == "derived-pass-789"

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_authenticate_with_direct_creds(self, mock_ensure: MagicMock) -> None:
        """authenticate() with pre-supplied credentials injects them directly."""
        mock_clob = _mock_clob_client()
        mock_ensure.return_value = mock_clob

        # Mock the ApiCreds import inside authenticate
        with patch("python.data.polymarket_api.ApiCreds", create=True):
            # The import is inside the method, so we need to patch at module level

            __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__

            client = PolymarketClient(
                private_key="0xkey",
                api_key="my-key",
                api_secret="my-secret",
                api_passphrase="my-pass",
            )
            client._client = mock_clob

            # Patch the import of ApiCreds inside the authenticate method
            mock_creds_instance = MagicMock()
            with patch.dict(
                "sys.modules",
                {"py_clob_client.clob_types": MagicMock(ApiCreds=lambda **kw: mock_creds_instance)},
            ):
                client.authenticate()

        assert client.is_authenticated is True
        mock_clob.set_api_creds.assert_called_once()

    def test_authenticate_no_private_key_noop(self) -> None:
        """authenticate() without a private key or API creds does nothing."""
        client = PolymarketClient(private_key="")
        # Clear the env var too
        with patch.dict("os.environ", {"POLYMARKET_PRIVATE_KEY": ""}, clear=False):
            client._private_key = ""
            client.authenticate()

        assert client.is_authenticated is False

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_authenticate_idempotent(self, mock_ensure: MagicMock) -> None:
        """Calling authenticate() twice should be a no-op the second time."""
        mock_clob = _mock_clob_client()
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xkey123")
        client._client = mock_clob
        client.authenticate()
        client.authenticate()  # Second call

        # create_or_derive should only be called once
        mock_clob.create_or_derive_api_creds.assert_called_once()

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_authenticate_derive_returns_none(self, mock_ensure: MagicMock) -> None:
        """If create_or_derive_api_creds returns None, auth should fail gracefully."""
        mock_clob = MagicMock()
        mock_clob.create_or_derive_api_creds.return_value = None
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xkey456")
        client._client = mock_clob
        client.authenticate()

        assert client.is_authenticated is False

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_authenticate_derive_raises_exception(self, mock_ensure: MagicMock) -> None:
        """If derivation throws an exception, auth should fail gracefully."""
        mock_clob = MagicMock()
        mock_clob.create_or_derive_api_creds.side_effect = RuntimeError("Derivation failed")
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xkey789")
        client._client = mock_clob
        client.authenticate()

        assert client.is_authenticated is False


# ===========================================================================
# Tests — Token ID resolution caching
# ===========================================================================


class TestTokenIdCaching:
    """Token ID resolution should cache results for repeated lookups."""

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_first_call_queries_api(self, mock_ensure: MagicMock) -> None:
        """First resolve_token_ids call should hit the API."""
        mock_clob = MagicMock()
        mock_clob.get_market.return_value = {
            "tokens": [
                {"outcome": "Yes", "token_id": "yes-token-abc"},
                {"outcome": "No", "token_id": "no-token-xyz"},
            ]
        }
        mock_ensure.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        result = client.resolve_token_ids("0xcondition_123")

        assert result["yes"] == "yes-token-abc"
        assert result["no"] == "no-token-xyz"
        mock_clob.get_market.assert_called_once_with("0xcondition_123")

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_second_call_returns_cached(self, mock_ensure: MagicMock) -> None:
        """Second call for the same condition_id should return cached result."""
        mock_clob = MagicMock()
        mock_clob.get_market.return_value = {
            "tokens": [
                {"outcome": "Yes", "token_id": "yes-cached"},
                {"outcome": "No", "token_id": "no-cached"},
            ]
        }
        mock_ensure.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        result1 = client.resolve_token_ids("0xcondition_456")
        result2 = client.resolve_token_ids("0xcondition_456")

        # API called only once
        mock_clob.get_market.assert_called_once()

        # Both results should be identical
        assert result1 == result2
        assert result2["yes"] == "yes-cached"

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_different_conditions_both_cached(self, mock_ensure: MagicMock) -> None:
        """Different condition_ids should each be cached independently."""
        mock_clob = MagicMock()
        mock_clob.get_market.side_effect = [
            {
                "tokens": [
                    {"outcome": "Yes", "token_id": "yes-1"},
                    {"outcome": "No", "token_id": "no-1"},
                ]
            },
            {
                "tokens": [
                    {"outcome": "Yes", "token_id": "yes-2"},
                    {"outcome": "No", "token_id": "no-2"},
                ]
            },
        ]
        mock_ensure.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        r1 = client.resolve_token_ids("condition-A")
        r2 = client.resolve_token_ids("condition-B")

        assert r1["yes"] == "yes-1"
        assert r2["yes"] == "yes-2"
        assert mock_clob.get_market.call_count == 2

        # Now cache hits
        r1_cached = client.resolve_token_ids("condition-A")
        assert r1_cached["yes"] == "yes-1"
        assert mock_clob.get_market.call_count == 2  # No additional call

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_cache_uses_clob_token_ids_fallback(self, mock_ensure: MagicMock) -> None:
        """Fallback to clobTokenIds when tokens list is missing."""
        mock_clob = MagicMock()
        mock_clob.get_market.return_value = {
            "clobTokenIds": ["clob-yes-token", "clob-no-token"]
        }
        mock_ensure.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob

        result = client.resolve_token_ids("0xfallback")
        assert result["yes"] == "clob-yes-token"
        assert result["no"] == "clob-no-token"


# ===========================================================================
# Tests — Error handling for invalid API responses
# ===========================================================================


class TestInvalidApiResponses:
    """Test that the client handles malformed API responses gracefully."""

    def test_extract_token_ids_none_response(self) -> None:
        """None response from get_market should return empty token IDs."""
        result = PolymarketClient._extract_token_ids(None)
        assert result == {"yes": "", "no": ""}

    def test_extract_token_ids_empty_dict(self) -> None:
        """Empty dict should return empty token IDs."""
        result = PolymarketClient._extract_token_ids({})
        assert result == {"yes": "", "no": ""}

    def test_extract_token_ids_missing_token_id_field(self) -> None:
        """Tokens without token_id field should be handled gracefully."""
        raw = {
            "tokens": [
                {"outcome": "Yes"},  # Missing token_id
                {"outcome": "No", "token_id": "no-token"},
            ]
        }
        result = PolymarketClient._extract_token_ids(raw)
        assert result["yes"] == ""
        assert result["no"] == "no-token"

    def test_extract_token_ids_unknown_outcome(self) -> None:
        """Unknown outcome labels should be ignored."""
        raw = {
            "tokens": [
                {"outcome": "Maybe", "token_id": "maybe-token"},
                {"outcome": "Yes", "token_id": "yes-token"},
            ]
        }
        result = PolymarketClient._extract_token_ids(raw)
        assert result["yes"] == "yes-token"
        assert result["no"] == ""

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_resolve_tokens_api_returns_empty(self, mock_ensure: MagicMock) -> None:
        """When API returns no tokens at all, result should have empty strings."""
        mock_clob = MagicMock()
        mock_clob.get_market.return_value = {}
        mock_ensure.return_value = mock_clob

        client = PolymarketClient()
        client._client = mock_clob
        result = client.resolve_token_ids("0xempty")

        assert result["yes"] == ""
        assert result["no"] == ""

    def test_parse_market_outcome_prices_string_json(self) -> None:
        """outcomePrices as a JSON string should be parsed correctly."""
        raw = {
            "condition_id": "0xjson_prices",
            "question": "JSON prices test",
            "outcomePrices": '[0.65, 0.35]',
            "volume": 1000,
            "liquidity": 500,
        }
        m = PolymarketClient._parse_market(raw)
        assert m is not None
        assert m.yes_price == pytest.approx(0.65)
        assert m.no_price == pytest.approx(0.35)


# ===========================================================================
# Tests — place_order_async()
# ===========================================================================


class TestPlaceOrderAsync:
    """Test that place_order_async delegates to the synchronous place_order."""

    async def test_place_order_async_calls_place_order(self) -> None:
        """place_order_async should delegate to place_order via run_in_executor."""
        client = PolymarketClient(private_key="0xtest")
        expected_response = {"status": "ok", "order_id": "ord-123"}

        with patch.object(client, "place_order", return_value=expected_response) as mock_place:
            order = Order(
                market_id="token-btc-yes",
                side=Side.BUY,
                price=Decimal("0.55"),
                quantity=Decimal("25"),
                strategy="sub_dollar",
            )
            result = await client.place_order_async(order)

        mock_place.assert_called_once_with(order)
        assert result == expected_response

    async def test_place_order_async_propagates_exception(self) -> None:
        """Exceptions from place_order should propagate through the async wrapper."""
        client = PolymarketClient(private_key="0xtest")

        with patch.object(
            client, "place_order", side_effect=RuntimeError("Order placement failed")
        ):
            order = Order(
                market_id="token-fail",
                side=Side.BUY,
                price=Decimal("0.50"),
                quantity=Decimal("10"),
            )
            with pytest.raises(RuntimeError, match="Order placement failed"):
                await client.place_order_async(order)

    async def test_place_order_async_correct_order_data(self) -> None:
        """Verify the order fields are passed through correctly."""
        client = PolymarketClient(private_key="0xtest")
        captured_orders: list[Order] = []

        def _capture_order(order: Order) -> dict:
            captured_orders.append(order)
            return {"status": "ok"}

        with patch.object(client, "place_order", side_effect=_capture_order):
            order = Order(
                market_id="0x_election_yes",
                side=Side.BUY,
                price=Decimal("0.62"),
                quantity=Decimal("50"),
                strategy="ai_arb",
            )
            await client.place_order_async(order)

        assert len(captured_orders) == 1
        assert captured_orders[0].market_id == "0x_election_yes"
        assert captured_orders[0].side == Side.BUY
        assert captured_orders[0].price == Decimal("0.62")
        assert captured_orders[0].quantity == Decimal("50")


# ===========================================================================
# Tests — cancel_order_async() error handling
# ===========================================================================


class TestCancelOrderAsync:
    """Test cancel_order_async error handling and delegation."""

    async def test_cancel_order_async_success(self) -> None:
        """Successful cancellation returns the expected response."""
        client = PolymarketClient(private_key="0xtest")

        with patch.object(
            client, "cancel_order", return_value={"status": "cancelled"}
        ) as mock_cancel:
            result = await client.cancel_order_async("order-abc-123")

        mock_cancel.assert_called_once_with("order-abc-123")
        assert result["status"] == "cancelled"

    async def test_cancel_order_async_propagates_error(self) -> None:
        """RuntimeError from cancel_order propagates through async wrapper."""
        client = PolymarketClient(private_key="0xtest")

        with patch.object(
            client, "cancel_order", side_effect=RuntimeError("Cancel failed — order not found")
        ), pytest.raises(RuntimeError, match="Cancel failed"):
            await client.cancel_order_async("nonexistent-order")

    async def test_cancel_order_async_connection_error(self) -> None:
        """ConnectionError during cancellation should propagate."""
        client = PolymarketClient(private_key="0xtest")

        with patch.object(
            client, "cancel_order", side_effect=ConnectionError("API unreachable")
        ), pytest.raises(ConnectionError, match="API unreachable"):
            await client.cancel_order_async("order-xyz")

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_cancel_order_sync_success(self, mock_ensure: MagicMock) -> None:
        """Synchronous cancel_order returns the response from the CLOB client."""
        mock_clob = MagicMock()
        mock_clob.cancel.return_value = {"status": "cancelled", "order_id": "ord-99"}
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xkey")
        client._client = mock_clob
        client._authenticated = True  # Skip auth

        result = client.cancel_order("ord-99")
        assert result["status"] == "cancelled"
        mock_clob.cancel.assert_called_once_with("ord-99")

    @patch("python.data.polymarket_api.PolymarketClient._ensure_client")
    def test_cancel_order_sync_nondict_response(self, mock_ensure: MagicMock) -> None:
        """When cancel returns a non-dict, it should be wrapped."""
        mock_clob = MagicMock()
        mock_clob.cancel.return_value = "ok"  # Non-dict response
        mock_ensure.return_value = mock_clob

        client = PolymarketClient(private_key="0xkey")
        client._client = mock_clob
        client._authenticated = True

        result = client.cancel_order("ord-100")
        assert result == {"status": "cancelled"}


# ===========================================================================
# Tests — resolve_token_ids_async
# ===========================================================================


class TestResolveTokenIdsAsync:
    """Test the async wrapper for token ID resolution."""

    async def test_resolve_token_ids_async_delegates(self) -> None:
        """resolve_token_ids_async should delegate to resolve_token_ids."""
        client = PolymarketClient()
        expected = {"yes": "yes-async-token", "no": "no-async-token"}

        with patch.object(client, "resolve_token_ids", return_value=expected):
            result = await client.resolve_token_ids_async("0xcondition_async")

        assert result == expected

    async def test_resolve_token_ids_async_caching(self) -> None:
        """Caching should work through the async path."""
        client = PolymarketClient()
        # Pre-populate cache
        client._token_cache["0xcached"] = {"yes": "cached-yes", "no": "cached-no"}

        result = await client.resolve_token_ids_async("0xcached")
        assert result["yes"] == "cached-yes"
        assert result["no"] == "cached-no"
