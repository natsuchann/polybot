"""Integration tests for the Redis bridge — pub/sub round-trip.

Uses MockRedis from conftest to test publish/subscribe without
a running Redis server.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import orjson
import pytest

from python.bridge import CHANNELS, ORDER_CHANNEL, RedisBridge

pytestmark = pytest.mark.integration


# ===========================================================================
# Tests — Pub/sub round-trip
# ===========================================================================


class TestRedisBridgeRoundTrip:
    """Publish an order, verify it arrives via subscriber."""

    async def test_publish_order_round_trip(self, mock_redis: MagicMock) -> None:
        """Publish an order via the bridge and verify it was sent to Redis."""
        bridge = RedisBridge(redis_url="redis://localhost:6379")
        bridge._redis = mock_redis

        order_data = {
            "market_id": "0x001",
            "side": "buy",
            "price": "0.55",
            "quantity": "10",
            "strategy": "ai_arb",
        }
        await bridge.publish_order(order_data)

        # Verify the message was published to the correct channel
        assert len(mock_redis.published_messages) == 1
        channel, raw_data = mock_redis.published_messages[0]
        assert channel == ORDER_CHANNEL

        # Verify the data round-trips through orjson
        decoded = orjson.loads(raw_data)
        assert decoded["market_id"] == "0x001"
        assert decoded["side"] == "buy"
        assert decoded["price"] == "0.55"

    async def test_multiple_orders_published(self, mock_redis: MagicMock) -> None:
        bridge = RedisBridge()
        bridge._redis = mock_redis

        for i in range(5):
            await bridge.publish_order({"market_id": f"mkt-{i}", "side": "buy"})

        assert len(mock_redis.published_messages) == 5

    async def test_publish_without_connection_is_noop(self) -> None:
        """Publishing without a Redis connection should silently do nothing."""
        bridge = RedisBridge()
        # _redis is None by default
        await bridge.publish_order({"market_id": "test"})
        # No exception raised


# ===========================================================================
# Tests — Handler registration and dispatch
# ===========================================================================


class TestHandlerDispatch:
    def test_register_handler(self) -> None:
        bridge = RedisBridge()
        handler = MagicMock()
        bridge.on("orderbook", handler)
        assert handler in bridge._handlers["orderbook"]

    def test_register_unknown_event_ignored(self) -> None:
        bridge = RedisBridge()
        handler = MagicMock()
        bridge.on("nonexistent_event", handler)
        # Should not crash, handler just not registered anywhere

    def test_multiple_handlers_same_event(self) -> None:
        bridge = RedisBridge()
        h1 = MagicMock()
        h2 = MagicMock()
        bridge.on("prices", h1)
        bridge.on("prices", h2)
        assert len(bridge._handlers["prices"]) == 2


# ===========================================================================
# Tests — Message processing loop
# ===========================================================================


class TestMessageProcessing:
    async def test_message_dispatched_to_handler(self, mock_redis: MagicMock) -> None:
        """Inject a message into mock PubSub and verify handler receives it."""
        bridge = RedisBridge()
        bridge._redis = mock_redis

        received = []

        async def handler(data: dict) -> None:
            received.append(data)

        bridge.on("orderbook", handler)

        # Inject a message into the mock PubSub
        pubsub = mock_redis.pubsub()
        orderbook_data = {"market_id": "0x001", "bids": [], "asks": []}
        pubsub.inject_message("polybot:orderbook", orjson.dumps(orderbook_data))

        # Set up the bridge's pubsub
        bridge._pubsub = pubsub
        bridge._running = True

        # Process one message then stop
        message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
        if message and message["type"] == "message":
            channel = message["channel"]
            if isinstance(channel, bytes):
                channel = channel.decode()
            event_type = CHANNELS.get(channel, "unknown")
            data = orjson.loads(message["data"])
            for h in bridge._handlers.get(event_type, []):
                result = h(data)
                if asyncio.iscoroutine(result):
                    await result

        assert len(received) == 1
        assert received[0]["market_id"] == "0x001"

    async def test_price_update_dispatched(self, mock_redis: MagicMock) -> None:
        bridge = RedisBridge()
        bridge._redis = mock_redis

        received = []
        bridge.on("prices", lambda data: received.append(data))

        pubsub = mock_redis.pubsub()
        price_data = {"market_id": "0x002", "yes_price": 0.65, "no_price": 0.35}
        pubsub.inject_message("polybot:prices", orjson.dumps(price_data))

        bridge._pubsub = pubsub
        message = await pubsub.get_message(ignore_subscribe_messages=True)
        if message:
            channel = message["channel"].decode() if isinstance(message["channel"], bytes) else message["channel"]
            event_type = CHANNELS.get(channel)
            if event_type:
                data = orjson.loads(message["data"])
                for h in bridge._handlers.get(event_type, []):
                    h(data)

        assert len(received) == 1
        assert received[0]["yes_price"] == 0.65


# ===========================================================================
# Tests — Connect / disconnect lifecycle
# ===========================================================================


class TestBridgeLifecycle:
    async def test_stop_sets_running_false(self, mock_redis: MagicMock) -> None:
        bridge = RedisBridge()
        bridge._redis = mock_redis
        bridge._pubsub = mock_redis.pubsub()
        bridge._running = True

        await bridge.stop()
        assert bridge._running is False

    async def test_channel_mapping_correct(self) -> None:
        """Verify that CHANNELS maps Redis channel names to event types."""
        assert CHANNELS["polybot:orderbook"] == "orderbook"
        assert CHANNELS["polybot:trades"] == "trades"
        assert CHANNELS["polybot:prices"] == "prices"
        assert CHANNELS["polybot:binance"] == "binance"
        assert ORDER_CHANNEL == "polybot:orders"
