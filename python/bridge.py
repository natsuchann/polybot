"""Redis pub/sub bridge between Rust data pipeline and Python strategies."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import orjson
import redis.asyncio as aioredis
import structlog

if TYPE_CHECKING:
    from collections.abc import Callable

logger = structlog.get_logger()

CHANNELS = {
    "polybot:orderbook": "orderbook",
    "polybot:trades": "trades",
    "polybot:prices": "prices",
    "polybot:binance": "binance",
}

ORDER_CHANNEL = "polybot:orders"


class RedisBridge:
    """Async Redis pub/sub bridge."""

    def __init__(self, redis_url: str = "redis://localhost:6379") -> None:
        self._redis_url = redis_url
        self._redis: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None
        self._handlers: dict[str, list[Callable]] = {v: [] for v in CHANNELS.values()}
        self._running = False

    async def connect(self) -> None:
        self._redis = aioredis.from_url(self._redis_url, decode_responses=False)
        await self._redis.ping()
        logger.info("redis_bridge.connected", url=self._redis_url)

    def on(self, event: str, handler: Callable) -> None:
        """Register a handler for an event type."""
        if event in self._handlers:
            self._handlers[event].append(handler)

    async def publish_order(self, order_data: dict[str, Any]) -> None:
        """Publish a trading decision back to Rust."""
        if self._redis:
            await self._redis.publish(ORDER_CHANNEL, orjson.dumps(order_data))
            logger.debug("redis_bridge.order_published", data=order_data)

    async def publish_cancel_all(self) -> None:
        """Publish a cancel-all-orders command to the Rust execution engine."""
        if self._redis:
            payload: dict[str, Any] = {"action": "cancel_all"}
            await self._redis.publish(ORDER_CHANNEL, orjson.dumps(payload))
            logger.info("redis_bridge.cancel_all_published")

    async def start(self) -> None:
        """Start listening to all channels."""
        if not self._redis:
            await self.connect()

        self._pubsub = self._redis.pubsub()
        await self._pubsub.subscribe(*CHANNELS.keys())
        self._running = True
        logger.info("redis_bridge.subscribed", channels=list(CHANNELS.keys()))

        while self._running:
            try:
                message = await self._pubsub.get_message(
                    ignore_subscribe_messages=True, timeout=1.0
                )
                if message and message["type"] == "message":
                    channel = message["channel"]
                    if isinstance(channel, bytes):
                        channel = channel.decode()
                    event_type = CHANNELS.get(channel, "unknown")
                    data = orjson.loads(message["data"])

                    for handler in self._handlers.get(event_type, []):
                        try:
                            result = handler(data)
                            if asyncio.iscoroutine(result):
                                await result
                        except Exception:
                            logger.exception("redis_bridge.handler_error", event=event_type)
            except Exception:
                logger.exception("redis_bridge.listen_error")
                await asyncio.sleep(1)

    async def stop(self) -> None:
        self._running = False
        if self._pubsub:
            await self._pubsub.unsubscribe()
            await self._pubsub.close()
        if self._redis:
            await self._redis.close()
        logger.info("redis_bridge.stopped")
