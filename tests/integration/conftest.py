"""Shared fixtures for integration tests.

Provides mock Redis, sample market data, and common setup used across
integration tests.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from python.models import (
    Market,
    Order,
    Orderbook,
    OrderbookLevel,
    Side,
    Signal,
    SignalDirection,
)

# ---------------------------------------------------------------------------
# Mock Redis
# ---------------------------------------------------------------------------


class MockPubSub:
    """In-memory pub/sub that mimics redis.asyncio.client.PubSub."""

    def __init__(self) -> None:
        self._subscriptions: set[str] = set()
        self._messages: list[dict[str, Any]] = []
        self._idx = 0

    async def subscribe(self, *channels: str) -> None:
        self._subscriptions.update(channels)

    async def unsubscribe(self, *channels: str) -> None:
        if channels:
            self._subscriptions -= set(channels)
        else:
            self._subscriptions.clear()

    async def close(self) -> None:
        self._subscriptions.clear()

    def inject_message(self, channel: str, data: bytes) -> None:
        """Inject a message for tests to consume."""
        self._messages.append(
            {"type": "message", "channel": channel.encode(), "data": data}
        )

    async def get_message(
        self, ignore_subscribe_messages: bool = True, timeout: float = 1.0
    ) -> dict | None:
        if self._idx < len(self._messages):
            msg = self._messages[self._idx]
            self._idx += 1
            return msg
        return None


class MockRedis:
    """In-memory Redis that supports basic pub/sub and key-value ops."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
        self._published: list[tuple[str, bytes]] = []
        self._pubsub = MockPubSub()

    async def ping(self) -> bool:
        return True

    async def publish(self, channel: str, data: bytes) -> int:
        self._published.append((channel, data))
        return 1

    def pubsub(self) -> MockPubSub:
        return self._pubsub

    async def close(self) -> None:
        pass

    # For assertion in tests
    @property
    def published_messages(self) -> list[tuple[str, bytes]]:
        return self._published


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_redis() -> MockRedis:
    return MockRedis()


@pytest.fixture
def sample_markets() -> list[Market]:
    """Return a diverse set of sample markets matching Polymarket data shapes."""
    return [
        Market(
            market_id="0x001_election",
            question="Will candidate X win the 2024 election?",
            yes_price=0.62,
            no_price=0.38,
            volume=500_000.0,
            liquidity=120_000.0,
            category="Politics",
            platform="polymarket",
        ),
        Market(
            market_id="0x002_btc_100k",
            question="Will BTC exceed $100k by December 2025?",
            yes_price=0.45,
            no_price=0.55,
            volume=800_000.0,
            liquidity=200_000.0,
            category="Crypto",
            platform="polymarket",
        ),
        Market(
            market_id="0x003_fed_rate",
            question="Will the Fed cut rates at the next meeting?",
            yes_price=0.30,
            no_price=0.70,
            volume=200_000.0,
            liquidity=80_000.0,
            category="Economics",
            platform="polymarket",
        ),
        Market(
            market_id="0x004_oscars",
            question="Will Film A win Best Picture?",
            yes_price=0.15,
            no_price=0.85,
            volume=50_000.0,
            liquidity=15_000.0,
            category="Pop Culture",
            platform="polymarket",
        ),
        Market(
            market_id="0x005_arb_target",
            question="Sub-dollar arb target",
            yes_price=0.30,
            no_price=0.30,
            volume=10_000.0,
            liquidity=5_000.0,
            category="Crypto",
            platform="polymarket",
        ),
    ]


@pytest.fixture
def sample_orderbook() -> Orderbook:
    """Realistic orderbook with bid-ask spread."""
    return Orderbook(
        market_id="0x001_election",
        bids=[
            OrderbookLevel(price=Decimal("0.61"), quantity=Decimal("500")),
            OrderbookLevel(price=Decimal("0.60"), quantity=Decimal("1000")),
            OrderbookLevel(price=Decimal("0.59"), quantity=Decimal("750")),
        ],
        asks=[
            OrderbookLevel(price=Decimal("0.63"), quantity=Decimal("400")),
            OrderbookLevel(price=Decimal("0.64"), quantity=Decimal("800")),
            OrderbookLevel(price=Decimal("0.65"), quantity=Decimal("600")),
        ],
    )


@pytest.fixture
def sample_signal() -> Signal:
    """A typical trading signal."""
    return Signal(
        direction=SignalDirection.LONG,
        strength=0.75,
        price=Decimal("0.45"),
        quantity=Decimal("20"),
        market_id="0x002_btc_100k",
        strategy="ai_arb",
    )


@pytest.fixture
def sample_order() -> Order:
    """A typical paper order."""
    return Order(
        market_id="0x002_btc_100k",
        side=Side.BUY,
        price=Decimal("0.45"),
        quantity=Decimal("20"),
        strategy="ai_arb",
    )
