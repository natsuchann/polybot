"""Tests for bot HTTP endpoints (health check and metrics).

Verifies that the HTTP handler endpoints return correct data:
- /health returns correct JSON structure
- /metrics returns Prometheus text format
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from python.models import (
    CircuitAction,
    Position,
    Side,
)
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bot():
    """Create a Polybot-like object with mocked internals for HTTP testing."""
    from python.bot import Polybot

    bot = Polybot.__new__(Polybot)
    bot.config = {
        "trading": {"mode": "paper", "max_exposure_usd": 2000},
        "redis": {"url": "redis://localhost:6379"},
        "risk": {},
        "strategies": {},
        "monitoring": {"health_check_port": 8080},
    }
    bot.mode = "paper"
    bot.bridge = MagicMock()
    bot.circuit_breaker = CircuitBreaker(
        CircuitBreakerConfig(pause_after_losses=3, halt_after_losses=5)
    )
    bot.exposure = ExposureManager(
        total_limit=Decimal("2000"),
        per_strategy_limit=Decimal("1000"),
    )
    bot.strategies = {"sub_dollar": MagicMock(), "ai_arb": MagicMock()}
    bot._markets = {}
    bot._positions = {}
    bot._trades = []
    bot._realized_pnl = Decimal("0")
    bot._realized_pnl_by_strategy = {}
    bot._positions_by_strategy = {}
    bot._cb_state = CircuitAction.CONTINUE
    bot._cb_lock = asyncio.Lock()
    bot._app = None
    bot._running = True
    return bot


def _build_app(bot) -> web.Application:
    app = web.Application()
    app.router.add_get("/health", bot._health_handler)
    app.router.add_get("/metrics", bot._metrics_handler)
    return app


# ===========================================================================
# Tests — /health endpoint
# ===========================================================================


class TestHealthEndpoint:
    async def test_health_returns_json(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            assert resp.status == 200
            assert resp.content_type == "application/json"

    async def test_health_contains_required_fields(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()

            assert "status" in data
            assert "mode" in data
            assert "strategies" in data
            assert "exposure" in data
            assert "positions" in data
            assert "realized_pnl" in data
            assert "unrealized_pnl" in data
            assert "circuit_breaker" in data

    async def test_health_status_healthy(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert data["status"] == "healthy"

    async def test_health_mode_matches_config(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert data["mode"] == "paper"

    async def test_health_strategies_listed(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert isinstance(data["strategies"], list)
            assert "sub_dollar" in data["strategies"]
            assert "ai_arb" in data["strategies"]

    async def test_health_with_open_positions(self) -> None:
        bot = _make_bot()
        bot._positions = {
            "sub_dollar:0x_btc": Position(
                market_id="0x_btc",
                quantity=Decimal("50"),
                avg_entry_price=Decimal("0.45"),
                unrealized_pnl=Decimal("2.50"),
                side=Side.BUY,
            ),
            "ai_arb:0x_election": Position(
                market_id="0x_election",
                quantity=Decimal("30"),
                avg_entry_price=Decimal("0.60"),
                unrealized_pnl=Decimal("-1.20"),
                side=Side.BUY,
            ),
        }

        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert data["positions"] == 2
            assert float(data["unrealized_pnl"]) == pytest.approx(1.30)

    async def test_health_circuit_breaker_state(self) -> None:
        bot = _make_bot()
        bot._cb_state = CircuitAction.PAUSE

        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert data["circuit_breaker"] == "pause"

    async def test_health_realized_pnl_string(self) -> None:
        bot = _make_bot()
        bot._realized_pnl = Decimal("42.50")

        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/health")
            data = await resp.json()
            assert data["realized_pnl"] == "42.50"


# ===========================================================================
# Tests — /metrics endpoint
# ===========================================================================


class TestMetricsEndpoint:
    async def test_metrics_returns_200(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/metrics")
            assert resp.status == 200

    async def test_metrics_content_type(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/metrics")
            assert "text/plain" in resp.content_type

    async def test_metrics_contains_polybot_metrics(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/metrics")
            text = await resp.text()
            assert "polybot_orders_total" in text or "polybot_pnl_total" in text
            assert "# HELP" in text or "# TYPE" in text

    async def test_metrics_is_valid_prometheus_format(self) -> None:
        bot = _make_bot()
        app = _build_app(bot)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/metrics")
            text = await resp.text()
            for line in text.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                assert (
                    line.startswith("#") or line[0].isalpha() or line[0] == "_"
                ), f"Invalid prometheus line: {line}"
