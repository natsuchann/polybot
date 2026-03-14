"""Polybot — main bot orchestrator."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tomllib
from decimal import Decimal
from typing import TYPE_CHECKING

import structlog
from aiohttp import web
from dotenv import load_dotenv
from prometheus_client import Counter, Gauge, Histogram, generate_latest

from python.bridge import RedisBridge
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager
from python.strategy.correlation import CorrelationStrategy
from python.strategy.late_window import LateWindowStrategy
from python.strategy.market_maker import MarketMakerStrategy
from python.strategy.sub_dollar import SubDollarStrategy

if TYPE_CHECKING:
    from python.models import Market

logger = structlog.get_logger()

# --- Prometheus metrics ---
ORDERS_TOTAL = Counter("polybot_orders_total", "Total orders placed", ["strategy", "side"])
PNL_GAUGE = Gauge("polybot_pnl_total", "Total PnL in USD")
EXPOSURE_GAUGE = Gauge("polybot_exposure_usd", "Current exposure in USD")
ORDER_LATENCY = Histogram("polybot_order_latency_seconds", "Order placement latency")


class Polybot:
    """Main bot orchestrator — ties strategies, risk, and data together."""

    def __init__(self, config_path: str = "config/base.toml") -> None:
        load_dotenv()
        self.config = self._load_config(config_path)
        self.bridge = RedisBridge(
            redis_url=os.getenv(
                "REDIS_URL", self.config.get("redis", {}).get("url", "redis://localhost:6379")
            )
        )

        # Risk management
        risk_cfg = self.config.get("risk", {})
        self.circuit_breaker = CircuitBreaker(
            CircuitBreakerConfig(
                pause_after_losses=risk_cfg.get("circuit_breaker_consecutive_losses", 3),
                daily_loss_limit=Decimal(str(risk_cfg.get("circuit_breaker_daily_loss_pct", -15))),
            )
        )
        self.exposure = ExposureManager(
            total_limit=Decimal(str(self.config["trading"].get("max_exposure_usd", 2000))),
        )

        # Strategies (initialized based on config)
        self.strategies: dict[str, any] = {}
        self._init_strategies()

        # State
        self._markets: dict[str, Market] = {}
        self._running = False
        self._app: web.Application | None = None

    def _load_config(self, path: str) -> dict:
        with open("config/base.toml", "rb") as f:
            base = tomllib.load(f)
        if os.path.exists(path) and path != "config/base.toml":
            with open(path, "rb") as f:
                override = tomllib.load(f)
            # Simple merge
            for k, v in override.items():
                if isinstance(v, dict) and k in base:
                    base[k].update(v)
                else:
                    base[k] = v
        return base

    def _init_strategies(self) -> None:
        strats = self.config.get("strategies", {})

        if strats.get("sub_dollar", {}).get("enabled", False):
            self.strategies["sub_dollar"] = SubDollarStrategy()

        if strats.get("correlation", {}).get("enabled", False):
            self.strategies["correlation"] = CorrelationStrategy()

        if strats.get("market_maker", {}).get("enabled", False):
            self.strategies["market_maker"] = MarketMakerStrategy()

        if strats.get("late_window", {}).get("enabled", False):
            self.strategies["late_window"] = LateWindowStrategy()

        logger.info("bot.strategies_loaded", strategies=list(self.strategies.keys()))

    async def _handle_orderbook(self, data: dict) -> None:
        """Process orderbook update from Rust via Redis."""
        market_id = data.get("market_id", "")
        logger.debug("bot.orderbook_update", market_id=market_id)
        # Route to market maker strategy if enabled
        if "market_maker" in self.strategies:
            # Strategy would generate quotes here
            pass

    async def _handle_prices(self, data: dict) -> None:
        """Process price update."""
        # Update internal market state
        market_id = data.get("market_id", "")
        if market_id in self._markets:
            self._markets[market_id].yes_price = data.get("yes_price", 0.5)
            self._markets[market_id].no_price = data.get("no_price", 0.5)

    # --- Health check & metrics server ---

    async def _health_handler(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "healthy",
                "mode": self.config["trading"].get("mode", "paper"),
                "strategies": list(self.strategies.keys()),
                "exposure": str(self.exposure.get_total()),
            }
        )

    async def _metrics_handler(self, request: web.Request) -> web.Response:
        return web.Response(body=generate_latest(), content_type="text/plain")

    async def _start_http(self) -> None:
        self._app = web.Application()
        self._app.router.add_get("/health", self._health_handler)
        self._app.router.add_get("/metrics", self._metrics_handler)
        port = self.config.get("monitoring", {}).get("health_check_port", 8080)
        runner = web.AppRunner(self._app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        logger.info("bot.http_started", port=port)

    # --- Main lifecycle ---

    async def start(self) -> None:
        """Start the bot."""
        mode = self.config["trading"].get("mode", "paper")
        logger.info("bot.starting", mode=mode, strategies=list(self.strategies.keys()))

        # Connect Redis bridge
        await self.bridge.connect()
        self.bridge.on("orderbook", self._handle_orderbook)
        self.bridge.on("prices", self._handle_prices)

        # Start HTTP server
        await self._start_http()

        # Start listening
        self._running = True

        if mode == "paper":
            logger.info("bot.paper_mode", msg="Running in paper trading mode — no real orders")

        await self.bridge.start()

    async def stop(self) -> None:
        self._running = False
        await self.bridge.stop()
        logger.info("bot.stopped")


async def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/base.toml"
    bot = Polybot(config_path=config_path)

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:  # noqa: SIM105
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.stop()))
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        await bot.start()
    except KeyboardInterrupt:
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
