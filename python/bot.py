"""Polybot — main bot orchestrator."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
import tomllib
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
from aiohttp import web
from dotenv import load_dotenv
from prometheus_client import Counter, Gauge, Histogram, generate_latest

from python.alerting import AlertManager
from python.bridge import RedisBridge
from python.models import (
    CircuitAction,
    Market,
    Order,
    OrderType,
    Position,
    Side,
    Signal,
    SignalDirection,
    Trade,
)
from python.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from python.risk.exposure import ExposureManager
from python.risk.reconciliation import PositionReconciler
from python.strategy.correlation import CorrelationStrategy
from python.strategy.late_window import LateWindowStrategy
from python.strategy.market_maker import MarketMakerStrategy
from python.strategy.sub_dollar import SubDollarStrategy

logger = structlog.get_logger()

# --- Prometheus metrics ---
ORDERS_TOTAL = Counter("polybot_orders_total", "Total orders placed", ["strategy", "side"])
SIGNALS_TOTAL = Counter(
    "polybot_signals_total", "Total signals generated", ["strategy", "direction"]
)
ERRORS_TOTAL = Counter("polybot_errors_total", "Total errors", ["component"])
PNL_GAUGE = Gauge("polybot_pnl_total", "Total PnL in USD")
PNL_STRATEGY_GAUGE = Gauge("polybot_pnl_strategy", "PnL per strategy", ["strategy"])
EXPOSURE_GAUGE = Gauge("polybot_exposure_usd", "Current exposure in USD")
STRATEGY_EXPOSURE_GAUGE = Gauge(
    "polybot_strategy_exposure", "Exposure per strategy", ["strategy"]
)
ACTIVE_POSITIONS_GAUGE = Gauge("polybot_active_positions", "Number of active positions")
CONSECUTIVE_LOSSES_GAUGE = Gauge("polybot_consecutive_losses", "Consecutive loss count")
CIRCUIT_BREAKER_STATE = Gauge(
    "polybot_circuit_breaker_state",
    "Circuit breaker state (0=trading,1=paused,2=halted)",
)
ORDER_LATENCY = Histogram("polybot_order_latency_seconds", "Order placement latency")

# Circuit action → numeric state for the Prometheus gauge
_CB_STATE_MAP: dict[CircuitAction, int] = {
    CircuitAction.CONTINUE: 0,
    CircuitAction.PAUSE: 1,
    CircuitAction.HALT: 2,
    CircuitAction.SHUTDOWN: 2,
}


class Polybot:
    """Main bot orchestrator — ties strategies, risk, and data together."""

    def __init__(self, config_path: str = "config/base.toml") -> None:
        load_dotenv()
        self.config = self._load_config(config_path)
        self.mode: str = self.config["trading"].get("mode", "paper")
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
                daily_loss_limit=Decimal(
                    str(risk_cfg.get("circuit_breaker_daily_loss_pct", -15))
                ),
            )
        )
        self.exposure = ExposureManager(
            total_limit=Decimal(str(self.config["trading"].get("max_exposure_usd", 2000))),
        )

        # Reconciliation
        self.reconciler = PositionReconciler()
        self._reconciliation_interval: int = risk_cfg.get("reconciliation_interval_s", 60)

        # Strategies (initialized based on config)
        self.strategies: dict[str, Any] = {}
        self._init_strategies()

        # State
        self._markets: dict[str, Market] = {}
        self._running = False
        self._app: web.Application | None = None
        self._killed = False

        # Positions & P&L tracking — keyed by "<strategy>:<market_id>"
        self._positions: dict[str, Position] = {}
        self._trades: list[Trade] = []
        self._realized_pnl: Decimal = Decimal("0")
        self._realized_pnl_by_strategy: dict[str, Decimal] = {}
        self._positions_by_strategy: dict[str, set[str]] = {}

        # Track the last circuit breaker action to avoid redundant log noise
        self._cb_state: CircuitAction = CircuitAction.CONTINUE
        self._cb_lock = asyncio.Lock()

        # Alerting (Discord / Telegram)
        self.alerts = AlertManager(
            discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", ""),
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
        )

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

    # ------------------------------------------------------------------
    # Position helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _position_key(strategy: str, market_id: str) -> str:
        return f"{strategy}:{market_id}"

    def _get_or_create_position(self, strategy: str, market_id: str) -> Position:
        key = self._position_key(strategy, market_id)
        if key not in self._positions:
            self._positions[key] = Position(market_id=market_id, side=Side.BUY)
            self._positions_by_strategy.setdefault(strategy, set()).add(key)
        return self._positions[key]

    # ------------------------------------------------------------------
    # Execution pipeline
    # ------------------------------------------------------------------

    async def _execute_signal(self, signal: Signal) -> None:
        """Full execution pipeline: signal -> risk checks -> order -> fill -> position update."""
        strategy = signal.strategy
        log = logger.bind(strategy=strategy, market_id=signal.market_id)

        SIGNALS_TOTAL.labels(strategy=strategy, direction=signal.direction.value).inc()

        # 1. Circuit breaker pre-check — block if we're paused/halted
        if self._cb_state in (CircuitAction.HALT, CircuitAction.SHUTDOWN):
            log.warning(
                "bot.signal_blocked",
                reason="circuit_breaker",
                state=self._cb_state.value,
            )
            ERRORS_TOTAL.labels(component="circuit_breaker").inc()
            return

        if self._cb_state == CircuitAction.PAUSE:
            log.info("bot.signal_skipped", reason="circuit_breaker_paused")
            return

        # 2. Exposure check
        order_value = signal.price * signal.quantity
        if not self.exposure.can_trade(strategy, order_value):
            log.warning(
                "bot.signal_blocked",
                reason="exposure_limit",
                order_value=str(order_value),
                total_exposure=str(self.exposure.get_total()),
            )
            ERRORS_TOTAL.labels(component="exposure").inc()
            return

        # 3. Build order from signal
        if signal.direction == SignalDirection.FLAT:
            log.debug("bot.flat_signal_ignored")
            return

        side = Side.BUY if signal.direction == SignalDirection.LONG else Side.SELL
        order = Order(
            market_id=signal.market_id,
            side=side,
            price=signal.price,
            quantity=signal.quantity,
            order_type=OrderType.LIMIT,
            strategy=strategy,
            metadata=signal.metadata.copy(),
        )

        # 4. Place / simulate the order
        t0 = time.monotonic()
        try:
            if self.mode == "paper":
                await self._paper_fill(order, log)
            else:
                await self._live_order(order, log)
        except Exception:
            log.exception("bot.order_error")
            ERRORS_TOTAL.labels(component="execution").inc()
            return
        finally:
            ORDER_LATENCY.observe(time.monotonic() - t0)

        ORDERS_TOTAL.labels(strategy=strategy, side=side.value).inc()

    async def _paper_fill(self, order: Order, log: Any) -> None:
        """Simulate an immediate fill at the order price (paper mode)."""
        fill_price = order.price
        fill_qty = order.quantity

        trade = Trade(
            market_id=order.market_id,
            side=order.side,
            price=fill_price,
            quantity=fill_qty,
            fee=self._estimate_fee(fill_price, fill_qty),
            strategy=order.strategy,
        )
        self._trades.append(trade)

        log.info(
            "bot.paper_fill",
            side=order.side.value,
            price=str(fill_price),
            qty=str(fill_qty),
            fee=str(trade.fee),
        )

        self._update_position(trade)
        self._update_metrics()

    async def _live_order(self, order: Order, log: Any) -> None:
        """Publish the order to the Rust execution engine via Redis."""
        order_data = {
            "id": str(uuid.uuid4()),
            "market_id": order.market_id,
            "side": order.side.value,
            "price": str(order.price),
            "quantity": str(order.quantity),
            "order_type": order.order_type.value,
            "strategy": order.strategy,
            "timestamp": datetime.now(tz=UTC).isoformat(),
        }
        await self.bridge.publish_order(order_data)
        log.info(
            "bot.order_published",
            side=order.side.value,
            price=str(order.price),
            qty=str(order.quantity),
        )

    def _update_position(self, trade: Trade) -> None:
        """Update in-memory position and P&L tracking after a fill."""
        key = self._position_key(trade.strategy, trade.market_id)
        pos = self._get_or_create_position(trade.strategy, trade.market_id)

        signed_qty = trade.quantity if trade.side == Side.BUY else -trade.quantity
        old_qty = pos.quantity
        new_qty = old_qty + signed_qty

        if old_qty == Decimal("0"):
            # Opening a fresh position
            pos.avg_entry_price = trade.price
            pos.side = trade.side
        elif (old_qty > 0 and signed_qty > 0) or (old_qty < 0 and signed_qty < 0):
            # Adding to an existing position — update weighted average entry
            total_cost = pos.avg_entry_price * abs(old_qty) + trade.price * abs(signed_qty)
            pos.avg_entry_price = total_cost / (abs(old_qty) + abs(signed_qty))
        else:
            # Reducing or flipping a position — realize P&L on the closed portion
            closed_qty = min(abs(signed_qty), abs(old_qty))
            if old_qty > 0:
                pnl = (trade.price - pos.avg_entry_price) * closed_qty
            else:
                pnl = (pos.avg_entry_price - trade.price) * closed_qty
            pnl -= trade.fee
            pos.realized_pnl += pnl
            self._realized_pnl += pnl
            self._realized_pnl_by_strategy[trade.strategy] = (
                self._realized_pnl_by_strategy.get(trade.strategy, Decimal("0")) + pnl
            )

            # Feed into circuit breaker
            cb_action = self.circuit_breaker.check(pnl)
            if cb_action != self._cb_state:
                prev_state = self._cb_state
                self._cb_state = cb_action
                logger.info("bot.circuit_breaker_state", action=cb_action.value)

                # Alert on circuit breaker state change
                asyncio.ensure_future(
                    self.alerts.notify_circuit_breaker(
                        action=cb_action.value,
                        details=(
                            f"Previous: {prev_state.value}, "
                            f"Daily P&L: {self.circuit_breaker.daily_pnl}, "
                            f"Consecutive losses: {self.circuit_breaker.consecutive_losses}"
                        ),
                    )
                )

                # When transitioning to HALT in live mode, cancel orders
                if (
                    cb_action in (CircuitAction.HALT, CircuitAction.SHUTDOWN)
                    and prev_state not in (CircuitAction.HALT, CircuitAction.SHUTDOWN)
                ):
                    asyncio.ensure_future(self._on_circuit_breaker_halt())

            # If the trade flips the position, reset entry to the new trade price
            if abs(signed_qty) > abs(old_qty):
                pos.avg_entry_price = trade.price
                pos.side = trade.side
            elif new_qty == Decimal("0"):
                pos.avg_entry_price = Decimal("0")

        pos.quantity = new_qty

        # Exposure tracking — update by the dollar delta
        exposure_delta = trade.price * trade.quantity
        if trade.side == Side.SELL:
            exposure_delta = -exposure_delta
        self.exposure.update(trade.strategy, exposure_delta)

        # Remove fully closed positions
        if pos.quantity == Decimal("0"):
            del self._positions[key]
            strategy_keys = self._positions_by_strategy.get(trade.strategy)
            if strategy_keys:
                strategy_keys.discard(key)

        logger.debug(
            "bot.position_updated",
            key=key,
            qty=str(new_qty),
            entry=str(pos.avg_entry_price),
            realized=str(pos.realized_pnl),
        )

    def _update_unrealized_pnl(self) -> None:
        """Recalculate unrealized P&L for all open positions from current market prices."""
        for _key, pos in list(self._positions.items()):
            market = self._markets.get(pos.market_id)
            if market is None:
                continue

            current_price = Decimal(str(market.yes_price))
            if pos.quantity > 0:
                pos.unrealized_pnl = (current_price - pos.avg_entry_price) * pos.quantity
            elif pos.quantity < 0:
                pos.unrealized_pnl = (pos.avg_entry_price - current_price) * abs(pos.quantity)
            else:
                pos.unrealized_pnl = Decimal("0")

    @staticmethod
    def _estimate_fee(price: Decimal, quantity: Decimal) -> Decimal:
        """Polymarket fee formula: fee = quantity * 0.25 * p * (1 - p)^2."""
        p = price
        fee = quantity * Decimal("0.25") * p * (1 - p) ** 2
        return fee.quantize(Decimal("0.000001"))

    def _update_metrics(self) -> None:
        """Push current state to Prometheus gauges."""
        total_unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        total_pnl = self._realized_pnl + total_unrealized
        PNL_GAUGE.set(float(total_pnl))

        for strategy, rpnl in self._realized_pnl_by_strategy.items():
            strategy_keys = self._positions_by_strategy.get(strategy, set())
            strategy_unrealized = sum(
                self._positions[k].unrealized_pnl
                for k in strategy_keys
                if k in self._positions
            )
            PNL_STRATEGY_GAUGE.labels(strategy=strategy).set(float(rpnl + strategy_unrealized))

        EXPOSURE_GAUGE.set(float(self.exposure.get_total()))
        for strat, exp in self.exposure.get_all().items():
            STRATEGY_EXPOSURE_GAUGE.labels(strategy=strat).set(float(exp))

        active = sum(1 for p in self._positions.values() if p.quantity != 0)
        ACTIVE_POSITIONS_GAUGE.set(active)
        CONSECUTIVE_LOSSES_GAUGE.set(self.circuit_breaker.consecutive_losses)
        CIRCUIT_BREAKER_STATE.set(_CB_STATE_MAP.get(self._cb_state, 0))

    # ------------------------------------------------------------------
    # Kill switch
    # ------------------------------------------------------------------

    async def kill(self) -> None:
        """Emergency shutdown — cancel all orders, log positions, halt, and stop."""
        if self._killed:
            return
        self._killed = True

        logger.error("bot.kill_switch_activated")

        # 0. Build positions snapshot early so alert can use it
        positions_snapshot: dict[str, dict[str, str]] = {}
        for key, pos in self._positions.items():
            positions_snapshot[key] = {
                "market_id": pos.market_id,
                "side": pos.side.value,
                "quantity": str(pos.quantity),
                "avg_entry_price": str(pos.avg_entry_price),
                "unrealized_pnl": str(pos.unrealized_pnl),
                "realized_pnl": str(pos.realized_pnl),
            }

        # Send kill switch alert (best-effort, don't block shutdown)
        try:
            await self.alerts.notify_kill_switch("kill_switch", positions_snapshot)
        except Exception:
            logger.exception("bot.kill_alert_error")

        # 1. Cancel all open orders via Redis
        try:
            await self.bridge.publish_cancel_all()
        except Exception:
            logger.exception("bot.kill_cancel_error")

        # 2. Log all current positions
        logger.error(
            "bot.kill_positions",
            positions=positions_snapshot,
            realized_pnl=str(self._realized_pnl),
        )

        # 3. Set circuit breaker to SHUTDOWN
        self._cb_state = CircuitAction.SHUTDOWN
        self.circuit_breaker.force_halt(
            positions=positions_snapshot,
            reason="kill_switch",
        )

        # 4. Stop the bot gracefully
        await self.stop()

    # ------------------------------------------------------------------
    # Circuit breaker live-mode actions
    # ------------------------------------------------------------------

    async def _on_circuit_breaker_halt(self) -> None:
        """Extra actions when the circuit breaker transitions to HALT in live mode."""
        if self.mode != "live":
            return

        try:
            await self.bridge.publish_cancel_all()
        except Exception:
            logger.exception("bot.cb_halt_cancel_error")

        positions_snapshot: dict[str, dict[str, str]] = {}
        for key, pos in self._positions.items():
            positions_snapshot[key] = {
                "market_id": pos.market_id,
                "side": pos.side.value,
                "quantity": str(pos.quantity),
                "avg_entry_price": str(pos.avg_entry_price),
                "unrealized_pnl": str(pos.unrealized_pnl),
                "realized_pnl": str(pos.realized_pnl),
            }

        logger.error(
            "bot.circuit_breaker_halt_live",
            positions=positions_snapshot,
            daily_pnl=str(self.circuit_breaker.daily_pnl),
            consecutive_losses=self.circuit_breaker.consecutive_losses,
        )

    # ------------------------------------------------------------------
    # Position reconciliation
    # ------------------------------------------------------------------

    def _get_local_position_map(self) -> dict[str, Decimal]:
        """Build a market_id -> quantity map from local positions."""
        result: dict[str, Decimal] = {}
        for _key, pos in self._positions.items():
            # Multiple strategies may hold the same market — aggregate
            if pos.market_id in result:
                result[pos.market_id] += pos.quantity
            else:
                result[pos.market_id] = pos.quantity
        return result

    async def run_reconciliation(self, api_positions: dict[str, Decimal]) -> None:
        """Run position reconciliation against API-reported positions."""
        local = self._get_local_position_map()
        result = self.reconciler.reconcile(local, api_positions)
        if not result.is_clean:
            logger.warning(
                "bot.reconciliation_discrepancies",
                count=len(result.discrepancies),
                details=[d.model_dump() for d in result.discrepancies],
            )

    async def _reconciliation_loop(self) -> None:
        """Periodically reconcile positions in live mode."""
        while self._running and self.mode == "live":
            try:
                # In a real deployment this would call the Polymarket API;
                # for now we log a placeholder and skip when no fetcher is
                # configured.
                logger.debug(
                    "bot.reconciliation_tick",
                    interval=self._reconciliation_interval,
                )
            except Exception:
                logger.exception("bot.reconciliation_error")
            await asyncio.sleep(self._reconciliation_interval)

    # ------------------------------------------------------------------
    # Redis event handlers
    # ------------------------------------------------------------------

    async def _handle_orderbook(self, data: dict) -> None:
        """Process orderbook update from Rust via Redis."""
        market_id = data.get("market_id", "")
        logger.debug("bot.orderbook_update", market_id=market_id)

        # Route to market maker strategy if enabled
        if "market_maker" in self.strategies:
            try:
                from python.models import Orderbook, OrderbookLevel, StrategyConfig

                bids = [
                    OrderbookLevel(
                        price=Decimal(str(b["price"])),
                        quantity=Decimal(str(b["size"])),
                    )
                    for b in data.get("bids", [])
                ]
                asks = [
                    OrderbookLevel(
                        price=Decimal(str(a["price"])),
                        quantity=Decimal(str(a["size"])),
                    )
                    for a in data.get("asks", [])
                ]
                # Validate prediction market prices (must be 0-1)
                bids = [b for b in bids if Decimal("0") <= b.price <= Decimal("1")]
                asks = [a for a in asks if Decimal("0") <= a.price <= Decimal("1")]
                book = Orderbook(market_id=market_id, bids=bids, asks=asks)
                position = self._get_or_create_position("market_maker", market_id)
                config = StrategyConfig(name="market_maker")

                mm: MarketMakerStrategy = self.strategies["market_maker"]
                orders = mm.generate_quotes(book, position, config)
                for order in orders:
                    # Convert MM orders into signals for uniform execution
                    direction = (
                        SignalDirection.LONG if order.side == Side.BUY else SignalDirection.SHORT
                    )
                    sig = Signal(
                        direction=direction,
                        strength=0.5,
                        price=order.price,
                        quantity=order.quantity,
                        market_id=order.market_id,
                        strategy="market_maker",
                        metadata=order.metadata.copy(),
                    )
                    await self._execute_signal(sig)
            except Exception:
                logger.exception("bot.market_maker_error", market_id=market_id)
                ERRORS_TOTAL.labels(component="market_maker").inc()

    async def _handle_prices(self, data: dict) -> None:
        """Process price update — update state, run strategies, recalculate P&L."""
        market_id = data.get("market_id", "")
        yes_price = data.get("yes_price", 0.5)
        no_price = data.get("no_price", 0.5)

        # Upsert market state
        if market_id in self._markets:
            self._markets[market_id].yes_price = yes_price
            self._markets[market_id].no_price = no_price
        else:
            self._markets[market_id] = Market(
                market_id=market_id,
                question=data.get("question", ""),
                yes_price=yes_price,
                no_price=no_price,
                volume=data.get("volume", 0.0),
                liquidity=data.get("liquidity", 0.0),
            )

        # Run sub-dollar strategy (operates on full market list)
        if "sub_dollar" in self.strategies:
            try:
                sub: SubDollarStrategy = self.strategies["sub_dollar"]
                opportunities = sub.scan(list(self._markets.values()))
                for opp in opportunities:
                    for leg in opp.legs:
                        direction = (
                            SignalDirection.LONG
                            if leg.side == Side.BUY
                            else SignalDirection.SHORT
                        )
                        sig = Signal(
                            direction=direction,
                            strength=0.8,
                            price=leg.price,
                            quantity=leg.quantity,
                            market_id=leg.market_id,
                            strategy="sub_dollar",
                            metadata={"arb_profit": str(opp.expected_profit)},
                        )
                        await self._execute_signal(sig)
            except Exception:
                logger.exception("bot.sub_dollar_error")
                ERRORS_TOTAL.labels(component="sub_dollar").inc()

        # Run correlation strategy
        if "correlation" in self.strategies:
            try:
                corr: CorrelationStrategy = self.strategies["correlation"]
                opportunities = corr.find_arbitrage(list(self._markets.values()))
                for opp in opportunities:
                    for leg in opp.legs:
                        direction = (
                            SignalDirection.LONG
                            if leg.side == Side.BUY
                            else SignalDirection.SHORT
                        )
                        sig = Signal(
                            direction=direction,
                            strength=0.7,
                            price=leg.price,
                            quantity=leg.quantity,
                            market_id=leg.market_id,
                            strategy="correlation",
                            metadata={"arb_profit": str(opp.expected_profit)},
                        )
                        await self._execute_signal(sig)
            except Exception:
                logger.exception("bot.correlation_error")
                ERRORS_TOTAL.labels(component="correlation").inc()

        # Run late-window strategy if the data includes window info
        if "late_window" in self.strategies and "remaining_seconds" in data:
            try:
                from python.models import WindowData

                window = WindowData(
                    current_price=data.get("current_price", yes_price),
                    open_price=data.get("open_price", 0.0),
                    remaining_seconds=data.get("remaining_seconds", 999.0),
                    epoch_duration_seconds=data.get("epoch_duration_seconds", 60.0),
                    volume=data.get("volume", 0.0),
                    market_id=market_id,
                )
                lw: LateWindowStrategy = self.strategies["late_window"]
                signal_result = lw.evaluate(window)
                if signal_result is not None:
                    await self._execute_signal(signal_result)
            except Exception:
                logger.exception("bot.late_window_error", market_id=market_id)
                ERRORS_TOTAL.labels(component="late_window").inc()

        # Recalculate unrealized P&L and update metrics
        self._update_unrealized_pnl()
        self._update_metrics()

    async def _handle_fill(self, data: dict) -> None:
        """Process a fill event from the Rust execution engine (live mode)."""
        required = ("market_id", "side", "price", "quantity")
        missing = [k for k in required if k not in data]
        if missing:
            logger.warning("bot.fill_missing_fields", missing=missing, data=data)
            ERRORS_TOTAL.labels(component="fill_handler").inc()
            return

        try:
            trade = Trade(
                market_id=data["market_id"],
                side=Side(data["side"]),
                price=Decimal(str(data["price"])),
                quantity=Decimal(str(data["quantity"])),
                fee=Decimal(str(data.get("fee", "0"))),
                strategy=data.get("strategy", ""),
            )
            self._trades.append(trade)
            self._update_position(trade)
            self._update_metrics()
            logger.info(
                "bot.live_fill",
                market_id=trade.market_id,
                side=trade.side.value,
                price=str(trade.price),
                qty=str(trade.quantity),
            )
        except Exception:
            logger.exception("bot.fill_error", data=data)
            ERRORS_TOTAL.labels(component="fill_handler").inc()

    # --- Health check & metrics server ---

    async def _health_handler(self, request: web.Request) -> web.Response:
        total_unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        return web.json_response(
            {
                "status": "healthy",
                "mode": self.mode,
                "strategies": list(self.strategies.keys()),
                "exposure": str(self.exposure.get_total()),
                "positions": len(self._positions),
                "realized_pnl": str(self._realized_pnl),
                "unrealized_pnl": str(total_unrealized),
                "circuit_breaker": self._cb_state.value,
            }
        )

    async def _metrics_handler(self, request: web.Request) -> web.Response:
        return web.Response(body=generate_latest(), content_type="text/plain")

    async def _kill_handler(self, request: web.Request) -> web.Response:
        """HTTP endpoint to trigger the kill switch."""
        logger.error("bot.kill_via_http")
        asyncio.ensure_future(self.kill())
        return web.json_response({"status": "kill_switch_activated"})

    async def _start_http(self) -> None:
        self._app = web.Application()
        self._app.router.add_get("/health", self._health_handler)
        self._app.router.add_get("/metrics", self._metrics_handler)
        self._app.router.add_post("/kill", self._kill_handler)
        port = self.config.get("monitoring", {}).get("health_check_port", 8080)
        runner = web.AppRunner(self._app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        logger.info("bot.http_started", port=port)

    # --- Main lifecycle ---

    async def start(self) -> None:
        """Start the bot."""
        logger.info("bot.starting", mode=self.mode, strategies=list(self.strategies.keys()))

        # Connect Redis bridge
        await self.bridge.connect()
        self.bridge.on("orderbook", self._handle_orderbook)
        self.bridge.on("prices", self._handle_prices)
        self.bridge.on("trades", self._handle_fill)

        # Start HTTP server
        await self._start_http()

        # Start listening
        self._running = True

        if self.mode == "paper":
            logger.info("bot.paper_mode", msg="Running in paper trading mode — no real orders")

        # Launch reconciliation loop in live mode
        if self.mode == "live":
            asyncio.ensure_future(self._reconciliation_loop())

        await self.bridge.start()

    async def stop(self) -> None:
        self._running = False
        await self.bridge.stop()

        # Log final state
        total_unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        logger.info(
            "bot.stopped",
            realized_pnl=str(self._realized_pnl),
            unrealized_pnl=str(total_unrealized),
            total_trades=len(self._trades),
            open_positions=len(self._positions),
        )


async def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/base.toml"
    bot = Polybot(config_path=config_path)

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:  # noqa: SIM105
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.kill()))
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        await bot.start()
    except KeyboardInterrupt:
        await bot.kill()


if __name__ == "__main__":
    asyncio.run(main())
