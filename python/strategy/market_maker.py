"""Market-making strategy with inventory-aware spread management."""

from __future__ import annotations

from decimal import Decimal

import structlog

from python.models import (
    Order,
    Orderbook,
    OrderbookLevel,
    OrderType,
    Position,
    Side,
    StrategyConfig,
)

logger = structlog.get_logger()

# Inventory thresholds (fraction of max position)
_WARN_RATIO = 0.25
_WIDEN_RATIO = 0.30
_FORCE_REDUCE_RATIO = 0.40


def _orderbook_imbalance(bids: list[OrderbookLevel], asks: list[OrderbookLevel], depth: int = 5) -> float:
    """Compute imbalance in [-1, 1].  Positive ⇒ more bid pressure."""
    bid_vol = sum(float(b.quantity) for b in bids[:depth])
    ask_vol = sum(float(a.quantity) for a in asks[:depth])
    total = bid_vol + ask_vol
    if total == 0:
        return 0.0
    return (bid_vol - ask_vol) / total


class MarketMakerStrategy:
    """Inventory-aware market-making strategy.

    * Tracks bid/ask inventory.
    * Calculates optimal spread — wider as inventory grows.
    * Uses orderbook imbalance to skew quotes toward the lighter side.
    """

    def __init__(
        self,
        base_spread_bps: int = 200,
        inventory_skew_factor: float = 0.5,
        imbalance_skew_factor: float = 0.3,
        max_position: Decimal = Decimal("1000"),
        order_size: Decimal = Decimal("10"),
    ) -> None:
        self.base_spread_bps = base_spread_bps
        self.inventory_skew_factor = inventory_skew_factor
        self.imbalance_skew_factor = imbalance_skew_factor
        self.max_position = max_position
        self.order_size = order_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_quotes(
        self,
        orderbook: Orderbook,
        position: Position,
        config: StrategyConfig,
    ) -> list[Order]:
        """Return a list of bid/ask orders adjusted for inventory & imbalance."""
        mid = self._mid_price(orderbook)
        if mid is None:
            logger.warning("market_maker.no_mid", market_id=orderbook.market_id)
            return []

        inv_ratio = self._inventory_ratio(position)
        self._log_inventory_warnings(inv_ratio, orderbook.market_id)

        # Force-reduce mode: only place orders that reduce inventory
        if inv_ratio >= _FORCE_REDUCE_RATIO:
            return self._force_reduce_orders(mid, position, orderbook.market_id)

        spread = self._optimal_spread(inv_ratio)
        imbalance = _orderbook_imbalance(orderbook.bids, orderbook.asks)

        # Skew: positive imbalance → raise bid, lower ask (lean into demand)
        imb_adj = Decimal(str(imbalance * self.imbalance_skew_factor * float(spread)))

        # Inventory skew: long inventory → lower bid (discourage more buying)
        inv_adj = Decimal(str(inv_ratio * self.inventory_skew_factor * float(spread)))
        if float(position.quantity) > 0:
            inv_adj = -inv_adj  # long → push bid down, push ask down to sell

        half_spread = spread / 2
        bid_price = (mid - half_spread + imb_adj + inv_adj).quantize(Decimal("0.01"))
        ask_price = (mid + half_spread + imb_adj + inv_adj).quantize(Decimal("0.01"))

        # Clamp to (0, 1) for prediction-market prices
        bid_price = max(Decimal("0.01"), min(bid_price, Decimal("0.99")))
        ask_price = max(Decimal("0.01"), min(ask_price, Decimal("0.99")))

        size = min(self.order_size, self.max_position - abs(position.quantity))
        if size <= 0:
            return []

        orders: list[Order] = [
            Order(
                market_id=orderbook.market_id,
                side=Side.BUY,
                price=bid_price,
                quantity=size,
                order_type=OrderType.LIMIT,
                strategy="market_maker",
            ),
            Order(
                market_id=orderbook.market_id,
                side=Side.SELL,
                price=ask_price,
                quantity=size,
                order_type=OrderType.LIMIT,
                strategy="market_maker",
            ),
        ]
        logger.info(
            "market_maker.quotes",
            market_id=orderbook.market_id,
            bid=str(bid_price),
            ask=str(ask_price),
            spread=str(spread),
            inv_ratio=round(inv_ratio, 4),
            imbalance=round(imbalance, 4),
        )
        return orders

    def should_cancel(self, order: Order, current_book: Orderbook) -> bool:
        """Cancel if our order is too far from the current mid or book has shifted."""
        mid = self._mid_price(current_book)
        if mid is None:
            return True  # no book → cancel
        distance = abs(order.price - mid)
        # Cancel if order is more than 2x base spread away from mid
        max_distance = Decimal(str(self.base_spread_bps / 10_000)) * 2
        if distance > max_distance:
            logger.info(
                "market_maker.cancel",
                order_side=order.side.value,
                order_price=str(order.price),
                mid=str(mid),
                distance=str(distance),
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _mid_price(self, orderbook: Orderbook) -> Decimal | None:
        if not orderbook.bids or not orderbook.asks:
            return None
        best_bid = orderbook.bids[0].price
        best_ask = orderbook.asks[0].price
        return (best_bid + best_ask) / 2

    def _inventory_ratio(self, position: Position) -> float:
        if self.max_position == 0:
            return 0.0
        return float(abs(position.quantity) / self.max_position)

    def _optimal_spread(self, inv_ratio: float) -> Decimal:
        """Widen spread as inventory grows."""
        multiplier = 1.0 + max(0.0, inv_ratio - _WARN_RATIO) * 4.0
        spread = Decimal(str(self.base_spread_bps * multiplier / 10_000))
        return spread

    def _force_reduce_orders(
        self, mid: Decimal, position: Position, market_id: str
    ) -> list[Order]:
        """Place aggressive orders to reduce inventory."""
        logger.warning(
            "market_maker.force_reduce",
            market_id=market_id,
            quantity=str(position.quantity),
        )
        reduce_side = Side.SELL if float(position.quantity) > 0 else Side.BUY
        # Price at mid (aggressive) to get filled quickly
        price = mid.quantize(Decimal("0.01"))
        price = max(Decimal("0.01"), min(price, Decimal("0.99")))
        return [
            Order(
                market_id=market_id,
                side=reduce_side,
                price=price,
                quantity=abs(position.quantity),
                order_type=OrderType.LIMIT,
                strategy="market_maker",
                metadata={"reason": "force_reduce"},
            )
        ]

    def _log_inventory_warnings(self, inv_ratio: float, market_id: str) -> None:
        if inv_ratio >= _FORCE_REDUCE_RATIO:
            logger.error(
                "market_maker.inventory_critical",
                market_id=market_id,
                ratio=round(inv_ratio, 4),
            )
        elif inv_ratio >= _WIDEN_RATIO:
            logger.warning(
                "market_maker.inventory_high",
                market_id=market_id,
                ratio=round(inv_ratio, 4),
            )
        elif inv_ratio >= _WARN_RATIO:
            logger.info(
                "market_maker.inventory_warning",
                market_id=market_id,
                ratio=round(inv_ratio, 4),
            )
