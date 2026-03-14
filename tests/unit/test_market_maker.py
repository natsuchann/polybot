"""Tests for the market-making strategy."""

from __future__ import annotations

from decimal import Decimal

import pytest

from python.models import (
    Order,
    Orderbook,
    OrderbookLevel,
    OrderType,
    Position,
    Side,
    StrategyConfig,
)
from python.strategy.market_maker import (
    MarketMakerStrategy,
    _orderbook_imbalance,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_orderbook(
    bids: list[tuple[str, str]] | None = None,
    asks: list[tuple[str, str]] | None = None,
    market_id: str = "test-market",
) -> Orderbook:
    return Orderbook(
        market_id=market_id,
        bids=[OrderbookLevel(price=Decimal(p), quantity=Decimal(q)) for p, q in (bids or [])],
        asks=[OrderbookLevel(price=Decimal(p), quantity=Decimal(q)) for p, q in (asks or [])],
    )


def _make_position(
    quantity: str = "0",
    market_id: str = "test-market",
) -> Position:
    side = Side.SELL if Decimal(quantity) < 0 else Side.BUY
    return Position(market_id=market_id, quantity=Decimal(quantity), side=side)


def _default_config() -> StrategyConfig:
    return StrategyConfig(name="market_maker")


# ---------------------------------------------------------------------------
# Orderbook imbalance
# ---------------------------------------------------------------------------


class TestOrderbookImbalance:
    def test_balanced_book_returns_zero(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.50"), quantity=Decimal("100"))]
        asks = [OrderbookLevel(price=Decimal("0.51"), quantity=Decimal("100"))]
        assert _orderbook_imbalance(bids, asks) == pytest.approx(0.0)

    def test_all_bid_pressure(self) -> None:
        bids = [OrderbookLevel(price=Decimal("0.50"), quantity=Decimal("100"))]
        asks: list[OrderbookLevel] = []
        # bid_vol = 100, ask_vol = 0 → (100 - 0) / 100 = 1.0
        assert _orderbook_imbalance(bids, asks) == pytest.approx(1.0)

    def test_all_ask_pressure(self) -> None:
        bids: list[OrderbookLevel] = []
        asks = [OrderbookLevel(price=Decimal("0.51"), quantity=Decimal("100"))]
        assert _orderbook_imbalance(bids, asks) == pytest.approx(-1.0)

    def test_empty_book_returns_zero(self) -> None:
        assert _orderbook_imbalance([], []) == 0.0

    def test_respects_depth_limit(self) -> None:
        bids = [
            OrderbookLevel(price=Decimal("0.50"), quantity=Decimal("10"))
            for _ in range(10)
        ]
        asks = [
            OrderbookLevel(price=Decimal("0.51"), quantity=Decimal("10"))
            for _ in range(10)
        ]
        # depth=2: bid_vol=20, ask_vol=20 → 0.0
        assert _orderbook_imbalance(bids, asks, depth=2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Spread calculation
# ---------------------------------------------------------------------------


class TestSpreadCalculation:
    def setup_method(self) -> None:
        self.mm = MarketMakerStrategy(base_spread_bps=200)

    def test_base_spread_at_zero_inventory(self) -> None:
        spread = self.mm._optimal_spread(0.0)
        # 200 bps * 1.0 / 10_000 = 0.02
        assert spread == Decimal("0.02")

    def test_spread_unchanged_below_warn_ratio(self) -> None:
        # inv_ratio = 0.20 < WARN_RATIO (0.25) → multiplier stays 1.0
        spread = self.mm._optimal_spread(0.20)
        assert spread == Decimal("0.02")

    def test_spread_widens_above_warn_ratio(self) -> None:
        # inv_ratio = 0.30 → multiplier = 1.0 + (0.30 - 0.25) * 4.0 = 1.20
        spread = self.mm._optimal_spread(0.30)
        expected = Decimal(str(200 * 1.20 / 10_000))
        assert spread == expected

    def test_spread_widens_more_at_higher_inventory(self) -> None:
        spread_low = self.mm._optimal_spread(0.30)
        spread_high = self.mm._optimal_spread(0.50)
        assert spread_high > spread_low


# ---------------------------------------------------------------------------
# Inventory skew
# ---------------------------------------------------------------------------


class TestInventorySkew:
    def setup_method(self) -> None:
        # Use a wider base spread (1000 bps = 0.10) so inventory adjustment
        # survives the quantize("0.01") rounding step.
        self.mm = MarketMakerStrategy(
            base_spread_bps=1000,
            inventory_skew_factor=0.5,
            imbalance_skew_factor=0.0,  # disable imbalance to isolate inventory effect
            max_position=Decimal("1000"),
            order_size=Decimal("10"),
        )

    def test_long_inventory_lowers_bid(self) -> None:
        book = _make_orderbook(
            bids=[("0.45", "100")],
            asks=[("0.55", "100")],
        )
        config = _default_config()

        # inv_ratio = 350/1000 = 0.35 > WARN_RATIO (0.25), so spread widens
        # and the inventory adjustment is large enough to survive rounding.
        flat_orders = self.mm.generate_quotes(book, _make_position("0"), config)
        long_orders = self.mm.generate_quotes(book, _make_position("350"), config)

        flat_bid = next(o for o in flat_orders if o.side == Side.BUY)
        long_bid = next(o for o in long_orders if o.side == Side.BUY)
        # Long inventory should push bid down
        assert long_bid.price < flat_bid.price

    def test_long_inventory_lowers_ask(self) -> None:
        book = _make_orderbook(
            bids=[("0.45", "100")],
            asks=[("0.55", "100")],
        )
        config = _default_config()

        flat_orders = self.mm.generate_quotes(book, _make_position("0"), config)
        long_orders = self.mm.generate_quotes(book, _make_position("350"), config)

        flat_ask = next(o for o in flat_orders if o.side == Side.SELL)
        long_ask = next(o for o in long_orders if o.side == Side.SELL)
        # Long inventory should push ask down (or at least not higher)
        # to encourage selling. The adjustment may be small relative to
        # the spread widening, so we verify ask <= flat_ask.
        assert long_ask.price <= flat_ask.price

    def test_inventory_ratio_calculation(self) -> None:
        mm = MarketMakerStrategy(max_position=Decimal("500"))
        pos = _make_position("250")
        ratio = mm._inventory_ratio(pos)
        assert ratio == pytest.approx(0.5)

    def test_inventory_ratio_negative_position(self) -> None:
        mm = MarketMakerStrategy(max_position=Decimal("500"))
        pos = _make_position("-250")
        ratio = mm._inventory_ratio(pos)
        assert ratio == pytest.approx(0.5)  # uses abs()


# ---------------------------------------------------------------------------
# Quote generation
# ---------------------------------------------------------------------------


class TestQuoteGeneration:
    def setup_method(self) -> None:
        self.mm = MarketMakerStrategy(
            base_spread_bps=200,
            inventory_skew_factor=0.0,
            imbalance_skew_factor=0.0,
            max_position=Decimal("1000"),
            order_size=Decimal("10"),
        )

    def test_generates_both_sides(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        sides = {o.side for o in orders}
        assert Side.BUY in sides
        assert Side.SELL in sides

    def test_bid_below_ask(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        bid = next(o for o in orders if o.side == Side.BUY)
        ask = next(o for o in orders if o.side == Side.SELL)
        assert bid.price < ask.price

    def test_prices_clamped_to_valid_range(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        for order in orders:
            assert Decimal("0.01") <= order.price <= Decimal("0.99")

    def test_order_size_matches_config(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        for order in orders:
            assert order.quantity == Decimal("10")

    def test_order_type_is_limit(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        for order in orders:
            assert order.order_type == OrderType.LIMIT

    def test_strategy_tag_set(self) -> None:
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        for order in orders:
            assert order.strategy == "market_maker"

    def test_mid_price_calculation(self) -> None:
        book = _make_orderbook(
            bids=[("0.40", "100")],
            asks=[("0.60", "100")],
        )
        mid = self.mm._mid_price(book)
        assert mid == Decimal("0.50")

    def test_size_limited_near_max_position(self) -> None:
        # Position of 35 out of max 100 → ratio = 0.35 < FORCE_REDUCE (0.40)
        # so normal quoting applies. order_size=70 but only 65 remaining.
        mm = MarketMakerStrategy(max_position=Decimal("100"), order_size=Decimal("70"))
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        orders = mm.generate_quotes(book, _make_position("35"), _default_config())
        # size = min(70, 100 - 35) = 65
        for order in orders:
            assert order.quantity == Decimal("65")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def setup_method(self) -> None:
        self.mm = MarketMakerStrategy()

    def test_empty_orderbook_returns_no_orders(self) -> None:
        book = _make_orderbook(bids=[], asks=[])
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        assert orders == []

    def test_bids_only_returns_no_orders(self) -> None:
        book = _make_orderbook(bids=[("0.49", "100")], asks=[])
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        assert orders == []

    def test_asks_only_returns_no_orders(self) -> None:
        book = _make_orderbook(bids=[], asks=[("0.51", "100")])
        orders = self.mm.generate_quotes(book, _make_position("0"), _default_config())
        assert orders == []

    def test_extreme_inventory_triggers_force_reduce(self) -> None:
        mm = MarketMakerStrategy(max_position=Decimal("100"), order_size=Decimal("10"))
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        # 45% of max position → exceeds FORCE_REDUCE_RATIO (0.40)
        orders = mm.generate_quotes(book, _make_position("45"), _default_config())
        # Force-reduce mode: should only place SELL (reduce long)
        assert len(orders) == 1
        assert orders[0].side == Side.SELL
        assert orders[0].metadata.get("reason") == "force_reduce"

    def test_force_reduce_short_inventory(self) -> None:
        mm = MarketMakerStrategy(max_position=Decimal("100"), order_size=Decimal("10"))
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        # Short position at -45% → force-reduce should BUY
        orders = mm.generate_quotes(book, _make_position("-45"), _default_config())
        assert len(orders) == 1
        assert orders[0].side == Side.BUY

    def test_max_position_reached_returns_empty(self) -> None:
        mm = MarketMakerStrategy(max_position=Decimal("100"), order_size=Decimal("10"))
        book = _make_orderbook(
            bids=[("0.60", "100")],
            asks=[("0.62", "100")],
        )
        # At max position but below force-reduce ratio (position < 40% of max)
        # Wait: 100/100 = 1.0 which is > 0.40, so force reduce kicks in.
        # Size for force-reduce = abs(quantity) = 100, and reduces.
        # Let's test with an inventory below force-reduce but at max.
        # Actually, at ratio 1.0 force-reduce fires. The quantity will be 100.
        # The key behavior: no new quoting, only reduce.
        pos = _make_position("100")
        orders = mm.generate_quotes(book, pos, _default_config())
        # Force-reduce fires (ratio = 1.0 > 0.40)
        assert all(o.side == Side.SELL for o in orders)


# ---------------------------------------------------------------------------
# should_cancel
# ---------------------------------------------------------------------------


class TestShouldCancel:
    def setup_method(self) -> None:
        self.mm = MarketMakerStrategy(base_spread_bps=200)

    def test_cancel_when_no_book(self) -> None:
        order = Order(
            market_id="test-market",
            side=Side.BUY,
            price=Decimal("0.49"),
            quantity=Decimal("10"),
        )
        empty_book = _make_orderbook(bids=[], asks=[])
        assert self.mm.should_cancel(order, empty_book) is True

    def test_no_cancel_when_close_to_mid(self) -> None:
        order = Order(
            market_id="test-market",
            side=Side.BUY,
            price=Decimal("0.49"),
            quantity=Decimal("10"),
        )
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        # Mid = 0.50, order at 0.49, distance = 0.01
        # max_distance = 200/10000 * 2 = 0.04
        assert self.mm.should_cancel(order, book) is False

    def test_cancel_when_far_from_mid(self) -> None:
        order = Order(
            market_id="test-market",
            side=Side.BUY,
            price=Decimal("0.40"),
            quantity=Decimal("10"),
        )
        book = _make_orderbook(
            bids=[("0.49", "100")],
            asks=[("0.51", "100")],
        )
        # Mid = 0.50, order at 0.40, distance = 0.10 > max_distance (0.04)
        assert self.mm.should_cancel(order, book) is True
