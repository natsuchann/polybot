"""Tests for the correlation / implication-graph arbitrage strategy."""

from __future__ import annotations

from decimal import Decimal

from python.models import Market, Side
from python.strategy.correlation import CorrelationStrategy

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_market(
    market_id: str,
    question: str,
    yes_price: float,
    no_price: float | None = None,
) -> Market:
    return Market(
        market_id=market_id,
        question=question,
        yes_price=yes_price,
        no_price=no_price if no_price is not None else 1.0 - yes_price,
    )


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


class TestImplicationGraph:
    def test_add_single_edge(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B", "A implies B")
        assert len(cs._edges) == 1
        assert cs._adj["A"] == ["B"]

    def test_add_multiple_edges(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("B", "C")
        cs.add_implication("A", "D")
        assert len(cs._edges) == 3
        assert cs._adj["A"] == ["B", "D"]
        assert cs._adj["B"] == ["C"]

    def test_empty_graph(self) -> None:
        cs = CorrelationStrategy()
        assert len(cs._edges) == 0
        assert len(cs._adj) == 0


# ---------------------------------------------------------------------------
# Arbitrage detection: direct violations
# ---------------------------------------------------------------------------


class TestDirectArbitrage:
    def test_violation_detected(self) -> None:
        """Source price > target price is an arb (sell source, buy target)."""
        cs = CorrelationStrategy()
        cs.add_implication("win-division", "make-playoffs")

        markets = [
            _make_market("win-division", "Team wins division?", 0.60),
            _make_market("make-playoffs", "Team makes playoffs?", 0.40),
        ]
        opps = cs.find_arbitrage(markets)

        # Direct edge violation: 0.60 > 0.40
        direct = [o for o in opps if len(o.market_ids) == 2]
        assert len(direct) == 1
        assert direct[0].expected_profit > Decimal("0")
        assert direct[0].expected_profit == Decimal(str(round(0.60 - 0.40, 6)))

    def test_arb_legs_have_correct_sides(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")

        markets = [
            _make_market("A", "A?", 0.70),
            _make_market("B", "B?", 0.50),
        ]
        opps = cs.find_arbitrage(markets)
        direct = [o for o in opps if len(o.market_ids) == 2]
        assert len(direct) == 1

        sell_leg = next(leg for leg in direct[0].legs if leg.side == Side.SELL)
        buy_leg = next(leg for leg in direct[0].legs if leg.side == Side.BUY)
        # Sell the overpriced source, buy the underpriced target
        assert sell_leg.market_id == "A"
        assert buy_leg.market_id == "B"

    def test_arb_legs_strategy_tag(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")

        markets = [
            _make_market("A", "A?", 0.70),
            _make_market("B", "B?", 0.50),
        ]
        opps = cs.find_arbitrage(markets)
        for opp in opps:
            for leg in opp.legs:
                assert leg.strategy == "correlation"


# ---------------------------------------------------------------------------
# No arb when prices are fair
# ---------------------------------------------------------------------------


class TestNoArbitrage:
    def test_no_violation_when_source_below_target(self) -> None:
        """If source price <= target price, implication is satisfied."""
        cs = CorrelationStrategy()
        cs.add_implication("win-division", "make-playoffs")

        markets = [
            _make_market("win-division", "Team wins division?", 0.30),
            _make_market("make-playoffs", "Team makes playoffs?", 0.60),
        ]
        opps = cs.find_arbitrage(markets)
        assert len(opps) == 0

    def test_no_violation_when_prices_equal(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")

        markets = [
            _make_market("A", "A?", 0.50),
            _make_market("B", "B?", 0.50),
        ]
        opps = cs.find_arbitrage(markets)
        assert len(opps) == 0

    def test_no_violation_with_empty_markets(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        opps = cs.find_arbitrage([])
        assert len(opps) == 0

    def test_missing_market_in_edge_skipped(self) -> None:
        """If one side of an implication has no market data, skip it."""
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")

        markets = [_make_market("A", "A?", 0.70)]  # B is missing
        opps = cs.find_arbitrage(markets)
        assert len(opps) == 0

    def test_no_edges_means_no_arbs(self) -> None:
        cs = CorrelationStrategy()
        markets = [
            _make_market("A", "A?", 0.90),
            _make_market("B", "B?", 0.10),
        ]
        opps = cs.find_arbitrage(markets)
        assert len(opps) == 0


# ---------------------------------------------------------------------------
# Transitive relationship detection
# ---------------------------------------------------------------------------


class TestTransitiveArbitrage:
    def test_transitive_violation_detected(self) -> None:
        """A->B->C with price(A) > price(C) should yield transitive arb."""
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("B", "C")

        markets = [
            _make_market("A", "Wins championship?", 0.70),
            _make_market("B", "Wins division?", 0.65),
            _make_market("C", "Makes playoffs?", 0.50),
        ]
        opps = cs.find_arbitrage(markets)

        # Direct violations: A(0.70) > B(0.65) and B(0.65) > C(0.50)
        # Transitive violation: A(0.70) > C(0.50)
        transitive = [o for o in opps if len(o.market_ids) == 3]
        assert len(transitive) == 1
        assert "A" in transitive[0].market_ids
        assert "C" in transitive[0].market_ids

    def test_no_transitive_when_prices_fair(self) -> None:
        """A->B->C with price(A) < price(B) < price(C) should have no arb."""
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("B", "C")

        markets = [
            _make_market("A", "A?", 0.30),
            _make_market("B", "B?", 0.50),
            _make_market("C", "C?", 0.70),
        ]
        opps = cs.find_arbitrage(markets)
        assert len(opps) == 0

    def test_self_loop_transitive_skipped(self) -> None:
        """A->B->A should not produce a transitive arb from A to itself."""
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("B", "A")

        markets = [
            _make_market("A", "A?", 0.60),
            _make_market("B", "B?", 0.40),
        ]
        opps = cs.find_arbitrage(markets)

        # Direct violations exist (A>B and B<A depending on direction).
        # But transitive A->B->A should be skipped (source == next_target).
        transitive = [o for o in opps if len(o.market_ids) == 3]
        assert len(transitive) == 0

    def test_transitive_profit_calculation(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("B", "C")

        markets = [
            _make_market("A", "A?", 0.80),
            _make_market("B", "B?", 0.75),  # Direct: A>B, B>C
            _make_market("C", "C?", 0.50),
        ]
        opps = cs.find_arbitrage(markets)
        transitive = [o for o in opps if len(o.market_ids) == 3]
        assert len(transitive) == 1
        # Transitive profit = 0.80 - 0.50 = 0.30
        assert transitive[0].expected_profit == Decimal(str(round(0.80 - 0.50, 6)))


# ---------------------------------------------------------------------------
# Multiple edges / complex graphs
# ---------------------------------------------------------------------------


class TestComplexGraphs:
    def test_multiple_independent_violations(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")
        cs.add_implication("C", "D")

        markets = [
            _make_market("A", "A?", 0.70),
            _make_market("B", "B?", 0.40),
            _make_market("C", "C?", 0.80),
            _make_market("D", "D?", 0.30),
        ]
        opps = cs.find_arbitrage(markets)
        direct = [o for o in opps if len(o.market_ids) == 2]
        assert len(direct) == 2

    def test_mixed_violations_and_fair(self) -> None:
        cs = CorrelationStrategy()
        cs.add_implication("A", "B")  # violation
        cs.add_implication("C", "D")  # fair

        markets = [
            _make_market("A", "A?", 0.70),
            _make_market("B", "B?", 0.50),
            _make_market("C", "C?", 0.30),
            _make_market("D", "D?", 0.60),
        ]
        opps = cs.find_arbitrage(markets)
        direct = [o for o in opps if len(o.market_ids) == 2]
        assert len(direct) == 1
        assert direct[0].market_ids == ["A", "B"]
