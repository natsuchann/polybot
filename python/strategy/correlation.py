"""Correlation / implication-graph arbitrage strategy."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

import structlog

from python.models import ArbOpportunity, Market, Order, OrderType, Side

logger = structlog.get_logger()


class _Edge:
    """A directed logical implication between two markets.

    ``implies`` means: if market_a resolves YES then market_b must also resolve YES.
    For example, "Team A wins division" implies "Team A makes playoffs".
    """

    def __init__(self, source: str, target: str, description: str = "") -> None:
        self.source = source
        self.target = target
        self.description = description


class CorrelationStrategy:
    """Detects logically impossible pricing across related prediction markets.

    Markets are nodes in a directed graph; logical implications are edges.
    If market A implies market B, then price(A) must be <= price(B).
    Violations represent arbitrage opportunities.
    """

    def __init__(self) -> None:
        # adjacency list: source_id -> list of target_ids
        self._edges: list[_Edge] = []
        self._adj: dict[str, list[str]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def add_implication(self, source_id: str, target_id: str, description: str = "") -> None:
        """Declare that *source* resolving YES implies *target* resolves YES."""
        edge = _Edge(source_id, target_id, description)
        self._edges.append(edge)
        self._adj[source_id].append(target_id)

    # ------------------------------------------------------------------
    # Arbitrage detection
    # ------------------------------------------------------------------

    def find_arbitrage(self, markets: list[Market]) -> list[ArbOpportunity]:
        """Scan all implication edges for pricing violations.

        A violation exists when the price of the *source* (the stronger
        claim) exceeds the price of the *target* (the weaker claim).
        """
        market_map: dict[str, Market] = {m.market_id: m for m in markets}
        opportunities: list[ArbOpportunity] = []

        for edge in self._edges:
            src = market_map.get(edge.source)
            tgt = market_map.get(edge.target)
            if src is None or tgt is None:
                continue

            src_price = src.yes_price
            tgt_price = tgt.yes_price

            if src_price <= tgt_price:
                continue  # no violation

            # Violation: source price > target price
            # Strategy: sell source YES, buy target YES
            edge_profit = Decimal(str(round(src_price - tgt_price, 6)))

            buy_leg = Order(
                market_id=tgt.market_id,
                side=Side.BUY,
                price=Decimal(str(round(tgt_price, 4))),
                quantity=Decimal("1"),
                order_type=OrderType.LIMIT,
                strategy="correlation",
            )
            sell_leg = Order(
                market_id=src.market_id,
                side=Side.SELL,
                price=Decimal(str(round(src_price, 4))),
                quantity=Decimal("1"),
                order_type=OrderType.LIMIT,
                strategy="correlation",
            )

            opp = ArbOpportunity(
                market_ids=[src.market_id, tgt.market_id],
                expected_profit=edge_profit,
                legs=[sell_leg, buy_leg],
                description=(
                    f"Implication violation: '{src.question}' (${src_price:.2f}) "
                    f"> '{tgt.question}' (${tgt_price:.2f}). {edge.description}"
                ),
            )
            opportunities.append(opp)
            logger.info(
                "correlation.arb_found",
                source=src.market_id,
                target=tgt.market_id,
                profit=str(edge_profit),
            )

        # Also check transitive paths (depth-2) for extra opportunities
        opportunities.extend(self._transitive_check(market_map))

        return opportunities

    # ------------------------------------------------------------------
    # Transitive checks
    # ------------------------------------------------------------------

    def _transitive_check(self, market_map: dict[str, Market]) -> list[ArbOpportunity]:
        """Check depth-2 transitive implications: A->B->C means A->C."""
        extra: list[ArbOpportunity] = []
        for edge in self._edges:
            for next_target in self._adj.get(edge.target, []):
                src = market_map.get(edge.source)
                tgt = market_map.get(next_target)
                if src is None or tgt is None:
                    continue
                if edge.source == next_target:
                    continue

                if src.yes_price > tgt.yes_price:
                    profit = Decimal(str(round(src.yes_price - tgt.yes_price, 6)))
                    opp = ArbOpportunity(
                        market_ids=[src.market_id, edge.target, tgt.market_id],
                        expected_profit=profit,
                        legs=[
                            Order(
                                market_id=src.market_id,
                                side=Side.SELL,
                                price=Decimal(str(round(src.yes_price, 4))),
                                quantity=Decimal("1"),
                                order_type=OrderType.LIMIT,
                                strategy="correlation",
                            ),
                            Order(
                                market_id=tgt.market_id,
                                side=Side.BUY,
                                price=Decimal(str(round(tgt.yes_price, 4))),
                                quantity=Decimal("1"),
                                order_type=OrderType.LIMIT,
                                strategy="correlation",
                            ),
                        ],
                        description=(
                            f"Transitive violation via {edge.target}: "
                            f"'{src.question}' > '{tgt.question}'"
                        ),
                    )
                    extra.append(opp)
                    logger.info(
                        "correlation.transitive_arb",
                        source=src.market_id,
                        via=edge.target,
                        target=tgt.market_id,
                        profit=str(profit),
                    )
        return extra
