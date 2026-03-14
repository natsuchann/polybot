"""Cross-platform arbitrage — compares equivalent markets on Polymarket and Kalshi."""

from __future__ import annotations

from decimal import Decimal

import structlog

from python.models import (
    ArbOpportunity,
    Market,
    MatchedMarket,
    Order,
    OrderType,
    Side,
)

logger = structlog.get_logger()

# Simple keyword-overlap similarity threshold for matching
_MATCH_THRESHOLD = 0.60


def _text_similarity(a: str, b: str) -> float:
    """Jaccard similarity on lowered word tokens."""
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


class CrossPlatformStrategy:
    """Compare equivalent markets across Polymarket and Kalshi.

    When the combined cost of buying YES on one platform and YES on the
    other sums to less than $1.00 (accounting for the complementary
    outcome), an arbitrage exists.
    """

    def __init__(
        self,
        match_threshold: float = _MATCH_THRESHOLD,
        min_profit: Decimal = Decimal("0.01"),
    ) -> None:
        self.match_threshold = match_threshold
        self.min_profit = min_profit
        self._polymarket_markets: list[Market] = []
        self._kalshi_markets: list[Market] = []

    def load_markets(
        self,
        polymarket: list[Market],
        kalshi: list[Market],
    ) -> None:
        """Load market lists from both platforms."""
        self._polymarket_markets = polymarket
        self._kalshi_markets = kalshi

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def match_markets(self) -> list[MatchedMarket]:
        """Find pairs of markets across platforms that refer to the same event."""
        matched: list[MatchedMarket] = []

        for pm in self._polymarket_markets:
            best_sim = 0.0
            best_kalshi: Market | None = None
            for km in self._kalshi_markets:
                sim = _text_similarity(pm.question, km.question)
                if sim > best_sim:
                    best_sim = sim
                    best_kalshi = km

            if best_kalshi is not None and best_sim >= self.match_threshold:
                matched.append(
                    MatchedMarket(
                        polymarket=pm,
                        kalshi=best_kalshi,
                        similarity=round(best_sim, 4),
                    )
                )
                logger.info(
                    "cross_platform.matched",
                    poly_id=pm.market_id,
                    kalshi_id=best_kalshi.market_id,
                    similarity=round(best_sim, 4),
                )

        return matched

    def find_arb(self, matched: MatchedMarket) -> ArbOpportunity | None:
        """Check a matched pair for arbitrage.

        Strategy: buy YES on the cheaper platform and NO (= sell YES) on
        the more expensive platform.  If the combined cost is < $1.00 an
        arbitrage exists regardless of outcome.
        """
        poly_yes = Decimal(str(matched.polymarket.yes_price))
        kalshi_yes = Decimal(str(matched.kalshi.yes_price))

        # Scenario 1: buy YES on Polymarket, buy NO on Kalshi
        # cost = poly_yes + (1 - kalshi_yes) | payout = 1
        cost_1 = poly_yes + (Decimal("1") - kalshi_yes)
        # Scenario 2: buy NO on Polymarket, buy YES on Kalshi
        cost_2 = (Decimal("1") - poly_yes) + kalshi_yes

        best_cost = min(cost_1, cost_2)
        if best_cost >= Decimal("1") - self.min_profit:
            return None

        profit = Decimal("1") - best_cost

        if cost_1 <= cost_2:
            legs = [
                Order(
                    market_id=matched.polymarket.market_id,
                    side=Side.BUY,
                    price=poly_yes,
                    quantity=Decimal("1"),
                    order_type=OrderType.LIMIT,
                    strategy="cross_platform",
                    metadata={"platform": "polymarket", "outcome": "YES"},
                ),
                Order(
                    market_id=matched.kalshi.market_id,
                    side=Side.BUY,
                    price=Decimal("1") - kalshi_yes,
                    quantity=Decimal("1"),
                    order_type=OrderType.LIMIT,
                    strategy="cross_platform",
                    metadata={"platform": "kalshi", "outcome": "NO"},
                ),
            ]
        else:
            legs = [
                Order(
                    market_id=matched.polymarket.market_id,
                    side=Side.BUY,
                    price=Decimal("1") - poly_yes,
                    quantity=Decimal("1"),
                    order_type=OrderType.LIMIT,
                    strategy="cross_platform",
                    metadata={"platform": "polymarket", "outcome": "NO"},
                ),
                Order(
                    market_id=matched.kalshi.market_id,
                    side=Side.BUY,
                    price=kalshi_yes,
                    quantity=Decimal("1"),
                    order_type=OrderType.LIMIT,
                    strategy="cross_platform",
                    metadata={"platform": "kalshi", "outcome": "YES"},
                ),
            ]

        opp = ArbOpportunity(
            market_ids=[matched.polymarket.market_id, matched.kalshi.market_id],
            expected_profit=profit.quantize(Decimal("0.0001")),
            legs=legs,
            description=(
                f"Cross-platform arb: combined cost {best_cost:.4f} < 1.00. "
                f"Profit: {profit:.4f}"
            ),
        )
        logger.info(
            "cross_platform.arb",
            poly_id=matched.polymarket.market_id,
            kalshi_id=matched.kalshi.market_id,
            profit=str(profit.quantize(Decimal("0.0001"))),
        )
        return opp
