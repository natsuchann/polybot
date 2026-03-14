"""Cross-platform arbitrage — compares equivalent markets on Polymarket and Kalshi."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from python.models import (
    ArbOpportunity,
    ConfidenceLevel,
    Market,
    MatchedMarket,
    Order,
    OrderType,
    Side,
    Signal,
    SignalDirection,
)

logger = structlog.get_logger()

# Simple keyword-overlap similarity threshold for matching
_MATCH_THRESHOLD = 0.60
_MIN_DIVERGENCE = 0.05  # 5-cent divergence to generate a signal


def _text_similarity(a: str, b: str) -> float:
    """Jaccard similarity on lowered word tokens."""
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# Kalshi API client (basic read-only)
# ---------------------------------------------------------------------------


class KalshiClient:
    """Lightweight Kalshi API client for market listing and price fetching.

    Uses the public v2 REST API.  Only read-only endpoints are
    implemented (no auth / trading).
    """

    BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

    def __init__(
        self,
        base_url: str | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.base_url = (base_url or self.BASE_URL).rstrip("/")
        self._client = http_client  # allow injection for testing

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import httpx

        self._client = httpx.Client(timeout=15.0)
        return self._client

    def list_markets(
        self,
        limit: int = 100,
        status: str = "open",
        cursor: str | None = None,
    ) -> list[Market]:
        """Fetch active Kalshi markets and convert to ``Market`` models."""
        client = self._get_client()
        params: dict[str, Any] = {"limit": limit, "status": status}
        if cursor:
            params["cursor"] = cursor

        resp = client.get(f"{self.base_url}/markets", params=params)
        resp.raise_for_status()
        data = resp.json()

        markets: list[Market] = []
        for m in data.get("markets", []):
            yes_price = (m.get("yes_ask", 0) or 0) / 100.0
            no_price = (m.get("no_ask", 0) or 0) / 100.0
            markets.append(
                Market(
                    market_id=m.get("ticker", ""),
                    question=m.get("title", ""),
                    yes_price=yes_price,
                    no_price=no_price,
                    volume=float(m.get("volume", 0)),
                    category=m.get("category", ""),
                    platform="kalshi",
                )
            )
        logger.info("kalshi.list_markets", count=len(markets))
        return markets

    def get_market(self, ticker: str) -> Market | None:
        """Fetch a single Kalshi market by ticker."""
        client = self._get_client()
        try:
            resp = client.get(f"{self.base_url}/markets/{ticker}")
            resp.raise_for_status()
        except Exception:
            logger.exception("kalshi.get_market_error", ticker=ticker)
            return None

        m = resp.json().get("market", {})
        yes_price = (m.get("yes_ask", 0) or 0) / 100.0
        no_price = (m.get("no_ask", 0) or 0) / 100.0
        return Market(
            market_id=m.get("ticker", ticker),
            question=m.get("title", ""),
            yes_price=yes_price,
            no_price=no_price,
            volume=float(m.get("volume", 0)),
            category=m.get("category", ""),
            platform="kalshi",
        )


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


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
        min_divergence: float = _MIN_DIVERGENCE,
        kalshi_client: KalshiClient | None = None,
    ) -> None:
        self.match_threshold = match_threshold
        self.min_profit = min_profit
        self.min_divergence = min_divergence
        self.kalshi_client = kalshi_client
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

    async def fetch_kalshi_markets(self, limit: int = 100) -> list[Market]:
        """Fetch markets from Kalshi via the API client.

        Falls back to an empty list if no client is configured.
        """
        if self.kalshi_client is None:
            logger.warning("cross_platform.no_kalshi_client")
            return []
        try:
            markets = self.kalshi_client.list_markets(limit=limit)
            self._kalshi_markets = markets
            return markets
        except Exception:
            logger.exception("cross_platform.kalshi_fetch_error")
            return []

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
                f"Cross-platform arb: combined cost {best_cost:.4f} < 1.00. Profit: {profit:.4f}"
            ),
        )
        logger.info(
            "cross_platform.arb",
            poly_id=matched.polymarket.market_id,
            kalshi_id=matched.kalshi.market_id,
            profit=str(profit.quantize(Decimal("0.0001"))),
        )
        return opp

    def generate_signal(self, matched: MatchedMarket) -> Signal | None:
        """Generate a trading signal when cross-platform price divergence
        exceeds *min_divergence*.

        Returns a ``Signal`` indicating the direction and strength, or
        ``None`` if the divergence is too small.
        """
        poly_yes = matched.polymarket.yes_price
        kalshi_yes = matched.kalshi.yes_price
        divergence = poly_yes - kalshi_yes  # positive ⇒ Polymarket is higher

        if abs(divergence) < self.min_divergence:
            return None

        # If Polymarket is higher than Kalshi, the market is cheap on Kalshi.
        # A rational trade is to buy on Kalshi (LONG) / sell on Polymarket.
        if divergence > 0:
            direction = SignalDirection.SHORT  # sell the expensive side
            market_id = matched.polymarket.market_id
        else:
            direction = SignalDirection.LONG
            market_id = matched.polymarket.market_id

        strength = min(1.0, abs(divergence) / 0.20)  # normalize to 20-cent scale

        if strength >= 0.8:
            conf = ConfidenceLevel.VERY_HIGH
        elif strength >= 0.6:
            conf = ConfidenceLevel.HIGH
        elif strength >= 0.4:
            conf = ConfidenceLevel.MEDIUM
        else:
            conf = ConfidenceLevel.LOW

        signal = Signal(
            direction=direction,
            strength=strength,
            price=Decimal(str(round(poly_yes, 4))),
            quantity=Decimal("1"),
            market_id=market_id,
            strategy="cross_platform",
            confidence=conf,
            metadata={
                "poly_yes": round(poly_yes, 4),
                "kalshi_yes": round(kalshi_yes, 4),
                "divergence": round(divergence, 4),
                "similarity": matched.similarity,
            },
        )
        logger.info(
            "cross_platform.signal",
            direction=direction.value,
            divergence=round(divergence, 4),
            strength=round(strength, 4),
        )
        return signal

    async def scan_all(self) -> list[Signal]:
        """Match all loaded markets and generate signals for divergent pairs."""
        matched_pairs = await self.match_markets()
        signals: list[Signal] = []
        for pair in matched_pairs:
            sig = self.generate_signal(pair)
            if sig is not None:
                signals.append(sig)
        logger.info(
            "cross_platform.scan_complete",
            matched=len(matched_pairs),
            signals=len(signals),
        )
        return signals
