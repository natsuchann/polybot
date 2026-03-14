"""Sub-dollar arbitrage — buy YES + NO when their combined price is below $1.00."""

from __future__ import annotations

from decimal import Decimal

import structlog

from python.models import ArbOpportunity, Market, Order, OrderType, Side

logger = structlog.get_logger()


class SubDollarStrategy:
    """Monitors YES + NO price pairs for sub-dollar opportunities.

    When ``yes_price + no_price < 1.00`` after accounting for fees,
    buying both sides guarantees a riskless profit equal to
    ``1.00 - yes_price - no_price - total_fees``.
    """

    def __init__(self, default_fee_rate_bps: int = 200) -> None:
        self.default_fee_rate_bps = default_fee_rate_bps

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(self, markets: list[Market]) -> list[ArbOpportunity]:
        """Scan a list of markets and return profitable sub-dollar arbs."""
        opportunities: list[ArbOpportunity] = []

        for market in markets:
            yes_price = Decimal(str(market.yes_price))
            no_price = Decimal(str(market.no_price))
            fee_bps = int(market.metadata.get("fee_rate_bps", self.default_fee_rate_bps))

            profit = self.calculate_profit(yes_price, no_price, fee_bps)
            if profit <= 0:
                continue

            buy_yes = Order(
                market_id=market.market_id,
                side=Side.BUY,
                price=yes_price,
                quantity=Decimal("1"),
                order_type=OrderType.LIMIT,
                strategy="sub_dollar",
            )
            buy_no = Order(
                market_id=market.market_id,
                side=Side.BUY,
                price=no_price,
                quantity=Decimal("1"),
                order_type=OrderType.LIMIT,
                strategy="sub_dollar",
                metadata={"outcome": "NO"},
            )

            opp = ArbOpportunity(
                market_ids=[market.market_id],
                expected_profit=profit,
                legs=[buy_yes, buy_no],
                description=(
                    f"Sub-dollar arb on '{market.question}': "
                    f"YES={yes_price} + NO={no_price} = {yes_price + no_price} < 1.00. "
                    f"Profit after fees: {profit}"
                ),
            )
            opportunities.append(opp)
            logger.info(
                "sub_dollar.found",
                market_id=market.market_id,
                yes=str(yes_price),
                no=str(no_price),
                profit=str(profit),
            )

        return opportunities

    @staticmethod
    def calculate_profit(
        yes_price: Decimal,
        no_price: Decimal,
        fee_rate_bps: int,
    ) -> Decimal:
        """Compute the per-unit profit for a YES+NO purchase.

        Fee formula (Polymarket style):
            fee = quantity * 0.25 * price * (1 - price)^2

        We compute fees for both the YES and NO legs.
        Profit = 1.00 - yes_price - no_price - fee_yes - fee_no
        """
        fee_yes = Decimal("0.25") * yes_price * (1 - yes_price) ** 2
        fee_no = Decimal("0.25") * no_price * (1 - no_price) ** 2
        total_cost = yes_price + no_price + fee_yes + fee_no
        profit = Decimal("1.00") - total_cost
        return profit.quantize(Decimal("0.000001"))
