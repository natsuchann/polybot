"""Event-driven backtesting engine."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Protocol

import structlog

from python.backtest.fees import PolymarketFeeModel
from python.backtest.metrics import max_drawdown, sharpe_ratio, sortino_ratio, win_rate, profit_factor
from python.models import (
    BacktestResult,
    Order,
    Orderbook,
    Position,
    Side,
    StrategyConfig,
    Trade,
)

logger = structlog.get_logger()


class Strategy(Protocol):
    """Minimal protocol that a strategy must satisfy for backtesting."""

    def generate_quotes(
        self,
        orderbook: Orderbook,
        position: Position,
        config: StrategyConfig,
    ) -> list[Order]: ...


class BacktestConfig:
    """Plain configuration object for a backtest run."""

    def __init__(
        self,
        initial_capital: Decimal = Decimal("10000"),
        fee_rate_bps: int = 200,
        strategy_name: str = "backtest",
        maker: bool = True,
    ) -> None:
        self.initial_capital = initial_capital
        self.fee_rate_bps = fee_rate_bps
        self.strategy_name = strategy_name
        self.maker = maker


class BacktestEngine:
    """Simple event-driven backtesting engine.

    Processes a chronologically ordered sequence of orderbook snapshots,
    asks the strategy to generate quotes, and simulates fills against
    the book.
    """

    def __init__(self) -> None:
        self._fee_model = PolymarketFeeModel()

    def run(
        self,
        strategy: Strategy,
        data: list[Orderbook],
        config: BacktestConfig | None = None,
    ) -> BacktestResult:
        """Execute the backtest and return aggregated results."""
        cfg = config or BacktestConfig()
        strat_cfg = StrategyConfig(name=cfg.strategy_name)

        capital = cfg.initial_capital
        position = Position(market_id=data[0].market_id if data else "")
        trades: list[Trade] = []
        equity_curve: list[float] = [float(capital)]
        total_fees = Decimal("0")

        for snapshot in data:
            orders = strategy.generate_quotes(snapshot, position, strat_cfg)
            for order in orders:
                fill = self._try_fill(order, snapshot, cfg.maker)
                if fill is None:
                    continue

                fee = self._fee_model.calculate_fee(
                    price=fill.price,
                    quantity=fill.quantity,
                    fee_rate_bps=cfg.fee_rate_bps,
                    maker=cfg.maker,
                )
                fill.fee = fee
                fill.strategy = cfg.strategy_name
                total_fees += fee
                trades.append(fill)

                # Update position
                position = self._update_position(position, fill)
                capital = capital - fill.price * fill.quantity * (1 if fill.side == Side.BUY else -1) - fee
                equity_curve.append(float(capital))

        # Compute metrics
        returns = self._equity_to_returns(equity_curve)
        result = BacktestResult(
            strategy=cfg.strategy_name,
            trades=trades,
            pnl=capital - cfg.initial_capital,
            sharpe=sharpe_ratio(returns),
            sortino=sortino_ratio(returns),
            max_drawdown=max_drawdown(equity_curve),
            win_rate=win_rate(trades),
            profit_factor=profit_factor(trades),
            total_fees=total_fees,
            equity_curve=equity_curve,
        )
        logger.info(
            "backtest.complete",
            trades=len(trades),
            pnl=str(result.pnl),
            sharpe=round(result.sharpe, 4),
        )
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _try_fill(order: Order, book: Orderbook, maker: bool) -> Trade | None:
        """Simulate a fill against the current orderbook snapshot."""
        if order.side == Side.BUY:
            # Check if any ask is <= our bid
            for ask in book.asks:
                if order.price >= ask.price:
                    fill_qty = min(order.quantity, ask.quantity)
                    return Trade(
                        market_id=order.market_id,
                        side=Side.BUY,
                        price=ask.price,
                        quantity=fill_qty,
                    )
        else:
            for bid in book.bids:
                if order.price <= bid.price:
                    fill_qty = min(order.quantity, bid.quantity)
                    return Trade(
                        market_id=order.market_id,
                        side=Side.SELL,
                        price=bid.price,
                        quantity=fill_qty,
                    )
        return None

    @staticmethod
    def _update_position(position: Position, trade: Trade) -> Position:
        """Return an updated position after a trade."""
        qty = position.quantity
        if trade.side == Side.BUY:
            new_qty = qty + trade.quantity
        else:
            new_qty = qty - trade.quantity

        if new_qty == 0:
            return Position(market_id=position.market_id)

        return Position(
            market_id=position.market_id,
            quantity=new_qty,
            avg_entry_price=(
                (position.avg_entry_price * qty + trade.price * trade.quantity)
                / (qty + trade.quantity)
                if trade.side == Side.BUY and (qty + trade.quantity) != 0
                else position.avg_entry_price
            ),
            side=Side.BUY if new_qty > 0 else Side.SELL,
        )

    @staticmethod
    def _equity_to_returns(curve: list[float]) -> list[float]:
        if len(curve) < 2:
            return []
        returns = []
        for i in range(1, len(curve)):
            prev = curve[i - 1]
            if prev == 0:
                returns.append(0.0)
            else:
                returns.append((curve[i] - prev) / prev)
        return returns
