"""Shared domain models used across the polybot system."""

from __future__ import annotations

import enum
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Side(enum.StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(enum.StrEnum):
    LIMIT = "limit"
    MARKET = "market"


class SignalDirection(enum.StrEnum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class Regime(enum.StrEnum):
    LOW_VOL = "low_vol"
    HIGH_VOL = "high_vol"
    TRENDING = "trending"


class CircuitAction(enum.StrEnum):
    CONTINUE = "continue"
    PAUSE = "pause"
    HALT = "halt"
    SHUTDOWN = "shutdown"


class ConfidenceLevel(enum.StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


# ---------------------------------------------------------------------------
# Core models
# ---------------------------------------------------------------------------


class Order(BaseModel):
    """Represents a single order to be placed."""

    market_id: str
    side: Side
    price: Decimal
    quantity: Decimal
    order_type: OrderType = OrderType.LIMIT
    strategy: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Signal(BaseModel):
    """Trading signal emitted by a strategy."""

    direction: SignalDirection
    strength: float = Field(ge=0.0, le=1.0)
    price: Decimal
    quantity: Decimal
    market_id: str = ""
    strategy: str = ""
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class Market(BaseModel):
    """Represents a prediction market."""

    market_id: str
    question: str
    yes_price: float
    no_price: float
    volume: float = 0.0
    liquidity: float = 0.0
    expiry: datetime | None = None
    category: str = ""
    platform: str = "polymarket"
    metadata: dict[str, Any] = Field(default_factory=dict)


class OrderbookLevel(BaseModel):
    price: Decimal
    quantity: Decimal


class Orderbook(BaseModel):
    market_id: str
    bids: list[OrderbookLevel] = Field(default_factory=list)
    asks: list[OrderbookLevel] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class Trade(BaseModel):
    market_id: str
    side: Side
    price: Decimal
    quantity: Decimal
    fee: Decimal = Decimal("0")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    strategy: str = ""


class Position(BaseModel):
    market_id: str
    quantity: Decimal = Decimal("0")
    avg_entry_price: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    side: Side = Side.BUY


class WindowData(BaseModel):
    """Data for the late-window strategy evaluation."""

    current_price: float
    open_price: float
    remaining_seconds: float
    epoch_duration_seconds: float = 60.0
    volume: float = 0.0
    market_id: str = ""


class AIPrediction(BaseModel):
    """Result from the AI / LLM analysis."""

    probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    sources: list[str] = Field(default_factory=list)


class EnsembleResult(BaseModel):
    """Aggregated result from multiple LLM providers."""

    probabilities: dict[str, float] = Field(default_factory=dict)
    weighted_median: float = 0.0
    confidence: float = 0.0
    disagreement: float = 0.0


class ArbOpportunity(BaseModel):
    """Describes an arbitrage opportunity."""

    market_ids: list[str] = Field(default_factory=list)
    expected_profit: Decimal = Decimal("0")
    legs: list[Order] = Field(default_factory=list)
    description: str = ""
    confidence: float = 1.0


class MatchedMarket(BaseModel):
    """A market matched across platforms."""

    polymarket: Market
    kalshi: Market
    similarity: float = Field(ge=0.0, le=1.0)


class NewsItem(BaseModel):
    title: str
    summary: str = ""
    url: str = ""
    source: str = ""
    published: datetime = Field(default_factory=datetime.utcnow)
    relevance_score: float = 0.0


class StrategyConfig(BaseModel):
    """Generic strategy configuration."""

    name: str
    enabled: bool = True
    max_position: Decimal = Decimal("1000")
    params: dict[str, Any] = Field(default_factory=dict)


class BacktestResult(BaseModel):
    """Results from a backtest run."""

    strategy: str = ""
    trades: list[Trade] = Field(default_factory=list)
    pnl: Decimal = Decimal("0")
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    calmar: float = 0.0
    total_fees: Decimal = Decimal("0")
    equity_curve: list[float] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BestParams(BaseModel):
    """Best parameters found by optimizer."""

    params: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    n_trials: int = 0


class WalkForwardResult(BaseModel):
    """Result from one walk-forward fold."""

    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    in_sample_sharpe: float = 0.0
    out_of_sample_sharpe: float = 0.0
    best_params: dict[str, Any] = Field(default_factory=dict)


class OHLC(BaseModel):
    """Open-High-Low-Close bar."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
