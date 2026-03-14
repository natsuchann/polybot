CREATE TABLE IF NOT EXISTS trades
(
    market_id   String,
    token_id    String,
    side        String,
    price       Decimal(18, 6),
    quantity    Decimal(18, 6),
    timestamp   DateTime64(3),
    maker       Bool
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(timestamp)
ORDER BY (market_id, timestamp);

CREATE TABLE IF NOT EXISTS orderbook_snapshots
(
    market_id   String,
    timestamp   DateTime64(3),
    bids        Array(Tuple(Decimal(18, 6), Decimal(18, 6))),
    asks        Array(Tuple(Decimal(18, 6), Decimal(18, 6)))
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(timestamp)
ORDER BY (market_id, timestamp);

CREATE TABLE IF NOT EXISTS positions
(
    strategy        String,
    market_id       String,
    side            String,
    entry_price     Decimal(18, 6),
    quantity        Decimal(18, 6),
    unrealized_pnl  Decimal(18, 6),
    timestamp       DateTime64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(timestamp)
ORDER BY (strategy, market_id, timestamp);

CREATE TABLE IF NOT EXISTS strategy_metrics
(
    strategy    String,
    timestamp   DateTime64(3),
    sharpe      Float64,
    win_rate    Float64,
    pnl         Decimal(18, 6),
    drawdown    Float64,
    num_trades  UInt64
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(timestamp)
ORDER BY (strategy, timestamp);

CREATE TABLE IF NOT EXISTS market_metadata
(
    market_id    String,
    question     String,
    category     String,
    end_date     DateTime64(3),
    active       Bool,
    fee_rate_bps UInt32
)
ENGINE = MergeTree
ORDER BY (market_id);
