"""ClickHouse read/write client for trade and metric storage."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import structlog

from python.models import Side, Trade

logger = structlog.get_logger()


class ClickHouseClient:
    """Wrapper around the ``clickhouse-connect`` driver for storing and
    querying trades and strategy metrics.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8123,
        username: str = "default",
        password: str = "",
        database: str = "polybot",
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.database = database
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import clickhouse_connect  # type: ignore[import-untyped]

            self._client = clickhouse_connect.get_client(
                host=self.host,
                port=self.port,
                username=self.username,
                password=self.password,
                database=self.database,
            )
        except ImportError:
            logger.error("clickhouse.missing_dependency", pkg="clickhouse-connect")
            raise
        return self._client

    # ------------------------------------------------------------------
    # Schema bootstrap
    # ------------------------------------------------------------------

    def create_tables(self) -> None:
        """Create the trades and metrics tables if they don't exist."""
        client = self._ensure_client()
        client.command(
            """
            CREATE TABLE IF NOT EXISTS trades (
                market_id    String,
                side         String,
                price        Float64,
                quantity     Float64,
                fee          Float64,
                strategy     String,
                timestamp    DateTime DEFAULT now()
            ) ENGINE = MergeTree()
            ORDER BY (market_id, timestamp)
            """
        )
        client.command(
            """
            CREATE TABLE IF NOT EXISTS strategy_metrics (
                strategy     String,
                metric_name  String,
                value        Float64,
                timestamp    DateTime DEFAULT now()
            ) ENGINE = MergeTree()
            ORDER BY (strategy, timestamp)
            """
        )
        logger.info("clickhouse.tables_created")

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    def insert_trades(self, trades: list[Trade]) -> int:
        """Batch-insert trades.  Returns the number inserted."""
        if not trades:
            return 0
        client = self._ensure_client()
        rows = [
            [
                t.market_id,
                t.side.value,
                float(t.price),
                float(t.quantity),
                float(t.fee),
                t.strategy,
                t.timestamp,
            ]
            for t in trades
        ]
        client.insert(
            "trades",
            rows,
            column_names=["market_id", "side", "price", "quantity", "fee", "strategy", "timestamp"],
        )
        logger.info("clickhouse.insert_trades", count=len(rows))
        return len(rows)

    def query_trades(
        self,
        market_id: str | None = None,
        strategy: str | None = None,
        since: datetime | None = None,
        limit: int = 1000,
    ) -> list[Trade]:
        """Query trades with optional filters."""
        client = self._ensure_client()
        conditions: list[str] = []
        params: dict[str, Any] = {}
        if market_id:
            conditions.append("market_id = {market_id:String}")
            params["market_id"] = market_id
        if strategy:
            conditions.append("strategy = {strategy:String}")
            params["strategy"] = strategy
        if since:
            conditions.append("timestamp >= {since:DateTime}")
            params["since"] = since

        where = " AND ".join(conditions) if conditions else "1"
        query = f"SELECT * FROM trades WHERE {where} ORDER BY timestamp DESC LIMIT {limit}"
        result = client.query(query, parameters=params)

        trades: list[Trade] = []
        for row in result.result_rows:
            trades.append(
                Trade(
                    market_id=row[0],
                    side=Side(row[1]),
                    price=Decimal(str(row[2])),
                    quantity=Decimal(str(row[3])),
                    fee=Decimal(str(row[4])),
                    strategy=row[5],
                    timestamp=row[6],
                )
            )
        return trades

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def insert_metrics(self, strategy: str, metrics: dict[str, float]) -> None:
        """Insert a batch of metric name/value pairs for a strategy."""
        client = self._ensure_client()
        rows = [[strategy, name, value, datetime.utcnow()] for name, value in metrics.items()]
        client.insert(
            "strategy_metrics",
            rows,
            column_names=["strategy", "metric_name", "value", "timestamp"],
        )
        logger.info("clickhouse.insert_metrics", strategy=strategy, count=len(rows))

    def get_strategy_performance(
        self,
        strategy: str,
        since: datetime | None = None,
    ) -> dict[str, float]:
        """Return the latest value for each metric of a strategy."""
        client = self._ensure_client()
        since_clause = ""
        params: dict[str, Any] = {"strategy": strategy}
        if since:
            since_clause = "AND timestamp >= {since:DateTime}"
            params["since"] = since

        query = f"""
            SELECT metric_name, argMax(value, timestamp) AS latest_value
            FROM strategy_metrics
            WHERE strategy = {{strategy:String}} {since_clause}
            GROUP BY metric_name
        """
        result = client.query(query, parameters=params)
        return {row[0]: row[1] for row in result.result_rows}
