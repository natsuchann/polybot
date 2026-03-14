"""Polybot — ClickHouse backup/restore to Parquet files.

Usage:
    uv run python scripts/backup_clickhouse.py backup
    uv run python scripts/backup_clickhouse.py restore --date 20260314
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import structlog
from dotenv import load_dotenv

logger = structlog.get_logger()

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "data" / "backups"


def get_client() -> "clickhouse_connect.driver.Client":  # type: ignore[name-defined]
    """Create a ClickHouse client from environment variables."""
    import clickhouse_connect

    url = os.getenv("CLICKHOUSE_URL", "http://localhost:8123")
    # Parse host and port from URL
    host = url.replace("http://", "").replace("https://", "").split(":")[0]
    port_str = url.replace("http://", "").replace("https://", "").split(":")[-1]
    port = int(port_str) if port_str.isdigit() else 8123

    return clickhouse_connect.get_client(
        host=host,
        port=port,
        database=os.getenv("CLICKHOUSE_DB", "polymarket"),
        username=os.getenv("CLICKHOUSE_USER", "default"),
        password=os.getenv("CLICKHOUSE_PASSWORD", ""),
    )


def list_tables(client: "clickhouse_connect.driver.Client") -> list[str]:  # type: ignore[name-defined]
    """Return a list of user tables in the current database."""
    result = client.query("SHOW TABLES")
    return [row[0] for row in result.result_rows]


def backup(backup_dir: Path | None = None) -> None:
    """Export all ClickHouse tables to Parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    load_dotenv()
    client = get_client()
    tables = list_tables(client)

    if not tables:
        logger.warning("backup.no_tables")
        return

    date_str = datetime.now(tz=UTC).strftime("%Y%m%d")
    target = (backup_dir or DEFAULT_BACKUP_DIR) / date_str
    target.mkdir(parents=True, exist_ok=True)

    for table_name in tables:
        log = logger.bind(table=table_name)
        try:
            result = client.query(f"SELECT * FROM {table_name}")  # noqa: S608
            if not result.result_rows:
                log.info("backup.table_empty")
                continue

            columns = result.column_names
            data = {col: [row[i] for row in result.result_rows] for i, col in enumerate(columns)}
            # Convert all values to strings to avoid Arrow type issues with Decimal/DateTime64
            str_data = {col: [str(v) for v in vals] for col, vals in data.items()}
            arrow_table = pa.table(str_data)

            out_path = target / f"{table_name}.parquet"
            pq.write_table(arrow_table, str(out_path))
            log.info("backup.table_done", rows=len(result.result_rows), path=str(out_path))
        except Exception:
            log.exception("backup.table_error")

    logger.info("backup.complete", dir=str(target), tables=len(tables))


def restore(date_str: str, backup_dir: Path | None = None) -> None:
    """Restore ClickHouse tables from Parquet backup files."""
    import pyarrow.parquet as pq

    load_dotenv()
    client = get_client()

    source = (backup_dir or DEFAULT_BACKUP_DIR) / date_str
    if not source.exists():
        logger.error("restore.dir_not_found", dir=str(source))
        sys.exit(1)

    parquet_files = list(source.glob("*.parquet"))
    if not parquet_files:
        logger.error("restore.no_parquet_files", dir=str(source))
        sys.exit(1)

    existing_tables = list_tables(client)

    for pf in parquet_files:
        table_name = pf.stem
        log = logger.bind(table=table_name)

        if table_name not in existing_tables:
            log.warning("restore.table_not_exists", msg="skipping — table does not exist in CH")
            continue

        try:
            arrow_table = pq.read_table(str(pf))
            columns = arrow_table.column_names
            rows = arrow_table.to_pydict()
            num_rows = arrow_table.num_rows

            if num_rows == 0:
                log.info("restore.empty_file")
                continue

            # Build INSERT from the Parquet data
            row_list = []
            for i in range(num_rows):
                row_list.append([rows[col][i] for col in columns])

            client.insert(table_name, row_list, column_names=columns)
            log.info("restore.table_done", rows=num_rows)
        except Exception:
            log.exception("restore.table_error")

    logger.info("restore.complete", date=date_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Polybot ClickHouse backup/restore")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("backup", help="Export all tables to Parquet")

    restore_parser = sub.add_parser("restore", help="Restore tables from Parquet backup")
    restore_parser.add_argument(
        "--date",
        required=True,
        help="Backup date folder name (YYYYMMDD)",
    )

    args = parser.parse_args()

    if args.command == "backup":
        backup()
    elif args.command == "restore":
        restore(args.date)


if __name__ == "__main__":
    main()
