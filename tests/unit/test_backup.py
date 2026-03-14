"""Tests for scripts.backup_clickhouse — ClickHouse backup/restore logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# We need to import the module under test. Because it lives in scripts/,
# we import it explicitly.
import importlib
import sys

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
backup_mod = importlib.import_module("scripts.backup_clickhouse")


# ---------------------------------------------------------------------------
# list_tables
# ---------------------------------------------------------------------------


class TestListTables:
    def test_returns_table_names(self) -> None:
        mock_client = MagicMock()
        mock_client.query.return_value.result_rows = [
            ("trades",),
            ("positions",),
            ("strategy_metrics",),
        ]
        result = backup_mod.list_tables(mock_client)
        assert result == ["trades", "positions", "strategy_metrics"]

    def test_empty_database(self) -> None:
        mock_client = MagicMock()
        mock_client.query.return_value.result_rows = []
        result = backup_mod.list_tables(mock_client)
        assert result == []


# ---------------------------------------------------------------------------
# backup
# ---------------------------------------------------------------------------


class TestBackup:
    @patch("scripts.backup_clickhouse.get_client")
    def test_backup_creates_parquet_files(self, mock_get_client: MagicMock, tmp_path: Path) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        # Simulate SHOW TABLES
        mock_client.query.side_effect = self._make_query_side_effect()

        backup_mod.backup(backup_dir=tmp_path)

        # Should have created a date-stamped subdirectory
        subdirs = list(tmp_path.iterdir())
        assert len(subdirs) == 1
        date_dir = subdirs[0]
        assert date_dir.is_dir()

        # Should have one parquet file for the 'trades' table
        parquet_files = list(date_dir.glob("*.parquet"))
        assert len(parquet_files) == 1
        assert parquet_files[0].name == "trades.parquet"

    @patch("scripts.backup_clickhouse.get_client")
    def test_backup_skips_empty_tables(
        self, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        call_count = 0

        def query_side_effect(sql: str) -> MagicMock:
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            if call_count == 1:
                # SHOW TABLES
                result.result_rows = [("empty_table",)]
            else:
                # SELECT * FROM empty_table — no rows
                result.result_rows = []
                result.column_names = ["id", "value"]
            return result

        mock_client.query.side_effect = query_side_effect

        backup_mod.backup(backup_dir=tmp_path)

        # Date dir should exist but have no parquet files
        subdirs = list(tmp_path.iterdir())
        assert len(subdirs) == 1
        parquet_files = list(subdirs[0].glob("*.parquet"))
        assert len(parquet_files) == 0

    @patch("scripts.backup_clickhouse.get_client")
    def test_backup_no_tables(self, mock_get_client: MagicMock, tmp_path: Path) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        mock_client.query.return_value.result_rows = []

        backup_mod.backup(backup_dir=tmp_path)

        # No subdirectory created when there are no tables
        assert list(tmp_path.iterdir()) == []

    @patch("scripts.backup_clickhouse.get_client")
    def test_backup_handles_query_error(
        self, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        call_count = 0

        def query_side_effect(sql: str) -> MagicMock:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                result = MagicMock()
                result.result_rows = [("broken_table",)]
                return result
            raise RuntimeError("ClickHouse error")

        mock_client.query.side_effect = query_side_effect

        # Should not raise — errors are logged per table
        backup_mod.backup(backup_dir=tmp_path)

    @staticmethod
    def _make_query_side_effect():
        """Return a side_effect function for the mock client.query()."""
        call_count = 0

        def side_effect(sql: str) -> MagicMock:
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            if call_count == 1:
                # SHOW TABLES
                result.result_rows = [("trades",)]
            else:
                # SELECT * FROM trades
                result.column_names = ["market_id", "side", "price"]
                result.result_rows = [
                    ("mkt1", "buy", "0.55"),
                    ("mkt2", "sell", "0.45"),
                ]
            return result

        return side_effect


# ---------------------------------------------------------------------------
# restore
# ---------------------------------------------------------------------------


class TestRestore:
    @patch("scripts.backup_clickhouse.get_client")
    def test_restore_inserts_data(self, mock_get_client: MagicMock, tmp_path: Path) -> None:
        # Create a fake parquet file
        import pyarrow as pa
        import pyarrow.parquet as pq

        date_dir = tmp_path / "20260314"
        date_dir.mkdir()
        table = pa.table({"market_id": ["mkt1", "mkt2"], "side": ["buy", "sell"]})
        pq.write_table(table, str(date_dir / "trades.parquet"))

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        # Simulate list_tables returning existing tables
        mock_client.query.return_value.result_rows = [("trades",)]

        backup_mod.restore("20260314", backup_dir=tmp_path)

        # Should have called insert on the 'trades' table
        mock_client.insert.assert_called_once()
        call_args = mock_client.insert.call_args
        assert call_args[0][0] == "trades"
        assert len(call_args[0][1]) == 2  # two rows

    @patch("scripts.backup_clickhouse.get_client")
    def test_restore_skips_missing_tables(
        self, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        date_dir = tmp_path / "20260314"
        date_dir.mkdir()
        table = pa.table({"x": ["1"]})
        pq.write_table(table, str(date_dir / "nonexistent_table.parquet"))

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.query.return_value.result_rows = [("trades",)]  # no 'nonexistent_table'

        backup_mod.restore("20260314", backup_dir=tmp_path)

        # insert should NOT have been called
        mock_client.insert.assert_not_called()

    @patch("scripts.backup_clickhouse.get_client")
    def test_restore_missing_dir_exits(self, mock_get_client: MagicMock, tmp_path: Path) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        with pytest.raises(SystemExit):
            backup_mod.restore("99990101", backup_dir=tmp_path)

    @patch("scripts.backup_clickhouse.get_client")
    def test_restore_empty_dir_exits(self, mock_get_client: MagicMock, tmp_path: Path) -> None:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        date_dir = tmp_path / "20260314"
        date_dir.mkdir()
        # No parquet files

        with pytest.raises(SystemExit):
            backup_mod.restore("20260314", backup_dir=tmp_path)

    @patch("scripts.backup_clickhouse.get_client")
    def test_restore_handles_insert_error(
        self, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        date_dir = tmp_path / "20260314"
        date_dir.mkdir()
        table = pa.table({"market_id": ["mkt1"]})
        pq.write_table(table, str(date_dir / "trades.parquet"))

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.query.return_value.result_rows = [("trades",)]
        mock_client.insert.side_effect = RuntimeError("insert failed")

        # Should not raise — errors are logged per table
        backup_mod.restore("20260314", backup_dir=tmp_path)
