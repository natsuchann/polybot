"""Tests for the FRED API client — caching, indicator helpers, observation parsing."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from python.data.fred_client import (
    SERIES_CPI,
    SERIES_FED_FUNDS,
    SERIES_GDP,
    SERIES_UNEMPLOYMENT,
    FREDClient,
    FREDObservation,
    FREDSeries,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_http_client(
    meta_response: dict | None = None,
    obs_response: dict | None = None,
) -> MagicMock:
    """Create a mock httpx-like client that returns configured responses."""
    if meta_response is None:
        meta_response = {
            "seriess": [{"title": "Test Series"}],
        }
    if obs_response is None:
        obs_response = {
            "observations": [
                {"date": "2024-01-01", "value": "3.5"},
                {"date": "2024-02-01", "value": "3.6"},
                {"date": "2024-03-01", "value": "."},
            ]
        }

    def _get(url: str, params: dict | None = None) -> MagicMock:
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if "/series/observations" in url:
            resp.json.return_value = obs_response
        else:
            resp.json.return_value = meta_response
        return resp

    mock = MagicMock()
    mock.get.side_effect = _get
    return mock


# ===========================================================================
# Tests — get_series
# ===========================================================================


class TestGetSeries:
    def test_basic_fetch(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_series("TEST")
        assert isinstance(series, FREDSeries)
        assert series.series_id == "TEST"
        assert series.title == "Test Series"
        assert len(series.observations) == 3

    def test_parses_numeric_values(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_series("TEST")
        assert series.observations[0].value == pytest.approx(3.5)
        assert series.observations[1].value == pytest.approx(3.6)

    def test_parses_missing_values_as_none(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_series("TEST")
        assert series.observations[2].value is None

    def test_parses_dates(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_series("TEST")
        assert series.observations[0].date == "2024-01-01"

    def test_passes_observation_start(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        client.get_series("TEST", observation_start="2024-01-01")
        # Verify the params were passed (the mock was called)
        assert http.get.call_count == 2  # meta + observations

    def test_empty_observations(self) -> None:
        http = _mock_http_client(obs_response={"observations": []})
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_series("EMPTY")
        assert series.observations == []


# ===========================================================================
# Tests — Caching
# ===========================================================================


class TestCaching:
    def test_cache_hit_avoids_http_call(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http, cache_ttl=300.0)

        # First call hits the API
        series1 = client.get_series("CACHED")
        call_count_after_first = http.get.call_count

        # Second call should hit cache
        series2 = client.get_series("CACHED")
        assert http.get.call_count == call_count_after_first  # No additional calls
        assert series1.series_id == series2.series_id

    def test_cache_expires(self) -> None:
        import time

        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http, cache_ttl=0.01)

        client.get_series("EXPIRED")
        first_count = http.get.call_count

        # Wait for cache to expire
        time.sleep(0.02)
        client.get_series("EXPIRED")
        assert http.get.call_count > first_count

    def test_different_params_different_cache_keys(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http, cache_ttl=300.0)

        client.get_series("TEST", observation_start="2024-01-01")
        count_1 = http.get.call_count

        client.get_series("TEST", observation_start="2023-01-01")
        assert http.get.call_count > count_1  # Different params → cache miss


# ===========================================================================
# Tests — get_indicator
# ===========================================================================


class TestGetIndicator:
    def test_get_indicator_calls_get_series(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_indicator("UNRATE")
        assert isinstance(series, FREDSeries)
        assert series.series_id == "UNRATE"

    def test_get_indicator_with_limit(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)

        series = client.get_indicator("CPI", limit=10)
        assert series is not None


# ===========================================================================
# Tests — get_latest
# ===========================================================================


class TestGetLatest:
    def test_get_latest_returns_first_non_null(self) -> None:
        http = _mock_http_client(
            obs_response={
                "observations": [
                    {"date": "2024-03-01", "value": "."},
                    {"date": "2024-02-01", "value": "3.6"},
                    {"date": "2024-01-01", "value": "3.5"},
                ]
            }
        )
        client = FREDClient(api_key="test-key", http_client=http)

        latest = client.get_latest("TEST")
        assert latest is not None
        assert latest.value == pytest.approx(3.6)
        assert latest.date == "2024-02-01"

    def test_get_latest_all_null(self) -> None:
        http = _mock_http_client(
            obs_response={
                "observations": [
                    {"date": "2024-03-01", "value": "."},
                    {"date": "2024-02-01", "value": "."},
                ]
            }
        )
        client = FREDClient(api_key="test-key", http_client=http)

        latest = client.get_latest("TEST")
        assert latest is None

    def test_get_latest_empty_series(self) -> None:
        http = _mock_http_client(obs_response={"observations": []})
        client = FREDClient(api_key="test-key", http_client=http)

        latest = client.get_latest("EMPTY")
        assert latest is None


# ===========================================================================
# Tests — Convenience methods
# ===========================================================================


class TestConvenienceMethods:
    def test_get_cpi(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)
        series = client.get_cpi()
        assert series.series_id == SERIES_CPI

    def test_get_gdp(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)
        series = client.get_gdp()
        assert series.series_id == SERIES_GDP

    def test_get_unemployment(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)
        series = client.get_unemployment()
        assert series.series_id == SERIES_UNEMPLOYMENT

    def test_get_fed_funds_rate(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)
        series = client.get_fed_funds_rate()
        assert series.series_id == SERIES_FED_FUNDS

    def test_convenience_with_start_date(self) -> None:
        http = _mock_http_client()
        client = FREDClient(api_key="test-key", http_client=http)
        series = client.get_cpi(start="2024-01-01")
        assert series is not None


# ===========================================================================
# Tests — Series constants
# ===========================================================================


class TestSeriesConstants:
    def test_series_ids_are_strings(self) -> None:
        assert isinstance(SERIES_GDP, str)
        assert isinstance(SERIES_CPI, str)
        assert isinstance(SERIES_UNEMPLOYMENT, str)
        assert isinstance(SERIES_FED_FUNDS, str)

    def test_series_ids_are_known(self) -> None:
        assert SERIES_GDP == "GDPC1"
        assert SERIES_CPI == "CPIAUCSL"
        assert SERIES_UNEMPLOYMENT == "UNRATE"
        assert SERIES_FED_FUNDS == "FEDFUNDS"


# ===========================================================================
# Tests — Models
# ===========================================================================


class TestModels:
    def test_fred_observation_with_value(self) -> None:
        obs = FREDObservation(date="2024-01-01", value=3.5)
        assert obs.date == "2024-01-01"
        assert obs.value == 3.5

    def test_fred_observation_without_value(self) -> None:
        obs = FREDObservation(date="2024-01-01")
        assert obs.value is None

    def test_fred_series(self) -> None:
        series = FREDSeries(
            series_id="TEST",
            title="Test",
            observations=[
                FREDObservation(date="2024-01-01", value=1.0),
            ],
        )
        assert series.series_id == "TEST"
        assert len(series.observations) == 1
