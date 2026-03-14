"""FRED (Federal Reserve Economic Data) API client with caching."""

from __future__ import annotations

import time
from typing import Any

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger()

_FRED_BASE = "https://api.stlouisfed.org/fred"

# Default cache TTL: 1 hour
_DEFAULT_CACHE_TTL = 3600.0

# Well-known FRED series IDs
SERIES_GDP = "GDPC1"
SERIES_CPI = "CPIAUCSL"
SERIES_UNEMPLOYMENT = "UNRATE"
SERIES_FED_FUNDS = "FEDFUNDS"


class FREDObservation(BaseModel):
    date: str
    value: float | None = None


class FREDSeries(BaseModel):
    series_id: str
    title: str = ""
    observations: list[FREDObservation] = Field(default_factory=list)


class _CacheEntry:
    """Internal cache entry for a FRED series response."""

    __slots__ = ("data", "fetched_at")

    def __init__(self, data: FREDSeries, fetched_at: float) -> None:
        self.data = data
        self.fetched_at = fetched_at


class FREDClient:
    """Fetches economic data from the FRED API.

    Uses httpx for HTTP calls and caches responses in memory with a
    configurable TTL.
    """

    def __init__(
        self,
        api_key: str,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
        http_client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.cache_ttl = cache_ttl
        self._http_client = http_client  # allow injection for testing
        self._cache: dict[str, _CacheEntry] = {}

    def _get_client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        import httpx

        self._http_client = httpx.Client(timeout=15.0)
        return self._http_client

    def _cache_key(
        self,
        series_id: str,
        observation_start: str | None,
        observation_end: str | None,
        limit: int,
    ) -> str:
        return f"{series_id}|{observation_start}|{observation_end}|{limit}"

    def _get_cached(self, key: str) -> FREDSeries | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        if (time.monotonic() - entry.fetched_at) >= self.cache_ttl:
            del self._cache[key]
            return None
        logger.debug("fred.cache_hit", key=key)
        return entry.data

    def _set_cache(self, key: str, data: FREDSeries) -> None:
        self._cache[key] = _CacheEntry(data=data, fetched_at=time.monotonic())

    # ------------------------------------------------------------------
    # Generic series fetcher
    # ------------------------------------------------------------------

    def get_series(
        self,
        series_id: str,
        observation_start: str | None = None,
        observation_end: str | None = None,
        limit: int = 1000,
    ) -> FREDSeries:
        """Fetch a FRED series and its observations.

        Results are cached; repeated calls within *cache_ttl* return the
        cached result.
        """
        cache_key = self._cache_key(series_id, observation_start, observation_end, limit)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        client = self._get_client()

        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "limit": limit,
            "sort_order": "desc",
        }
        if observation_start:
            params["observation_start"] = observation_start
        if observation_end:
            params["observation_end"] = observation_end

        # Series metadata
        meta_resp = client.get(
            f"{_FRED_BASE}/series",
            params={
                "series_id": series_id,
                "api_key": self.api_key,
                "file_type": "json",
            },
        )
        meta_resp.raise_for_status()
        meta = meta_resp.json().get("seriess", [{}])[0]
        title = meta.get("title", "")

        # Observations
        obs_resp = client.get(f"{_FRED_BASE}/series/observations", params=params)
        obs_resp.raise_for_status()
        raw_obs = obs_resp.json().get("observations", [])

        observations: list[FREDObservation] = []
        for o in raw_obs:
            val = o.get("value", ".")
            try:
                value = float(val) if val != "." else None
            except (ValueError, TypeError):
                value = None
            observations.append(FREDObservation(date=o.get("date", ""), value=value))

        series = FREDSeries(series_id=series_id, title=title, observations=observations)
        self._set_cache(cache_key, series)

        logger.info("fred.get_series", series_id=series_id, count=len(observations))
        return series

    # ------------------------------------------------------------------
    # Generic indicator helpers
    # ------------------------------------------------------------------

    def get_indicator(self, series_id: str, limit: int = 1000) -> FREDSeries:
        """Fetch an economic indicator by its FRED series ID.

        This is a convenience wrapper around ``get_series`` with
        sensible defaults.
        """
        return self.get_series(series_id, limit=limit)

    def get_latest(self, series_id: str) -> FREDObservation | None:
        """Return the most recent non-null observation for *series_id*.

        Returns ``None`` if the series has no valid observations.
        """
        series = self.get_series(series_id, limit=5)
        for obs in series.observations:
            if obs.value is not None:
                return obs
        return None

    # ------------------------------------------------------------------
    # Convenience methods for well-known series
    # ------------------------------------------------------------------

    def get_cpi(self, start: str | None = None) -> FREDSeries:
        """Fetch CPI-U (CPIAUCSL)."""
        return self.get_series(SERIES_CPI, observation_start=start)

    def get_gdp(self, start: str | None = None) -> FREDSeries:
        """Fetch Real GDP (GDPC1)."""
        return self.get_series(SERIES_GDP, observation_start=start)

    def get_unemployment(self, start: str | None = None) -> FREDSeries:
        """Fetch Unemployment Rate (UNRATE)."""
        return self.get_series(SERIES_UNEMPLOYMENT, observation_start=start)

    def get_fed_funds_rate(self, start: str | None = None) -> FREDSeries:
        """Fetch Fed Funds Rate (FEDFUNDS)."""
        return self.get_series(SERIES_FED_FUNDS, observation_start=start)
