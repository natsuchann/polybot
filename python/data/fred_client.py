"""FRED (Federal Reserve Economic Data) API client."""

from __future__ import annotations

from typing import Any

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger()

_FRED_BASE = "https://api.stlouisfed.org/fred"


class FREDObservation(BaseModel):
    date: str
    value: float | None = None


class FREDSeries(BaseModel):
    series_id: str
    title: str = ""
    observations: list[FREDObservation] = Field(default_factory=list)


class FREDClient:
    """Fetches economic data from the FRED API."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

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
        """Fetch a FRED series and its observations."""
        import requests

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
        meta_resp = requests.get(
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
        obs_resp = requests.get(f"{_FRED_BASE}/series/observations", params=params)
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

        logger.info("fred.get_series", series_id=series_id, count=len(observations))
        return FREDSeries(series_id=series_id, title=title, observations=observations)

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def get_cpi(self, start: str | None = None) -> FREDSeries:
        """Fetch CPI-U (CPIAUCSL)."""
        return self.get_series("CPIAUCSL", observation_start=start)

    def get_gdp(self, start: str | None = None) -> FREDSeries:
        """Fetch Real GDP (GDPC1)."""
        return self.get_series("GDPC1", observation_start=start)

    def get_unemployment(self, start: str | None = None) -> FREDSeries:
        """Fetch Unemployment Rate (UNRATE)."""
        return self.get_series("UNRATE", observation_start=start)
