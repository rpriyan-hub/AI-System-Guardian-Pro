"""Open-Meteo API client (live/recent data and historical training data).

Two different Open-Meteo services are used:

* Forecast API  -> recent hours up to "now" (the monitoring window).
* Historical Weather API -> multi-year hourly history used to TRAIN the model.

Important honesty note
----------------------
Neither service returns raw readings from a single weather station. The
forecast API returns the output of numerical weather models (analysis /
short-range model values) and the Historical Weather API returns *reanalysis*
data (ERA5 and similar), which blends past observations with a physics model on
a global grid (roughly 9-25 km cells). Values can therefore differ from what a
thermometer at your exact location would read, and rainfall in particular is a
modelled estimate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from . import config
from .utils import utc_now, utc_now_iso

HOURLY_VARIABLES: list[str] = config.FEATURES + [config.PRECIP_COL]


class WeatherAPIError(Exception):
    """Any problem talking to Open-Meteo (network, bad response, bad request)."""


class WeatherRateLimitError(WeatherAPIError):
    """Open-Meteo answered 'too many requests' (HTTP 429)."""


@dataclass
class WeatherFetchResult:
    """Data returned by a fetch, plus where/when it came from."""

    data: pd.DataFrame
    fetched_at: str
    latest_observation_time: str | None
    source: str


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def validate_coordinates(latitude: float, longitude: float) -> None:
    """Raise ValueError with a clear message if coordinates are impossible."""
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be numbers.") from exc
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"Latitude {lat} is outside the valid range -90 to 90.")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"Longitude {lon} is outside the valid range -180 to 180.")


# --------------------------------------------------------------------------- #
# Low-level HTTP with retries
# --------------------------------------------------------------------------- #
def _request_json(
    url: str,
    params: dict[str, Any],
    timeout: float,
    max_retries: int = config.API_MAX_RETRIES,
    backoff_seconds: float = config.API_BACKOFF_SECONDS,
) -> dict[str, Any]:
    """GET a URL and return parsed JSON, retrying temporary failures.

    Retries: timeouts, connection errors, HTTP 5xx and HTTP 429.
    No retry: HTTP 400 (our request is wrong - retrying cannot help).
    """
    last_error: Exception | None = None
    rate_limited = False
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.exceptions.Timeout as exc:
            last_error = exc
            rate_limited = False
        except requests.exceptions.ConnectionError as exc:
            last_error = exc
            rate_limited = False
        except requests.exceptions.RequestException as exc:
            raise WeatherAPIError(f"Unexpected network error: {exc}") from exc
        else:
            if response.status_code == 429:
                rate_limited = True
                last_error = WeatherAPIError("HTTP 429 Too Many Requests")
            elif response.status_code >= 500:
                rate_limited = False
                last_error = WeatherAPIError(f"Open-Meteo server error (HTTP {response.status_code})")
            elif response.status_code >= 400:
                reason = ""
                try:
                    reason = str(response.json().get("reason", ""))
                except ValueError:
                    pass
                raise WeatherAPIError(
                    f"Open-Meteo rejected the request (HTTP {response.status_code}). {reason}".strip()
                )
            else:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise WeatherAPIError("Open-Meteo returned a response that is not valid JSON.") from exc
                if isinstance(payload, dict) and payload.get("error"):
                    raise WeatherAPIError(f"Open-Meteo error: {payload.get('reason', 'unknown reason')}")
                return payload
        if attempt < max_retries:
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))

    if rate_limited:
        raise WeatherRateLimitError(
            "Open-Meteo rate limit reached (HTTP 429). Wait a few minutes or use a longer "
            "monitoring interval."
        )
    if isinstance(last_error, requests.exceptions.Timeout):
        raise WeatherAPIError("The request to Open-Meteo timed out. Check your internet connection.")
    if isinstance(last_error, requests.exceptions.ConnectionError):
        raise WeatherAPIError("Could not connect to Open-Meteo. Check your internet connection.")
    raise WeatherAPIError(str(last_error) if last_error else "Unknown Open-Meteo error.")


def _hourly_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert the ``hourly`` section of an Open-Meteo response to a DataFrame."""
    hourly = payload.get("hourly") if isinstance(payload, dict) else None
    if not isinstance(hourly, dict) or "time" not in hourly or not hourly["time"]:
        raise WeatherAPIError("Open-Meteo response did not contain hourly data.")
    n = len(hourly["time"])
    frame = pd.DataFrame({config.TIME_COL: pd.to_datetime(hourly["time"], errors="coerce")})
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable)
        if values is None or len(values) != n:
            # Missing variable: keep the column as NaN so the quality monitor reports it.
            frame[variable] = float("nan")
        else:
            frame[variable] = pd.to_numeric(pd.Series(values), errors="coerce")
    frame = frame.dropna(subset=[config.TIME_COL]).reset_index(drop=True)
    if frame.empty:
        raise WeatherAPIError("Open-Meteo response contained no valid timestamps.")
    return frame


# --------------------------------------------------------------------------- #
# Public functions
# --------------------------------------------------------------------------- #
def fetch_recent_window(
    latitude: float,
    longitude: float,
    past_days: int = config.MONITOR_WINDOW_DAYS,
) -> WeatherFetchResult:
    """Fetch hourly model data for the last ``past_days`` days up to the current hour.

    Uses the Forecast API with ``past_days``; hours in the future are removed.
    All times are UTC.
    """
    validate_coordinates(latitude, longitude)
    params = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "hourly": ",".join(HOURLY_VARIABLES),
        "past_days": int(past_days),
        "forecast_days": 1,
        "timezone": "UTC",
    }
    payload = _request_json(config.FORECAST_URL, params, config.API_TIMEOUT_SECONDS)
    frame = _hourly_to_frame(payload)

    now_hour = pd.Timestamp(utc_now()).tz_localize(None).floor("h")
    frame = frame[frame[config.TIME_COL] <= now_hour].reset_index(drop=True)
    if frame.empty:
        raise WeatherAPIError("Open-Meteo returned no hours up to the current time.")

    complete = frame.dropna(subset=config.FEATURES)
    latest = complete[config.TIME_COL].max() if not complete.empty else None
    return WeatherFetchResult(
        data=frame,
        fetched_at=utc_now_iso(),
        latest_observation_time=None if latest is None else pd.Timestamp(latest).isoformat(),
        source="open-meteo-forecast",
    )


def fetch_historical(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
) -> WeatherFetchResult:
    """Fetch hourly historical (reanalysis) data for model training. All times are UTC."""
    validate_coordinates(latitude, longitude)
    if start_date >= end_date:
        raise ValueError("The start date must be earlier than the end date.")
    latest_allowed = utc_now().date() - timedelta(days=config.ARCHIVE_DELAY_DAYS)
    if end_date > latest_allowed:
        end_date = latest_allowed
    params = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
    }
    payload = _request_json(config.ARCHIVE_URL, params, config.API_HISTORICAL_TIMEOUT_SECONDS)
    frame = _hourly_to_frame(payload)
    return WeatherFetchResult(
        data=frame,
        fetched_at=utc_now_iso(),
        latest_observation_time=pd.Timestamp(frame[config.TIME_COL].max()).isoformat(),
        source="open-meteo-archive",
    )


def historical_date_range(days: int) -> tuple[date, date]:
    """Start/end dates for ``days`` of history ending at the latest available day."""
    end = utc_now().date() - timedelta(days=config.ARCHIVE_DELAY_DAYS)
    return end - timedelta(days=int(days)), end
