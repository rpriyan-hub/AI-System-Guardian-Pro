"""Tests for the Open-Meteo client using MOCKED HTTP responses.

These tests never touch the internet, so they prove the parsing and error
handling logic but NOT that the live service is reachable.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest
import requests

from src import config, weather_api
from src.utils import utc_now


class FakeResponse:
    def __init__(self, status=200, payload=None, json_error=False):
        self.status_code = status
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("bad json")
        return self._payload


def hourly_payload(hours_back=72, hours_forward=24, drop=None):
    now = pd.Timestamp(utc_now()).tz_localize(None).floor("h")
    times = pd.date_range(now - pd.Timedelta(hours=hours_back), now + pd.Timedelta(hours=hours_forward), freq="h")
    n = len(times)
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
    for i, var in enumerate(weather_api.HOURLY_VARIABLES):
        hourly[var] = [float(i + 1)] * n
    hourly["precipitation"][-1] = None  # API gives null for missing values
    if drop:
        hourly.pop(drop)
    return {"hourly": hourly}, now


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(weather_api.time, "sleep", lambda *_: None)


def patch_get(monkeypatch, *responses):
    calls = {"n": 0}
    queue = list(responses)

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(weather_api.requests, "get", fake_get)
    return calls


def test_recent_window_drops_future_hours_and_parses(monkeypatch):
    payload, now = hourly_payload()
    patch_get(monkeypatch, FakeResponse(200, payload))
    result = weather_api.fetch_recent_window(13.08, 80.27)
    assert result.data["time"].max() == now
    assert set(config.FEATURES + ["precipitation"]).issubset(result.data.columns)
    assert result.latest_observation_time is not None
    assert result.source == "open-meteo-forecast"


def test_null_values_become_nan(monkeypatch):
    payload, _ = hourly_payload(hours_forward=0)
    payload["hourly"]["temperature_2m"][-1] = None
    patch_get(monkeypatch, FakeResponse(200, payload))
    result = weather_api.fetch_recent_window(13.08, 80.27)
    assert pd.isna(result.data["temperature_2m"].iloc[-1])
    # latest *complete* observation is the previous hour
    assert pd.Timestamp(result.latest_observation_time) == result.data["time"].iloc[-2]


def test_missing_variable_becomes_nan_column(monkeypatch):
    payload, _ = hourly_payload(drop="cloud_cover")
    patch_get(monkeypatch, FakeResponse(200, payload))
    result = weather_api.fetch_recent_window(13.08, 80.27)
    assert result.data["cloud_cover"].isna().all()


def test_rate_limit_raises_specific_error_after_retries(monkeypatch):
    calls = patch_get(monkeypatch, FakeResponse(429))
    with pytest.raises(weather_api.WeatherRateLimitError):
        weather_api.fetch_recent_window(13.08, 80.27)
    assert calls["n"] == config.API_MAX_RETRIES


def test_transient_server_error_is_retried(monkeypatch):
    payload, _ = hourly_payload()
    calls = patch_get(monkeypatch, FakeResponse(503), FakeResponse(200, payload))
    result = weather_api.fetch_recent_window(13.08, 80.27)
    assert not result.data.empty and calls["n"] == 2


def test_timeout_and_connection_errors_have_clear_messages(monkeypatch):
    patch_get(monkeypatch, requests.exceptions.Timeout())
    with pytest.raises(weather_api.WeatherAPIError, match="timed out"):
        weather_api.fetch_recent_window(13.08, 80.27)
    patch_get(monkeypatch, requests.exceptions.ConnectionError())
    with pytest.raises(weather_api.WeatherAPIError, match="Could not connect"):
        weather_api.fetch_recent_window(13.08, 80.27)


def test_bad_request_is_not_retried_and_shows_reason(monkeypatch):
    calls = patch_get(monkeypatch, FakeResponse(400, {"error": True, "reason": "Latitude must be in range"}))
    with pytest.raises(weather_api.WeatherAPIError, match="Latitude must be in range"):
        weather_api.fetch_recent_window(13.08, 80.27)
    assert calls["n"] == 1


def test_invalid_json_and_empty_payload(monkeypatch):
    patch_get(monkeypatch, FakeResponse(200, json_error=True))
    with pytest.raises(weather_api.WeatherAPIError, match="not valid JSON"):
        weather_api.fetch_recent_window(13.08, 80.27)
    patch_get(monkeypatch, FakeResponse(200, {"hourly": {}}))
    with pytest.raises(weather_api.WeatherAPIError, match="hourly data"):
        weather_api.fetch_recent_window(13.08, 80.27)


def test_invalid_coordinates_are_rejected_before_any_request(monkeypatch):
    calls = patch_get(monkeypatch, FakeResponse(200, {}))
    with pytest.raises(ValueError, match="Latitude"):
        weather_api.fetch_recent_window(120, 10)
    with pytest.raises(ValueError, match="Longitude"):
        weather_api.fetch_recent_window(10, 400)
    assert calls["n"] == 0


def test_historical_end_date_is_clamped_to_available_data(monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen.update(params)
        payload, _ = hourly_payload()
        return FakeResponse(200, payload)

    monkeypatch.setattr(weather_api.requests, "get", fake_get)
    today = utc_now().date()
    weather_api.fetch_historical(13.08, 80.27, today - timedelta(days=100), today)
    assert date.fromisoformat(seen["end_date"]) <= today - timedelta(days=config.ARCHIVE_DELAY_DAYS)
    assert seen["timezone"] == "UTC"


def test_historical_requires_ordered_dates():
    with pytest.raises(ValueError, match="earlier"):
        weather_api.fetch_historical(13.08, 80.27, date(2025, 2, 1), date(2025, 1, 1))
