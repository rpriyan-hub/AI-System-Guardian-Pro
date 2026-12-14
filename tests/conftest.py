"""Shared test helpers: synthetic weather data and isolated temporary storage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, database


def make_weather_frame(n: int = 1500, seed: int = 0, temp_shift: float = 0.0) -> pd.DataFrame:
    """Synthetic hourly weather with a learnable rain pattern (test data only)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01", periods=n, freq="h")
    humidity = np.clip(rng.normal(75, 15, n), 20, 100)
    cloud = np.clip(humidity + rng.normal(0, 15, n), 0, 100)
    pressure = rng.normal(1008, 3, n)
    temp = rng.normal(28, 3, n) + temp_shift
    wind = np.clip(rng.normal(12, 5, n), 0, None)
    dew = temp - (100 - humidity) / 5
    p_rain = 1 / (1 + np.exp(-(0.08 * (humidity - 85) + 0.03 * (cloud - 70) - 0.3 * (pressure - 1008))))
    # Rain in hour t+1 depends on conditions in hour t, so the next-hour target is learnable.
    rain = np.zeros(n)
    rain[1:] = np.where(rng.random(n - 1) < p_rain[:-1], rng.gamma(2, 0.7, n - 1) + 0.1, 0.0)
    return pd.DataFrame({
        "time": times,
        "temperature_2m": temp,
        "relative_humidity_2m": humidity,
        "surface_pressure": pressure,
        "wind_speed_10m": wind,
        "cloud_cover": cloud,
        "dew_point_2m": dew,
        "precipitation": rain,
    })


@pytest.fixture
def weather_frame() -> pd.DataFrame:
    return make_weather_frame()


@pytest.fixture
def temp_db(tmp_path) -> str:
    """A fresh, empty SQLite database for one test."""
    path = tmp_path / "test.db"
    database.init_db(path)
    return str(path)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Redirect all model/reference/database paths into a temporary folder."""
    models = tmp_path / "models"
    processed = tmp_path / "processed"
    models.mkdir()
    processed.mkdir()
    monkeypatch.setattr(config, "MODEL_PATH", models / "model.joblib")
    monkeypatch.setattr(config, "REFERENCE_PATH", processed / "reference.csv")
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    db_file = tmp_path / "guardian.db"
    monkeypatch.setattr(config, "DB_PATH", db_file)
    database.init_db(db_file)
    return {"db": str(db_file), "model": models / "model.joblib", "reference": processed / "reference.csv"}
