"""Generate SYNTHETIC sample CSV files for testing the upload features.

These files are artificial (made with a random number generator and simple
weather-like rules). They are NOT real measurements - they exist only so you can
try CSV upload, validation, training and drift detection without internet access.

Run from the project folder:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "sample_data"
OUT.mkdir(exist_ok=True)


def make_weather(n_hours: int, start: str, seed: int, temp_shift: float = 0.0,
                 humidity_shift: float = 0.0, with_precip: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=n_hours, freq="h")
    hour = times.hour.to_numpy()
    day_wave = np.sin((hour - 9) / 24 * 2 * np.pi)

    temperature = 28 + 4 * day_wave + rng.normal(0, 1.2, n_hours) + temp_shift
    humidity = np.clip(75 - 12 * day_wave + rng.normal(0, 8, n_hours) + humidity_shift, 20, 100)
    pressure = 1008 + 3 * np.sin(np.arange(n_hours) / 60) + rng.normal(0, 1.0, n_hours)
    wind = np.clip(12 + 5 * rng.standard_normal(n_hours), 0, None)
    cloud = np.clip(55 + 0.5 * (humidity - 75) + rng.normal(0, 20, n_hours), 0, 100)
    # Dew point from the Magnus approximation.
    a, b = 17.62, 243.12
    gamma = np.log(np.clip(humidity, 1, 100) / 100) + a * temperature / (b + temperature)
    dew = b * gamma / (a - gamma)

    frame = pd.DataFrame({
        "time": times,
        "temperature_2m": temperature.round(2),
        "relative_humidity_2m": humidity.round(1),
        "surface_pressure": pressure.round(1),
        "wind_speed_10m": wind.round(1),
        "cloud_cover": cloud.round(0),
        "dew_point_2m": dew.round(2),
    })
    if with_precip:
        # Rain becomes more likely with high humidity, high cloud cover and low pressure.
        # Rain in hour t+1 depends on the conditions in hour t, so the model has something to learn.
        score = 0.05 * (humidity - 80) + 0.03 * (cloud - 60) - 0.4 * (pressure - 1008)
        p_rain = 1 / (1 + np.exp(-(score - 1.0)))
        precip = np.zeros(n_hours)
        rains = rng.random(n_hours - 1) < p_rain[:-1]
        precip[1:] = np.where(rains, rng.gamma(1.5, 0.8, n_hours - 1) + 0.1, 0.0)
        frame["precipitation"] = precip.round(2)
    return frame


def main() -> None:
    training = make_weather(3000, "2025-01-01", seed=1)
    training.to_csv(OUT / "sample_training_weather.csv", index=False)

    # 400 rows span a full cycle of the slow pressure wave, so this file should look like the training data.
    ok = make_weather(400, "2025-06-01", seed=2, with_precip=False)
    ok.to_csv(OUT / "sample_incoming_similar.csv", index=False)

    drifted = make_weather(120, "2025-06-01", seed=3, temp_shift=7.0, humidity_shift=-25.0, with_precip=False)
    drifted.to_csv(OUT / "sample_incoming_drifted.csv", index=False)

    # Same data but with deliberate quality problems.
    bad = make_weather(120, "2025-06-01", seed=4, with_precip=False)
    bad.loc[5:14, "temperature_2m"] = np.nan
    bad.loc[20, "relative_humidity_2m"] = 140          # physically impossible
    bad.loc[30, "surface_pressure"] = 50               # physically impossible
    bad.loc[40, "cloud_cover"] = -20                   # physically impossible
    bad = pd.concat([bad, bad.iloc[[50, 51]]], ignore_index=True)  # duplicate rows
    bad["wind_speed_10m"] = bad["wind_speed_10m"].astype(object)
    bad.loc[60, "wind_speed_10m"] = "windy"            # wrong data type
    bad.to_csv(OUT / "sample_incoming_quality_problems.csv", index=False)

    # Training file WITHOUT any target information (the app must refuse to train on it).
    no_target = training.drop(columns=["precipitation"])
    no_target.to_csv(OUT / "sample_training_no_target.csv", index=False)

    # Training file with a ready-made 0/1 target column instead of precipitation.
    ready = training.copy()
    ready["rain_next_hour"] = (ready["precipitation"].shift(-1) >= 0.1).astype(int)
    ready = ready.iloc[:-1].drop(columns=["precipitation"])
    ready.to_csv(OUT / "sample_training_with_target_column.csv", index=False)

    print("Sample files written to", OUT)


if __name__ == "__main__":
    main()
