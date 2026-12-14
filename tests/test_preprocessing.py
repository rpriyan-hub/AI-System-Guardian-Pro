"""Tests for target creation, cleaning and the chronological split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, preprocessing


def _frame(precip: list[float], start: str = "2025-01-01") -> pd.DataFrame:
    n = len(precip)
    return pd.DataFrame({
        "time": pd.date_range(start, periods=n, freq="h"),
        "temperature_2m": np.arange(n, dtype=float),
        "precipitation": precip,
    })


def test_target_uses_next_hour_precipitation():
    df = preprocessing.create_next_hour_target(_frame([0.0, 0.5, 0.0, 0.1, 0.05]))
    # Row t looks at precipitation of row t+1 (threshold 0.1 mm, inclusive).
    assert df[config.TARGET_COL].tolist()[:4] == [1.0, 0.0, 1.0, 0.0]


def test_last_row_has_no_target():
    df = preprocessing.create_next_hour_target(_frame([0.0, 1.0, 1.0]))
    assert np.isnan(df[config.TARGET_COL].iloc[-1])


def test_time_gap_makes_target_missing():
    df = _frame([0.0, 1.0, 1.0, 1.0])
    df.loc[2:, "time"] = df.loc[2:, "time"] + pd.Timedelta(hours=5)  # gap after row 1
    out = preprocessing.create_next_hour_target(df)
    assert np.isnan(out[config.TARGET_COL].iloc[1])  # next row is 6 h later, not 1 h
    assert out[config.TARGET_COL].iloc[0] == 1.0


def test_prepare_requires_target_information():
    df = _frame([0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="no target information"):
        preprocessing.prepare_training_frame(df, ["temperature_2m"], time_col="time")


def test_prepare_rejects_missing_feature_column():
    with pytest.raises(ValueError, match="not found"):
        preprocessing.prepare_training_frame(
            _frame([0.0, 1.0, 0.0]), ["humidity"], time_col="time", precip_col="precipitation"
        )


def test_prepare_rejects_non_binary_target():
    df = _frame([0.0, 1.0, 0.0, 1.0])
    df["rain"] = [0, 1, 2, 1]
    with pytest.raises(ValueError, match="only 0 and 1"):
        preprocessing.prepare_training_frame(df, ["temperature_2m"], target_col="rain")


def test_prepare_drops_unusable_rows_and_reports(weather_frame):
    df = weather_frame.copy()
    df.loc[10, "temperature_2m"] = np.nan
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # duplicate timestamp
    frame, report = preprocessing.prepare_training_frame(
        df, config.FEATURES, time_col="time", precip_col="precipitation"
    )
    assert report.duplicate_time_rows == 1
    assert report.rows_missing_features >= 1
    assert frame[config.TARGET_COL].isin([0, 1]).all()
    assert report.rows_out == len(frame)


def test_prepare_does_not_stitch_across_dropped_rows():
    # Row 2 has a missing feature. The target of row 1 must still come from row 2's
    # precipitation (the true next hour), not from row 3.
    df = _frame([0.0, 0.0, 5.0, 0.0, 0.0])
    df.loc[2, "temperature_2m"] = np.nan
    frame, _ = preprocessing.prepare_training_frame(
        df, ["temperature_2m"], time_col="time", precip_col="precipitation"
    )
    row1 = frame[frame["temperature_2m"] == 1.0].iloc[0]
    assert row1[config.TARGET_COL] == 1


def test_chronological_split_has_no_overlap_and_keeps_order(weather_frame):
    train, test = preprocessing.chronological_split(weather_frame, 0.2, time_col="time")
    assert len(train) + len(test) == len(weather_frame)
    assert train["time"].max() < test["time"].min()
    assert train["time"].is_monotonic_increasing and test["time"].is_monotonic_increasing


def test_chronological_split_sorts_shuffled_input(weather_frame):
    shuffled = weather_frame.sample(frac=1.0, random_state=1)
    train, test = preprocessing.chronological_split(shuffled, 0.25, time_col="time")
    assert train["time"].max() < test["time"].min()


def test_split_rejects_tiny_data():
    with pytest.raises(ValueError):
        preprocessing.chronological_split(pd.DataFrame({"a": [1]}), 0.2)
