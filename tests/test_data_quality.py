"""Tests for data quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, data_quality


def test_clean_data_scores_high(weather_frame):
    report = data_quality.assess_quality(weather_frame, config.FEATURES)
    assert report.completeness_pct == 100.0
    assert report.n_duplicate_rows == 0
    assert report.quality_score >= 90
    assert report.status == "Good"


def test_missing_values_reduce_completeness(weather_frame):
    df = weather_frame.copy()
    df.loc[:149, "temperature_2m"] = np.nan  # 10 % of one column of six
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.missing_by_column["temperature_2m"] == 150
    assert 98.0 < report.completeness_pct < 99.0
    assert any("missing" in a["message"] for a in report.alerts)


def test_duplicates_are_detected(weather_frame):
    df = pd.concat([weather_frame, weather_frame.iloc[:10]], ignore_index=True)
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.n_duplicate_rows == 10


def test_implausible_values_are_detected(weather_frame):
    df = weather_frame.copy()
    df.loc[0, "relative_humidity_2m"] = 150
    df.loc[1, "surface_pressure"] = 20
    df.loc[2, "temperature_2m"] = 200
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.implausible_by_column == {
        "relative_humidity_2m": 1, "surface_pressure": 1, "temperature_2m": 1,
    }
    assert report.quality_score < 100


def test_invalid_types_are_detected(weather_frame):
    df = weather_frame.copy()
    df["wind_speed_10m"] = df["wind_speed_10m"].astype(object)
    df.loc[3, "wind_speed_10m"] = "windy"
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.invalid_type_by_column == {"wind_speed_10m": 1}


def test_outliers_are_detected(weather_frame):
    df = weather_frame.copy()
    df.loc[0, "wind_speed_10m"] = 300  # plausible physically, but extreme for this data
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.outliers_by_column.get("wind_speed_10m", 0) >= 1


def test_missing_expected_column_is_critical(weather_frame):
    df = weather_frame.drop(columns=["cloud_cover"])
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.missing_columns == ["cloud_cover"]
    assert report.status == "Critical"


def test_empty_dataframe_is_handled():
    report = data_quality.assess_quality(pd.DataFrame(), config.FEATURES)
    assert report.status == "No data"
    assert report.quality_score == 0.0


def test_status_thresholds():
    assert data_quality.status_from_score(95) == "Good"
    assert data_quality.status_from_score(80) == "Warning"
    assert data_quality.status_from_score(50) == "Critical"
    assert data_quality.status_from_score(None) == "No data"


def test_few_implausible_values_cap_the_status_below_good(weather_frame):
    df = weather_frame.copy()
    df.loc[0, "relative_humidity_2m"] = 150   # one impossible cell in thousands
    report = data_quality.assess_quality(df, config.FEATURES)
    assert report.quality_score <= data_quality.HARD_PROBLEM_CAP
    assert report.status == "Warning"
    assert any("capped" in a["message"] for a in report.alerts)


def test_clean_data_is_not_capped(weather_frame):
    report = data_quality.assess_quality(weather_frame, config.FEATURES)
    assert not any("capped" in a["message"] for a in report.alerts)
