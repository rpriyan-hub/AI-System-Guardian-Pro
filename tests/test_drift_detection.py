"""Tests for KS-test based drift detection."""

from __future__ import annotations

import pandas as pd

from conftest import make_weather_frame
from src import config, drift_detection


def test_same_distribution_shows_no_drift():
    reference = make_weather_frame(2000, seed=1)
    incoming = make_weather_frame(300, seed=2)
    report = drift_detection.detect_drift(reference, incoming, config.FEATURES)
    assert report.n_tested == len(config.FEATURES)
    assert report.overall_status in (drift_detection.STATUS_NONE, drift_detection.STATUS_MINOR)
    # With identical generating distributions at most a stray false alarm is expected.
    assert report.n_drifted <= 1


def test_shifted_feature_is_flagged():
    reference = make_weather_frame(2000, seed=1)
    incoming = make_weather_frame(300, seed=2, temp_shift=8.0)
    report = drift_detection.detect_drift(reference, incoming, config.FEATURES)
    assert "temperature_2m" in report.drifted_features
    temp = next(f for f in report.features if f.feature == "temperature_2m")
    assert temp.p_value < 0.05 and temp.ks_statistic > 0.5


def test_many_shifted_features_is_significant():
    reference = make_weather_frame(2000, seed=1)
    incoming = make_weather_frame(300, seed=2, temp_shift=8.0).copy()
    incoming["relative_humidity_2m"] -= 30
    incoming["surface_pressure"] += 12
    incoming["cloud_cover"] = 5.0 + incoming["cloud_cover"] * 0.1
    report = drift_detection.detect_drift(reference, incoming, config.FEATURES)
    assert report.overall_status == drift_detection.STATUS_SIGNIFICANT


def test_too_little_data_is_reported_not_guessed():
    reference = make_weather_frame(2000, seed=1)
    incoming = make_weather_frame(5, seed=2)
    report = drift_detection.detect_drift(reference, incoming, config.FEATURES)
    assert report.n_tested == 0
    assert report.overall_status == drift_detection.STATUS_INSUFFICIENT
    assert all(not f.tested for f in report.features)


def test_missing_reference_is_unavailable():
    report = drift_detection.detect_drift(None, make_weather_frame(100), config.FEATURES)
    assert report.overall_status == drift_detection.STATUS_UNAVAILABLE


def test_missing_column_is_skipped_with_note():
    reference = make_weather_frame(500, seed=1)
    incoming = make_weather_frame(100, seed=2).drop(columns=["wind_speed_10m"])
    report = drift_detection.detect_drift(reference, incoming, config.FEATURES)
    wind = next(f for f in report.features if f.feature == "wind_speed_10m")
    assert not wind.tested and "missing" in wind.note.lower()
    assert report.n_tested == len(config.FEATURES) - 1


def test_overall_status_mapping():
    assert drift_detection.overall_status(6, 0) == drift_detection.STATUS_NONE
    assert drift_detection.overall_status(6, 2) == drift_detection.STATUS_MINOR
    assert drift_detection.overall_status(6, 3) == drift_detection.STATUS_SIGNIFICANT
    assert drift_detection.overall_status(0, 0) == drift_detection.STATUS_INSUFFICIENT


def test_report_converts_to_frame_and_dict():
    report = drift_detection.detect_drift(
        make_weather_frame(500, seed=1), make_weather_frame(100, seed=2), config.FEATURES
    )
    assert isinstance(report.to_frame(), pd.DataFrame)
    assert "disclaimer" in report.to_dict()
