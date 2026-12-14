"""Tests for local model training, evaluation, saving and prediction."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from conftest import make_weather_frame
from src import config, database, model_training, prediction


def _train(storage, df=None, **kwargs):
    df = make_weather_frame(2500, seed=3) if df is None else df
    return model_training.train_from_dataframe(
        df, config.FEATURES, source_detail="unit test", time_col="time",
        precip_col="precipitation", db_path=storage["db"], **kwargs,
    )


def test_training_creates_model_reference_and_database_record(storage):
    result = _train(storage)
    assert storage["model"].exists() and storage["reference"].exists()
    m = result.metrics
    for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix"):
        assert key in m
    assert np.array(m["confusion_matrix"]).shape == (2, 2)
    assert sum(sum(row) for row in m["confusion_matrix"]) == result.n_test
    assert result.n_train + result.n_test <= 2500
    run = database.get_active_model_run(storage["db"])
    assert run["version"] == result.version and run["features"] == config.FEATURES


def test_split_is_chronological_in_metrics(storage):
    result = _train(storage)
    train_end = pd.Timestamp(result.metrics["train_period"][1])
    test_start = pd.Timestamp(result.metrics["test_period"][0])
    assert train_end < test_start


def test_reference_contains_only_training_rows(storage):
    result = _train(storage)
    ref = pd.read_csv(storage["reference"])
    assert len(ref) <= result.n_train          # never includes test rows
    assert list(ref.columns) == config.FEATURES


def test_model_is_freshly_trained_random_forest(storage):
    _train(storage)
    artifact = model_training.load_model_artifact(storage["model"])
    assert type(artifact["model"]).__name__ == "RandomForestClassifier"
    assert artifact["model"].n_estimators == config.RF_PARAMS["n_estimators"]
    assert artifact["features"] == config.FEATURES


def test_model_learns_signal_better_than_chance(storage):
    result = _train(storage)
    assert result.metrics["roc_auc"] is not None and result.metrics["roc_auc"] > 0.65


def test_retraining_creates_new_version_and_single_active_run(storage):
    first = _train(storage)
    second = _train(storage, df=make_weather_frame(2500, seed=4))
    assert first.version != second.version
    runs = database.list_model_runs(db_path=storage["db"])
    assert len(runs) == 2 and runs["is_active"].sum() == 1


def test_training_without_target_information_fails_clearly(storage):
    df = make_weather_frame(1000).drop(columns=["precipitation"])
    with pytest.raises(model_training.TrainingError, match="no target information"):
        model_training.train_from_dataframe(
            df, config.FEATURES, source_detail="x", time_col="time", db_path=storage["db"]
        )
    assert not storage["model"].exists()       # no model pretended into existence


def test_training_with_too_few_rows_fails(storage):
    with pytest.raises(model_training.TrainingError, match="usable rows"):
        _train(storage, df=make_weather_frame(100))


def test_training_with_one_class_fails_clearly(storage):
    df = make_weather_frame(1000)
    df["precipitation"] = 0.0
    with pytest.raises(model_training.TrainingError, match="only one class"):
        _train(storage, df=df)


def test_ready_made_target_column_is_supported(storage):
    df = make_weather_frame(2000, seed=5)
    df["rain_label"] = (df["precipitation"].shift(-1) >= 0.1).astype(int)
    result = model_training.train_from_dataframe(
        df.drop(columns=["precipitation"]), config.FEATURES, source_detail="labels",
        time_col="time", target_col="rain_label", db_path=storage["db"],
    )
    assert result.n_train > 0


def test_load_returns_none_when_no_model(storage):
    assert model_training.load_model_artifact(storage["model"]) is None


def test_corrupt_model_file_raises_clear_error(storage):
    storage["model"].write_bytes(b"not a model")
    with pytest.raises(model_training.ModelLoadError):
        model_training.load_model_artifact(storage["model"])


def test_wrong_format_model_file_raises(storage):
    joblib.dump({"hello": 1}, storage["model"])
    with pytest.raises(model_training.ModelLoadError, match="unexpected format"):
        model_training.load_model_artifact(storage["model"])


def test_prediction_returns_probability_between_0_and_1(storage):
    _train(storage)
    artifact = model_training.load_model_artifact(storage["model"])
    result = prediction.predict_latest(artifact, make_weather_frame(48, seed=9))
    assert 0.0 <= result.probability <= 1.0
    assert result.predicted_class in (0, 1)
    assert result.model_version == artifact["version"]


def test_prediction_probability_matches_inputs(storage):
    """Wet, cloudy, low-pressure air should score higher than dry, clear, high-pressure air."""
    _train(storage)
    artifact = model_training.load_model_artifact(storage["model"])
    wet = pd.DataFrame([{"temperature_2m": 27, "relative_humidity_2m": 98, "surface_pressure": 1000,
                         "wind_speed_10m": 10, "cloud_cover": 100, "dew_point_2m": 26.6}])
    dry = pd.DataFrame([{"temperature_2m": 30, "relative_humidity_2m": 40, "surface_pressure": 1016,
                         "wind_speed_10m": 10, "cloud_cover": 5, "dew_point_2m": 15.2}])
    p_wet = prediction.probability_of_rain(artifact, wet)[0]
    p_dry = prediction.probability_of_rain(artifact, dry)[0]
    assert p_wet > p_dry


def test_prediction_with_missing_columns_raises(storage):
    _train(storage)
    artifact = model_training.load_model_artifact(storage["model"])
    with pytest.raises(prediction.PredictionError, match="does not contain"):
        prediction.predict_latest(artifact, make_weather_frame(24).drop(columns=["cloud_cover"]))


def test_prediction_skips_incomplete_latest_row(storage):
    _train(storage)
    artifact = model_training.load_model_artifact(storage["model"])
    df = make_weather_frame(24, seed=2)
    df.loc[df.index[-1], "temperature_2m"] = np.nan
    result = prediction.predict_latest(artifact, df)
    assert pd.Timestamp(result.observation_time) == df["time"].iloc[-2]
