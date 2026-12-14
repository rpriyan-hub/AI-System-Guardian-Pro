"""Tests for SQLite storage: persistence and duplicate protection."""

from __future__ import annotations

import pandas as pd

from conftest import make_weather_frame
from src import database


def test_init_is_idempotent(temp_db):
    database.init_db(temp_db)
    database.init_db(temp_db)
    assert database.recent_cycles(db_path=temp_db).empty


def test_status_roundtrip_and_overwrite(temp_db):
    database.set_status("location", {"lat": 13.08, "lon": 80.27}, db_path=temp_db)
    database.set_status("location", {"lat": 1.0, "lon": 2.0}, db_path=temp_db)
    assert database.get_status("location", db_path=temp_db) == {"lat": 1.0, "lon": 2.0}
    assert database.get_status("missing", "fallback", db_path=temp_db) == "fallback"


def test_observations_are_not_duplicated(temp_db):
    df = make_weather_frame(48)
    database.upsert_observations(df, 13.0827, 80.2707, "2026-01-01T00:00:00+00:00", db_path=temp_db)
    database.upsert_observations(df, 13.0827, 80.2707, "2026-01-01T01:00:00+00:00", db_path=temp_db)
    cached = database.load_cached_observations(13.0827, 80.2707, db_path=temp_db)
    assert len(cached) == 48
    assert cached["time"].is_monotonic_increasing


def test_cached_observations_are_per_location(temp_db):
    database.upsert_observations(make_weather_frame(10), 13.0, 80.0, "t", db_path=temp_db)
    assert database.load_cached_observations(51.5, -0.1, db_path=temp_db).empty


def test_nan_values_are_stored_as_null(temp_db):
    df = make_weather_frame(5)
    df.loc[2, "cloud_cover"] = float("nan")
    database.upsert_observations(df, 1.0, 1.0, "t", db_path=temp_db)
    cached = database.load_cached_observations(1.0, 1.0, db_path=temp_db)
    assert cached["cloud_cover"].isna().sum() == 1


def _cycle(**overrides):
    base = {"source": "api", "latitude": 13.0827, "longitude": 80.2707, "status": "ok",
            "message": "m", "reliability_score": 88.0, "model_version": "v1"}
    base.update(overrides)
    return base


def test_save_cycle_stores_related_rows(temp_db):
    pred = {"latitude": 13.0827, "longitude": 80.2707, "observation_time": "2026-01-01T05:00",
            "model_version": "v1", "predicted_class": 1, "probability": 0.7}
    cid = database.save_cycle(
        _cycle(), quality={"quality_score": 95, "completeness_pct": 100, "status": "Good", "details": {"a": 1}},
        drift={"overall_status": "No drift detected", "n_tested": 6, "n_drifted": 0, "details": {}},
        prediction=pred, db_path=temp_db,
    )
    bundle = database.get_latest_cycle_bundle(db_path=temp_db)
    assert bundle["cycle"]["id"] == cid
    assert bundle["quality"]["details"] == {"a": 1}
    assert bundle["drift"]["n_drifted"] == 0
    assert database.get_latest_prediction(13.0827, 80.2707, db_path=temp_db)["probability"] == 0.7


def test_same_hour_prediction_is_stored_once(temp_db):
    pred = {"latitude": 1.0, "longitude": 1.0, "observation_time": "2026-01-01T05:00",
            "model_version": "v1", "predicted_class": 0, "probability": 0.2}
    database.save_cycle(_cycle(latitude=1.0, longitude=1.0), prediction=pred, db_path=temp_db)
    database.save_cycle(_cycle(latitude=1.0, longitude=1.0), prediction=pred, db_path=temp_db)
    assert len(database.recent_predictions(db_path=temp_db)) == 1
    assert len(database.recent_cycles(db_path=temp_db)) == 2   # cycles themselves are separate events


def test_status_counts(temp_db):
    for status in ["ok", "failed", "degraded", "ok"]:
        database.save_cycle(_cycle(status=status), db_path=temp_db)
    assert database.recent_status_counts(10, temp_db) == {"total": 4, "failed": 1, "degraded": 1}


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "persist.db"
    database.init_db(path)
    database.save_cycle(_cycle(), db_path=path)
    database.init_db(path)  # simulates an app restart
    assert len(database.recent_cycles(db_path=path)) == 1


def test_model_run_activation(temp_db):
    for i in (1, 2):
        database.save_model_run(f"v{i}", f"2026-01-0{i}T00:00:00+00:00", "api", "x", 10, 5, ["a"],
                                {"accuracy": 0.9}, "p", db_path=temp_db)
    assert database.get_active_model_run(temp_db)["version"] == "v2"
    runs = database.list_model_runs(db_path=temp_db)
    assert runs["is_active"].tolist() == [1, 0]


def test_dataset_registry(temp_db):
    database.register_dataset("training", "a.csv", "/x/a.csv", 10, 3, db_path=temp_db)
    database.register_dataset("monitoring", "b.csv", "/x/b.csv", 5, 3, db_path=temp_db)
    assert len(database.list_datasets("training", temp_db)) == 1
    assert len(database.list_datasets(None, temp_db)) == 2


def test_reliability_history_is_sorted(temp_db):
    for score in (70.0, 80.0, 90.0):
        database.save_cycle(_cycle(reliability_score=score), db_path=temp_db)
    hist = database.reliability_history(db_path=temp_db)
    assert hist["reliability_score"].tolist() == [70.0, 80.0, 90.0]
    assert isinstance(hist["ts"].iloc[0], pd.Timestamp)
