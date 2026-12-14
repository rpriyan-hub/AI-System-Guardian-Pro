"""Tests for the monitoring pipeline using a mocked data fetcher (no internet)."""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import make_weather_frame
from src import config, database, model_training, monitoring, weather_api
from src.utils import utc_now, utc_now_iso

LAT, LON = 13.0827, 80.2707


def recent_window(seed=7, temp_shift=0.0) -> pd.DataFrame:
    """A 7-day hourly window that ends at the current hour (so it is never pruned)."""
    df = make_weather_frame(168, seed=seed, temp_shift=temp_shift)
    end = pd.Timestamp(utc_now()).tz_localize(None).floor("h")
    df["time"] = pd.date_range(end=end, periods=len(df), freq="h")
    return df


def good_fetcher(window=None):
    frame = recent_window() if window is None else window

    def fetch(lat, lon, past_days=7):
        return weather_api.WeatherFetchResult(
            data=frame.copy(), fetched_at=utc_now_iso(),
            latest_observation_time=pd.Timestamp(frame["time"].max()).isoformat(),
            source="open-meteo-forecast",
        )
    return fetch


def failing_fetcher(lat, lon, past_days=7):
    raise weather_api.WeatherAPIError("Could not connect to Open-Meteo.")


@pytest.fixture
def trained(storage):
    model_training.train_from_dataframe(
        make_weather_frame(2500, seed=3), config.FEATURES, source_detail="test", time_col="time",
        precip_col="precipitation", db_path=storage["db"],
    )
    return storage


def run(storage, fetcher, **kw):
    return monitoring.run_monitoring_cycle(
        LAT, LON, fetcher=fetcher, db_path=storage["db"], model_path=storage["model"],
        reference_path=storage["reference"], **kw,
    )


def test_normal_cycle_records_everything(trained):
    out = run(trained, good_fetcher())
    assert out["status"] == "ok" and not out["stale"]
    assert out["quality"].status in {"Good", "Warning"}
    assert out["drift"].n_tested == len(config.FEATURES)
    assert out["prediction"] is not None and 0 <= out["prediction"].probability <= 1
    assert out["reliability"].score is not None
    db = trained["db"]
    assert len(database.recent_cycles(db_path=db)) == 1
    assert len(database.recent_predictions(db_path=db)) == 1
    assert database.get_last_ingestion(only_success=True, db_path=db) is not None
    assert not database.load_cached_observations(LAT, LON, db_path=db).empty


def test_api_failure_without_cache_is_a_failed_cycle(trained):
    out = run(trained, failing_fetcher)
    assert out["status"] == "failed"
    assert out["prediction"] is None and out["quality"] is None
    assert database.get_last_ingestion(db_path=trained["db"])["status"] == "error"
    assert len(database.recent_cycles(db_path=trained["db"])) == 1


def test_api_failure_with_cache_uses_stale_data_and_labels_it(trained):
    run(trained, good_fetcher())                      # fills the cache
    out = run(trained, failing_fetcher)               # API now down
    assert out["status"] == "degraded" and out["stale"] is True
    assert out["quality"] is not None                 # app stays usable
    assert out["prediction"] is None                  # no new prediction from stale data
    cycle = database.get_latest_cycle_bundle(db_path=trained["db"])["cycle"]
    assert cycle["data_is_stale"] == 1
    assert "STALE" in cycle["message"]
    assert len(database.recent_predictions(db_path=trained["db"])) == 1   # only the first one


def test_cycle_without_model_still_monitors_data(storage):
    out = run(storage, good_fetcher())
    assert out["status"] == "ok"
    assert out["prediction"] is None
    assert out["quality"] is not None
    assert out["drift"].overall_status == "Unavailable"
    components = {c["key"]: c["score"] for c in out["reliability"].components}
    assert components["model_availability"] == 0.0
    assert out["reliability"].partial


def test_corrupt_model_is_reported_not_crashing(storage):
    storage["model"].write_bytes(b"garbage")
    out = run(storage, good_fetcher())
    assert out["status"] == "ok"
    assert any("could not be loaded" in n for n in out["notes"])


def test_drifted_live_data_is_flagged(trained):
    out = run(trained, good_fetcher(recent_window(seed=8, temp_shift=10.0)))
    assert "temperature_2m" in out["drift"].drifted_features
    assert out["reliability"].score < 100


def test_quality_problems_in_live_data_are_flagged(trained):
    window = recent_window()
    window.loc[window.index[-5:], "relative_humidity_2m"] = 190
    out = run(trained, good_fetcher(window))
    assert out["quality"].implausible_by_column.get("relative_humidity_2m") == 5


def test_rerun_guard_prevents_duplicate_cycles(trained):
    kwargs = dict(db_path=trained["db"], model_path=trained["model"],
                  reference_path=trained["reference"], fetcher=good_fetcher())
    first = monitoring.run_cycle_if_due(LAT, LON, 300, **kwargs)
    assert first is not None
    # Simulated Streamlit reruns right after the first cycle: nothing may run.
    for _ in range(5):
        assert monitoring.run_cycle_if_due(LAT, LON, 300, **kwargs) is None
    assert monitoring.run_cycle_if_due(LAT, LON, 300, force=True, **kwargs) is None  # min-gap guard
    assert len(database.recent_cycles(db_path=trained["db"])) == 1
    assert len(database.recent_predictions(db_path=trained["db"])) == 1


def test_cycle_runs_again_once_the_interval_has_passed(trained, monkeypatch):
    kwargs = dict(db_path=trained["db"], model_path=trained["model"],
                  reference_path=trained["reference"], fetcher=good_fetcher())
    monitoring.run_cycle_if_due(LAT, LON, 300, **kwargs)
    monkeypatch.setattr(monitoring, "seconds_since", lambda _ts: 301.0)
    assert monitoring.run_cycle_if_due(LAT, LON, 300, **kwargs) is not None
    cycles = database.recent_cycles(db_path=trained["db"])
    assert len(cycles) == 2
    # Same hour of data -> still only one stored prediction.
    assert len(database.recent_predictions(db_path=trained["db"])) == 1


def test_error_rate_reduces_reliability(trained):
    good = run(trained, good_fetcher())["reliability"].score
    for _ in range(3):
        run(trained, failing_fetcher)
    later = run(trained, good_fetcher())["reliability"].score
    assert later < good


def test_csv_monitoring_scores_batch_and_stores_cycle(trained):
    incoming = make_weather_frame(150, seed=11, temp_shift=9.0)
    out = monitoring.run_csv_monitoring(
        incoming, config.FEATURES, "incoming.csv", time_col="time", db_path=trained["db"],
        model_path=trained["model"], reference_path=trained["reference"],
    )
    assert out["batch_prediction"]["rows_scored"] == 150
    assert "temperature_2m" in out["drift"].drifted_features
    cycles = database.recent_cycles(source="csv", db_path=trained["db"])
    assert len(cycles) == 1 and "incoming.csv" in cycles.iloc[0]["message"]


def test_csv_monitoring_with_incompatible_features_degrades_clearly(trained):
    incoming = make_weather_frame(100).rename(columns={"cloud_cover": "clouds"})
    out = monitoring.run_csv_monitoring(
        incoming, [c for c in incoming.columns if c in config.FEATURES or c == "clouds"], "x.csv",
        db_path=trained["db"], model_path=trained["model"], reference_path=trained["reference"],
    )
    assert out["status"] == "degraded"
    assert any("does not contain" in n for n in out["notes"])


def test_model_info(trained, storage):
    info = monitoring.get_model_info(trained["db"], trained["model"])
    assert info["available"] and info["run"]["features"] == config.FEATURES
    empty = monitoring.get_model_info(trained["db"], trained["model"].with_name("nothing.joblib"))
    assert not empty["available"]
