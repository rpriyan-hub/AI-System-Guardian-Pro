"""The monitoring pipeline: one "cycle" = ingest -> quality -> drift -> predict -> score -> save.

Duplicate protection
--------------------
Streamlit re-runs the page script many times (every click, every auto-refresh).
``run_cycle_if_due`` therefore checks the database for the time of the last
cycle and refuses to start a new one before the chosen interval has (almost)
passed. A process-wide lock also stops two browser tabs from running a cycle at
the same moment. Result: no duplicate API calls and no duplicate history rows.

Monitoring only runs while the app is open and monitoring is switched on; there
is no background service.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import (
    config,
    data_quality,
    database,
    drift_detection,
    model_training,
    prediction,
    reliability,
    weather_api,
)
from .utils import seconds_since, utc_now_iso

_cycle_lock = threading.Lock()
Fetcher = Callable[..., weather_api.WeatherFetchResult]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_model_info(
    db_path: str | Path | None = None, model_path: str | Path | None = None
) -> dict[str, Any]:
    """Summary of the current model for the dashboard."""
    run = database.get_active_model_run(db_path)
    error = None
    available = False
    try:
        available = model_training.load_model_artifact(model_path) is not None
    except model_training.ModelLoadError as exc:
        error = str(exc)
    return {"available": available, "run": run, "error": error}


def _reliability_for(
    quality_score: float | None,
    drift_fraction: float | None,
    model_available: bool,
    current_status: str,
    db_path: str | Path | None,
) -> reliability.ReliabilityResult:
    counts = database.recent_status_counts(config.RELIABILITY_ERROR_WINDOW - 1, db_path)
    total = counts["total"] + 1
    failed = counts["failed"] + (1 if current_status == "failed" else 0)
    degraded = counts["degraded"] + (1 if current_status == "degraded" else 0)
    rate = reliability.error_rate_from_counts(total, failed, degraded)
    return reliability.compute_reliability(quality_score, drift_fraction, model_available, rate)


# --------------------------------------------------------------------------- #
# One live (API) cycle
# --------------------------------------------------------------------------- #
def run_monitoring_cycle(
    latitude: float,
    longitude: float,
    *,
    fetcher: Fetcher | None = None,
    db_path: str | Path | None = None,
    model_path: str | Path | None = None,
    reference_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one complete monitoring cycle for the live API source and store the results."""
    started = time.monotonic()
    ts = utc_now_iso()
    fetch = fetcher or weather_api.fetch_recent_window
    notes: list[str] = []
    stale = False
    window: pd.DataFrame | None = None

    # 1) Ingest (fall back to cached data if the API is unavailable).
    try:
        result = fetch(latitude, longitude, past_days=config.MONITOR_WINDOW_DAYS)
        window = result.data
        database.upsert_observations(window, latitude, longitude, result.fetched_at, db_path=db_path)
        database.prune_observations(db_path=db_path)
        database.log_ingestion(
            result.source, "success", latitude, longitude,
            rows_fetched=len(window), latest_observation_time=result.latest_observation_time,
            db_path=db_path,
        )
    except (weather_api.WeatherAPIError, ValueError) as exc:
        database.log_ingestion(
            "open-meteo-forecast", "error", latitude, longitude, message=str(exc), db_path=db_path
        )
        notes.append(f"Live API unavailable: {exc}")
        cached = database.load_cached_observations(
            latitude, longitude, limit=config.MONITOR_WINDOW_DAYS * 24, db_path=db_path
        )
        if not cached.empty:
            window = cached.drop(columns=["fetched_at"], errors="ignore")
            stale = True
            notes.append("Showing previously saved data (STALE).")

    # 2) Load model + reference data.
    artifact = None
    model_load_failed = False
    try:
        artifact = model_training.load_model_artifact(model_path)
    except model_training.ModelLoadError as exc:
        model_load_failed = True
        notes.append(str(exc))
    if artifact is None and not model_load_failed:
        notes.append("No trained model yet - open Model Lab and train one.")
    reference = model_training.load_reference(reference_path)

    quality_report = drift_report = None
    prediction_result: prediction.PredictionResult | None = None
    prediction_failed = False

    if window is not None and not window.empty:
        # 3) Data quality.
        bounds = (
            data_quality.reference_bounds_from(reference, config.FEATURES)
            if reference is not None else None
        )
        quality_report = data_quality.assess_quality(window, config.FEATURES, reference_bounds=bounds)
        # 4) Drift against the training reference.
        drift_report = drift_detection.detect_drift(reference, window, config.FEATURES)
        # 5) Prediction (not for stale data - it would repeat an old situation as if it were new).
        if artifact is not None and not stale:
            try:
                prediction_result = prediction.predict_latest(artifact, window)
            except prediction.PredictionError as exc:
                prediction_failed = True
                notes.append(str(exc))
        elif artifact is not None and stale:
            notes.append("No new prediction was made because the data is stale.")

    # 6) Status + reliability.
    if window is None or window.empty:
        status = "failed"
    elif stale or prediction_failed:
        status = "degraded"
    else:
        status = "ok"

    rel = _reliability_for(
        None if quality_report is None else quality_report.quality_score,
        None if drift_report is None else drift_report.drift_fraction,
        artifact is not None,
        status,
        db_path,
    )

    pred_dict = None
    if prediction_result is not None and prediction_result.observation_time:
        pred_dict = {
            "latitude": latitude, "longitude": longitude,
            "observation_time": prediction_result.observation_time,
            "model_version": prediction_result.model_version,
            "predicted_class": prediction_result.predicted_class,
            "probability": prediction_result.probability,
        }

    cycle_id = database.save_cycle(
        {
            "ts": ts, "source": "api", "latitude": latitude, "longitude": longitude,
            "status": status, "message": " ".join(notes) or "Cycle completed normally.",
            "data_is_stale": stale, "reliability_score": rel.score,
            "reliability_details": rel.to_dict(),
            "duration_s": round(time.monotonic() - started, 2),
            "model_version": None if artifact is None else artifact.get("version"),
        },
        quality=None if quality_report is None else {
            "quality_score": quality_report.quality_score,
            "completeness_pct": quality_report.completeness_pct,
            "status": quality_report.status,
            "details": quality_report.to_dict(),
        },
        drift=None if drift_report is None else {
            "overall_status": drift_report.overall_status,
            "n_tested": drift_report.n_tested,
            "n_drifted": drift_report.n_drifted,
            "details": drift_report.to_dict(),
        },
        prediction=pred_dict,
        db_path=db_path,
    )
    return {
        "cycle_id": cycle_id, "status": status, "stale": stale, "notes": notes,
        "reliability": rel, "quality": quality_report, "drift": drift_report,
        "prediction": prediction_result,
    }


def run_cycle_if_due(
    latitude: float,
    longitude: float,
    interval_seconds: float,
    *,
    force: bool = False,
    db_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any] | None:
    """Run a live cycle only if enough time has passed since the last one.

    Returns the cycle result, or ``None`` when the cycle was skipped (too soon,
    or another cycle is already running). ``force=True`` is used by the
    "Run check now" button but still honours a short minimum gap.
    """
    if not _cycle_lock.acquire(blocking=False):
        return None
    try:
        last = database.get_last_cycle_time("api", latitude, longitude, db_path=db_path)
        elapsed = seconds_since(last)
        min_gap = (
            config.MIN_CYCLE_GAP_SECONDS
            if force
            else max(config.MIN_CYCLE_GAP_SECONDS, 0.9 * float(interval_seconds))
        )
        if elapsed is not None and elapsed < min_gap:
            return None
        return run_monitoring_cycle(latitude, longitude, db_path=db_path, **kwargs)
    finally:
        _cycle_lock.release()


# --------------------------------------------------------------------------- #
# One CSV (incoming dataset) cycle
# --------------------------------------------------------------------------- #
def run_csv_monitoring(
    df: pd.DataFrame,
    features: list[str],
    dataset_label: str,
    *,
    time_col: str | None = None,
    db_path: str | Path | None = None,
    model_path: str | Path | None = None,
    reference_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Monitor an uploaded incoming dataset (quality, drift, batch predictions)."""
    if not _cycle_lock.acquire(blocking=False):
        return None
    try:
        last = database.get_last_cycle_time("csv", db_path=db_path)
        elapsed = seconds_since(last)
        if elapsed is not None and elapsed < config.MIN_CYCLE_GAP_SECONDS:
            return None

        started = time.monotonic()
        notes: list[str] = []
        artifact = None
        try:
            artifact = model_training.load_model_artifact(model_path)
        except model_training.ModelLoadError as exc:
            notes.append(str(exc))
        reference = model_training.load_reference(reference_path)

        bounds = data_quality.reference_bounds_from(reference, features) if reference is not None else None
        quality_report = data_quality.assess_quality(df, features, time_col=time_col, reference_bounds=bounds)
        drift_report = drift_detection.detect_drift(reference, df, features)

        batch: dict[str, Any] | None = None
        prediction_failed = False
        if artifact is not None:
            try:
                scored = prediction.predict_frame(artifact, df)
                batch = {
                    "rows_scored": int(len(scored)),
                    "rain_predicted_share": float(scored["rain_predicted"].mean()),
                    "mean_probability": float(scored["rain_probability"].mean()),
                }
                notes.append(
                    f"Scored {batch['rows_scored']} rows; rain predicted for "
                    f"{batch['rain_predicted_share'] * 100:.1f} % of them."
                )
            except prediction.PredictionError as exc:
                prediction_failed = True
                notes.append(str(exc))
        else:
            notes.append("No trained model available, so no predictions were made.")

        status = "degraded" if prediction_failed else "ok"
        rel = _reliability_for(
            quality_report.quality_score, drift_report.drift_fraction, artifact is not None, status, db_path
        )
        cycle_id = database.save_cycle(
            {
                "source": "csv", "latitude": None, "longitude": None, "status": status,
                "message": f"{dataset_label}: " + " ".join(notes),
                "data_is_stale": False, "reliability_score": rel.score,
                "reliability_details": rel.to_dict(),
                "duration_s": round(time.monotonic() - started, 2),
                "model_version": None if artifact is None else artifact.get("version"),
            },
            quality={
                "quality_score": quality_report.quality_score,
                "completeness_pct": quality_report.completeness_pct,
                "status": quality_report.status,
                "details": quality_report.to_dict(),
            },
            drift={
                "overall_status": drift_report.overall_status,
                "n_tested": drift_report.n_tested,
                "n_drifted": drift_report.n_drifted,
                "details": drift_report.to_dict(),
            },
            db_path=db_path,
        )
        return {
            "cycle_id": cycle_id, "status": status, "notes": notes, "reliability": rel,
            "quality": quality_report, "drift": drift_report, "batch_prediction": batch,
        }
    finally:
        _cycle_lock.release()
