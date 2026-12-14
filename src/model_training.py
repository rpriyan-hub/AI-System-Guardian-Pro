"""Train, evaluate, save and load the Random Forest model - all locally.

No pretrained weights or external prediction services are used. The model starts
as an *untrained* scikit-learn ``RandomForestClassifier`` and learns only from
the data given to it here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config, database, preprocessing, weather_api
from .utils import utc_now, utc_now_iso

ProgressFn = Callable[[str], None]


class ModelLoadError(Exception):
    """The saved model file exists but cannot be read."""


class TrainingError(Exception):
    """Training could not be completed (message is user-facing)."""


@dataclass
class TrainingResult:
    version: str
    trained_at: str
    source: str
    source_detail: str
    features: list[str]
    n_train: int
    n_test: int
    metrics: dict[str, Any]
    model_path: str
    prep_report: preprocessing.PrepReport = field(default_factory=preprocessing.PrepReport)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_model(
    model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series, y_train: pd.Series
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, confusion matrix and a baseline."""
    proba = model.predict_proba(X_test.to_numpy(dtype=float))
    classes = list(model.classes_)
    p1 = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X_test))
    y_pred = (p1 >= config.DECISION_THRESHOLD).astype(int)
    y_true = y_test.to_numpy(dtype=int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    majority = int(y_train.mean() >= 0.5)
    baseline_acc = float(accuracy_score(y_true, np.full_like(y_true, majority)))
    auc: float | None = None
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, p1))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),           # [[TN, FP], [FN, TP]]
        "baseline_accuracy_majority_class": baseline_acc,
        "test_positive_rate": float(y_true.mean()),
        "train_positive_rate": float(y_train.mean()),
        "decision_threshold": config.DECISION_THRESHOLD,
    }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _new_version(db_path: str | Path | None) -> str:
    runs = database.list_model_runs(limit=1000, db_path=db_path)
    return f"v{len(runs) + 1}-{utc_now().strftime('%Y%m%d-%H%M%S')}"


def train_model(
    frame: pd.DataFrame,
    features: list[str],
    *,
    source: str,
    source_detail: str,
    time_col: str | None = None,
    prep_report: preprocessing.PrepReport | None = None,
    test_fraction: float = config.TEST_FRACTION,
    model_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    db_path: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> TrainingResult:
    """Train on the earlier part of ``frame`` and evaluate on the later part.

    ``frame`` must already contain the feature columns and ``config.TARGET_COL``
    (use ``preprocessing.prepare_training_frame``).
    """
    say = progress or (lambda _msg: None)
    if len(frame) < config.MIN_ROWS_FOR_TRAINING:
        raise TrainingError(
            f"Only {len(frame)} usable rows are available; at least "
            f"{config.MIN_ROWS_FOR_TRAINING} are needed for a meaningful model."
        )

    say("Splitting data chronologically (earlier rows train, later rows test)...")
    try:
        train_df, test_df = preprocessing.chronological_split(
            frame, test_fraction=test_fraction, time_col=time_col
        )
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc

    y_train = train_df[config.TARGET_COL].astype(int)
    y_test = test_df[config.TARGET_COL].astype(int)
    if y_train.nunique() < 2:
        raise TrainingError(
            "The training part of the data contains only one class "
            f"(all {'rain' if y_train.iloc[0] == 1 else 'no-rain'}). A model cannot learn "
            "from that. Use a longer period or a location/dataset where both outcomes occur."
        )

    say(f"Training Random Forest on {len(train_df):,} rows (this runs on your computer)...")
    model = RandomForestClassifier(**config.RF_PARAMS)
    model.fit(train_df[features].to_numpy(dtype=float), y_train.to_numpy())

    say(f"Evaluating on {len(test_df):,} later, unseen rows...")
    metrics = evaluate_model(model, test_df[features], y_test, y_train)
    metrics["feature_importance"] = {
        f: float(v) for f, v in zip(features, model.feature_importances_)
    }
    metrics["rf_params"] = {k: v for k, v in config.RF_PARAMS.items()}
    if y_test.nunique() < 2:
        metrics["warning"] = "The test period contains only one class, so some metrics are not informative."
    if time_col and time_col in train_df.columns:
        metrics["train_period"] = [str(train_df[time_col].min()), str(train_df[time_col].max())]
        metrics["test_period"] = [str(test_df[time_col].min()), str(test_df[time_col].max())]

    say("Saving model and reference data...")
    version = _new_version(db_path)
    trained_at = utc_now_iso()
    artifact = {
        "model": model,
        "features": list(features),
        "version": version,
        "trained_at": trained_at,
        "source": source,
        "source_detail": source_detail,
        "target_definition": (
            f"1 if precipitation in the next hour >= {config.RAIN_THRESHOLD_MM} mm "
            "(or the user-supplied 0/1 target column)"
        ),
        "metrics": metrics,
    }
    path = Path(model_path) if model_path else config.MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)

    # Reference sample = TRAINING rows only (never test rows) for drift comparison.
    ref_path = Path(reference_path) if reference_path else config.REFERENCE_PATH
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    reference = train_df[features]
    if len(reference) > config.REFERENCE_MAX_ROWS:
        reference = reference.sample(config.REFERENCE_MAX_ROWS, random_state=config.RANDOM_STATE)
    reference.to_csv(ref_path, index=False)

    database.save_model_run(
        version=version,
        trained_at=trained_at,
        source=source,
        source_detail=source_detail,
        n_train=len(train_df),
        n_test=len(test_df),
        features=list(features),
        metrics=metrics,
        model_path=path,
        db_path=db_path,
    )
    say("Done.")
    return TrainingResult(
        version=version,
        trained_at=trained_at,
        source=source,
        source_detail=source_detail,
        features=list(features),
        n_train=len(train_df),
        n_test=len(test_df),
        metrics=metrics,
        model_path=str(path),
        prep_report=prep_report or preprocessing.PrepReport(),
    )


def train_from_api(
    latitude: float,
    longitude: float,
    days: int = config.DEFAULT_TRAINING_DAYS,
    *,
    db_path: str | Path | None = None,
    progress: ProgressFn | None = None,
    **kwargs: Any,
) -> TrainingResult:
    """Download historical (reanalysis) data from Open-Meteo and train on it."""
    say = progress or (lambda _msg: None)
    start, end = weather_api.historical_date_range(days)
    say(f"Downloading hourly history {start} to {end} from Open-Meteo...")
    try:
        fetched = weather_api.fetch_historical(latitude, longitude, start, end)
    except (weather_api.WeatherAPIError, ValueError) as exc:
        database.log_ingestion(
            "open-meteo-archive", "error", latitude, longitude, message=str(exc), db_path=db_path
        )
        raise TrainingError(f"Could not download training data: {exc}") from exc
    database.log_ingestion(
        "open-meteo-archive", "success", latitude, longitude,
        rows_fetched=len(fetched.data),
        latest_observation_time=fetched.latest_observation_time,
        message=f"{start} to {end}", db_path=db_path,
    )

    say("Cleaning data and creating the 'rain in next hour' target...")
    try:
        frame, report = preprocessing.prepare_training_frame(
            fetched.data, config.FEATURES, time_col=config.TIME_COL, precip_col=config.PRECIP_COL
        )
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    if kwargs.get("save_processed", False):
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(config.PROCESSED_DIR / "last_training_frame.csv", index=False)
    return train_model(
        frame,
        config.FEATURES,
        source="open-meteo-reanalysis",
        source_detail=f"lat={latitude:.4f}, lon={longitude:.4f}, {start} to {end}",
        time_col=config.TIME_COL,
        prep_report=report,
        db_path=db_path,
        progress=progress,
    )


def train_from_dataframe(
    df: pd.DataFrame,
    features: list[str],
    *,
    source_detail: str,
    time_col: str | None = None,
    target_col: str | None = None,
    precip_col: str | None = None,
    db_path: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> TrainingResult:
    """Train from an uploaded CSV (already read into a DataFrame)."""
    say = progress or (lambda _msg: None)
    say("Cleaning data and preparing the target...")
    try:
        frame, report = preprocessing.prepare_training_frame(
            df, features, time_col=time_col, target_col=target_col, precip_col=precip_col
        )
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    return train_model(
        frame,
        features,
        source="csv-upload",
        source_detail=source_detail,
        time_col=time_col,
        prep_report=report,
        db_path=db_path,
        progress=progress,
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_model_artifact(model_path: str | Path | None = None) -> dict[str, Any] | None:
    """Load the saved model. Returns None if no model has been trained yet.

    Only load model files created by this application: joblib files can run code
    when loaded, so never load a ``.joblib`` file from an untrusted source.
    """
    path = Path(model_path) if model_path else config.MODEL_PATH
    if not path.exists():
        return None
    try:
        artifact = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - any failure here means "unreadable file"
        raise ModelLoadError(f"The saved model file could not be loaded ({exc}). Retrain the model.") from exc
    required = {"model", "features", "version"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ModelLoadError("The saved model file has an unexpected format. Retrain the model.")
    return artifact


def load_reference(reference_path: str | Path | None = None) -> pd.DataFrame | None:
    """Load the training reference sample used for drift detection (None if absent)."""
    path = Path(reference_path) if reference_path else config.REFERENCE_PATH
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None
