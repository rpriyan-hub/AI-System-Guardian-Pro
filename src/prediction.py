"""Prediction pipeline: use the locally trained model to estimate rain probability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import config


class PredictionError(Exception):
    """The model cannot make a prediction from the given data (message is user-facing)."""


@dataclass
class PredictionResult:
    predicted_class: int          # 1 = rain expected in the next hour, 0 = no rain
    probability: float            # model's probability for class 1 (NOT a calibrated guarantee)
    model_version: str
    observation_time: str | None
    inputs: dict[str, float]


def _check_features(artifact: dict[str, Any], df: pd.DataFrame) -> list[str]:
    features: list[str] = list(artifact["features"])
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise PredictionError(
            "The active model was trained on features that this data does not contain: "
            + ", ".join(missing)
            + ". Retrain the model with features that match the data you are monitoring."
        )
    return features


def probability_of_rain(artifact: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1 for each row of X (columns must match the model features)."""
    model = artifact["model"]
    proba = model.predict_proba(X[artifact["features"]].to_numpy(dtype=float))
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return proba[:, classes.index(1)]


def predict_frame(artifact: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Predict for every complete row. Returns a copy with ``rain_probability`` and ``rain_predicted``."""
    features = _check_features(artifact, df)
    work = df.copy()
    for col in features:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    complete = work.dropna(subset=features).copy()
    if complete.empty:
        raise PredictionError("No rows with complete feature values are available for prediction.")
    complete["rain_probability"] = probability_of_rain(artifact, complete)
    complete["rain_predicted"] = (complete["rain_probability"] >= config.DECISION_THRESHOLD).astype(int)
    return complete


def predict_latest(artifact: dict[str, Any], df: pd.DataFrame, time_col: str = config.TIME_COL) -> PredictionResult:
    """Predict from the most recent row that has all required features."""
    scored = predict_frame(artifact, df)
    if time_col in scored.columns:
        scored = scored.sort_values(time_col)
    row = scored.iloc[-1]
    obs_time = None
    if time_col in scored.columns and pd.notna(row[time_col]):
        obs_time = pd.Timestamp(row[time_col]).isoformat()
    return PredictionResult(
        predicted_class=int(row["rain_predicted"]),
        probability=float(row["rain_probability"]),
        model_version=str(artifact.get("version", "unknown")),
        observation_time=obs_time,
        inputs={f: float(row[f]) for f in artifact["features"]},
    )
