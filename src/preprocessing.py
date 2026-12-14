"""Data cleaning, target creation and the chronological train/test split.

No-leakage rules implemented here
---------------------------------
1. The target for row *t* ("rain in hour t+1") is built from the NEXT row's
   precipitation only; the precipitation of row *t* itself is never a feature.
2. The split is chronological: the model trains on the earlier 80 % of the
   timeline and is tested on the later 20 %. Rows are never shuffled.
3. Target creation happens BEFORE rows with missing features are dropped, so a
   dropped row can never "stitch together" two hours that are not neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class PrepReport:
    """What happened to the data during preparation (shown to the user)."""

    rows_in: int = 0
    rows_out: int = 0
    invalid_time_rows: int = 0
    duplicate_time_rows: int = 0
    rows_without_target: int = 0
    rows_missing_features: int = 0
    positive_rate: float | None = None
    notes: list[str] = field(default_factory=list)


def coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return a copy where the given columns are numeric (bad values become NaN)."""
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def create_next_hour_target(
    df: pd.DataFrame,
    precip_col: str = config.PRECIP_COL,
    time_col: str | None = config.TIME_COL,
    threshold: float = config.RAIN_THRESHOLD_MM,
    target_col: str = config.TARGET_COL,
) -> pd.DataFrame:
    """Add ``target_col`` = 1 if the NEXT hour's precipitation >= threshold, else 0.

    * The last row has no "next hour" so its target is missing (NaN).
    * If a time column is given, the next row must be exactly 1 hour later;
      otherwise the target is NaN (a gap would make the label meaningless).
    """
    if precip_col not in df.columns:
        raise ValueError(f"Precipitation column '{precip_col}' not found.")
    out = df.copy()
    precip = pd.to_numeric(out[precip_col], errors="coerce")
    next_precip = precip.shift(-1)
    target = pd.Series(np.where(next_precip >= threshold, 1.0, 0.0), index=out.index)
    target[next_precip.isna()] = np.nan
    if time_col is not None and time_col in out.columns:
        times = pd.to_datetime(out[time_col], errors="coerce")
        gap = times.shift(-1) - times
        target[gap != pd.Timedelta(hours=1)] = np.nan
    out[target_col] = target
    return out


def chronological_split(
    df: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    time_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split in time order: earlier rows -> train, later rows -> test (no shuffling)."""
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5.")
    data = df
    if time_col is not None and time_col in df.columns:
        data = df.sort_values(time_col, kind="stable")
    data = data.reset_index(drop=True)
    cut = int(round(len(data) * (1 - test_fraction)))
    if cut < 1 or cut >= len(data):
        raise ValueError("Not enough rows to create both a training and a test set.")
    return data.iloc[:cut].copy(), data.iloc[cut:].copy()


def prepare_training_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    time_col: str | None = None,
    target_col: str | None = None,
    precip_col: str | None = None,
    threshold: float = config.RAIN_THRESHOLD_MM,
) -> tuple[pd.DataFrame, PrepReport]:
    """Clean raw data and return ``(frame, report)`` ready for training.

    Provide EITHER ``target_col`` (ready 0/1 labels) OR ``precip_col`` (the target
    is generated from the next hour's precipitation). Providing neither raises a
    ``ValueError`` explaining what is missing - training never pretends to work.
    """
    report = PrepReport(rows_in=len(df))
    if not feature_cols:
        raise ValueError("No feature columns were selected.")
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError("Feature columns not found in the data: " + ", ".join(missing))
    if target_col is None and precip_col is None:
        raise ValueError(
            "The dataset has no target information. Provide either a precipitation column "
            "(the app builds 'rain in the next hour' from it) or a ready-made 0/1 target "
            "column. Without one of these the model cannot be trained."
        )

    work = df.copy()

    # 1) Time handling: parse, drop unusable timestamps, sort, remove duplicate hours.
    if time_col:
        if time_col not in work.columns:
            raise ValueError(f"Time column '{time_col}' not found.")
        work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
        report.invalid_time_rows = int(work[time_col].isna().sum())
        work = work.dropna(subset=[time_col])
        work = work.sort_values(time_col, kind="stable")
        before = len(work)
        work = work.drop_duplicates(subset=[time_col], keep="first")
        report.duplicate_time_rows = before - len(work)
        work = work.reset_index(drop=True)
    else:
        report.notes.append(
            "No time column selected: rows are assumed to be in time order, one row per hour."
        )

    # 2) Numeric features.
    work = coerce_numeric(work, feature_cols)

    # 3) Target (built BEFORE dropping rows so neighbours stay correct).
    if target_col is not None:
        if target_col not in work.columns:
            raise ValueError(f"Target column '{target_col}' not found.")
        raw_target = pd.to_numeric(work[target_col], errors="coerce")
        bad = raw_target.dropna()
        if not bad.empty and not bad.isin([0, 1]).all():
            raise ValueError(
                f"Target column '{target_col}' must contain only 0 and 1 "
                f"(found other values such as {sorted(bad.unique())[:5]})."
            )
        work[config.TARGET_COL] = raw_target
    else:
        if precip_col not in work.columns:
            raise ValueError(f"Precipitation column '{precip_col}' not found.")
        work = create_next_hour_target(
            work, precip_col=precip_col, time_col=time_col, threshold=threshold
        )

    # 4) Drop rows that cannot be used.
    no_target = work[config.TARGET_COL].isna()
    report.rows_without_target = int(no_target.sum())
    work = work.loc[~no_target]
    missing_feat = work[feature_cols].isna().any(axis=1)
    report.rows_missing_features = int(missing_feat.sum())
    work = work.loc[~missing_feat].reset_index(drop=True)
    work[config.TARGET_COL] = work[config.TARGET_COL].astype(int)

    report.rows_out = len(work)
    if report.rows_out:
        report.positive_rate = float(work[config.TARGET_COL].mean())
    if report.rows_out == 0:
        extra = ""
        if target_col is None and time_col:
            extra = (
                " Because the target is built from the next hour, rows must be spaced exactly "
                "1 hour apart in the time column."
            )
        raise ValueError("No usable rows remain after cleaning." + extra)
    return work, report
