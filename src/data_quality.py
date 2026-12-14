"""Data quality monitoring.

Checks performed on a block of incoming data:

* missing values and **completeness %**
* duplicate records
* invalid data types (text where numbers are expected)
* outliers (IQR rule)
* physically implausible values (e.g. humidity 140 %)

The quality score (0-100) is a transparent penalty system, not a statistical
probability. Penalties are listed in the report so the user can see exactly why
the score is what it is. Any implausible or non-numeric value additionally caps
the score at 89 (below "Good"), because a handful of impossible readings is a
real defect even when the percentage is tiny.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import config

# Penalty weights (score = 100 - sum of penalties, floored at 0).
PENALTY_WEIGHTS = {
    "missing_or_invalid_cells": 1.0,   # per 1 % of cells that are empty or non-numeric
    "implausible_cells": 2.0,          # per 1 % of cells outside physical limits
    "duplicate_rows": 0.5,             # per 1 % of duplicate rows
    "outlier_cells": 0.25,             # per 1 % of cells flagged as outliers
}
GOOD_SCORE = 90.0
WARNING_SCORE = 70.0
# Any physically implausible or non-numeric value is a real defect even when it is only a few
# cells, so it keeps the score below the "Good" threshold (stays visible as "Warning" at best).
HARD_PROBLEM_CAP = 89.0


@dataclass
class QualityReport:
    n_rows: int
    n_features_checked: int
    completeness_pct: float
    missing_by_column: dict[str, int]
    invalid_type_by_column: dict[str, int]
    n_duplicate_rows: int
    duplicate_pct: float
    implausible_by_column: dict[str, int]
    outliers_by_column: dict[str, int]
    penalties: dict[str, float]
    quality_score: float
    status: str
    alerts: list[dict[str, str]] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def status_from_score(score: float | None) -> str:
    if score is None:
        return "No data"
    if score >= GOOD_SCORE:
        return "Good"
    if score >= WARNING_SCORE:
        return "Warning"
    return "Critical"


def reference_bounds_from(reference: pd.DataFrame, features: list[str]) -> dict[str, tuple[float, float]]:
    """IQR outlier fences computed from reference (training) data."""
    bounds: dict[str, tuple[float, float]] = {}
    for col in features:
        if col not in reference.columns:
            continue
        values = pd.to_numeric(reference[col], errors="coerce").dropna()
        if len(values) < 20:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            bounds[col] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
    return bounds


def assess_quality(
    df: pd.DataFrame,
    features: list[str],
    *,
    time_col: str | None = config.TIME_COL,
    plausible_ranges: dict[str, tuple[float, float]] | None = None,
    reference_bounds: dict[str, tuple[float, float]] | None = None,
) -> QualityReport:
    """Run all quality checks on ``df`` for the given feature columns."""
    ranges = plausible_ranges if plausible_ranges is not None else config.PLAUSIBLE_RANGES
    n_rows = int(len(df))
    alerts: list[dict[str, str]] = []

    if n_rows == 0 or not features:
        return QualityReport(
            n_rows=n_rows, n_features_checked=len(features), completeness_pct=0.0,
            missing_by_column={}, invalid_type_by_column={}, n_duplicate_rows=0, duplicate_pct=0.0,
            implausible_by_column={}, outliers_by_column={}, penalties={}, quality_score=0.0,
            status="No data",
            alerts=[{"severity": "critical", "message": "No data rows were received."}],
        )

    missing_columns = [f for f in features if f not in df.columns]
    present = [f for f in features if f in df.columns]
    if missing_columns:
        alerts.append({
            "severity": "critical",
            "message": "Expected columns are absent: " + ", ".join(missing_columns),
        })

    numeric = pd.DataFrame(index=df.index)
    invalid_type: dict[str, int] = {}
    missing_by_col: dict[str, int] = {}
    for col in present:
        raw = df[col]
        blank_free = raw.replace(r"^\s*$", np.nan, regex=True) if raw.dtype == object or str(raw.dtype).startswith(("str", "string")) else raw
        coerced = pd.to_numeric(blank_free, errors="coerce")
        n_invalid = int((coerced.isna() & blank_free.notna()).sum())
        if n_invalid:
            invalid_type[col] = n_invalid
        missing_by_col[col] = int(blank_free.isna().sum())
        numeric[col] = coerced.astype(float)
    for col in missing_columns:
        missing_by_col[col] = n_rows

    total_cells = n_rows * len(features)
    usable_cells = int(numeric.notna().sum().sum()) if present else 0
    completeness = 100.0 * usable_cells / total_cells if total_cells else 0.0
    unusable_pct = 100.0 - completeness

    # Duplicates: duplicate timestamps (when a time column exists) or fully identical rows.
    dup_mask = df.duplicated()
    if time_col and time_col in df.columns:
        dup_mask = dup_mask | df.duplicated(subset=[time_col])
    n_dup = int(dup_mask.sum())
    dup_pct = 100.0 * n_dup / n_rows

    # Implausible values.
    implausible: dict[str, int] = {}
    for col in present:
        if col in ranges:
            low, high = ranges[col]
            n_bad = int(((numeric[col] < low) | (numeric[col] > high)).sum())
            if n_bad:
                implausible[col] = n_bad
    implausible_pct = 100.0 * sum(implausible.values()) / total_cells if total_cells else 0.0

    # Outliers (implausible values are excluded so they are not counted twice).
    outliers: dict[str, int] = {}
    for col in present:
        series = numeric[col].dropna()
        if col in ranges:
            low_r, high_r = ranges[col]
            series = series[(series >= low_r) & (series <= high_r)]
        if reference_bounds and col in reference_bounds:
            low, high = reference_bounds[col]
        elif len(series) >= 8:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        else:
            continue
        n_out = int(((series < low) | (series > high)).sum())
        if n_out:
            outliers[col] = n_out
    outlier_pct = 100.0 * sum(outliers.values()) / total_cells if total_cells else 0.0

    penalties = {
        "missing_or_invalid_cells": round(unusable_pct * PENALTY_WEIGHTS["missing_or_invalid_cells"], 2),
        "implausible_cells": round(implausible_pct * PENALTY_WEIGHTS["implausible_cells"], 2),
        "duplicate_rows": round(dup_pct * PENALTY_WEIGHTS["duplicate_rows"], 2),
        "outlier_cells": round(outlier_pct * PENALTY_WEIGHTS["outlier_cells"], 2),
    }
    score = float(max(0.0, 100.0 - sum(penalties.values())))
    capped_by_hard_problem = False
    if (implausible or invalid_type) and score > HARD_PROBLEM_CAP:
        score = HARD_PROBLEM_CAP
        capped_by_hard_problem = True
    if missing_columns:
        score = min(score, 30.0)  # a missing expected column is a serious structural problem

    # Alerts (human-readable).
    for col, n in invalid_type.items():
        alerts.append({"severity": "critical", "message": f"'{col}': {n} non-numeric value(s) found."})
    for col, n in implausible.items():
        low, high = ranges[col]
        alerts.append({
            "severity": "critical",
            "message": f"'{col}': {n} physically implausible value(s) outside {low:g} to {high:g}.",
        })
    for col, n in missing_by_col.items():
        if n and col not in missing_columns:
            sev = "warning" if n / n_rows < 0.2 else "critical"
            alerts.append({"severity": sev, "message": f"'{col}': {n} missing value(s) ({100*n/n_rows:.1f} %)."})
    if n_dup:
        alerts.append({"severity": "warning", "message": f"{n_dup} duplicate record(s) ({dup_pct:.1f} %)."})
    for col, n in outliers.items():
        alerts.append({"severity": "info", "message": f"'{col}': {n} statistical outlier(s)."})
    if capped_by_hard_problem:
        alerts.append({
            "severity": "info",
            "message": f"Score capped at {HARD_PROBLEM_CAP:.0f} because implausible or non-numeric values were found.",
        })
    if not alerts:
        alerts.append({"severity": "info", "message": "No data quality problems detected."})

    return QualityReport(
        n_rows=n_rows,
        n_features_checked=len(features),
        completeness_pct=round(completeness, 2),
        missing_by_column=missing_by_col,
        invalid_type_by_column=invalid_type,
        n_duplicate_rows=n_dup,
        duplicate_pct=round(dup_pct, 2),
        implausible_by_column=implausible,
        outliers_by_column=outliers,
        penalties=penalties,
        quality_score=round(score, 1),
        status=status_from_score(score),
        alerts=alerts,
        missing_columns=missing_columns,
    )
