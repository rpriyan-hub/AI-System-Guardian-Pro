"""Data drift detection with the two-sample Kolmogorov-Smirnov (KS) test.

For each numeric feature the KS test compares the distribution of the incoming
data with the distribution of the training reference data.

    * KS statistic: the largest gap between the two cumulative distributions
      (0 = identical, 1 = completely different).
    * p-value: how surprising such a gap would be if both samples came from the
      same distribution. A small p-value (below alpha) flags *possible* drift.

Please read this before trusting a "drift" flag
-----------------------------------------------
* Drift is a WARNING SIGNAL, not proof that the model got worse. Only
  comparing predictions with real outcomes can show that.
* Weather has seasons and day/night cycles. A short recent window can look
  "different" from two years of history simply because of the time of year.
* Hourly values are correlated with their neighbours, so the p-values are more
  optimistic (smaller) than the test assumes. Treat them as a rough guide.
* Six features are tested at once, so an occasional false alarm is expected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from scipy import stats

from . import config

STATUS_NONE = "No drift detected"
STATUS_MINOR = "Minor drift"
STATUS_SIGNIFICANT = "Significant drift"
STATUS_INSUFFICIENT = "Insufficient data"
STATUS_UNAVAILABLE = "Unavailable"

DRIFT_DISCLAIMER = (
    "Statistical drift is a warning signal, not proof that model performance has degraded. "
    "Seasonality, short windows and correlated hourly values can all trigger it."
)


@dataclass
class FeatureDrift:
    feature: str
    tested: bool
    ks_statistic: float | None = None
    p_value: float | None = None
    drifted: bool = False
    n_reference: int = 0
    n_incoming: int = 0
    reference_mean: float | None = None
    incoming_mean: float | None = None
    reference_std: float | None = None
    incoming_std: float | None = None
    note: str = ""


@dataclass
class DriftReport:
    overall_status: str
    n_tested: int
    n_drifted: int
    alpha: float
    features: list[FeatureDrift] = field(default_factory=list)
    drifted_features: list[str] = field(default_factory=list)
    message: str = ""
    disclaimer: str = DRIFT_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def drift_fraction(self) -> float | None:
        """Share of tested features that drifted (None if nothing could be tested)."""
        return None if self.n_tested == 0 else self.n_drifted / self.n_tested

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(f) for f in self.features])


def overall_status(n_tested: int, n_drifted: int) -> str:
    """Map the number of drifted features to an overall label."""
    if n_tested == 0:
        return STATUS_INSUFFICIENT
    if n_drifted == 0:
        return STATUS_NONE
    if n_drifted / n_tested <= 1 / 3:
        return STATUS_MINOR
    return STATUS_SIGNIFICANT


def detect_drift(
    reference: pd.DataFrame | None,
    incoming: pd.DataFrame | None,
    features: list[str],
    alpha: float = config.DRIFT_P_THRESHOLD,
    min_samples: int = config.MIN_DRIFT_SAMPLES,
) -> DriftReport:
    """Compare ``incoming`` with ``reference`` feature by feature using the KS test."""
    if reference is None or reference.empty:
        return DriftReport(
            overall_status=STATUS_UNAVAILABLE, n_tested=0, n_drifted=0, alpha=alpha,
            message="No training reference data is available yet. Train a model first.",
        )
    if incoming is None or incoming.empty:
        return DriftReport(
            overall_status=STATUS_INSUFFICIENT, n_tested=0, n_drifted=0, alpha=alpha,
            message="There is no incoming data to compare.",
        )

    results: list[FeatureDrift] = []
    for feature in features:
        if feature not in reference.columns or feature not in incoming.columns:
            results.append(FeatureDrift(feature=feature, tested=False, note="Column missing in reference or incoming data."))
            continue
        ref = pd.to_numeric(reference[feature], errors="coerce").dropna()
        inc = pd.to_numeric(incoming[feature], errors="coerce").dropna()
        if len(ref) < min_samples or len(inc) < min_samples:
            results.append(FeatureDrift(
                feature=feature, tested=False, n_reference=len(ref), n_incoming=len(inc),
                note=f"Need at least {min_samples} values in both datasets.",
            ))
            continue
        ks = stats.ks_2samp(ref.to_numpy(), inc.to_numpy())
        results.append(FeatureDrift(
            feature=feature, tested=True,
            ks_statistic=float(ks.statistic), p_value=float(ks.pvalue),
            drifted=bool(ks.pvalue < alpha),
            n_reference=len(ref), n_incoming=len(inc),
            reference_mean=float(ref.mean()), incoming_mean=float(inc.mean()),
            reference_std=float(ref.std()), incoming_std=float(inc.std()),
        ))

    tested = [r for r in results if r.tested]
    drifted = [r.feature for r in tested if r.drifted]
    status = overall_status(len(tested), len(drifted))
    if not tested:
        message = "Not enough overlapping data to test any feature."
    elif drifted:
        message = "Possible drift in: " + ", ".join(drifted) + ". " + DRIFT_DISCLAIMER
    else:
        message = "No feature shows a statistically significant difference from the training data."
    return DriftReport(
        overall_status=status, n_tested=len(tested), n_drifted=len(drifted), alpha=alpha,
        features=results, drifted_features=drifted, message=message,
    )
