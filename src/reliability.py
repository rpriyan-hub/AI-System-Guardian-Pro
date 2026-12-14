"""System reliability score.

The score is a transparent, weighted *heuristic* between 0 and 100. It is NOT a
calibrated probability that the model is correct, and it should not be read as a
guarantee of anything. It only summarises four health signals:

    Component              Weight   Component score (0-100)
    ---------------------  ------   --------------------------------------------
    Data quality            35 %    the quality score of the latest data
    Data drift              25 %    100 x (1 - share of tested features that drifted)
    Model availability      25 %    100 if a trained model is loaded, otherwise 0
    Monitoring errors       15 %    100 x (1 - weighted failure rate of recent cycles)
                                    (failed cycle = 1, degraded/stale cycle = 0.5)

If a component cannot be measured (for example drift before any model exists)
it is left out and the remaining weights are rescaled; the result is then marked
as "partial" so the user knows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from . import config

LEVEL_HEALTHY = "Healthy"
LEVEL_ATTENTION = "Needs attention"
LEVEL_AT_RISK = "At risk"
LEVEL_UNKNOWN = "Unknown"


@dataclass
class ReliabilityResult:
    score: float | None
    level: str
    partial: bool
    components: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def level_from_score(score: float | None) -> str:
    if score is None:
        return LEVEL_UNKNOWN
    if score >= 85:
        return LEVEL_HEALTHY
    if score >= 60:
        return LEVEL_ATTENTION
    return LEVEL_AT_RISK


def error_rate_from_counts(total: int, failed: int, degraded: int) -> float | None:
    """Weighted failure rate of recent cycles (failed = 1, degraded = 0.5)."""
    if total <= 0:
        return None
    return min(1.0, (failed + 0.5 * degraded) / total)


def compute_reliability(
    quality_score: float | None,
    drift_fraction: float | None,
    model_available: bool,
    error_rate: float | None,
    weights: dict[str, float] | None = None,
) -> ReliabilityResult:
    """Combine the four signals into one 0-100 score with a full breakdown."""
    w = weights or config.RELIABILITY_WEIGHTS
    components = [
        {
            "name": "Data quality",
            "key": "data_quality",
            "weight": w["data_quality"],
            "score": None if quality_score is None else float(max(0.0, min(100.0, quality_score))),
            "detail": "Latest data quality score." if quality_score is not None else "No data assessed yet.",
        },
        {
            "name": "Data drift",
            "key": "data_drift",
            "weight": w["data_drift"],
            "score": None if drift_fraction is None else 100.0 * (1.0 - float(drift_fraction)),
            "detail": (
                f"{drift_fraction * 100:.0f} % of tested features show possible drift."
                if drift_fraction is not None
                else "Drift could not be measured (no reference data or too little incoming data)."
            ),
        },
        {
            "name": "Model availability",
            "key": "model_availability",
            "weight": w["model_availability"],
            "score": 100.0 if model_available else 0.0,
            "detail": "A trained model is loaded." if model_available else "No usable trained model.",
        },
        {
            "name": "Monitoring errors",
            "key": "monitoring_errors",
            "weight": w["monitoring_errors"],
            "score": None if error_rate is None else 100.0 * (1.0 - float(error_rate)),
            "detail": (
                f"Weighted failure rate of recent cycles: {error_rate * 100:.0f} %."
                if error_rate is not None
                else "No monitoring cycles recorded yet."
            ),
        },
    ]

    available = [c for c in components if c["score"] is not None]
    total_weight = sum(c["weight"] for c in available)
    if not available or total_weight <= 0:
        return ReliabilityResult(
            score=None, level=LEVEL_UNKNOWN, partial=True, components=components,
            explanation="Nothing could be measured yet. Run a monitoring check first.",
        )
    score = sum(c["score"] * c["weight"] for c in available) / total_weight
    partial = len(available) < len(components)
    for c in components:
        c["effective_weight"] = (c["weight"] / total_weight) if c["score"] is not None else 0.0

    parts = " + ".join(
        f"{c['effective_weight'] * 100:.0f} % x {c['name'].lower()} ({c['score']:.0f})"
        for c in components if c["score"] is not None
    )
    explanation = f"Score = {parts} = {score:.1f}. This is a heuristic indicator, not a calibrated probability."
    if partial:
        explanation += " Some components could not be measured and were left out (partial score)."
    return ReliabilityResult(
        score=round(score, 1), level=level_from_score(score), partial=partial,
        components=components, explanation=explanation,
    )
