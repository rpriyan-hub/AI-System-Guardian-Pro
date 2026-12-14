"""Tests for the reliability score."""

from __future__ import annotations

import pytest

from src import reliability


def test_perfect_inputs_give_100():
    result = reliability.compute_reliability(100, 0.0, True, 0.0)
    assert result.score == 100.0
    assert result.level == reliability.LEVEL_HEALTHY
    assert not result.partial


def test_weighted_average_is_correct():
    # 0.35*80 + 0.25*50 + 0.25*100 + 0.15*100 = 28 + 12.5 + 25 + 15 = 80.5
    result = reliability.compute_reliability(80, 0.5, True, 0.0)
    assert result.score == pytest.approx(80.5)


def test_no_model_costs_a_quarter():
    with_model = reliability.compute_reliability(100, 0.0, True, 0.0).score
    without = reliability.compute_reliability(100, 0.0, False, 0.0).score
    assert with_model - without == pytest.approx(25.0)


def test_unmeasured_components_are_dropped_and_marked_partial():
    result = reliability.compute_reliability(None, None, True, None)
    assert result.partial
    assert result.score == 100.0  # only model availability could be measured
    assert "partial" in result.explanation.lower()


def test_nothing_measurable_gives_unknown():
    # Model availability is always measurable, so give it zero weight to leave nothing usable.
    result = reliability.compute_reliability(
        None, None, False, None,
        weights={"data_quality": 0.5, "data_drift": 0.5, "model_availability": 0.0, "monitoring_errors": 0.0},
    )
    assert result.score is None
    assert result.level == reliability.LEVEL_UNKNOWN


def test_level_thresholds():
    assert reliability.level_from_score(90) == reliability.LEVEL_HEALTHY
    assert reliability.level_from_score(70) == reliability.LEVEL_ATTENTION
    assert reliability.level_from_score(30) == reliability.LEVEL_AT_RISK
    assert reliability.level_from_score(None) == reliability.LEVEL_UNKNOWN


def test_error_rate_counts_failed_and_degraded():
    assert reliability.error_rate_from_counts(0, 0, 0) is None
    assert reliability.error_rate_from_counts(10, 2, 2) == pytest.approx(0.3)
    assert reliability.error_rate_from_counts(2, 2, 2) == 1.0


def test_explanation_mentions_heuristic():
    assert "heuristic" in reliability.compute_reliability(90, 0.1, True, 0.1).explanation.lower()
