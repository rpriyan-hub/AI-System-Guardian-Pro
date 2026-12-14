"""Tests for CSV reading, summaries and validation messages."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config, csv_ingestion
from src.csv_ingestion import CSVValidationError


def test_reads_valid_csv():
    df = csv_ingestion.read_csv(b"time,temperature_2m\n2025-01-01 00:00,25.1\n2025-01-01 01:00,25.4\n")
    assert df.shape == (2, 2)


def test_empty_file_is_rejected():
    with pytest.raises(CSVValidationError, match="empty"):
        csv_ingestion.read_csv(b"")


def test_header_only_is_rejected():
    with pytest.raises(CSVValidationError, match="no data rows"):
        csv_ingestion.read_csv(b"a,b,c\n")


def test_excel_file_gets_helpful_message():
    with pytest.raises(CSVValidationError, match="Excel"):
        csv_ingestion.read_csv(b"PK\x03\x04rest-of-zip")


def test_missing_header_is_rejected():
    with pytest.raises(CSVValidationError):
        csv_ingestion.read_csv(b",\n,\n")


def test_semicolon_separated_file_is_handled():
    df = csv_ingestion.read_csv(b"a;b\n1;2\n3;4\n")
    assert list(df.columns) == ["a", "b"]


def test_latin1_file_is_handled():
    df = csv_ingestion.read_csv("name,temp\nMadrás,30\n".encode("latin-1"))
    assert df.shape == (1, 2)


def test_summary_counts():
    df = pd.DataFrame({"a": [1, 1, None], "b": ["x", "x", "y"]})
    s = csv_ingestion.summarize(df)
    assert s["n_rows"] == 3 and s["n_cols"] == 2
    assert s["missing_total"] == 1
    assert s["missing_by_column"]["a"] == 1
    assert s["duplicate_rows"] == 1   # rows 0 and 1 are identical
    assert "a" in s["dtypes"]


def test_feature_check_reports_every_problem():
    df = pd.DataFrame({
        "good": [1.0, 2.0, 3.0],
        "text": ["1", "abc", "3"],
        "empty": [None, None, None],
        "flat": [5, 5, 5],
    })
    check = csv_ingestion.check_feature_columns(df, ["good", "text", "empty", "flat", "ghost"])
    assert not check.ok
    assert check.missing_columns == ["ghost"]
    assert "text" in check.non_numeric and check.non_numeric["text"]["bad_count"] == 1
    assert check.all_empty == ["empty"]
    assert check.constant == ["flat"]
    assert len(check.errors) == 3        # missing, all-empty, non-numeric
    assert len(check.warnings) == 1      # constant column is only a warning


def test_feature_check_passes_clean_numeric_columns():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.5], "b": [4, 5, 7]})
    check = csv_ingestion.check_feature_columns(df, ["a", "b"])
    assert check.ok and not check.warnings


def test_feature_check_requires_selection():
    assert not csv_ingestion.check_feature_columns(pd.DataFrame({"a": [1]}), []).ok


def test_suggest_features_prefers_standard_weather_columns():
    df = pd.DataFrame({c: [1.0, 2.0] for c in config.FEATURES + ["other"]})
    assert csv_ingestion.suggest_feature_columns(df) == config.FEATURES
    assert csv_ingestion.suggest_feature_columns(pd.DataFrame({"x": [1.0], "y": ["a"]})) == ["x"]


def test_detect_time_column():
    df = pd.DataFrame({"time": ["2025-01-01 00:00", "2025-01-01 01:00"], "v": [1, 2]})
    assert csv_ingestion.detect_time_column(df) == "time"
    assert csv_ingestion.detect_time_column(pd.DataFrame({"v": [1, 2]})) is None


def test_save_upload_sanitises_name(tmp_path):
    path = csv_ingestion.save_upload(b"a,b\n1,2\n", "../../my weird file!.csv", "training", tmp_path)
    assert path.parent == tmp_path
    assert path.exists() and path.name.startswith("training_") and path.suffix == ".csv"
    assert ".." not in path.name and " " not in path.name


def test_sample_files_load_and_match_expectations():
    root = config.PROJECT_ROOT / "sample_data"
    training = csv_ingestion.read_csv(root / "sample_training_weather.csv")
    assert set(config.FEATURES + ["precipitation", "time"]).issubset(training.columns)
    no_target = csv_ingestion.read_csv(root / "sample_training_no_target.csv")
    assert "precipitation" not in no_target.columns
