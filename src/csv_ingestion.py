"""CSV upload handling: safe reading, summaries, and column validation.

The goal is that a bad file produces a *clear message*, never a crash and never
a silent "fix". Columns that cannot be used are reported to the user.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from . import config
from .utils import utc_now

MAX_UPLOAD_MB = 50
_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")


class CSVValidationError(ValueError):
    """Raised when an uploaded file cannot be used. The message is shown to the user."""


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _to_bytes(source: bytes | str | Path | BinaryIO) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise CSVValidationError(f"File not found: {path.name}")
        return path.read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "read"):
        return source.read()
    raise CSVValidationError("Unsupported file input.")


def read_csv(source: bytes | str | Path | BinaryIO, max_mb: int = MAX_UPLOAD_MB) -> pd.DataFrame:
    """Read a CSV into a DataFrame, raising ``CSVValidationError`` with a helpful message."""
    raw = _to_bytes(source)
    if len(raw) == 0:
        raise CSVValidationError("The file is empty (0 bytes).")
    if len(raw) > max_mb * 1024 * 1024:
        raise CSVValidationError(f"The file is larger than {max_mb} MB. Please upload a smaller file.")
    if raw[:4] == b"PK\x03\x04":
        raise CSVValidationError(
            "This looks like an Excel (.xlsx) file, not a CSV. In Excel use "
            "File > Save As > 'CSV (Comma delimited)' and upload that file."
        )

    df: pd.DataFrame | None = None
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            # A single column whose header contains ';' or tab usually means a different separator.
            if df.shape[1] == 1:
                header = str(df.columns[0])
                for sep in (";", "\t", "|"):
                    if sep in header:
                        df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=sep)
                        break
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise CSVValidationError("The file has no data (no header row found).") from exc
        except pd.errors.ParserError as exc:
            raise CSVValidationError(
                f"The file could not be parsed as CSV. Details: {exc}"
            ) from exc
    if df is None:
        raise CSVValidationError(
            f"The file's text encoding is not supported ({last_error}). Save it as UTF-8 CSV."
        )

    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise CSVValidationError("The file contains a header but no data rows.")
    if all(c.startswith("Unnamed") for c in df.columns):
        raise CSVValidationError(
            "No column names were found. The first row of the file must contain column names."
        )
    return df


def save_upload(
    raw: bytes, original_name: str, role: str, upload_dir: str | Path | None = None
) -> Path:
    """Store the uploaded bytes under data/uploads with a safe, unique file name."""
    folder = Path(upload_dir) if upload_dir else config.UPLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem).strip("._") or "dataset"
    stamp = utc_now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{role}_{stamp}_{stem}.csv"
    path.write_bytes(raw)
    return path


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def summarize(df: pd.DataFrame) -> dict:
    """Row/column counts, missing values, duplicates and data types."""
    missing = df.isna().sum()
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_total": int(missing.sum()),
        "missing_by_column": missing.astype(int).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1_048_576, 3),
    }


def detect_time_column(df: pd.DataFrame) -> str | None:
    """Best guess for the timestamp column (None if nothing looks like one)."""
    candidates = [c for c in df.columns if str(c).lower() in {"time", "datetime", "timestamp", "date", "date_time"}]
    for col in candidates:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.9:
            return col
    return None


def suggest_feature_columns(df: pd.DataFrame) -> list[str]:
    """Default feature selection: the standard weather features that exist in the file."""
    standard = [c for c in config.FEATURES if c in df.columns]
    if standard:
        return standard
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class ColumnCheck:
    """Result of checking that selected columns are usable as numeric features."""

    missing_columns: list[str] = field(default_factory=list)
    non_numeric: dict[str, dict] = field(default_factory=dict)   # col -> {bad_count, examples}
    all_empty: list[str] = field(default_factory=list)
    constant: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_feature_columns(df: pd.DataFrame, feature_cols: list[str]) -> ColumnCheck:
    """Validate the chosen feature columns and explain every problem (nothing is ignored silently)."""
    check = ColumnCheck()
    if not feature_cols:
        check.errors.append("No feature columns selected. Choose at least one column.")
        return check

    for col in feature_cols:
        if col not in df.columns:
            check.missing_columns.append(col)
            continue
        series = df[col]
        if series.isna().all():
            check.all_empty.append(col)
            continue
        if not pd.api.types.is_numeric_dtype(series):
            text = series.astype("string").str.strip()
            coerced = pd.to_numeric(text.replace("", pd.NA), errors="coerce")
            bad_mask = coerced.isna() & text.notna() & (text != "")
            if bad_mask.any():
                check.non_numeric[col] = {
                    "bad_count": int(bad_mask.sum()),
                    "examples": [str(v) for v in text[bad_mask].unique()[:5]],
                }
        valid = pd.to_numeric(series, errors="coerce").dropna()
        if len(valid) > 1 and valid.nunique() == 1:
            check.constant.append(col)

    if check.missing_columns:
        check.errors.append(
            "These columns do not exist in the file: " + ", ".join(check.missing_columns)
        )
    if check.all_empty:
        check.errors.append("These columns contain no values at all: " + ", ".join(check.all_empty))
    for col, info in check.non_numeric.items():
        check.errors.append(
            f"Column '{col}' has {info['bad_count']} non-numeric value(s), e.g. "
            + ", ".join(repr(x) for x in info["examples"])
            + ". Fix them in the file or remove this column from the feature selection."
        )
    if check.constant:
        check.warnings.append(
            "These columns have a single constant value and carry no information: "
            + ", ".join(check.constant)
        )
    return check


TRAINING_CSV_HELP = f"""
**What a training CSV needs**

1. **One row per hour**, in time order (or include a time column so the app can sort it).
2. **Feature columns** - numeric columns the model will learn from
   (the weather model uses: {", ".join(config.FEATURES)}).
3. **A way to build the target "will it rain in the next hour?"** - choose ONE option:
   * **Precipitation column** (mm per hour): the app creates the target by looking at the
     *next* row. A row is "rain" when the next hour's precipitation is at least
     **{config.RAIN_THRESHOLD_MM} mm**. This requires a time column with rows exactly 1 hour apart.
   * **Ready-made target column** with values 0 / 1 (1 = it rained in the following hour).

If neither is available, the app **cannot** train and will tell you why - it never pretends.
"""
