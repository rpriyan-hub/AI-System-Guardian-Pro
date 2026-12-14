"""SQLite storage layer.

All reading and writing of persistent data goes through this module, so the
rest of the code never contains SQL. Data survives application restarts because
it is stored in the file ``database/guardian.db``.

Duplicate protection
--------------------
* ``observations`` has a UNIQUE key (latitude, longitude, observation_time), so
  re-fetching the same hour updates the row instead of adding a copy.
* ``predictions`` has a UNIQUE key (model_version, latitude, longitude,
  observation_time), so one hour of data never creates two predictions.
* ``monitoring_cycles`` are protected by the "minimum gap" guard in
  ``monitoring.py`` (page reruns cannot create extra cycles).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from . import config
from .utils import jsonable, utc_now, utc_now_iso

OBS_COLUMNS: list[str] = config.FEATURES + [config.PRECIP_COL]


def _build_schema() -> str:
    obs_cols_sql = ",\n    ".join(f"{col} REAL" for col in OBS_COLUMNS)
    return f"""
CREATE TABLE IF NOT EXISTS system_status (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS ingestion_log (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                      TEXT NOT NULL,
    source                  TEXT NOT NULL,
    latitude                REAL,
    longitude               REAL,
    status                  TEXT NOT NULL,
    rows_fetched            INTEGER,
    latest_observation_time TEXT,
    message                 TEXT
);

CREATE TABLE IF NOT EXISTS observations (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    latitude         REAL NOT NULL,
    longitude        REAL NOT NULL,
    observation_time TEXT NOT NULL,
    {obs_cols_sql},
    fetched_at       TEXT NOT NULL,
    UNIQUE (latitude, longitude, observation_time)
);

CREATE TABLE IF NOT EXISTS datasets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    role          TEXT NOT NULL,
    original_name TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    n_rows        INTEGER,
    n_cols        INTEGER
);

CREATE TABLE IF NOT EXISTS model_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    version       TEXT NOT NULL UNIQUE,
    trained_at    TEXT NOT NULL,
    source        TEXT NOT NULL,
    source_detail TEXT,
    n_train       INTEGER,
    n_test        INTEGER,
    features      TEXT,
    metrics       TEXT,
    model_path    TEXT,
    is_active     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS monitoring_cycles (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  TEXT NOT NULL,
    source              TEXT NOT NULL,
    latitude            REAL,
    longitude           REAL,
    status              TEXT NOT NULL,
    message             TEXT,
    data_is_stale       INTEGER NOT NULL DEFAULT 0,
    reliability_score   REAL,
    reliability_details TEXT,
    duration_s          REAL,
    model_version       TEXT
);

CREATE TABLE IF NOT EXISTS quality_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id         INTEGER NOT NULL,
    ts               TEXT NOT NULL,
    quality_score    REAL,
    completeness_pct REAL,
    status           TEXT,
    details          TEXT,
    FOREIGN KEY (cycle_id) REFERENCES monitoring_cycles(id)
);

CREATE TABLE IF NOT EXISTS drift_results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id       INTEGER NOT NULL,
    ts             TEXT NOT NULL,
    overall_status TEXT,
    n_tested       INTEGER,
    n_drifted      INTEGER,
    details        TEXT,
    FOREIGN KEY (cycle_id) REFERENCES monitoring_cycles(id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id         INTEGER,
    ts               TEXT NOT NULL,
    latitude         REAL NOT NULL,
    longitude        REAL NOT NULL,
    observation_time TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    predicted_class  INTEGER NOT NULL,
    probability      REAL NOT NULL,
    UNIQUE (model_version, latitude, longitude, observation_time)
);

CREATE INDEX IF NOT EXISTS idx_cycles_ts ON monitoring_cycles(ts);
CREATE INDEX IF NOT EXISTS idx_pred_time ON predictions(observation_time);
"""


# --------------------------------------------------------------------------- #
# Connection handling
# --------------------------------------------------------------------------- #
def _resolve(db_path: str | Path | None) -> Path:
    return Path(db_path) if db_path else Path(config.DB_PATH)


@contextmanager
def connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a connection; commit on success, roll back on error, always close."""
    path = _resolve(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create all tables if they do not exist yet (safe to call on every start)."""
    with connect(db_path) as conn:
        conn.executescript(_build_schema())


def _round_coord(value: float) -> float:
    return round(float(value), 4)


def _norm_time(value: Any) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M")


def _query_df(sql: str, params: tuple = (), db_path: str | Path | None = None) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


# --------------------------------------------------------------------------- #
# Key/value system status (also used for saved user settings)
# --------------------------------------------------------------------------- #
def set_status(key: str, value: Any, db_path: str | Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO system_status(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, json.dumps(jsonable(value)), utc_now_iso()),
        )


def get_status(key: str, default: Any = None, db_path: str | Path | None = None) -> Any:
    with connect(db_path) as conn:
        row = conn.execute("SELECT value FROM system_status WHERE key = ?", (key,)).fetchone()
    if row is None or row["value"] is None:
        return default
    try:
        return json.loads(row["value"])
    except json.JSONDecodeError:
        return default


# --------------------------------------------------------------------------- #
# Ingestion log and cached observations
# --------------------------------------------------------------------------- #
def log_ingestion(
    source: str,
    status: str,
    latitude: float | None = None,
    longitude: float | None = None,
    rows_fetched: int | None = None,
    latest_observation_time: str | None = None,
    message: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO ingestion_log(ts, source, latitude, longitude, status, rows_fetched, "
            "latest_observation_time, message) VALUES (?,?,?,?,?,?,?,?)",
            (
                utc_now_iso(), source, latitude, longitude, status,
                rows_fetched, latest_observation_time, message,
            ),
        )


def get_last_ingestion(
    only_success: bool = False,
    source: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Most recent ingestion log row (optionally only successes / only one source)."""
    clauses: list[str] = []
    params: list[Any] = []
    if only_success:
        clauses.append("status = 'success'")
    if source:
        clauses.append("source = ?")
        params.append(source)
    sql = "SELECT * FROM ingestion_log"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC LIMIT 1"
    with connect(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


def recent_ingestions(limit: int = 50, db_path: str | Path | None = None) -> pd.DataFrame:
    return _query_df("SELECT * FROM ingestion_log ORDER BY id DESC LIMIT ?", (limit,), db_path)


def upsert_observations(
    df: pd.DataFrame,
    latitude: float,
    longitude: float,
    fetched_at: str,
    db_path: str | Path | None = None,
) -> int:
    """Cache hourly observations. Existing hours are updated, never duplicated."""
    if df is None or df.empty:
        return 0
    lat, lon = _round_coord(latitude), _round_coord(longitude)
    cols = [c for c in OBS_COLUMNS if c in df.columns]
    rows = []
    for _, record in df.iterrows():
        values = [None if pd.isna(record[c]) else float(record[c]) for c in cols]
        rows.append((lat, lon, _norm_time(record[config.TIME_COL]), *values, fetched_at))
    col_sql = ", ".join(cols)
    placeholders = ", ".join("?" for _ in range(len(cols) + 4))
    update_sql = ", ".join(f"{c}=excluded.{c}" for c in cols + ["fetched_at"])
    with connect(db_path) as conn:
        conn.executemany(
            f"INSERT INTO observations(latitude, longitude, observation_time, {col_sql}, fetched_at) "
            f"VALUES ({placeholders}) "
            f"ON CONFLICT(latitude, longitude, observation_time) DO UPDATE SET {update_sql}",
            rows,
        )
    return len(rows)


def prune_observations(
    keep_days: int = config.CACHE_KEEP_DAYS, db_path: str | Path | None = None
) -> None:
    cutoff = (utc_now() - timedelta(days=keep_days)).strftime("%Y-%m-%dT%H:%M")
    with connect(db_path) as conn:
        conn.execute("DELETE FROM observations WHERE observation_time < ?", (cutoff,))


def load_cached_observations(
    latitude: float,
    longitude: float,
    limit: int | None = None,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Return cached observations for a location (oldest first, newest ``limit`` rows)."""
    df = _query_df(
        "SELECT * FROM observations WHERE latitude = ? AND longitude = ? "
        "ORDER BY observation_time DESC" + (" LIMIT ?" if limit else ""),
        (_round_coord(latitude), _round_coord(longitude)) + ((limit,) if limit else ()),
        db_path,
    )
    if df.empty:
        return pd.DataFrame(columns=[config.TIME_COL] + OBS_COLUMNS + ["fetched_at"])
    df[config.TIME_COL] = pd.to_datetime(df["observation_time"])
    df = df.sort_values(config.TIME_COL).reset_index(drop=True)
    return df[[config.TIME_COL] + OBS_COLUMNS + ["fetched_at"]]


# --------------------------------------------------------------------------- #
# Uploaded dataset registry
# --------------------------------------------------------------------------- #
def register_dataset(
    role: str,
    original_name: str,
    stored_path: str | Path,
    n_rows: int,
    n_cols: int,
    db_path: str | Path | None = None,
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO datasets(ts, role, original_name, stored_path, n_rows, n_cols) "
            "VALUES (?,?,?,?,?,?)",
            (utc_now_iso(), role, original_name, str(stored_path), n_rows, n_cols),
        )
        return int(cur.lastrowid)


def list_datasets(role: str | None = None, db_path: str | Path | None = None) -> pd.DataFrame:
    if role:
        return _query_df(
            "SELECT * FROM datasets WHERE role = ? ORDER BY id DESC", (role,), db_path
        )
    return _query_df("SELECT * FROM datasets ORDER BY id DESC", (), db_path)


# --------------------------------------------------------------------------- #
# Model training metadata
# --------------------------------------------------------------------------- #
def save_model_run(
    version: str,
    trained_at: str,
    source: str,
    source_detail: str,
    n_train: int,
    n_test: int,
    features: list[str],
    metrics: dict[str, Any],
    model_path: str | Path,
    db_path: str | Path | None = None,
) -> None:
    """Store training metadata and mark this run as the active model."""
    with connect(db_path) as conn:
        conn.execute("UPDATE model_runs SET is_active = 0")
        conn.execute(
            "INSERT INTO model_runs(version, trained_at, source, source_detail, n_train, n_test, "
            "features, metrics, model_path, is_active) VALUES (?,?,?,?,?,?,?,?,?,1)",
            (
                version, trained_at, source, source_detail, n_train, n_test,
                json.dumps(features), json.dumps(jsonable(metrics)), str(model_path),
            ),
        )


def _decode_model_row(row: sqlite3.Row | dict | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    data["features"] = json.loads(data["features"]) if data.get("features") else []
    data["metrics"] = json.loads(data["metrics"]) if data.get("metrics") else {}
    return data


def get_active_model_run(db_path: str | Path | None = None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_runs WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return _decode_model_row(row)


def list_model_runs(limit: int = 20, db_path: str | Path | None = None) -> pd.DataFrame:
    return _query_df(
        "SELECT version, trained_at, source, source_detail, n_train, n_test, is_active, metrics "
        "FROM model_runs ORDER BY id DESC LIMIT ?",
        (limit,),
        db_path,
    )


# --------------------------------------------------------------------------- #
# Monitoring cycles (+ quality, drift, prediction results)
# --------------------------------------------------------------------------- #
def get_last_cycle_time(
    source: str,
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: str | Path | None = None,
) -> str | None:
    sql = "SELECT ts FROM monitoring_cycles WHERE source = ?"
    params: list[Any] = [source]
    if latitude is not None and longitude is not None:
        sql += " AND latitude = ? AND longitude = ?"
        params += [_round_coord(latitude), _round_coord(longitude)]
    sql += " ORDER BY id DESC LIMIT 1"
    with connect(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
    return row["ts"] if row else None


def save_cycle(
    cycle: dict[str, Any],
    quality: dict[str, Any] | None = None,
    drift: dict[str, Any] | None = None,
    prediction: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Save one monitoring cycle and its results in a single transaction."""
    ts = cycle.get("ts") or utc_now_iso()
    lat = None if cycle.get("latitude") is None else _round_coord(cycle["latitude"])
    lon = None if cycle.get("longitude") is None else _round_coord(cycle["longitude"])
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO monitoring_cycles(ts, source, latitude, longitude, status, message, "
            "data_is_stale, reliability_score, reliability_details, duration_s, model_version) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                ts, cycle["source"], lat, lon, cycle["status"], cycle.get("message"),
                1 if cycle.get("data_is_stale") else 0, cycle.get("reliability_score"),
                json.dumps(jsonable(cycle.get("reliability_details", {}))),
                cycle.get("duration_s"), cycle.get("model_version"),
            ),
        )
        cycle_id = int(cur.lastrowid)
        if quality is not None:
            conn.execute(
                "INSERT INTO quality_results(cycle_id, ts, quality_score, completeness_pct, status, "
                "details) VALUES (?,?,?,?,?,?)",
                (
                    cycle_id, ts, quality.get("quality_score"), quality.get("completeness_pct"),
                    quality.get("status"), json.dumps(jsonable(quality.get("details", {}))),
                ),
            )
        if drift is not None:
            conn.execute(
                "INSERT INTO drift_results(cycle_id, ts, overall_status, n_tested, n_drifted, details) "
                "VALUES (?,?,?,?,?,?)",
                (
                    cycle_id, ts, drift.get("overall_status"), drift.get("n_tested"),
                    drift.get("n_drifted"), json.dumps(jsonable(drift.get("details", {}))),
                ),
            )
        if prediction is not None:
            # INSERT OR IGNORE: the same model + place + hour is stored only once.
            conn.execute(
                "INSERT OR IGNORE INTO predictions(cycle_id, ts, latitude, longitude, "
                "observation_time, model_version, predicted_class, probability) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    cycle_id, ts, _round_coord(prediction["latitude"]),
                    _round_coord(prediction["longitude"]),
                    _norm_time(prediction["observation_time"]), prediction["model_version"],
                    int(prediction["predicted_class"]), float(prediction["probability"]),
                ),
            )
    return cycle_id


def _parse_json_col(value: Any) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None


def get_latest_cycle_bundle(
    source: str | None = None, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    """Latest cycle together with its quality and drift details (parsed from JSON)."""
    sql = "SELECT * FROM monitoring_cycles"
    params: tuple = ()
    if source:
        sql += " WHERE source = ?"
        params = (source,)
    sql += " ORDER BY id DESC LIMIT 1"
    with connect(db_path) as conn:
        cycle = conn.execute(sql, params).fetchone()
        if cycle is None:
            return None
        quality = conn.execute(
            "SELECT * FROM quality_results WHERE cycle_id = ?", (cycle["id"],)
        ).fetchone()
        drift = conn.execute(
            "SELECT * FROM drift_results WHERE cycle_id = ?", (cycle["id"],)
        ).fetchone()
    bundle: dict[str, Any] = {"cycle": dict(cycle), "quality": None, "drift": None}
    bundle["cycle"]["reliability_details"] = _parse_json_col(cycle["reliability_details"]) or {}
    if quality is not None:
        q = dict(quality)
        q["details"] = _parse_json_col(q["details"]) or {}
        bundle["quality"] = q
    if drift is not None:
        d = dict(drift)
        d["details"] = _parse_json_col(d["details"]) or {}
        bundle["drift"] = d
    return bundle


def recent_cycles(
    limit: int = 50, source: str | None = None, db_path: str | Path | None = None
) -> pd.DataFrame:
    sql = (
        "SELECT c.id, c.ts, c.source, c.status, c.data_is_stale, c.reliability_score, "
        "c.model_version, c.duration_s, c.message, q.quality_score, q.completeness_pct, "
        "d.overall_status AS drift_status, d.n_drifted, d.n_tested "
        "FROM monitoring_cycles c "
        "LEFT JOIN quality_results q ON q.cycle_id = c.id "
        "LEFT JOIN drift_results d ON d.cycle_id = c.id "
    )
    params: tuple = ()
    if source:
        sql += "WHERE c.source = ? "
        params = (source,)
    sql += "ORDER BY c.id DESC LIMIT ?"
    return _query_df(sql, params + (limit,), db_path)


def recent_predictions(
    limit: int = 200,
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    sql = "SELECT * FROM predictions"
    params: list[Any] = []
    if latitude is not None and longitude is not None:
        sql += " WHERE latitude = ? AND longitude = ?"
        params += [_round_coord(latitude), _round_coord(longitude)]
    sql += " ORDER BY observation_time DESC LIMIT ?"
    params.append(limit)
    df = _query_df(sql, tuple(params), db_path)
    if not df.empty:
        df["observation_time"] = pd.to_datetime(df["observation_time"])
    return df


def get_latest_prediction(
    latitude: float, longitude: float, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    df = recent_predictions(1, latitude, longitude, db_path)
    return None if df.empty else df.iloc[0].to_dict()


def recent_status_counts(
    limit: int = config.RELIABILITY_ERROR_WINDOW, db_path: str | Path | None = None
) -> dict[str, int]:
    """How many of the last ``limit`` cycles were ok / degraded / failed."""
    df = _query_df(
        "SELECT status FROM monitoring_cycles ORDER BY id DESC LIMIT ?", (limit,), db_path
    )
    return {
        "total": int(len(df)),
        "failed": int((df["status"] == "failed").sum()) if not df.empty else 0,
        "degraded": int((df["status"] == "degraded").sum()) if not df.empty else 0,
    }


def reliability_history(limit: int = 200, db_path: str | Path | None = None) -> pd.DataFrame:
    df = _query_df(
        "SELECT id, ts, reliability_score, status, source FROM monitoring_cycles "
        "WHERE reliability_score IS NOT NULL ORDER BY id DESC LIMIT ?",
        (limit,),
        db_path,
    )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values(["ts", "id"]).reset_index(drop=True)


def quality_history(limit: int = 200, db_path: str | Path | None = None) -> pd.DataFrame:
    df = _query_df(
        "SELECT id, ts, quality_score, completeness_pct, status FROM quality_results "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
        db_path,
    )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values(["ts", "id"]).reset_index(drop=True)


def drift_history(limit: int = 200, db_path: str | Path | None = None) -> pd.DataFrame:
    df = _query_df(
        "SELECT id, ts, overall_status, n_tested, n_drifted FROM drift_results "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
        db_path,
    )
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values(["ts", "id"]).reset_index(drop=True)


def table_counts(db_path: str | Path | None = None) -> dict[str, int]:
    """Number of rows in each table (shown on the System Information page)."""
    tables = [
        "monitoring_cycles", "ingestion_log", "observations", "predictions",
        "quality_results", "drift_results", "model_runs", "datasets",
    ]
    counts: dict[str, int] = {}
    with connect(db_path) as conn:
        for table in tables:
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return counts
