"""Small helper functions shared by many modules (time handling, JSON safety)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def utc_now() -> datetime:
    """Current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string without microseconds."""
    return utc_now().replace(microsecond=0).isoformat()


def parse_iso(value: Any) -> datetime | None:
    """Parse an ISO string / Timestamp into an aware UTC datetime (None if impossible)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        parsed = pd.Timestamp(value).to_pydatetime()
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_local(value: Any, fmt: str = "%d %b %Y, %H:%M:%S") -> str:
    """Format a stored UTC time in the computer's local time zone for display."""
    parsed = parse_iso(value)
    if parsed is None:
        return "—"
    local = parsed.astimezone()
    return f"{local.strftime(fmt)} {local.tzname() or ''}".strip()


def time_ago(value: Any) -> str:
    """Human friendly age such as '5 min ago'."""
    parsed = parse_iso(value)
    if parsed is None:
        return "never"
    seconds = max(0, int((utc_now() - parsed).total_seconds()))
    if seconds < 60:
        return f"{seconds} s ago"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} d ago"


def seconds_since(value: Any) -> float | None:
    """Seconds elapsed since the given time (None when the time is unknown)."""
    parsed = parse_iso(value)
    if parsed is None:
        return None
    return (utc_now() - parsed).total_seconds()


def jsonable(obj: Any) -> Any:
    """Convert numpy / pandas objects into plain Python so json.dumps never fails.

    NaN and infinity become None because they are not valid JSON.
    """
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NaT:
        return None
    return obj
