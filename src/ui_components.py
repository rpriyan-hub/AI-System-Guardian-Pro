"""Shared Streamlit helpers: styling, sidebar, status badges, uploads, auto-monitoring.

Only presentation and session handling lives here. All real work (data, ML,
monitoring) happens in the other modules so it can be tested without a browser.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from . import config, csv_ingestion, database, drift_detection, monitoring, reliability
from .utils import format_local, time_ago

# --------------------------------------------------------------------------- #
# Streamlit version compatibility (the "stretch to full width" argument changed)
# --------------------------------------------------------------------------- #
def _streamlit_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except (ValueError, AttributeError):
        return (0, 0)


_NEW_WIDTH_API = _streamlit_version() >= (1, 50)


def show_df(df: pd.DataFrame, **kwargs: Any) -> None:
    """Show a table that fills the available width."""
    if _NEW_WIDTH_API:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def show_plot(fig: Any, key: str | None = None) -> None:
    """Show a Plotly figure that fills the available width."""
    if _NEW_WIDTH_API:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


# --------------------------------------------------------------------------- #
# Styling and badges
# --------------------------------------------------------------------------- #
LEVEL_COLORS = {
    "good": "#16a34a", "warn": "#d97706", "bad": "#dc2626", "info": "#2563eb", "muted": "#6b7280",
}
QUALITY_LEVEL = {"Good": "good", "Warning": "warn", "Critical": "bad"}
DRIFT_LEVEL = {
    drift_detection.STATUS_NONE: "good",
    drift_detection.STATUS_MINOR: "warn",
    drift_detection.STATUS_SIGNIFICANT: "bad",
}
CYCLE_LEVEL = {"ok": "good", "degraded": "warn", "failed": "bad"}
RELIABILITY_LEVEL = {
    reliability.LEVEL_HEALTHY: "good",
    reliability.LEVEL_ATTENTION: "warn",
    reliability.LEVEL_AT_RISK: "bad",
}
SEVERITY_ICON = {"critical": ":material/error:", "warning": ":material/warning:", "info": ":material/info:"}

_CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
.sg-badge {
    display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: 0.78rem;
    font-weight: 600; letter-spacing: 0.01em; color: var(--c);
    background: color-mix(in srgb, var(--c) 15%, transparent);
    border: 1px solid color-mix(in srgb, var(--c) 45%, transparent);
}
.sg-sub {opacity: 0.72; font-size: 0.92rem; margin-top: -0.4rem; margin-bottom: 1.1rem;}
.sg-big {font-size: 1.7rem; font-weight: 700; line-height: 1.25; margin: 0.15rem 0 0.35rem 0;}
.sg-small {opacity: 0.7; font-size: 0.82rem;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def badge_html(text: str, level: str = "muted") -> str:
    color = LEVEL_COLORS.get(level, LEVEL_COLORS["muted"])
    return f'<span class="sg-badge" style="--c:{color}">{html.escape(str(text))}</span>'


def badge(text: str, level: str = "muted") -> None:
    st.markdown(badge_html(text, level), unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<div class="sg-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def big_text(text: str) -> None:
    st.markdown(f'<div class="sg-big">{html.escape(text)}</div>', unsafe_allow_html=True)


def small_text(text: str) -> None:
    st.markdown(f'<div class="sg-small">{html.escape(text)}</div>', unsafe_allow_html=True)


def empty_state(message: str, icon: str = ":material/inbox:") -> None:
    st.info(message, icon=icon)


# --------------------------------------------------------------------------- #
# Session start-up
# --------------------------------------------------------------------------- #
def init_session() -> None:
    """Create folders and the database, and load saved settings (once per browser session)."""
    ss = st.session_state
    if ss.get("_guardian_ready"):
        return
    config.ensure_directories()
    database.init_db()
    saved = database.get_status("location", config.DEFAULT_LOCATION) or config.DEFAULT_LOCATION
    ss["loc_name"] = saved.get("name", config.DEFAULT_LOCATION["name"])
    ss["lat"] = float(saved.get("latitude", config.DEFAULT_LOCATION["latitude"]))
    ss["lon"] = float(saved.get("longitude", config.DEFAULT_LOCATION["longitude"]))
    interval = database.get_status("interval_min", config.DEFAULT_INTERVAL_MINUTES)
    ss["monitor_interval_min"] = interval if interval in config.INTERVAL_OPTIONS_MINUTES else config.DEFAULT_INTERVAL_MINUTES
    # Monitoring always starts switched OFF: it only runs while the app is open and the user starts it.
    ss["monitoring_enabled"] = False
    ss["_saved_loc"] = (ss["loc_name"], ss["lat"], ss["lon"])
    ss["_guardian_ready"] = True


def _on_preset_change() -> None:
    ss = st.session_state
    choice = ss.get("loc_choice")
    if choice in config.LOCATION_PRESETS:
        lat, lon = config.LOCATION_PRESETS[choice]
        ss["lat_input"], ss["lon_input"] = lat, lon


def render_sidebar() -> None:
    """Location settings and a compact monitoring status, shown on every page."""
    ss = st.session_state
    ss.setdefault("lat_input", ss["lat"])
    ss.setdefault("lon_input", ss["lon"])
    names = list(config.LOCATION_PRESETS) + ["Custom"]
    if "loc_choice" not in ss:
        ss["loc_choice"] = ss["loc_name"] if ss["loc_name"] in config.LOCATION_PRESETS else "Custom"

    with st.sidebar:
        st.markdown("### AI System Guardian")
        st.caption("Intelligent Data & ML Reliability Platform")
        st.divider()
        st.markdown("**Monitored location**")
        st.selectbox("Preset", names, key="loc_choice", on_change=_on_preset_change)
        st.number_input("Latitude", min_value=-90.0, max_value=90.0, step=0.01, format="%.4f", key="lat_input")
        st.number_input("Longitude", min_value=-180.0, max_value=180.0, step=0.01, format="%.4f", key="lon_input")

        lat, lon = float(ss["lat_input"]), float(ss["lon_input"])
        preset = config.LOCATION_PRESETS.get(ss["loc_choice"])
        if preset and abs(preset[0] - lat) < 1e-4 and abs(preset[1] - lon) < 1e-4:
            name = ss["loc_choice"]
        else:
            name = f"Custom ({lat:.2f}, {lon:.2f})"
        ss["loc_name"], ss["lat"], ss["lon"] = name, lat, lon
        if ss.get("_saved_loc") != (name, lat, lon):
            database.set_status("location", {"name": name, "latitude": lat, "longitude": lon})
            ss["_saved_loc"] = (name, lat, lon)

        st.divider()
        if ss.get("monitoring_enabled"):
            badge(f"Monitoring ON - every {ss['monitor_interval_min']} min", "good")
        else:
            badge("Monitoring OFF", "muted")
        last = database.get_last_cycle_time("api", lat, lon)
        st.caption(f"Last live check: {time_ago(last)}" if last else "No live check yet for this location.")
        st.divider()
        st.caption(
            "Weather data: Open-Meteo (weather-model and reanalysis data, **not** raw "
            "ground-station readings). The ML model is trained locally on this computer."
        )


# --------------------------------------------------------------------------- #
# Auto-monitoring (runs only while the app is open and monitoring is switched on)
# --------------------------------------------------------------------------- #
def monitoring_tick() -> dict[str, Any] | None:
    """Run a monitoring cycle if monitoring is on (or a manual run was requested).

    The check is guarded: if a cycle already ran recently (for example because
    Streamlit re-ran the script after a click) nothing happens.
    """
    ss = st.session_state
    force = bool(ss.get("force_cycle", False))
    if force:
        ss["force_cycle"] = False
    if not (ss.get("monitoring_enabled") or force):
        return None
    with st.spinner("Running monitoring check..."):
        return monitoring.run_cycle_if_due(
            ss["lat"], ss["lon"], ss["monitor_interval_min"] * 60, force=force
        )


def live_fragment(body: Callable[[], None]) -> Callable[[], None]:
    """Wrap ``body`` in a fragment that re-runs itself on a timer while monitoring is on.

    Only the fragment refreshes - the sidebar and page header stay untouched.
    """
    ss = st.session_state
    run_every = ss["monitor_interval_min"] * 60 if ss.get("monitoring_enabled") else None
    return st.fragment(body, run_every=run_every)


def monitoring_controls() -> None:
    """Start/stop buttons, interval selector and a manual 'run now' button."""
    ss = st.session_state
    options = config.INTERVAL_OPTIONS_MINUTES
    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1.2, 2.4], vertical_alignment="bottom")
    with c1:
        current = ss["monitor_interval_min"]
        choice = st.selectbox(
            "Refresh interval", options, index=options.index(current) if current in options else 1,
            format_func=lambda m: f"Every {m} min", key="interval_select",
        )
        if choice != current:
            ss["monitor_interval_min"] = choice
            database.set_status("interval_min", choice)
            if ss.get("monitoring_enabled"):
                st.rerun()
    with c2:
        if not ss.get("monitoring_enabled"):
            if st.button("Start monitoring", type="primary", icon=":material/play_arrow:", key="btn_start"):
                ss["monitoring_enabled"] = True
                ss["force_cycle"] = True
                st.rerun()
        else:
            if st.button("Stop monitoring", icon=":material/stop:", key="btn_stop"):
                ss["monitoring_enabled"] = False
                st.rerun()
    with c3:
        if st.button("Run check now", icon=":material/refresh:", key="btn_run_now"):
            ss["force_cycle"] = True
            st.rerun()
    with c4:
        st.caption(
            "Monitoring runs only while this page is open in your browser and monitoring is ON. "
            "Closing the app or the tab stops it. Open-Meteo updates its data about once an hour."
        )


# --------------------------------------------------------------------------- #
# CSV upload helpers (shared by Model Lab and Data Explorer)
# --------------------------------------------------------------------------- #
def _file_cache() -> dict[str, Any]:
    return st.session_state.setdefault("_file_cache", {})


def handle_upload(uploaded: Any, role: str) -> tuple[pd.DataFrame, Path] | None:
    """Validate, save and register an uploaded file exactly once (reruns reuse the result)."""
    cache = _file_cache()
    key = f"{role}:{uploaded.name}:{uploaded.size}"
    if key in cache:
        return cache[key]
    raw = uploaded.getvalue()
    try:
        df = csv_ingestion.read_csv(raw)
    except csv_ingestion.CSVValidationError as exc:
        st.error(f"Could not use **{uploaded.name}**: {exc}", icon=":material/error:")
        return None
    path = csv_ingestion.save_upload(raw, uploaded.name, role)
    database.register_dataset(role, uploaded.name, path, len(df), df.shape[1])
    cache[key] = (df, path)
    return cache[key]


def dataset_picker(role: str, key: str, label: str) -> tuple[pd.DataFrame, str, Path] | None:
    """File uploader plus a list of previously uploaded files (they survive restarts)."""
    uploaded = st.file_uploader(label, type=["csv"], key=f"{key}_uploader")
    if uploaded is not None:
        result = handle_upload(uploaded, role)
        if result is None:
            return None
        return result[0], uploaded.name, result[1]

    saved = database.list_datasets(role)
    if saved.empty:
        empty_state("No file uploaded yet. Upload a CSV above (sample files are in the `sample_data` folder).")
        return None
    labels = {
        int(r.id): f"{r.original_name}  -  uploaded {format_local(r.ts, '%d %b %H:%M')}  ({int(r.n_rows):,} rows)"
        for r in saved.itertuples()
    }
    chosen = st.selectbox(
        "...or use a previously uploaded file", list(labels), format_func=lambda i: labels[i], key=f"{key}_saved"
    )
    row = saved[saved["id"] == chosen].iloc[0]
    path = Path(row["stored_path"])
    cache = _file_cache()
    cache_key = f"path:{path}"
    if cache_key not in cache:
        try:
            cache[cache_key] = csv_ingestion.read_csv(path)
        except csv_ingestion.CSVValidationError as exc:
            st.error(f"The saved file **{row['original_name']}** could not be read: {exc}", icon=":material/error:")
            return None
    return cache[cache_key], str(row["original_name"]), path


def columns_signature(df: pd.DataFrame) -> str:
    """Short text identifying a set of column names (used in widget keys)."""
    return str(abs(hash(tuple(df.columns))) % 10**8)


# --------------------------------------------------------------------------- #
# Reusable result renderers
# --------------------------------------------------------------------------- #
def render_alerts(alerts: list[dict[str, str]]) -> None:
    """Show data-quality alerts, most serious first."""
    order = {"critical": 0, "warning": 1, "info": 2}
    for alert in sorted(alerts, key=lambda a: order.get(a.get("severity", "info"), 3)):
        sev = alert.get("severity", "info")
        text = alert.get("message", "")
        icon = SEVERITY_ICON.get(sev, ":material/info:")
        if sev == "critical":
            st.error(text, icon=icon)
        elif sev == "warning":
            st.warning(text, icon=icon)
        else:
            st.info(text, icon=icon)


def drift_table(features: list[dict[str, Any]]) -> pd.DataFrame:
    """Readable table from the drift details stored in the database."""
    rows = []
    for f in features:
        rows.append({
            "Feature": config.FEATURE_LABELS.get(f["feature"], f["feature"]),
            "Tested": "yes" if f.get("tested") else "no",
            "KS statistic": None if f.get("ks_statistic") is None else round(f["ks_statistic"], 3),
            "p-value": None if f.get("p_value") is None else round(f["p_value"], 4),
            "Possible drift": ("YES" if f.get("drifted") else "no") if f.get("tested") else "-",
            "Training mean": None if f.get("reference_mean") is None else round(f["reference_mean"], 2),
            "Incoming mean": None if f.get("incoming_mean") is None else round(f["incoming_mean"], 2),
            "Note": f.get("note", ""),
        })
    return pd.DataFrame(rows)


def format_cycles_table(cycles: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw cycle history into a display-friendly table."""
    if cycles.empty:
        return cycles
    out = pd.DataFrame({
        "Time": [format_local(t, "%d %b %H:%M:%S") for t in cycles["ts"]],
        "Source": cycles["source"].map({"api": "Live API", "csv": "CSV upload"}).fillna(cycles["source"]),
        "Status": cycles["status"] + cycles["data_is_stale"].map(lambda v: " (stale data)" if v else ""),
        "Reliability": cycles["reliability_score"].round(1),
        "Quality": cycles["quality_score"].round(1),
        "Drift": cycles["drift_status"],
        "Drifted features": cycles.apply(
            lambda r: "-" if pd.isna(r["n_tested"]) else f"{int(r['n_drifted'])}/{int(r['n_tested'])}", axis=1
        ),
        "Details": cycles["message"],
    })
    return out
