"""Page 1 - Overview: the health of the whole system at a glance."""

import pandas as pd
import streamlit as st

from src import charts, database, monitoring
from src import ui_components as ui
from src.utils import format_local, time_ago

ui.init_session()
ui.page_header(
    "Overview",
    "Reliability, data ingestion, model status, predictions, data quality and drift in one place.",
)


def overview_body() -> None:
    ss = st.session_state
    lat, lon = ss["lat"], ss["lon"]

    # Runs a monitoring cycle only if monitoring is ON (or "run now" was pressed) and one is due.
    ui.monitoring_tick()

    bundle = database.get_latest_cycle_bundle(source="api")
    model = monitoring.get_model_info()
    last_ok = database.get_last_ingestion(only_success=True, source="open-meteo-forecast")
    last_any = database.get_last_ingestion(source="open-meteo-forecast")
    latest_pred = database.get_latest_prediction(lat, lon)

    if bundle is None:
        ui.empty_state(
            "No monitoring check has been run for this location yet. "
            "Train a model in **Model Lab**, then run a first check below or start monitoring in **Live Monitor**.",
            ":material/rocket_launch:",
        )
        if st.button("Run first monitoring check", type="primary", icon=":material/play_arrow:", key="ov_first"):
            ss["force_cycle"] = True
            st.rerun()

    cycle = bundle["cycle"] if bundle else None
    quality = bundle["quality"] if bundle else None
    drift = bundle["drift"] if bundle else None

    # ---- Row 1: reliability / ingestion / model / prediction ---------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True):
        st.caption("System reliability (heuristic)")
        score = None if cycle is None else cycle["reliability_score"]
        ui.show_plot(charts.reliability_gauge(score), key="ov_gauge")
        details = {} if cycle is None else cycle.get("reliability_details", {})
        level = details.get("level", "Unknown")
        ui.badge(level + (" - partial" if details.get("partial") else ""), ui.RELIABILITY_LEVEL.get(level, "muted"))

    with c2, st.container(border=True):
        st.caption("Latest data ingestion")
        if last_ok is None:
            ui.big_text("No data yet")
            ui.badge("Never fetched", "muted")
        else:
            stale = bool(cycle and cycle["data_is_stale"])
            failing = last_any is not None and last_any["status"] == "error"
            ui.big_text(time_ago(last_ok["ts"]))
            ui.small_text(f"Last successful fetch: {format_local(last_ok['ts'])}")
            if stale or failing:
                ui.badge("API unavailable - showing saved (stale) data", "warn")
            else:
                ui.badge("Live data OK", "good")
        ui.small_text(f"Location: {ss['loc_name']}")

    with c3, st.container(border=True):
        st.caption("Model training status")
        run = model["run"]
        if model["error"]:
            ui.big_text("Unreadable")
            ui.badge("Retrain needed", "bad")
            ui.small_text(model["error"])
        elif not model["available"]:
            ui.big_text("Not trained")
            ui.badge("No model yet", "warn")
            st.page_link("pages/2_Model_Lab.py", label="Open Model Lab", icon=":material/science:")
        else:
            ui.big_text(run["version"] if run else "Trained")
            ui.badge("Locally trained", "good")
            if run:
                ui.small_text(f"Trained {format_local(run['trained_at'])}")
                ui.small_text(f"Data: {run['source']}")

    with c4, st.container(border=True):
        st.caption("Current prediction")
        if latest_pred is None:
            ui.big_text("-")
            ui.badge("No prediction yet", "muted")
        else:
            rain = int(latest_pred["predicted_class"]) == 1
            ui.big_text("Rain likely" if rain else "No rain expected")
            ui.badge(f"{latest_pred['probability'] * 100:.0f}% model probability", "bad" if rain else "good")
            ui.small_text(
                f"For the hour after {pd.Timestamp(latest_pred['observation_time']):%d %b %H:%M} UTC. "
                "Output of the locally trained model, not an official forecast."
            )

    # ---- Row 2: quality / drift / monitoring --------------------------------------------------
    d1, d2, d3 = st.columns(3)
    with d1, st.container(border=True):
        st.caption("Data quality")
        if quality is None:
            ui.big_text("-")
            ui.badge("No data assessed", "muted")
        else:
            ui.big_text(f"{quality['quality_score']:.0f} / 100")
            ui.badge(quality["status"], ui.QUALITY_LEVEL.get(quality["status"], "muted"))
            ui.small_text(f"Completeness {quality['completeness_pct']:.1f}% - {quality['details'].get('n_rows', 0)} rows checked")

    with d2, st.container(border=True):
        st.caption("Data drift (vs training data)")
        if drift is None:
            ui.big_text("-")
            ui.badge("Not assessed", "muted")
        else:
            ui.big_text(drift["overall_status"])
            ui.badge(
                f"{drift['n_drifted']} of {drift['n_tested']} features flagged",
                ui.DRIFT_LEVEL.get(drift["overall_status"], "muted"),
            )
            ui.small_text("A warning signal only - not proof the model got worse.")

    with d3, st.container(border=True):
        st.caption("Automatic monitoring")
        if ss.get("monitoring_enabled"):
            ui.big_text(f"Every {ss['monitor_interval_min']} min")
            ui.badge("Running (while this app is open)", "good")
        else:
            ui.big_text("Stopped")
            ui.badge("Switched off", "muted")
        if cycle:
            ui.small_text(f"Last cycle: {time_ago(cycle['ts'])} - {cycle['status']}")
        st.page_link("pages/3_Live_Monitor.py", label="Open Live Monitor", icon=":material/monitor_heart:")

    # ---- Row 3: trend charts -------------------------------------------------------------------
    t1, t2 = st.columns(2)
    with t1, st.container(border=True):
        history = database.reliability_history(200)
        if len(history) < 2:
            ui.empty_state("The reliability trend appears after at least two monitoring cycles.", ":material/show_chart:")
        else:
            ui.show_plot(charts.reliability_trend(history), key="ov_rel_trend")
    with t2, st.container(border=True):
        preds = database.recent_predictions(200, lat, lon)
        if preds.empty:
            ui.empty_state("Prediction history appears once the model has scored live data.", ":material/show_chart:")
        else:
            ui.show_plot(charts.probability_timeline(preds), key="ov_pred_trend")

    # ---- Row 4: recent activity ----------------------------------------------------------------
    st.subheader("Recent monitoring activity")
    cycles = database.recent_cycles(10)
    if cycles.empty:
        ui.empty_state("No monitoring cycles recorded yet.")
    else:
        ui.show_df(ui.format_cycles_table(cycles))


ui.live_fragment(overview_body)()
