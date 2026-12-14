"""Page 3 - Live Monitor: current data, prediction, alerts and automatic monitoring."""

import pandas as pd
import streamlit as st

from src import charts, config, database, monitoring
from src import ui_components as ui
from src.utils import format_local, parse_iso, time_ago, utc_now

ui.init_session()
ui.page_header(
    "Live Monitor",
    "Recent Open-Meteo data for the selected location, checked for quality and drift, with a rain prediction.",
)

ui.monitoring_controls()


def monitor_body() -> None:
    ss = st.session_state
    lat, lon = ss["lat"], ss["lon"]
    interval_s = ss["monitor_interval_min"] * 60

    outcome = ui.monitoring_tick()
    bundle = database.get_latest_cycle_bundle(source="api")
    last_ok = database.get_last_ingestion(only_success=True, source="open-meteo-forecast")
    window = database.load_cached_observations(lat, lon, limit=config.MONITOR_WINDOW_DAYS * 24)
    model = monitoring.get_model_info()

    # ---- Status strip ---------------------------------------------------------------------------
    s1, s2, s3 = st.columns(3)
    with s1, st.container(border=True):
        st.caption("Monitoring")
        if ss.get("monitoring_enabled"):
            ui.badge(f"ON - every {ss['monitor_interval_min']} min", "good")
        else:
            ui.badge("OFF", "muted")
        if bundle:
            nxt = parse_iso(bundle["cycle"]["ts"])
            if ss.get("monitoring_enabled") and nxt is not None:
                remaining = max(0, int(interval_s - (utc_now() - nxt).total_seconds()))
                ui.small_text(f"Next check in about {remaining // 60} min {remaining % 60} s (while this page is open)")
    with s2, st.container(border=True):
        st.caption("Latest successful data fetch")
        if last_ok:
            ui.big_text(format_local(last_ok["ts"], "%d %b %H:%M:%S"))
            ui.small_text(f"{time_ago(last_ok['ts'])} - {last_ok['rows_fetched']} hourly rows")
        else:
            ui.big_text("Never")
    with s3, st.container(border=True):
        st.caption("Most recent monitoring cycle")
        if bundle:
            cyc = bundle["cycle"]
            ui.badge(cyc["status"].upper(), ui.CYCLE_LEVEL.get(cyc["status"], "muted"))
            ui.small_text(f"{format_local(cyc['ts'], '%d %b %H:%M:%S')} - took {cyc['duration_s']} s")
        else:
            ui.big_text("None yet")

    if outcome is not None:
        st.toast(f"Monitoring cycle finished: {outcome['status']}")

    if bundle is None:
        ui.empty_state(
            "No monitoring cycle has run for this location yet. Press **Run check now** or **Start monitoring**.",
            ":material/play_circle:",
        )
        return

    cyc = bundle["cycle"]
    if cyc["data_is_stale"]:
        st.warning(
            "**Stale data:** the live API could not be reached, so the values below come from the last "
            f"successful fetch ({format_local(last_ok['ts']) if last_ok else 'unknown time'}). "
            f"Details: {cyc['message']}",
            icon=":material/cloud_off:",
        )
    elif cyc["status"] == "failed":
        st.error(f"The last cycle failed and no saved data exists yet. {cyc['message']}", icon=":material/error:")
    elif cyc["message"] and cyc["message"] != "Cycle completed normally.":
        st.info(cyc["message"], icon=":material/info:")

    # ---- Current data + prediction ------------------------------------------------------------
    left, right = st.columns([3, 2])
    complete = window.dropna(subset=config.FEATURES) if not window.empty else window
    with left, st.container(border=True):
        st.markdown("**Current data** (latest complete hourly values)")
        if complete.empty:
            ui.empty_state("No complete hourly values are available yet.")
        else:
            latest = complete.iloc[-1]
            st.caption(f"Hour: {pd.Timestamp(latest['time']):%d %b %Y %H:%M} UTC")
            cols = st.columns(3)
            for i, feature in enumerate(config.FEATURES):
                with cols[i % 3]:
                    st.metric(config.FEATURE_LABELS[feature], f"{latest[feature]:.1f}")

    with right, st.container(border=True):
        st.markdown("**Latest prediction**")
        pred = database.get_latest_prediction(lat, lon)
        if not model["available"]:
            ui.empty_state("No trained model yet. Train one in Model Lab.", ":material/science:")
        elif pred is None:
            ui.empty_state("No prediction has been stored yet for this location.")
        else:
            rain = int(pred["predicted_class"]) == 1
            ui.big_text("Rain likely in the next hour" if rain else "No rain expected in the next hour")
            st.progress(float(pred["probability"]), text=f"Model rain probability: {pred['probability'] * 100:.0f}%")
            ui.small_text(
                f"Model {pred['model_version']} - input hour {pd.Timestamp(pred['observation_time']):%d %b %H:%M} UTC. "
                f"Rain is predicted when the probability reaches {config.DECISION_THRESHOLD * 100:.0f}%. "
                "The probability is the model's score, not a calibrated guarantee."
            )

    # ---- Alerts -----------------------------------------------------------------------------------
    a1, a2 = st.columns(2)
    with a1, st.container(border=True):
        st.markdown("**Data quality alerts**")
        q = bundle["quality"]
        if q is None:
            ui.empty_state("No data was available to assess.")
        else:
            ui.badge(f"{q['status']} - score {q['quality_score']:.0f}/100 - completeness {q['completeness_pct']:.1f}%",
                     ui.QUALITY_LEVEL.get(q["status"], "muted"))
            ui.render_alerts(q["details"].get("alerts", []))
    with a2, st.container(border=True):
        st.markdown("**Drift alerts**")
        d = bundle["drift"]
        if d is None:
            ui.empty_state("No drift assessment is available.")
        else:
            details = d["details"]
            ui.badge(f"{d['overall_status']} - {d['n_drifted']}/{d['n_tested']} features flagged",
                     ui.DRIFT_LEVEL.get(d["overall_status"], "muted"))
            if details.get("message"):
                st.caption(details["message"])
            if d["overall_status"] == "Unavailable":
                ui.empty_state("Train a model first: its training data is the drift reference.")

    # ---- Drift detail + recent window --------------------------------------------------------
    d = bundle["drift"]
    if d and d["details"].get("features"):
        with st.expander("Drift statistics (Kolmogorov-Smirnov test)", expanded=False):
            table = ui.drift_table(d["details"]["features"])
            ui.show_df(table)
            tested = pd.DataFrame(d["details"]["features"])
            if tested["tested"].any():
                ui.show_plot(charts.drift_bar(tested), key="lm_drift_bar")
            st.caption(
                f"Threshold: p-value below {d['details'].get('alpha', config.DRIFT_P_THRESHOLD)} flags possible drift. "
                "Drift is a warning signal, not proof that predictions got worse; seasons, short windows and "
                "correlated hourly values can all trigger it."
            )

    with st.expander("Recent data window (last 7 days, UTC)", expanded=False):
        if window.empty:
            ui.empty_state("No cached data for this location yet.")
        else:
            ui.show_plot(charts.window_timeseries(window, config.FEATURES), key="lm_window")

    with st.expander("How the reliability score was calculated", expanded=False):
        rel = cyc.get("reliability_details") or {}
        if rel.get("components"):
            st.write(rel.get("explanation", ""))
            ui.show_plot(charts.component_bars(rel["components"]), key="lm_rel_components")
            st.caption("Heuristic indicator of system health - not a statistically calibrated probability.")

    # ---- Prediction history and monitoring history -------------------------------------------
    st.subheader("Prediction history")
    preds = database.recent_predictions(200, lat, lon)
    if preds.empty:
        ui.empty_state("No predictions stored yet.")
    else:
        ui.show_plot(charts.probability_timeline(preds), key="lm_pred_hist")
        shown = preds.head(25).copy()
        shown["Rain probability"] = (shown["probability"] * 100).round(0).astype(int).astype(str) + "%"
        shown["Prediction"] = shown["predicted_class"].map({1: "Rain likely", 0: "No rain"})
        shown["Input hour (UTC)"] = shown["observation_time"].dt.strftime("%d %b %H:%M")
        ui.show_df(shown[["Input hour (UTC)", "Prediction", "Rain probability", "model_version"]]
                   .rename(columns={"model_version": "Model"}))

    st.subheader("Monitoring history")
    cycles = database.recent_cycles(50)
    if cycles.empty:
        ui.empty_state("No monitoring cycles recorded yet.")
    else:
        ui.show_df(ui.format_cycles_table(cycles))


ui.live_fragment(monitor_body)()
