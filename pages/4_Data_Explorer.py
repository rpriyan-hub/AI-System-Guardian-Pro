"""Page 4 - Data Explorer: inspect uploaded CSVs, quality reports and training-vs-incoming drift."""

import pandas as pd
import streamlit as st

from src import charts, config, csv_ingestion, data_quality, database, drift_detection, model_training, monitoring
from src import ui_components as ui

ui.init_session()
ui.page_header(
    "Data Explorer",
    "Upload a training dataset and a separate incoming dataset, inspect their quality and compare them.",
)


def explore_dataset(role: str, key: str, label: str) -> tuple[pd.DataFrame, str, list[str], str | None] | None:
    """Upload/select a dataset and show its information. Returns what the compare tab needs."""
    picked = ui.dataset_picker(role, key, label)
    if picked is None:
        return None
    df, name, _path = picked
    summary = csv_ingestion.summarize(df)
    sig = ui.columns_signature(df)
    time_col = csv_ingestion.detect_time_column(df)

    st.markdown(f"**File:** {name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{summary['n_rows']:,}")
    m2.metric("Columns", summary["n_cols"])
    m3.metric("Missing values", f"{summary['missing_total']:,}")
    m4.metric("Duplicate rows", f"{summary['duplicate_rows']:,}")

    columns = list(df.columns)
    features = st.multiselect(
        "Feature columns to analyse", columns, default=csv_ingestion.suggest_feature_columns(df), key=f"{key}_features_{sig}",
        help="The weather features are pre-selected when the file contains them.",
    )
    check = csv_ingestion.check_feature_columns(df, features)
    for err in check.errors:
        st.error(err, icon=":material/error:")
    for warn in check.warnings:
        st.warning(warn, icon=":material/warning:")
    if features and check.ok:
        st.success("The selected feature columns are valid numeric columns.", icon=":material/check_circle:")

    t_prev, t_miss, t_dup, t_dist, t_qual = st.tabs(
        ["Preview and types", "Missing values", "Duplicates", "Distributions", "Quality report"]
    )
    with t_prev:
        ui.show_df(df.head(50))
        st.caption("Showing the first 50 rows.")
        ui.show_df(pd.DataFrame({
            "Column": columns,
            "Data type": [summary["dtypes"][c] for c in columns],
            "Missing": [summary["missing_by_column"][c] for c in columns],
            "Missing %": [round(100 * summary["missing_by_column"][c] / summary["n_rows"], 2) for c in columns],
        }))
    with t_miss:
        if summary["missing_total"] == 0:
            st.success("No missing values in any column.", icon=":material/check_circle:")
        ui.show_plot(charts.missing_bar(summary["missing_by_column"], summary["n_rows"]), key=f"{key}_miss")
    with t_dup:
        dup_full = int(df.duplicated().sum())
        st.write(f"Fully identical rows: **{dup_full}**")
        if time_col:
            dup_time = int(df.duplicated(subset=[time_col]).sum())
            st.write(f"Repeated timestamps in '{time_col}': **{dup_time}**")
        if dup_full:
            st.caption("Rows that appear more than once (first 50):")
            ui.show_df(df[df.duplicated(keep=False)].head(50))
        else:
            st.success("No identical rows found.", icon=":material/check_circle:")
    with t_dist:
        numeric = [c for c in features if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()]
        if not numeric:
            ui.empty_state("Select at least one numeric feature column above to see distributions.")
        else:
            chosen = st.selectbox("Feature", numeric, key=f"{key}_dist_{sig}", format_func=lambda c: config.FEATURE_LABELS.get(c, c))
            ui.show_plot(charts.distribution_hist(df[chosen], chosen), key=f"{key}_hist")
            st.dataframe(pd.to_numeric(df[chosen], errors="coerce").describe().to_frame("value"))
    with t_qual:
        if not features:
            ui.empty_state("Select feature columns above to run the quality report.")
        else:
            report = data_quality.assess_quality(df, features, time_col=time_col)
            q1, q2, q3 = st.columns(3)
            q1.metric("Quality score", f"{report.quality_score:.0f} / 100")
            q2.metric("Completeness", f"{report.completeness_pct:.1f}%")
            q3.metric("Status", report.status)
            ui.show_plot(charts.penalties_bar(report.penalties), key=f"{key}_pen")
            ui.render_alerts(report.alerts)
            per_column = pd.DataFrame({
                "Column": features,
                "Missing": [report.missing_by_column.get(f, 0) for f in features],
                "Non-numeric": [report.invalid_type_by_column.get(f, 0) for f in features],
                "Implausible": [report.implausible_by_column.get(f, 0) for f in features],
                "Outliers": [report.outliers_by_column.get(f, 0) for f in features],
            })
            ui.show_df(per_column)
            st.caption(
                "The score starts at 100 and loses points for missing/invalid cells (1 point per 1%), implausible "
                "values (2 per 1%), duplicate rows (0.5 per 1%) and outliers (0.25 per 1%). Any implausible or "
                "non-numeric value also caps the score at 89. It is a transparent heuristic, not a statistical probability."
            )
    return df, name, features, time_col


tab_train, tab_inc, tab_cmp = st.tabs(["Training dataset", "Incoming (monitoring) dataset", "Compare and monitor"])

with tab_train:
    st.caption("The data the model learns from. Keep it separate from the incoming data you want to monitor.")
    train_info = explore_dataset("training", "dx_train", "Upload a training CSV")

with tab_inc:
    st.caption("New data to check for quality problems and drift. It is never used to train the model.")
    inc_info = explore_dataset("monitoring", "dx_inc", "Upload an incoming / monitoring CSV")

with tab_cmp:
    st.markdown("Compare a **reference** (training) dataset with **incoming** data using the Kolmogorov-Smirnov test.")

    ref_options: dict[str, pd.DataFrame] = {}
    if train_info is not None:
        ref_options["Uploaded training dataset"] = train_info[0]
    saved_reference = model_training.load_reference()
    if saved_reference is not None:
        ref_options["Saved training reference of the active model"] = saved_reference

    inc_options: dict[str, pd.DataFrame] = {}
    if inc_info is not None:
        inc_options["Uploaded incoming dataset"] = inc_info[0]
    live = database.load_cached_observations(st.session_state["lat"], st.session_state["lon"], limit=config.MONITOR_WINDOW_DAYS * 24)
    if not live.empty:
        inc_options["Latest live API window (saved)"] = live.drop(columns=["fetched_at"], errors="ignore")

    if not ref_options or not inc_options:
        missing = []
        if not ref_options:
            missing.append("a training dataset (upload one, or train a model so its reference data is saved)")
        if not inc_options:
            missing.append("incoming data (upload one, or run a live monitoring check)")
        ui.empty_state("To compare, you still need " + " and ".join(missing) + ".", ":material/compare_arrows:")
    else:
        r1, r2 = st.columns(2)
        ref_name = r1.radio("Reference (historical) data", list(ref_options), key="cmp_ref")
        inc_name = r2.radio("Incoming data", list(inc_options), key="cmp_inc")
        ref_df, inc_df = ref_options[ref_name], inc_options[inc_name]

        common = [
            c for c in ref_df.columns
            if c in inc_df.columns
            and pd.to_numeric(ref_df[c], errors="coerce").notna().any()
            and pd.to_numeric(inc_df[c], errors="coerce").notna().any()
        ]
        if not common:
            st.error(
                "The two datasets share no numeric columns, so they cannot be compared. "
                f"Reference columns: {', '.join(map(str, ref_df.columns))}. "
                f"Incoming columns: {', '.join(map(str, inc_df.columns))}.",
                icon=":material/error:",
            )
        else:
            default = [f for f in config.FEATURES if f in common] or common[:6]
            sig = ui.columns_signature(pd.DataFrame(columns=common))
            chosen = st.multiselect("Columns to compare", common, default=default, key=f"cmp_cols_{sig}")
            skipped_ref = [c for c in ref_df.columns if c not in inc_df.columns]
            skipped_inc = [c for c in inc_df.columns if c not in ref_df.columns]
            if skipped_ref or skipped_inc:
                st.info(
                    "Columns present in only one dataset are not compared. "
                    f"Only in reference: {', '.join(map(str, skipped_ref)) or '-'}. "
                    f"Only in incoming: {', '.join(map(str, skipped_inc)) or '-'}.",
                    icon=":material/info:",
                )
            if chosen:
                report = drift_detection.detect_drift(ref_df, inc_df, chosen)
                level = ui.DRIFT_LEVEL.get(report.overall_status, "muted")
                ui.badge(f"{report.overall_status} - {report.n_drifted} of {report.n_tested} columns flagged", level)
                st.caption(report.message)
                frame = report.to_frame()
                ui.show_df(ui.drift_table(frame.to_dict("records")))
                if frame["tested"].any():
                    ui.show_plot(charts.drift_bar(frame), key="cmp_drift_bar")
                    feature = st.selectbox(
                        "Show distributions for", [f for f in chosen if f in set(frame[frame["tested"]]["feature"])],
                        key=f"cmp_hist_{sig}", format_func=lambda c: config.FEATURE_LABELS.get(c, c),
                    )
                    ui.show_plot(charts.histogram_overlay(ref_df[feature], inc_df[feature], feature), key="cmp_hist_fig")
                st.caption(drift_detection.DRIFT_DISCLAIMER)

                # ---- Save a monitoring cycle for an uploaded incoming dataset -----------------------
                if inc_name == "Uploaded incoming dataset" and inc_info is not None:
                    st.divider()
                    st.markdown("**Record this incoming dataset in the monitoring history**")
                    st.caption(
                        "Runs the full pipeline on the uploaded file (quality, drift against the training reference, "
                        "batch predictions if the model's features are present) and stores the result."
                    )
                    if st.button("Run monitoring check on incoming dataset", type="primary",
                                 icon=":material/fact_check:", key="cmp_run_csv"):
                        with st.spinner("Checking the incoming dataset..."):
                            outcome = monitoring.run_csv_monitoring(
                                inc_info[0], chosen, inc_info[1], time_col=inc_info[3]
                            )
                        if outcome is None:
                            st.info("A check was just recorded; wait a few seconds before running another.")
                        else:
                            rel = outcome["reliability"]
                            st.success(
                                f"Check recorded (status: {outcome['status']}). Reliability score: "
                                f"{'n/a' if rel.score is None else f'{rel.score:.0f}'} ({rel.level}). "
                                "It now appears in the monitoring history as 'CSV upload'.",
                                icon=":material/check_circle:",
                            )
                            for note in outcome["notes"]:
                                st.caption(note)
                            if outcome.get("batch_prediction"):
                                b = outcome["batch_prediction"]
                                st.write(
                                    f"Rows scored: {b['rows_scored']:,} - rain predicted for "
                                    f"{b['rain_predicted_share'] * 100:.1f}% - mean rain probability "
                                    f"{b['mean_probability'] * 100:.1f}%"
                                )
