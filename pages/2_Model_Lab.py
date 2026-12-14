"""Page 2 - Model Lab: train the Random Forest locally and inspect its evaluation."""

import pandas as pd
import streamlit as st

from src import charts, config, csv_ingestion, database, model_training, monitoring, weather_api
from src import ui_components as ui
from src.utils import format_local

ui.init_session()
ui.page_header(
    "Model Lab",
    "Train a Random Forest on your own computer, then review how it performs on later, unseen data.",
)

st.info(
    "The model is **trained locally from scratch** with scikit-learn on the data you choose. No pretrained "
    "model, pretrained weights or external prediction service is used. It is a learning/portfolio project, "
    "**not a certified or production-grade forecasting system**.",
    icon=":material/verified_user:",
)

tab_train, tab_results = st.tabs(["Train a model", "Current model and evaluation"])


def show_training_outcome(result: model_training.TrainingResult) -> None:
    st.success(
        f"Training complete: model **{result.version}** trained on {result.n_train:,} rows and "
        f"evaluated on {result.n_test:,} later rows. See the next tab for the full evaluation.",
        icon=":material/check_circle:",
    )
    rep = result.prep_report
    with st.expander("What happened to the data during preparation"):
        st.write(
            f"- Rows received: **{rep.rows_in:,}**\n"
            f"- Rows used after cleaning: **{rep.rows_out:,}**\n"
            f"- Rows without a target (last hour / time gaps): {rep.rows_without_target:,}\n"
            f"- Rows dropped for missing feature values: {rep.rows_missing_features:,}\n"
            f"- Duplicate timestamps removed: {rep.duplicate_time_rows:,}\n"
            f"- Rows with unreadable timestamps removed: {rep.invalid_time_rows:,}\n"
            f"- Share of 'rain next hour' in the cleaned data: "
            f"{'n/a' if rep.positive_rate is None else f'{rep.positive_rate * 100:.1f}%'}"
        )
        for note in rep.notes:
            st.caption(note)


with tab_train:
    source = st.radio(
        "Training data source",
        ["Open-Meteo historical data (recommended)", "Uploaded CSV file"],
        horizontal=True,
        key="train_source",
    )

    # ------------------------------------------------------------------ API training
    if source.startswith("Open-Meteo"):
        with st.container(border=True):
            st.markdown(f"**Location:** {st.session_state['loc_name']} "
                        f"({st.session_state['lat']:.4f}, {st.session_state['lon']:.4f}) - change it in the sidebar.")
            days = st.slider(
                "Amount of history to download (days)",
                config.MIN_TRAINING_DAYS, config.MAX_TRAINING_DAYS, config.DEFAULT_TRAINING_DAYS, step=30,
                help="More history gives the model more rainy and dry examples, but takes longer to download and train.",
            )
            start, end = weather_api.historical_date_range(days)
            st.caption(
                f"Period: {start} to {end} (UTC, hourly). The newest ~{config.ARCHIVE_DELAY_DAYS} days are not yet "
                "available in the historical dataset."
            )
            st.markdown(
                f"**Features:** {', '.join(config.FEATURES)}  \n"
                f"**Target:** 1 if precipitation in the *next hour* is at least **{config.RAIN_THRESHOLD_MM} mm**, else 0  \n"
                f"**Split:** first {int((1 - config.TEST_FRACTION) * 100)}% of the timeline trains the model, "
                f"the last {int(config.TEST_FRACTION * 100)}% tests it (no shuffling, so no future data leaks into training)."
            )
            with st.expander("Reanalysis data vs ground-station observations - why it matters"):
                st.markdown(
                    "The Historical Weather API returns **reanalysis** data (such as ERA5): a physics-based weather "
                    "model that is continuously corrected with past observations (stations, satellites, balloons) "
                    "and written out on a regular grid of roughly 9-25 km. It is a consistent, gap-free "
                    "*reconstruction* of the weather, **not** a thermometer or rain-gauge reading at your exact "
                    "location. Modelled rainfall in particular can differ noticeably from what a local rain gauge records.\n\n"
                    "The live (forecast API) values used for monitoring are also model output. The model therefore learns "
                    "'how rain follows from modelled conditions', and its results should not be read as a statement about "
                    "what a station would measure."
                )

        if st.button("Train model from Open-Meteo history", type="primary", icon=":material/model_training:", key="train_api"):
            with st.status("Training the model...", expanded=True) as status:
                try:
                    result = model_training.train_from_api(
                        st.session_state["lat"], st.session_state["lon"], days, progress=st.write
                    )
                except model_training.TrainingError as exc:
                    status.update(label="Training failed", state="error")
                    st.error(str(exc), icon=":material/error:")
                else:
                    status.update(label="Training complete", state="complete", expanded=False)
                    st.session_state["last_training"] = result

    # ------------------------------------------------------------------ CSV training
    else:
        with st.expander("What a training CSV must contain", expanded=False):
            st.markdown(csv_ingestion.TRAINING_CSV_HELP)
        picked = ui.dataset_picker("training", "ml_train", "Upload a training CSV file")
        if picked is not None:
            df, name, path = picked
            summary = csv_ingestion.summarize(df)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rows", f"{summary['n_rows']:,}")
            m2.metric("Columns", summary["n_cols"])
            m3.metric("Missing values", f"{summary['missing_total']:,}")
            m4.metric("Duplicate rows", f"{summary['duplicate_rows']:,}")

            st.markdown("**Data preview** (first 20 rows)")
            ui.show_df(df.head(20))
            with st.expander("Column data types"):
                ui.show_df(pd.DataFrame({"Column": list(summary["dtypes"]), "Type": list(summary["dtypes"].values()),
                                         "Missing": [summary["missing_by_column"][c] for c in summary["dtypes"]]}))

            sig = ui.columns_signature(df)
            columns = list(df.columns)
            guessed_time = csv_ingestion.detect_time_column(df)
            with st.container(border=True):
                st.markdown("**1. Choose columns**")
                time_choice = st.selectbox(
                    "Time column (strongly recommended)", ["(none)"] + columns,
                    index=(columns.index(guessed_time) + 1) if guessed_time else 0, key=f"ml_time_{sig}",
                    help="Used to sort the rows and to check that rows are exactly one hour apart.",
                )
                features = st.multiselect(
                    "Feature columns (what the model learns from)", columns,
                    default=csv_ingestion.suggest_feature_columns(df), key=f"ml_features_{sig}",
                )
                st.markdown("**2. How should the 'rain in the next hour' target be created?**")
                mode = st.radio(
                    "Target source",
                    ["Create it from a precipitation column", "My file already has a 0/1 target column"],
                    key=f"ml_mode_{sig}",
                )
                target_col = precip_col = None
                if mode.startswith("Create"):
                    default_idx = columns.index("precipitation") if "precipitation" in columns else 0
                    precip_col = st.selectbox("Precipitation column (mm per hour)", columns, index=default_idx,
                                              key=f"ml_precip_{sig}")
                    st.caption(f"Row t gets target 1 when the precipitation of row t+1 is at least {config.RAIN_THRESHOLD_MM} mm.")
                else:
                    default_idx = columns.index("rain_next_hour") if "rain_next_hour" in columns else 0
                    target_col = st.selectbox("Target column (values 0 or 1)", columns, index=default_idx,
                                              key=f"ml_target_{sig}")

            # ---- validation: every problem is reported, none is silently ignored
            problems: list[str] = []
            check = csv_ingestion.check_feature_columns(df, features)
            problems += check.errors
            for w in check.warnings:
                st.warning(w, icon=":material/warning:")
            used_target = target_col or precip_col
            if used_target in features and target_col:
                problems.append(f"The target column '{target_col}' cannot also be a feature (that would leak the answer).")
            if precip_col and precip_col in features:
                st.warning(
                    f"'{precip_col}' is also selected as a feature: the model will use the CURRENT hour's rain to "
                    "predict the NEXT hour. That is allowed (no leakage), but the live monitor needs this column too.",
                    icon=":material/warning:",
                )
            if precip_col and time_choice == "(none)":
                st.warning(
                    "No time column selected: the app assumes every row is exactly one hour after the previous one. "
                    "If that is not true, the target will be wrong.",
                    icon=":material/warning:",
                )
            for p in problems:
                st.error(p, icon=":material/error:")

            if st.button("Train model from this CSV", type="primary", icon=":material/model_training:",
                         key="train_csv", disabled=bool(problems)):
                with st.status("Training the model...", expanded=True) as status:
                    try:
                        result = model_training.train_from_dataframe(
                            df, features, source_detail=f"file={name}",
                            time_col=None if time_choice == "(none)" else time_choice,
                            target_col=target_col, precip_col=precip_col, progress=st.write,
                        )
                    except model_training.TrainingError as exc:
                        status.update(label="Training failed - no model was created", state="error")
                        st.error(str(exc), icon=":material/error:")
                        st.markdown(csv_ingestion.TRAINING_CSV_HELP)
                    else:
                        status.update(label="Training complete", state="complete", expanded=False)
                        st.session_state["last_training"] = result
                        if set(features) != set(config.FEATURES):
                            st.warning(
                                "This model uses different features than the live weather monitor provides, so the "
                                "Live Monitor cannot make predictions with it (quality and drift checks still work).",
                                icon=":material/warning:",
                            )

    last = st.session_state.get("last_training")
    if last is not None:
        show_training_outcome(last)

# ---------------------------------------------------------------------- results (after training ran)
with tab_results:
    info = monitoring.get_model_info()
    run = info["run"]
    if info["error"]:
        st.error(info["error"], icon=":material/error:")
    if not info["available"] or run is None:
        ui.empty_state(
            "No trained model yet. Use the **Train a model** tab to create one.", ":material/science:"
        )
    else:
        metrics = run["metrics"]
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Model version", run["version"].split("-")[0])
        h2.metric("Trained at", format_local(run["trained_at"], "%d %b %H:%M"))
        h3.metric("Training rows", f"{run['n_train']:,}")
        h4.metric("Test rows (later period)", f"{run['n_test']:,}")
        st.caption(
            f"Full version id: {run['version']} - data source: {run['source']} ({run['source_detail']}) - "
            f"features: {', '.join(run['features'])}"
        )
        if metrics.get("train_period"):
            st.caption(
                f"Training period: {metrics['train_period'][0]} to {metrics['train_period'][1]}  |  "
                f"Test period: {metrics['test_period'][0]} to {metrics['test_period'][1]}"
            )
        if metrics.get("warning"):
            st.warning(metrics["warning"], icon=":material/warning:")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        k2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        k3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
        k4.metric("F1-score", f"{metrics['f1'] * 100:.1f}%")
        k5.metric("ROC-AUC", "n/a" if metrics.get("roc_auc") is None else f"{metrics['roc_auc']:.3f}")
        st.caption(
            f"For context: always predicting the most common outcome would score "
            f"{metrics['baseline_accuracy_majority_class'] * 100:.1f}% accuracy on the same test data. "
            f"Rain occurs in {metrics['test_positive_rate'] * 100:.1f}% of test hours, so accuracy alone can look "
            "better than the model really is - check precision and recall too."
        )

        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            ui.show_plot(charts.confusion_matrix_fig(metrics["confusion_matrix"]), key="ml_cm")
            tn, fp = metrics["confusion_matrix"][0]
            fn, tp = metrics["confusion_matrix"][1]
            st.caption(f"Correct dry hours: {tn} | False alarms: {fp} | Missed rain: {fn} | Correct rain hours: {tp}")
        with c2, st.container(border=True):
            ui.show_plot(charts.feature_importance_fig(metrics["feature_importance"]), key="ml_fi")
            st.caption("Importance shows what the forest relied on in training; it is not a causal explanation.")

        with st.expander("How to read these results honestly"):
            st.markdown(
                "- The test set is the **latest 20% of the timeline**, which the model never saw during training.\n"
                "- Results describe performance on this location and period only; other places or seasons may differ.\n"
                "- Target and inputs come from reanalysis model data, not rain-gauge measurements.\n"
                "- Decision rule: rain is predicted when the model's probability is at least "
                f"{metrics.get('decision_threshold', config.DECISION_THRESHOLD)}.\n"
                "- This is an educational model; do not use it for safety-critical decisions."
            )

    st.subheader("Training history")
    runs = database.list_model_runs(20)
    if runs.empty:
        ui.empty_state("No models have been trained yet.")
    else:
        view = pd.DataFrame({
            "Version": runs["version"],
            "Trained at": [format_local(t, "%d %b %Y %H:%M") for t in runs["trained_at"]],
            "Data source": runs["source"],
            "Train rows": runs["n_train"],
            "Test rows": runs["n_test"],
            "Active": runs["is_active"].map({1: "yes", 0: ""}),
        })
        ui.show_df(view)
