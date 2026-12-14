"""Page 5 - System Information: what the system is, how it works, and what it cannot do."""

import platform
import sys
from importlib import metadata

import pandas as pd
import streamlit as st

from src import config, database, drift_detection, monitoring
from src import ui_components as ui

ui.init_session()
ui.page_header(
    "System Information",
    "Objective, architecture, methods and honest limitations of AI System Guardian.",
)

ARCHITECTURE = """
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.5;
  node [shape=box, style="rounded,filled", fillcolor="#2563eb", fontcolor="white", color="transparent",
        fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
  edge [color="#9ca3af", fontname="Helvetica", fontsize=9, fontcolor="#9ca3af"];
  api  [label="Open-Meteo APIs\\nforecast + historical", fillcolor="#475569"];
  csv  [label="CSV uploads\\ntraining + incoming", fillcolor="#475569"];
  ing  [label="Ingestion\\nweather_api.py\\ncsv_ingestion.py"];
  prep [label="Preprocessing\\npreprocessing.py"];
  train[label="Local training\\nmodel_training.py"];
  store[label="Model + reference data\\nmodels/ data/processed/", fillcolor="#475569"];
  mon  [label="Monitoring cycle\\nmonitoring.py", fillcolor="#0f766e"];
  qual [label="Data quality\\ndata_quality.py", fillcolor="#0f766e"];
  drift[label="Drift (KS test)\\ndrift_detection.py", fillcolor="#0f766e"];
  pred [label="Prediction\\nprediction.py", fillcolor="#0f766e"];
  rel  [label="Reliability score\\nreliability.py", fillcolor="#0f766e"];
  db   [label="SQLite\\ndatabase.py", shape=cylinder, fillcolor="#475569"];
  ui   [label="Streamlit dashboard\\napp.py + pages/", fillcolor="#7c3aed"];
  api -> ing; csv -> ing; ing -> prep -> train -> store;
  ing -> mon; store -> mon;
  mon -> qual; mon -> drift; mon -> pred;
  qual -> rel; drift -> rel; pred -> rel;
  mon -> db; rel -> db; train -> db; db -> ui; store -> ui;
}
"""

TRAINING_FLOW = """
digraph T {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#2563eb", fontcolor="white", color="transparent",
        fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
  edge [color="#9ca3af"];
  a [label="1. Download hourly\\nhistory (or read CSV)"];
  b [label="2. Clean + build target\\n(next-hour rain >= 0.1 mm)"];
  c [label="3. Chronological split\\nolder 80% / newer 20%"];
  d [label="4. Train Random\\nForest locally"];
  e [label="5. Evaluate on the\\nnewer 20%"];
  f [label="6. Save with Joblib\\n+ metadata in SQLite"];
  a -> b -> c -> d -> e -> f;
}
"""

MONITOR_FLOW = """
digraph M {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#0f766e", fontcolor="white", color="transparent",
        fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
  edge [color="#9ca3af"];
  a [label="1. Fetch last 7 days\\n(Forecast API)"];
  b [label="2. Cache + log\\nin SQLite"];
  c [label="3. Quality checks"];
  d [label="4. KS drift test vs\\ntraining reference"];
  e [label="5. Predict latest hour\\nwith local model"];
  f [label="6. Reliability score"];
  g [label="7. Save cycle\\n+ show on dashboard"];
  a -> b -> c -> d -> e -> f -> g;
}
"""

tabs = st.tabs(["Objective", "Architecture", "Data flow", "ML pipeline", "Monitoring methods",
                "Technologies", "Limitations", "Live system status"])

with tabs[0]:
    st.markdown(
        """
**AI System Guardian** is an end-to-end learning project that shows how a machine-learning system can be
*watched after it is built*. It:

1. ingests weather data from the public **Open-Meteo** API and from **CSV files you upload**,
2. **trains its own Random Forest model locally** to estimate whether it will rain in the next hour,
3. repeatedly **monitors incoming data** for quality problems and distribution drift,
4. records predictions, checks and a transparent **reliability score** in a local SQLite database, and
5. presents everything in a dashboard.

The weather task is the example; the monitoring ideas (quality checks, drift tests, health scoring) apply to
any tabular ML system.
"""
    )

with tabs[1]:
    st.graphviz_chart(ARCHITECTURE)
    st.markdown(
        """
| Layer | Files | Responsibility |
|---|---|---|
| Dashboard | `app.py`, `pages/`, `src/ui_components.py`, `src/charts.py` | Display only - no ML logic |
| Ingestion | `src/weather_api.py`, `src/csv_ingestion.py` | Fetch/read data, retries, validation messages |
| Preparation | `src/preprocessing.py` | Cleaning, target creation, chronological split |
| Machine learning | `src/model_training.py`, `src/prediction.py` | Training, evaluation, saving, predicting |
| Monitoring | `src/data_quality.py`, `src/drift_detection.py`, `src/reliability.py`, `src/monitoring.py` | Checks and the monitoring cycle |
| Storage | `src/database.py` | All SQLite reading/writing |
"""
    )

with tabs[2]:
    st.markdown("**Training flow** (you press *Train* in Model Lab)")
    st.graphviz_chart(TRAINING_FLOW)
    st.markdown("**Monitoring flow** (one cycle, repeated while monitoring is ON)")
    st.graphviz_chart(MONITOR_FLOW)
    st.caption(
        "If the API cannot be reached in step 1, the cycle falls back to the last saved data and labels everything "
        "as STALE; no new prediction is made from stale data."
    )

with tabs[3]:
    st.markdown(
        f"""
**Features:** {', '.join(f'`{f}`' for f in config.FEATURES)}

**Target:** `rain_next_hour` = 1 if the precipitation of the *next* hour is at least **{config.RAIN_THRESHOLD_MM} mm**.
The target of hour *t* is read from hour *t+1* only; rows that are not exactly one hour apart get no target.

**Split:** chronological. The earliest {int((1 - config.TEST_FRACTION) * 100)}% of the hours train the model; the latest
{int(config.TEST_FRACTION * 100)}% test it. Rows are never shuffled, so the model cannot learn from the future.
Drift reference data is sampled from the **training part only**.

**Model:** scikit-learn `RandomForestClassifier` ({config.RF_PARAMS['n_estimators']} trees, max depth
{config.RF_PARAMS['max_depth']}, balanced class weights). It starts untrained and learns only from your data.
No pretrained weights or external prediction services are used.

**Evaluation:** accuracy, precision, recall, F1, ROC-AUC and the confusion matrix on the unseen later period, plus the
accuracy of a "always predict the most common class" baseline for honest context.

**Prediction:** probability of class 1 from the forest; rain is predicted when it reaches {config.DECISION_THRESHOLD}.
The probability is the model's score, **not a calibrated probability**.

**Storage:** the model is saved with Joblib in `models/`; training metadata is stored in SQLite.
"""
    )

with tabs[4]:
    st.markdown(
        f"""
**Data quality** (score 0-100 = 100 minus penalties): missing or non-numeric cells (1 point per 1%), physically
implausible values such as humidity above 100% (2 points per 1%), duplicate rows (0.5 per 1%), outliers by the IQR rule
(0.25 per 1%). Any implausible or non-numeric value also caps the score at 89, so it can never read as "Good". Completeness is the share of usable cells. Status: Good at 90+, Warning at 70+, otherwise Critical.

**Drift:** a two-sample Kolmogorov-Smirnov test per feature compares the last {config.MONITOR_WINDOW_DAYS} days of data
with the training reference. A p-value below {config.DRIFT_P_THRESHOLD} flags *possible* drift. Overall status:
no features flagged = *{drift_detection.STATUS_NONE}*, up to one third = *{drift_detection.STATUS_MINOR}*, more =
*{drift_detection.STATUS_SIGNIFICANT}*.

> {drift_detection.DRIFT_DISCLAIMER}

**Reliability score** (heuristic, 0-100): a weighted average of four signals.
"""
    )
    weights = config.RELIABILITY_WEIGHTS
    ui.show_df(pd.DataFrame({
        "Component": ["Data quality", "Data drift", "Model availability", "Monitoring errors"],
        "Weight": [f"{weights[k] * 100:.0f}%" for k in ("data_quality", "data_drift", "model_availability", "monitoring_errors")],
        "How its 0-100 score is obtained": [
            "Quality score of the latest data",
            "100 x (1 - share of tested features flagged as drifted)",
            "100 if a trained model is loaded, otherwise 0",
            f"100 x (1 - weighted failure rate of the last {config.RELIABILITY_ERROR_WINDOW} cycles; failed = 1, stale/degraded = 0.5)",
        ],
    }))
    st.caption(
        "Components that cannot be measured yet are left out and the other weights are rescaled; the score is then "
        "marked 'partial'. The score is a transparent indicator, **not** a statistically calibrated probability."
    )
    st.markdown(
        f"""
**Automatic monitoring:** uses Streamlit's timed fragment refresh. It runs **only while the app is open in a browser
and monitoring is switched ON**; closing the tab or stopping the app stops it - there is no background service.
Duplicate protection: a cycle is skipped if the previous one is newer than about 90% of the chosen interval
(minimum {config.MIN_CYCLE_GAP_SECONDS} s), and one predicted hour is stored only once.
"""
    )

with tabs[5]:
    ui.show_df(pd.DataFrame({
        "Technology": ["Python", "Streamlit", "Plotly", "Pandas", "NumPy", "scikit-learn", "SciPy", "Joblib", "SQLite", "Requests", "pytest"],
        "Used for": [
            "Everything", "Dashboard, navigation, timed refresh", "Interactive charts", "Data handling",
            "Numerical work", "Random Forest, evaluation metrics", "Kolmogorov-Smirnov test",
            "Saving/loading the trained model", "Persistent storage (built into Python)", "HTTP calls to Open-Meteo",
            "Automated tests",
        ],
    }))

with tabs[6]:
    st.markdown(
        """
- **Not ground truth.** Open-Meteo returns weather-model output (forecast/analysis for live data, **reanalysis** such as
  ERA5 for history), not readings from a station at your exact location. Reanalysis blends past observations into a
  physics model on a grid of roughly 9-25 km; modelled rainfall can differ markedly from a rain gauge.
- **Training and live data differ in source.** The model trains on reanalysis and monitors forecast-API data. Small
  systematic differences between the two can appear as drift even when nothing is wrong.
- **Drift is only a warning.** Seasonality, short windows and correlated hourly values can trigger it, and six tests
  at once produce occasional false alarms. Only comparing predictions with real outcomes proves degradation, and this
  app does not collect real rain outcomes.
- **Evaluation is limited.** Metrics come from one location and one later time slice; rain is rare, so accuracy alone
  is misleading. The model is educational and is **not production-certified** or suitable for safety-critical use.
- **Monitoring is not a service.** It runs only while the app is open with monitoring ON. The history therefore has gaps.
- **Reliability score is a heuristic** with hand-chosen weights, not a calibrated probability.
- **Local, single-user design.** SQLite and the saved model file are meant for one person on one computer.
- **Model files:** Joblib files can run code when loaded; only load model files created by this app.
- **Internet needed** for live data and for API-based training; CSV workflows and saved data work offline.
"""
    )

with tabs[7]:
    def _version(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "not installed"

    info = monitoring.get_model_info()
    ui.show_df(pd.DataFrame({
        "Item": ["Python", "Operating system", "Streamlit", "Plotly", "pandas", "NumPy", "scikit-learn", "SciPy",
                 "Database file", "Model file", "Model file present", "Active model version"],
        "Value": [sys.version.split()[0], platform.platform(), _version("streamlit"), _version("plotly"),
                  _version("pandas"), _version("numpy"), _version("scikit-learn"), _version("scipy"),
                  str(config.DB_PATH), str(config.MODEL_PATH), "yes" if config.MODEL_PATH.exists() else "no",
                  info["run"]["version"] if info["run"] else "none"],
    }))
    st.markdown("**Rows stored in the database**")
    counts = database.table_counts()
    ui.show_df(pd.DataFrame({"Table": list(counts), "Rows": list(counts.values())}))
