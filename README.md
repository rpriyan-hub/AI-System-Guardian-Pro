# AI System Guardian - Intelligent Data & ML Reliability Platform

A portfolio project that shows how a machine-learning system can be **built, then watched**.
It ingests real weather data from the free Open-Meteo API (and from CSV files you upload), **trains its own
Random Forest model on your computer**, and then keeps checking incoming data for quality problems and drift -
all shown in a Streamlit dashboard and stored in a local SQLite database.

> **Honest summary:** this is an educational project. The model is trained locally from scratch (no pretrained
> model, no external prediction service) and is **not production-certified**. Weather data comes from
> weather-model output, not from a thermometer or rain gauge at your exact location (see
> [Data sources](#8-data-sources)).

---

## Contents

1. [Project introduction](#1-project-introduction)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Main features](#4-main-features)
5. [Technologies used](#5-technologies-used)
6. [System architecture](#6-system-architecture)
7. [How the system works](#7-how-the-system-works)
8. [Data sources](#8-data-sources)
9. [ML model explanation](#9-ml-model-explanation)
10. [Monitoring methodology](#10-monitoring-methodology)
11. [Folder structure](#11-folder-structure-and-what-each-file-does)
12. [Installation instructions](#12-installation-instructions-windows)
13. [How to run in VS Code](#13-how-to-run-in-vs-code)
14. [How to train the model](#14-how-to-train-the-model)
15. [How to upload CSV datasets](#15-how-to-upload-csv-datasets)
16. [How to start automatic monitoring](#16-how-to-start-automatic-monitoring)
17. [Running the automated tests](#17-running-the-automated-tests)
18. [Troubleshooting](#18-troubleshooting)
19. [Limitations and future enhancements](#19-limitations-and-future-enhancements)
20. [What has and has not been verified](#20-what-has-and-has-not-been-verified)

---

## 1. Project introduction

Most student ML projects stop once a model is trained. Real systems keep running, and the data they receive keeps
changing. **AI System Guardian** demonstrates the part that comes *after* training:

- fetching fresh data on a schedule,
- checking that the data is healthy,
- detecting when it no longer looks like the training data,
- recording predictions and system health over time.

The example task is: **"Will it rain in the next hour at this location?"**

## 2. Problem statement

A model that was accurate when it was trained can quietly become unreliable when the data feeding it changes
(sensor faults, missing values, seasons, a new location). Without monitoring, nobody notices. This project builds a
small but real monitoring platform around a locally trained model so that such problems become visible.

## 3. Objectives

- Ingest real-world data from a live API **and** from user-uploaded CSV files.
- Train a Random Forest locally, with a leak-free chronological evaluation.
- Monitor incoming data automatically: quality, drift, predictions and a transparent reliability score.
- Keep persistent history in SQLite so everything survives a restart.
- Present it in a clean multi-page dashboard, written as modular, tested Python code.

## 4. Main features

| Area | What you get |
|---|---|
| Live data | Open-Meteo Forecast API for recent hours; configurable latitude/longitude (default Chennai) |
| Historical data | Open-Meteo Historical Weather API for 3 months to 5 years of hourly training data |
| CSV upload | Preview, row/column counts, missing values, duplicates, data types, feature selection, validation with clear messages |
| Training | Local Random Forest, chronological split, accuracy / precision / recall / F1 / ROC-AUC / confusion matrix, retrain any time |
| Data quality | Missing values, duplicates, wrong data types, outliers, physically impossible values, completeness % |
| Drift | Kolmogorov-Smirnov test per feature with statistics and p-values, overall drift status |
| Predictions | Rain probability for the next hour, stored history, trend chart |
| Reliability | Transparent weighted 0-100 score with an explanation (a heuristic, not a probability) |
| Auto monitoring | Start / stop / interval selection, timed refresh while the app is open, no duplicate records |
| Resilience | If the API is down, the last saved data is shown with a clear **STALE** label |
| Storage | SQLite database, saved model, uploaded files - all local |

## 5. Technologies used

Python, Streamlit, Plotly, Pandas, NumPy, scikit-learn (Random Forest), SciPy (KS test), Joblib, SQLite,
Requests, pytest.

## 6. System architecture

```
 Open-Meteo APIs ─┐                                           ┌─► Overview
                  ├─► Ingestion ─► Preprocessing ─► Training ─┤─► Model Lab
 CSV uploads ─────┘   (weather_api,  (preprocessing)  (model_   │─► Live Monitor
                       csv_ingestion)                  training)│─► Data Explorer
                                          │                     └─► System Information
                                          ▼
                              Saved model + reference data
                                          │
          every monitoring cycle:         ▼
   fetch ─► quality ─► drift (KS) ─► predict ─► reliability score ─► SQLite
```

The dashboard (`app.py`, `pages/`) only *displays* results. All real work happens in the `src/` modules, which
can be tested without a browser.

## 7. How the system works

**Training (you press a button in Model Lab):**

1. Download hourly history (or read your CSV).
2. Clean it and build the target: *1 if precipitation in the next hour is at least 0.1 mm*.
3. Split in time order: the earliest 80% trains the model, the latest 20% tests it.
4. Train a Random Forest on your computer, evaluate on the unseen later period.
5. Save the model with Joblib, save a reference sample of the *training* data, record metadata in SQLite.

**One monitoring cycle (manual or automatic):**

1. Fetch the last 7 days of hourly data from the Forecast API (hours in the future are removed).
2. Cache it in SQLite and log the ingestion. If the API fails, load the cache and mark everything **stale**.
3. Run data quality checks.
4. Run the KS drift test against the training reference.
5. Predict rain for the latest complete hour (not for stale data).
6. Compute the reliability score and save the whole cycle.

## 8. Data sources

### Live / recent data - Open-Meteo Forecast API
`https://api.open-meteo.com/v1/forecast` with `past_days=7`. Variables: `temperature_2m`,
`relative_humidity_2m`, `surface_pressure`, `wind_speed_10m` (km/h), `cloud_cover`, `dew_point_2m`,
`precipitation`. All times are UTC.

### Training data - Open-Meteo Historical Weather API
`https://archive-api.open-meteo.com/v1/archive`, same variables, hourly. The newest ~6 days are not available yet
(the underlying ERA5 data is published with a delay), so training data ends about 6 days ago.

### Reanalysis data vs ground-station observations (important)

| | Ground-station observation | Reanalysis (used for training) | Forecast-API values (used for monitoring) |
|---|---|---|---|
| What it is | A reading from an instrument at one spot | A physics-based weather model continuously corrected with past observations (stations, satellites, balloons) and written onto a regular grid (~9-25 km) | Output of numerical weather models |
| Rainfall | Measured by a rain gauge | **Modelled estimate** for a whole grid cell | Modelled estimate |
| Gaps | Possible | None (always complete) | None |

So this project learns "how modelled rain follows from modelled conditions". Results are **not** a statement about
what a rain gauge in your street would record. The training data and the monitoring data also come from different
model products, so small systematic differences can show up as drift.

### CSV files
You can train on your own CSV and monitor a separate incoming CSV. See [section 15](#15-how-to-upload-csv-datasets).

## 9. ML model explanation

- **Algorithm:** scikit-learn `RandomForestClassifier` (150 trees, max depth 12, balanced class weights).
  It starts completely untrained. No pretrained weights, no external prediction service.
- **Features (6):** `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `wind_speed_10m`,
  `cloud_cover`, `dew_point_2m`.
- **Target:** `rain_next_hour` = 1 if the **next** hour's precipitation is >= 0.1 mm, otherwise 0.
- **No data leakage:**
  - the target of hour *t* comes only from hour *t+1*;
  - rows that are not exactly one hour apart get no target;
  - the split is chronological (never shuffled) - the test period is *later* than the training period;
  - the drift reference contains training rows only.
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and the accuracy of a
  "always predict the most common outcome" baseline. Because rain is relatively rare, **accuracy alone can look
  good even for a weak model** - check precision and recall.
- **Decision rule:** "rain" when the model's probability is >= 0.5. The probability is the forest's score, not a
  calibrated guarantee.
- **Saved files:** `models/rain_model_active.joblib` (model), `data/processed/reference_features.csv`
  (training sample for drift checks), model metadata in SQLite.

## 10. Monitoring methodology

**Data quality score (0-100)** starts at 100 and loses points:
1 point per 1% of cells that are missing or non-numeric, 2 points per 1% of physically implausible cells
(e.g. humidity 140%), 0.5 per 1% of duplicate rows, 0.25 per 1% of outlier cells (IQR rule). Any implausible or
non-numeric value also caps the score at 89, so it can never be called "Good".
Status: Good >= 90, Warning >= 70, otherwise Critical. *Completeness %* is the share of usable cells.

**Drift:** a two-sample Kolmogorov-Smirnov test compares each feature in the last 7 days with the training
reference. p-value < 0.05 flags **possible** drift. Overall: none flagged = *No drift detected*, up to one third of
features = *Minor drift*, more = *Significant drift*, too little data = *Insufficient data*.

> **Drift is a warning signal, not proof that the model got worse.** Seasons, short windows and correlated hourly
> values can all trigger it, and testing six features at once produces occasional false alarms. Only comparing
> predictions with real outcomes can prove degradation (this app does not collect real rain outcomes).

**Reliability score (heuristic):** weighted average of data quality 35%, drift 25%, model availability 25%,
monitoring errors 15%. Drift score = 100 x (1 - share of drifted features). Monitoring-error score uses the last
20 cycles (failed = 1, stale/degraded = 0.5). Components that cannot be measured yet are left out and the other
weights are rescaled (the score is then labelled *partial*). **It is not a statistically calibrated probability.**

**Automatic monitoring** uses Streamlit's timed fragment refresh. It runs **only while the app is open in your
browser and monitoring is switched ON** - there is no background service. Duplicate protection: a cycle is skipped
if the previous one is newer than ~90% of the chosen interval (minimum 10 seconds), and one predicted hour is stored
only once.

## 11. Folder structure and what each file does

```
AI_System_Guardian_Pro/
├── app.py                  Starts the dashboard: page setup, sidebar, navigation
├── requirements.txt        List of Python packages to install
├── README.md               This file
├── .gitignore              Files Git should ignore
├── pytest.ini              Test settings
├── .streamlit/config.toml  Accent colour and Streamlit settings
│
├── src/                    All the real logic (no browser needed to test it)
│   ├── config.py           Settings in ONE place: paths, feature names, thresholds, API addresses
│   ├── utils.py            Small helpers (time formatting, JSON safety)
│   ├── weather_api.py      Talks to Open-Meteo: retries, rate limits, error messages
│   ├── csv_ingestion.py    Reads/validates uploaded CSVs and explains problems
│   ├── preprocessing.py    Cleaning, target creation, chronological split
│   ├── model_training.py   Trains, evaluates, saves and loads the Random Forest
│   ├── prediction.py       Turns data into rain probabilities
│   ├── data_quality.py     Missing / duplicate / invalid / outlier / implausible checks
│   ├── drift_detection.py  Kolmogorov-Smirnov drift test
│   ├── reliability.py      The transparent reliability score
│   ├── monitoring.py       One monitoring cycle + the duplicate-run guard
│   ├── database.py         ALL SQLite reading and writing
│   ├── charts.py           Plotly chart builders
│   └── ui_components.py    Shared dashboard helpers (badges, sidebar, uploads, auto-refresh)
│
├── pages/                  One file per dashboard page
│   ├── 1_Overview.py
│   ├── 2_Model_Lab.py
│   ├── 3_Live_Monitor.py
│   ├── 4_Data_Explorer.py
│   └── 5_System_Information.py
│
├── data/uploads/           Your uploaded CSVs are saved here
├── data/processed/         Training reference sample (reference_features.csv)
├── models/                 The trained model (rain_model_active.joblib)
├── database/               The SQLite file (guardian.db), created on first start
├── sample_data/            Synthetic CSV files for testing the upload features
├── scripts/                generate_sample_data.py (re-creates the sample files)
└── tests/                  Automated tests
```

## 12. Installation instructions (Windows)

You need: **Windows 10/11**, **Python 3.12** (3.11 should also work) and **VS Code**. An internet connection is needed for
installing packages and for live weather data.

### Step 1 - Install Python (once)
1. Download Python 3.12 from <https://www.python.org/downloads/>.
2. In the installer, **tick "Add python.exe to PATH"**, then click *Install Now*.
3. Check it worked. Open **PowerShell** (Start menu -> type `PowerShell`) and run:
   ```powershell
   py --version
   ```
   You should see something like `Python 3.12.x`. (Very new Python versions may not have packages ready yet; if
   installation of packages fails, install Python 3.12.)

### Step 2 - Get the project folder
Unzip `AI_System_Guardian_Pro.zip` somewhere simple, for example `C:\Projects\AI_System_Guardian_Pro`
(right-click the ZIP -> *Extract All*). Avoid folders inside OneDrive if you can; they can lock files.

### Step 3 - Open the folder in VS Code
1. Start VS Code -> **File -> Open Folder...** -> choose `AI_System_Guardian_Pro`
   (you should see `app.py` and `README.md` in the left panel).
2. Open a terminal inside VS Code: **Terminal -> New Terminal**.
   It opens in the project folder. Check with:
   ```powershell
   pwd
   ```
   It must end with `AI_System_Guardian_Pro`. **Every command below is run in this VS Code terminal, in this folder.**
   (If you use a separate PowerShell window instead, first run `cd C:\Projects\AI_System_Guardian_Pro` using your path.)

### Step 4 - Create and activate a virtual environment (once)
A virtual environment is a private box for this project's packages.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
(If `py -3.12` is not found but `py --version` works, use `py -m venv .venv` instead.)
When it works, your prompt starts with `(.venv)`.

If PowerShell says *"running scripts is disabled on this system"*, run this once and activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Step 5 - Tell VS Code to use it
Press **Ctrl+Shift+P** -> type **Python: Select Interpreter** -> choose the one that shows `.venv`.

### Step 6 - Install the packages (once)
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This downloads Streamlit, Plotly, pandas, scikit-learn and the rest (a few minutes).

## 13. How to run in VS Code

In the VS Code terminal, inside the project folder, with `(.venv)` showing:

```powershell
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. If it does not, open that address yourself.
(The first start may ask for an email - just press Enter.)

- **Stop the app:** click the terminal and press **Ctrl+C**.
- **Next time:** open the folder in VS Code, open a terminal, run `.\.venv\Scripts\Activate.ps1`, then
  `streamlit run app.py`. Your database, uploads and model are still there.
- **Another port:** `streamlit run app.py --server.port 8502`

The app creates the `database/guardian.db` file and the data folders by itself on first start.

## 14. How to train the model

**Option A - from Open-Meteo history (recommended; needs internet)**
1. Open **Model Lab -> Train a model**.
2. Choose a location in the left sidebar (default Chennai) or type latitude/longitude.
3. Keep *Open-Meteo historical data*, pick how many days of history (730 = 2 years is a good start).
4. Click **Train model from Open-Meteo history**. The status box shows each step
   (download, clean, split, train, evaluate, save). It usually takes under a minute or two.
5. Open the **Current model and evaluation** tab: version, training time, metrics, confusion matrix,
   feature importance.

Retrain any time with the same button; a new version becomes the active model.

**Option B - from a CSV file:** see the next section.

> Train a model **before** you start monitoring - its training data is the reference for drift detection.

## 15. How to upload CSV datasets

Sample files are in the `sample_data` folder (they are **synthetic**, made by `scripts/generate_sample_data.py`,
and are not real measurements):

| File | Use it for |
|---|---|
| `sample_training_weather.csv` | Training: has `time`, the 6 features and `precipitation` |
| `sample_training_with_target_column.csv` | Training with a ready-made 0/1 column `rain_next_hour` |
| `sample_training_no_target.csv` | Shows the "cannot train - no target information" explanation |
| `sample_incoming_similar.csv` | Incoming data that looks like the training data (expect little or no drift) |
| `sample_incoming_drifted.csv` | Incoming data with a hot, dry shift (expect significant drift) |
| `sample_incoming_quality_problems.csv` | Missing values, impossible values, duplicates and a text value in a number column |

**Training CSV** (Model Lab -> Train a model -> *Uploaded CSV file*):
1. One row per hour, in time order; include a time column.
2. Needs feature columns (numeric) **and** a way to make the target: either a precipitation column (mm per hour -
   the app builds "rain in the next hour" from the next row) or a ready-made 0/1 target column.
3. Upload it, check the preview and summary (rows, columns, missing values, duplicates, data types).
4. Choose the time column, the feature columns and how the target is created. Every problem (missing columns,
   non-numeric values, empty columns) is listed - nothing is silently ignored - and the Train button stays
   disabled until the selection is valid.
5. Click **Train model from this CSV**. If the file has no usable target information the app says so and does
   not create a model.

If you train on features other than the six weather features, the Live Monitor cannot predict with that model
(quality and drift checks still work), and the app tells you.

**Incoming (monitoring) CSV** (Data Explorer -> *Incoming (monitoring) dataset*):
1. Upload it; it is kept separate from the training data and never used for training.
2. Inspect preview, missing values, duplicates, distributions and the quality report.
3. Open **Compare and monitor** to compare it with the training data (KS test, overlay histograms) and click
   **Run monitoring check on incoming dataset** to store the result in the monitoring history.

Uploaded files are saved in `data/uploads/` and stay selectable after a restart.

## 16. How to start automatic monitoring

1. Train a model first (section 14).
2. Open **Live Monitor**.
3. Choose a **Refresh interval** (1, 5, 10, 15, 30 or 60 minutes). Open-Meteo refreshes about hourly, so 5-15
   minutes is plenty; very short intervals add little.
4. Click **Start monitoring**. A first check runs immediately; later checks run on the timer.
5. Watch current values, the prediction and probability, data-quality and drift alerts, and the history table.
   **Run check now** forces one extra check; **Stop monitoring** switches it off.

Important: monitoring runs **only while the app is running and the Live Monitor or Overview page is open with
monitoring ON**. It is switched OFF every time you start the app, and it does **not** run in the background after
you close the browser tab or stop the app.

If the internet or API is down, the app keeps working: it shows the last saved data with a **STALE** warning,
makes no new prediction from stale data, and lowers the reliability score through the error component.

## 17. Running the automated tests

In the VS Code terminal (project folder, `(.venv)` active):
```powershell
python -m pytest
```
The tests cover preprocessing (target creation, no leakage, chronological split), data quality, drift detection,
reliability scoring, CSV validation, SQLite persistence and duplicate protection, local model training and
prediction, the Open-Meteo client (with **mocked** HTTP responses - no internet needed) and the monitoring cycle
(including API failure, stale data and rerun guards).

## 18. Troubleshooting

| Problem | What to do |
|---|---|
| `streamlit : The term 'streamlit' is not recognized` | The virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1` (prompt must show `(.venv)`), or install: `pip install -r requirements.txt`. |
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again. |
| `ModuleNotFoundError: No module named 'src'` | You started the app from the wrong folder. `cd` into the folder that contains `app.py`, then run `streamlit run app.py`. |
| `ModuleNotFoundError: No module named 'streamlit'` (or pandas etc.) | Activate `.venv`, run `pip install -r requirements.txt`, and make sure VS Code uses the `.venv` interpreter. |
| Package installation fails with build errors | You probably have a very new/old Python. Install Python 3.12 and recreate `.venv`. |
| "Port 8501 is already in use" | Another Streamlit is running (press Ctrl+C in its terminal) or use `--server.port 8502`. |
| Training says "Could not download training data" | Check your internet/firewall/VPN, wait a minute (rate limit), or try fewer days. You can still train from a CSV. |
| "Open-Meteo rate limit reached (HTTP 429)" | Wait a few minutes and use a longer monitoring interval. |
| Data shows a yellow **STALE** warning | The API could not be reached; saved data is shown. It recovers automatically at the next successful check. |
| "No usable rows remain after cleaning" (CSV) | Rows must be exactly one hour apart in the time column when the target is built from precipitation. |
| "...contains only one class" | The data has only rainy or only dry hours. Use a longer period or another dataset/location. |
| "The saved model file could not be loaded" | Retrain in Model Lab (this also happens if the file was copied from another Python/scikit-learn version). |
| Drift says "Unavailable" | Train a model first - its training data is the reference. |
| Times look different from other sites | Data times are UTC; timestamps of checks are shown in your computer's local time. |
| Start completely fresh | Stop the app, then delete `database\guardian.db`, `models\rain_model_active.joblib`, and the files in `data\processed` and `data\uploads`. |

## 19. Limitations and future enhancements

**Limitations**
- Weather values are model/reanalysis output, not station or rain-gauge measurements; training and monitoring data
  come from different model products.
- One location per model; metrics describe one place and one later time slice and may not transfer elsewhere.
- Drift flags can be caused by seasons and short windows; they do not prove degraded accuracy. The app does not
  collect real rain outcomes, so true live accuracy is never measured.
- The reliability score is a hand-weighted heuristic.
- Monitoring runs only while the app is open; history has gaps otherwise.
- Local single-user design (SQLite, one model file). Joblib files can execute code when loaded - only load model
  files that this app created.
- Not production-certified; not for safety-critical decisions.

**Possible future work**
- Compare past predictions with later observed precipitation to measure real performance.
- Add more data sources and models; per-location models; probability calibration.
- Seasonal-aware drift references and multiple-testing correction.
- Email/webhook alerts; a real background scheduler; user accounts and a server database.

## 20. What has and has not been verified

Verified when this project was built (automated, in a Linux build environment with Python 3.13, pandas 3.0,
NumPy 2.5, scikit-learn 1.9, SciPy 1.18):
- all `src/` modules and the 106 tests pass, including model training, evaluation, persistence, drift, quality,
  CSV validation, monitoring cycles, stale-data fallback and duplicate-run guards;
- all five pages and `app.py` were executed end-to-end against a **stand-in** for Streamlit and Plotly
  (empty state, populated state, stale state, CSV training, CSV monitoring) to catch coding errors.

**Not verified there** (the build environment could not install Streamlit/Plotly and has no direct access to Open-Meteo):
- the real Streamlit/Plotly rendering in a browser (layout, colours, timed refresh behaviour);
- the live Open-Meteo API (the client was tested with mocked responses and checked against the public API
  documentation for endpoint and variable names);
- Windows/VS Code specifics (instructions follow standard behaviour but were not run on Windows).

If you see an error when you first run it, copy the red message from the browser or terminal - it will point to the
exact line, and it is usually a quick fix.

---
*Educational project. Weather data courtesy of [Open-Meteo.com](https://open-meteo.com/) (free for non-commercial
use; please respect their terms and rate limits).*
