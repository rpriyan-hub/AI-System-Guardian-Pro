"""Central configuration for AI System Guardian Pro.

Everything that other modules might want to change (folder paths, feature
names, thresholds, API addresses) lives in this one file, so you never have to
hunt through the code to find a "magic number".
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Folders and files
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DATABASE_DIR = PROJECT_ROOT / "database"

# The SQLite file. Tests can override it with the GUARDIAN_DB_PATH variable.
DB_PATH = Path(os.environ.get("GUARDIAN_DB_PATH", DATABASE_DIR / "guardian.db"))

# The currently active locally-trained model, and the training "reference" data
# that incoming data is compared against for drift detection.
MODEL_PATH = MODELS_DIR / "rain_model_active.joblib"
REFERENCE_PATH = PROCESSED_DIR / "reference_features.csv"

# --------------------------------------------------------------------------- #
# Weather features and target
# --------------------------------------------------------------------------- #
FEATURES: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
    "dew_point_2m",
]
PRECIP_COL = "precipitation"
TIME_COL = "time"
TARGET_COL = "rain_next_hour"
RAIN_THRESHOLD_MM = 0.1  # "rain" means at least this much precipitation in the next hour

FEATURE_LABELS: dict[str, str] = {
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Relative humidity (%)",
    "surface_pressure": "Surface pressure (hPa)",
    "wind_speed_10m": "Wind speed (km/h)",
    "cloud_cover": "Cloud cover (%)",
    "dew_point_2m": "Dew point (°C)",
    "precipitation": "Precipitation (mm)",
}

# Values outside these ranges are physically implausible for Earth's surface weather.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "temperature_2m": (-90.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "surface_pressure": (300.0, 1100.0),
    "wind_speed_10m": (0.0, 400.0),
    "cloud_cover": (0.0, 100.0),
    "dew_point_2m": (-100.0, 50.0),
    "precipitation": (0.0, 500.0),
}

# --------------------------------------------------------------------------- #
# Locations
# --------------------------------------------------------------------------- #
DEFAULT_LOCATION = {"name": "Chennai, India", "latitude": 13.0827, "longitude": 80.2707}
LOCATION_PRESETS: dict[str, tuple[float, float]] = {
    "Chennai, India": (13.0827, 80.2707),
    "Bengaluru, India": (12.9716, 77.5946),
    "Mumbai, India": (19.0760, 72.8777),
    "Delhi, India": (28.6139, 77.2090),
    "Kolkata, India": (22.5726, 88.3639),
    "London, UK": (51.5072, -0.1276),
    "New York, USA": (40.7128, -74.0060),
    "Tokyo, Japan": (35.6762, 139.6503),
}

# --------------------------------------------------------------------------- #
# Open-Meteo API
# --------------------------------------------------------------------------- #
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
API_TIMEOUT_SECONDS = 30
API_HISTORICAL_TIMEOUT_SECONDS = 90
API_MAX_RETRIES = 3
API_BACKOFF_SECONDS = 1.5
# ERA5 reanalysis data is published with a delay of roughly 5 days.
ARCHIVE_DELAY_DAYS = 6
DEFAULT_TRAINING_DAYS = 730
MIN_TRAINING_DAYS = 90
MAX_TRAINING_DAYS = 1825

# --------------------------------------------------------------------------- #
# Machine learning
# --------------------------------------------------------------------------- #
TEST_FRACTION = 0.2          # the LAST 20 % of the timeline is used for testing
MIN_ROWS_FOR_TRAINING = 200
DECISION_THRESHOLD = 0.5     # probability >= this => "rain expected"
RANDOM_STATE = 42
RF_PARAMS = {
    "n_estimators": 150,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
REFERENCE_MAX_ROWS = 5000    # size of the saved reference sample used for drift checks

# --------------------------------------------------------------------------- #
# Monitoring
# --------------------------------------------------------------------------- #
MONITOR_WINDOW_DAYS = 7              # how much recent data each check looks at
INTERVAL_OPTIONS_MINUTES = [1, 5, 10, 15, 30, 60]
DEFAULT_INTERVAL_MINUTES = 5
MIN_CYCLE_GAP_SECONDS = 10           # hard guard against accidental duplicate cycles
CACHE_KEEP_DAYS = 21                 # cached observations older than this are removed

DRIFT_P_THRESHOLD = 0.05
MIN_DRIFT_SAMPLES = 20

# Reliability score weights (must add up to 1.0).
RELIABILITY_WEIGHTS = {
    "data_quality": 0.35,
    "data_drift": 0.25,
    "model_availability": 0.25,
    "monitoring_errors": 0.15,
}
RELIABILITY_ERROR_WINDOW = 20        # number of recent cycles used for the error rate


def ensure_directories() -> None:
    """Create all local folders the application writes into."""
    for folder in (UPLOAD_DIR, PROCESSED_DIR, MODELS_DIR, DB_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
