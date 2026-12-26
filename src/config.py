"""Shared paths and settings for the electricity forecasting project."""

# --------------------------------------------------
# DATA
# --------------------------------------------------

RAW_DIR = "data/raw"
MAIN_REGION = "PJME"
REGIONS = ["PJME", "PJMW", "AEP", "DOM"]          # PJME is the main study; others test generalisation
REGION_NAMES = {
    "PJME": "PJM East",
    "PJMW": "PJM West",
    "AEP": "American Electric Power",
    "DOM": "Dominion Virginia Power",
}

PROCESSED_DIR = "data/processed"

def clean_path(region):
    return f"{PROCESSED_DIR}/{region}_clean.parquet"

# Gaps up to this many hours are filled by interpolation; longer gaps stay missing
MAX_INTERPOLATE_HOURS = 3

# --------------------------------------------------
# SPLIT (by time)
# --------------------------------------------------

TRAIN_END = "2015-12-31 23:00"
VALIDATION_END = "2016-12-31 23:00"      # test = everything after (2017-01-01 to 2018-08-02)

# --------------------------------------------------
# FORECASTING
# --------------------------------------------------

# Horizon in hours: features may only use loads at least this many hours old
HORIZONS = {"Day-ahead": 24, "Week-ahead": 168}
MAIN_HORIZON = "Day-ahead"

HGB_GRID = [
    {"learning_rate": 0.05, "max_leaf_nodes": 31},
    {"learning_rate": 0.05, "max_leaf_nodes": 63},
    {"learning_rate": 0.1, "max_leaf_nodes": 63},
]
HGB_MAX_ITER = 600
RIDGE_ALPHAS = [0.1, 1.0, 10.0]
INTERVAL_QUANTILES = (0.1, 0.9)          # 80% prediction interval

RANDOM_STATE = 42

# --------------------------------------------------
# OUTPUTS
# --------------------------------------------------

MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = "reports/figures"

def model_path(region, horizon):
    return f"{MODELS_DIR}/{region}_{horizon.lower().replace('-', '_')}.pkl"

DATASET_SUMMARY_FILE = "reports/dataset_summary.json"
TUNING_FILE = "reports/tuning_results.csv"
VALIDATION_FILE = "reports/validation_comparison.csv"
TEST_METRICS_FILE = "reports/test_metrics.csv"
ERROR_BY_HOUR_FILE = "reports/error_by_hour.csv"
ERROR_BY_MONTH_FILE = "reports/error_by_month.csv"
INTERVAL_FILE = "reports/interval_coverage.csv"
TEST_FORECASTS_FILE = "reports/test_forecasts.parquet"
FEATURE_IMPORTANCE_FILE = "reports/feature_importance.csv"
