"""Shared configuration for the Lab 2 project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RETAIL_FILENAME = "a10.csv"
AIRPASSENGERS_FILENAME = "AirPassengers.csv"
RETAIL_PATH = RAW_DATA_DIR / RETAIL_FILENAME
AIRPASSENGERS_PATH = RAW_DATA_DIR / AIRPASSENGERS_FILENAME

RETAIL_URL = (
    "https://raw.githubusercontent.com/robjhyndman/fpp2-package/"
    "master/data-raw/a10.csv"
)
AIR_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/"
    "master/airline-passengers.csv"
)
DATASET_URLS = {
    "retail": RETAIL_URL,
    "airpassengers": AIR_URL,
}

ALPHA = 0.05
N_LAGS = 40
TRAIN_RATIO = 0.8
TEST_SIZE = 1 - TRAIN_RATIO
SEASONAL_PERIOD = 12
S = SEASONAL_PERIOD
RANDOM_STATE = 42
SEED = RANDOM_STATE
MAX_D = 2

FIG_DIR = FIGURES_DIR
TABLE_DIR = TABLES_DIR
DATA_PROCESSED = PROCESSED_DATA_DIR
