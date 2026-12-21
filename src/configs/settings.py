from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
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

SEASONAL_PERIOD = 12
TEST_SIZE = 0.2
RANDOM_STATE = 42

DATASET_URLS = {
    "retail": (
        "https://raw.githubusercontent.com/robjhyndman/fpp2-package/"
        "master/data-raw/a10.csv"
    ),
    "airpassengers": (
        "https://raw.githubusercontent.com/jbrownlee/Datasets/"
        "master/airline-passengers.csv"
    ),
}
