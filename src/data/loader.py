from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

from src.configs.settings import (
    AIRPASSENGERS_PATH,
    DATASET_URLS,
    RETAIL_PATH,
)


def _download_dataset(dataset: str, destination: Path) -> Path:
    """Download a public source CSV when the default local copy is missing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(DATASET_URLS[dataset], timeout=30) as response:
            content = response.read()
    except (OSError, URLError) as exc:
        raise RuntimeError(
            f"Could not download the {dataset} dataset from "
            f"{DATASET_URLS[dataset]}."
        ) from exc

    destination.write_bytes(content)
    return destination


def _resolve_path(path: str | Path | None, dataset: str, default: Path) -> Path:
    if path is not None:
        resolved = Path(path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"Dataset file does not exist: {resolved}")
        return resolved

    if default.is_file():
        return default

    downloads_dir = Path.home() / "Downloads"
    attachment_name = "a10 (1).csv" if dataset == "retail" else "AirPassengers.csv"
    attachment_path = downloads_dir / attachment_name
    if attachment_path.is_file():
        return attachment_path

    return _download_dataset(dataset, default)


def _load_monthly_series(
    path: Path,
    date_column: str,
    value_column: str,
    series_name: str,
) -> pd.Series:
    frame = pd.read_csv(path)
    missing_columns = {date_column, value_column}.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path} is missing required column(s): "
            f"{', '.join(sorted(missing_columns))}"
        )

    dates = pd.to_datetime(frame[date_column], errors="raise")
    values = pd.to_numeric(frame[value_column], errors="raise")
    series = pd.Series(values.to_numpy(), index=dates, name=series_name)
    series.index = series.index.to_period("M").to_timestamp()
    series.index.name = "date"
    if series.index.has_duplicates:
        raise ValueError(f"{path} contains duplicate monthly observations.")

    series = series.sort_index().asfreq("MS")
    if series.isna().any():
        missing_months = series.index[series.isna()].strftime("%Y-%m").tolist()
        raise ValueError(
            f"{path} has missing values or months: {', '.join(missing_months)}"
        )
    return series


def load_retail(path: str | Path | None = None) -> pd.Series:
    """Load monthly retail sales as a numeric Series indexed at month start."""
    source = _resolve_path(path, "retail", RETAIL_PATH)
    return _load_monthly_series(source, "date", "value", "retail_sales")


def load_airpassengers(path: str | Path | None = None) -> pd.Series:
    """Load monthly AirPassengers observations as a numeric Series."""
    source = _resolve_path(path, "airpassengers", AIRPASSENGERS_PATH)
    frame = pd.read_csv(source)

    if "Month" in frame.columns and "#Passengers" in frame.columns:
        date_column, value_column = "Month", "#Passengers"
    elif "Month" in frame.columns and "Passengers" in frame.columns:
        date_column, value_column = "Month", "Passengers"
    else:
        raise ValueError(
            f"{source} must contain either Month and #Passengers or "
            "Month and Passengers columns."
        )

    return _load_monthly_series(
        source, date_column, value_column, "air_passengers"
    )
