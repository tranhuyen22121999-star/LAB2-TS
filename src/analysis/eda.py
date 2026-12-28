import numpy as np
import pandas as pd

from src.configs.settings import SEASONAL_PERIOD


def _validate_series(series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    clean = series.dropna()
    if clean.empty:
        raise ValueError("series must contain at least one non-missing value.")
    if not pd.api.types.is_numeric_dtype(clean):
        raise TypeError("series values must be numeric.")
    return clean.astype(float)


def describe_series(series: pd.Series) -> pd.Series:
    """Return descriptive statistics for a numeric time series."""
    return _validate_series(series).describe()


def trend_slope(series: pd.Series) -> float:
    """Estimate the linear trend per observation using least squares."""
    values = _validate_series(series).to_numpy()
    if values.size < 2:
        raise ValueError("At least two observations are required to estimate trend.")
    return float(np.polyfit(np.arange(values.size), values, deg=1)[0])


def seasonal_profile(
    series: pd.Series, period: int = SEASONAL_PERIOD
) -> pd.DataFrame:
    """Summarize observations by seasonal position (calendar month for monthly data)."""
    clean = _validate_series(series)
    if period < 2:
        raise ValueError("period must be at least 2.")

    if isinstance(clean.index, pd.DatetimeIndex):
        positions = clean.index.month
        labels = list(range(1, period + 1))
    else:
        positions = np.arange(len(clean)) % period + 1
        labels = list(range(1, period + 1))

    grouped = clean.groupby(positions)
    profile = grouped.agg(["mean", "median", "std", "count"])
    profile.index.name = "season"
    return profile.reindex(labels)


def eda_summary(series: pd.Series) -> dict[str, object]:
    """Collect descriptive, trend, and seasonal summaries for a series."""
    clean = _validate_series(series)
    slope = trend_slope(clean)
    profile = seasonal_profile(clean)
    if slope > 0:
        direction = "increasing"
    elif slope < 0:
        direction = "decreasing"
    else:
        direction = "approximately flat"

    return {
        "statistics": describe_series(clean),
        "trend_slope": slope,
        "trend_direction": direction,
        "seasonal_profile": profile,
        "seasonal_range": float(profile["mean"].max() - profile["mean"].min()),
        "n_observations": int(clean.size),
    }
