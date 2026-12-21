import numpy as np
import pandas as pd
import pytest

from src.analysis.eda import (
    describe_series,
    eda_summary,
    seasonal_profile,
    trend_slope,
)


def test_eda_summary_reports_increasing_trend_and_monthly_profile(sample_series):
    result = eda_summary(sample_series)

    assert result["trend_slope"] == pytest.approx(1.0)
    assert result["trend_direction"] == "increasing"
    assert result["n_observations"] == 24
    assert len(result["seasonal_profile"]) == 12
    assert result["seasonal_profile"].loc[1, "mean"] == pytest.approx(6.0)


def test_describe_series_uses_non_missing_values(sample_series):
    series = sample_series.copy()
    series.iloc[0] = np.nan

    assert describe_series(series)["count"] == 23


def test_trend_requires_two_observations():
    with pytest.raises(ValueError, match="At least two"):
        trend_slope(pd.Series([1.0]))


def test_seasonal_profile_supports_undated_series():
    profile = seasonal_profile(pd.Series([1, 2, 3, 4], dtype=float), period=2)

    assert profile["mean"].tolist() == [2.0, 3.0]
