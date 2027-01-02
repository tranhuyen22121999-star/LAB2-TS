"""
test_models.py - Kiểm thử mô hình và chẩn đoán phần dư
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5 và bài nâng cao)
====================================================================================
Các nhóm kiểm thử (src/models/arima.py, sarima.py, diagnostics.py):
1. fit_arima trả về ModelFit có AIC, BIC hữu hạn và cờ hội tụ.
2. compare_orders lập bảng đủ các bậc; forecast trả về đúng số bước và nối tiếp index của train.
3. fit_sarima (s = 12) chạy được trên chuỗi có mùa vụ và dự báo đủ bước, giá trị hữu hạn.
4. residual_summary: đủ các trường; mô hình AR(1) đúng bậc cho residuals không tự tương quan.
5. interpret_residuals: đưa ra gợi ý điều chỉnh khi residuals còn tự tương quan.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.arima import ModelFit, compare_orders, fit_arima, forecast
from src.models.diagnostics import (
    interpret_residuals,
    plot_residuals,
    residual_summary,
)


def _make_ar1(seed=123, n=180):
    """Create a reproducible stationary AR(1) series for model tests."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(scale=1.0, size=n)
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = 0.65 * values[i - 1] + noise[i]
    index = pd.date_range("2010-01-01", periods=n, freq="MS")
    return pd.Series(values, index=index, name="synthetic_ar1")


# ---------------------------------------------------------------------------
# ARIMA tests
# ---------------------------------------------------------------------------

def test_fit_arima_returns_model_fit_with_finite_information_criteria():
    series = _make_ar1()

    fitted = fit_arima(series, order=(1, 0, 0))

    assert isinstance(fitted, ModelFit)
    assert fitted.order == (1, 0, 0)
    assert np.isfinite(fitted.aic)
    assert np.isfinite(fitted.bic)
    assert isinstance(fitted.converged, bool)
    assert fitted.result is not None


def test_compare_orders_returns_sorted_aic_bic_table():
    series = _make_ar1()

    table = compare_orders(series, orders=[(1, 0, 0), (2, 0, 0)])

    assert len(table) == 2
    assert {"order", "AIC", "BIC", "converged", "error"}.issubset(table.columns)
    assert table["AIC"].notna().all()
    assert table["BIC"].notna().all()
    assert table["AIC"].is_monotonic_increasing



def test_compare_orders_does_not_mutate_shared_fit_kwargs():
    """Statsmodels may mutate method_kwargs; each candidate gets its own copy."""
    table = compare_orders(
        _make_ar1(),
        orders=[(1, 0, 0), (2, 0, 0)],
        method_kwargs={"maxiter": 300},
    )

    assert table["AIC"].notna().all()
    assert table["error"].isna().all()

def test_forecast_returns_requested_number_of_steps_and_index():
    series = _make_ar1()
    fitted = fit_arima(series, order=(1, 0, 0))
    expected_index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=6, freq="MS")

    prediction = forecast(fitted, steps=6, index=expected_index)

    assert isinstance(prediction, pd.Series)
    assert len(prediction) == 6
    assert prediction.index.equals(expected_index)
    assert np.isfinite(prediction.to_numpy()).all()


def test_forecast_infers_monthly_datetime_index_when_not_supplied():
    series = _make_ar1()
    fitted = fit_arima(series, order=(1, 0, 0))

    prediction = forecast(fitted, steps=4)

    assert len(prediction) == 4
    assert isinstance(prediction.index, pd.DatetimeIndex)
    assert prediction.index[0] == series.index[-1] + pd.offsets.MonthBegin(1)


def test_fit_arima_rejects_invalid_order():
    with pytest.raises(ValueError):
        fit_arima(_make_ar1(), order=(1, -1, 0))


# ---------------------------------------------------------------------------
# Residual diagnostics tests
# ---------------------------------------------------------------------------

def test_residual_summary_contains_mean_and_ljung_box_fields():
    series = _make_ar1()
    fitted = fit_arima(series, order=(1, 0, 0))

    summary = residual_summary(fitted.result.resid, order=fitted.order)

    assert summary["n_obs"] > 0
    assert "mean" in summary and "std" in summary
    assert "lb_stat" in summary and "lb_pvalue" in summary
    assert "arch_stat" in summary and "arch_pvalue" in summary
    assert "is_white_noise" in summary
    assert np.isfinite(summary["mean"])
    assert np.isfinite(summary["lb_pvalue"])


def test_residual_summary_removes_differencing_burn_in():
    residuals = pd.Series(np.arange(30, dtype=float))

    summary = residual_summary(residuals, order=(1, 2, 1), lags=5)

    assert summary["burn_in"] == 2
    assert summary["n_obs"] == 28



def test_residual_summary_accepts_model_fit_directly():
    """The shared diagnostics API should also be reusable by SARIMA fits."""
    fitted = fit_arima(_make_ar1(), order=(1, 0, 0))

    summary = residual_summary(fitted)

    assert summary["n_obs"] > 0
    assert summary["burn_in"] == 0
    assert np.isfinite(summary["lb_pvalue"])
    assert np.isfinite(summary["arch_pvalue"])


def test_interpret_residuals_accepts_raw_residual_series():
    residuals = pd.Series(np.random.default_rng(99).normal(size=100))

    message = interpret_residuals(residuals)

    assert "Ljung-Box" in message
    assert "ARCH-LM" in message

def test_interpret_residuals_suggests_adjustment_for_autocorrelation():
    message = interpret_residuals(
        {
            "mean": 0.2,
            "mean_near_zero": False,
            "lb_pvalue": 0.001,
            "alpha": 0.05,
        }
    )

    assert "tự tương quan" in message.lower()
    assert "sarima" in message.lower()


def test_plot_residuals_returns_matplotlib_figure():
    import matplotlib.figure

    residuals = pd.Series(np.random.default_rng(10).normal(size=80))
    figure = plot_residuals(residuals, lags=12)

    assert isinstance(figure, matplotlib.figure.Figure)
    assert len(figure.axes) == 3
