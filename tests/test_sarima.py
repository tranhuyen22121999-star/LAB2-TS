import numpy as np
import pandas as pd
import pytest

from src.models.base import ModelFit, forecast
from src.models.sarima import compare_on_test, compare_sarima_orders, fit_sarima


@pytest.fixture(scope="module")
def seasonal_series():
    rng = np.random.default_rng(42)
    t = np.arange(108)
    log_y = 4 + 0.01 * t + 0.2 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.02, 108)
    index = pd.date_range("2000-01-01", periods=108, freq="MS")
    return pd.Series(np.exp(log_y), index=index)


@pytest.fixture(scope="module")
def split(seasonal_series):
    return seasonal_series.iloc[:84], seasonal_series.iloc[84:]


@pytest.fixture(scope="module")
def fitted(split):
    return fit_sarima(split[0], log=True)


def test_fit_sarima_returns_modelfit(fitted):
    assert isinstance(fitted, ModelFit)
    assert np.isfinite([fitted.aic, fitted.bic]).all()
    assert fitted.converged is True
    assert fitted.seasonal_order == (0, 1, 1, 12)


def test_forecast_continues_train_index_on_original_scale(fitted, split):
    train, test = split
    predicted = forecast(fitted, len(test))
    assert predicted.index.equals(test.index)
    assert np.isfinite(predicted).all()
    # Nếu quên np.exp, dự báo chỉ quanh 4-5 thay vì hơn 100
    assert (predicted / test).between(0.8, 1.2).all()


def test_sarima_beats_arima_on_seasonal_data(fitted, split):
    train, test = split
    arima = fit_sarima(train, (1, 1, 1), (0, 0, 0, 0), log=True)
    table = compare_on_test([arima, fitted], test)
    assert arima.name == "ARIMA(1, 1, 1) log"
    assert table.loc[fitted.name, "RMSE"] < table.loc[arima.name, "RMSE"]


def test_compare_on_test_matches_hand_calculation():
    class Result:
        def forecast(self, steps):
            return pd.Series([10.0, 24.0])

    model = ModelFit("gia", (0, 0, 0), (0, 0, 0, 0), 1.0, 2.0, True, Result())
    index = pd.date_range("2020-01-01", periods=2, freq="MS")
    row = compare_on_test([model], pd.Series([10.0, 20.0], index=index)).loc["gia"]
    assert row["MAE"] == pytest.approx(2)
    assert row["RMSE"] == pytest.approx(np.sqrt(8))
    assert row["MAPE (%)"] == pytest.approx(10)


def test_compare_orders_sorted_by_aic(split):
    s = (0, 1, 1, 12)
    table = compare_sarima_orders(split[0], [((1, 1, 0), s), ((0, 1, 1), s)], log=True)
    assert len(table) == 2
    assert table["AIC"].is_monotonic_increasing


def test_compare_orders_rejects_different_differencing(split):
    with pytest.raises(ValueError, match="cùng d, D và s"):
        compare_sarima_orders(
            split[0], [((1, 1, 1), (0, 0, 0, 0)), ((0, 1, 1), (0, 1, 1, 12))]
        )


def test_invalid_inputs(split, fitted):
    train = split[0]
    with pytest.raises(ValueError, match="> 0"):
        fit_sarima(train - train.max(), log=True)
    with pytest.raises(ValueError, match="thiếu"):
        fit_sarima(train.where(train.index != train.index[3]))
    with pytest.raises(ValueError, match="steps"):
        forecast(fitted, 0)
