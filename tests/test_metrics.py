"""
test_metrics.py - Kiểm thử chỉ số đánh giá (src/evaluation/metrics.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 5)
====================================================================================
Các nhóm kiểm thử với số liệu tính tay:
1. MAE, RMSE, MAPE đúng giá trị trên ví dụ nhỏ; dự báo hoàn hảo cho sai số bằng 0.
2. RMSE >= MAE (bất đẳng thức luôn đúng).
3. RMSE nhạy với outlier hơn MAE: thêm một sai số rất lớn thì RMSE tăng nhiều hơn MAE.
4. MAPE không lỗi khi giá trị thực bằng 0; độ dài khác nhau phải báo lỗi.
5. compare_models trả về bảng đủ 3 chỉ số; largest_error trả về đúng thời điểm sai lệch lớn nhất.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    compare_models,
    evaluate,
    largest_error,
    mae,
    mape,
    rmse,
)

# Sai số: -10, 20, 0, -40
ACTUAL = [100.0, 200.0, 300.0, 400.0]
PREDICTED = [110.0, 180.0, 300.0, 440.0]


def test_hand_calculation():
    assert mae(ACTUAL, PREDICTED) == pytest.approx(17.5)  # (10+20+0+40)/4
    assert rmse(ACTUAL, PREDICTED) == pytest.approx(np.sqrt(525))  # 2100/4
    assert mape(ACTUAL, PREDICTED) == pytest.approx(7.5)  # (10+10+0+10)/4


def test_perfect_forecast():
    assert evaluate(ACTUAL, ACTUAL) == {"MAE": 0, "RMSE": 0, "MAPE (%)": 0}


def test_rmse_more_sensitive_to_outlier():
    actual, predicted = [0.0] * 5, [1.0] * 5
    outlier = [1.0, 1.0, 1.0, 1.0, 11.0]
    # MAE: 1 -> 3; RMSE: 1 -> 5
    assert mae(actual, outlier) - mae(actual, predicted) == pytest.approx(2)
    assert rmse(actual, outlier) - rmse(actual, predicted) == pytest.approx(4)


def test_mape_skips_zero_actuals():
    assert mape([0, 10], [5, 12]) == pytest.approx(20)
    assert np.isnan(mape([0, 0], [1, 2]))


@pytest.mark.parametrize(
    "actual, predicted",
    [([1, 2], [1]), ([], []), ([1, np.nan], [1, 2])],
)
def test_invalid_inputs(actual, predicted):
    with pytest.raises(ValueError):
        mae(actual, predicted)


def test_misaligned_index_raises():
    first = pd.Series([1.0, 2.0], index=[0, 1])
    with pytest.raises(ValueError, match="index"):
        mae(first, pd.Series([1.0, 2.0], index=[1, 2]))


def test_compare_models_and_largest_error():
    index = pd.date_range("2020-01-01", periods=4, freq="MS")
    actual = pd.Series(ACTUAL, index=index)

    table = compare_models(actual, {"lech": PREDICTED, "dung": ACTUAL})
    assert list(table.columns) == ["MAE", "RMSE", "MAPE (%)"]
    assert list(table.index) == ["dung", "lech"]

    worst = largest_error(actual, PREDICTED)
    assert worst["date"] == pd.Timestamp("2020-04-01")
    assert worst["error"] == pytest.approx(-40)
    assert worst["abs_error"] == pytest.approx(40)
