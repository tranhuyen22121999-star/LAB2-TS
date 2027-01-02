"""
test_differencing_split.py - Kiểm thử sai phân và chia train/test
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 3 và Bài 5)
====================================================================================
Các nhóm kiểm thử (src/preprocessing/differencing.py và split.py):
1. Sai phân bậc d làm mất đúng d quan sát; giá trị bằng y_t - y_(t-1).
2. Sai phân chuỗi xu hướng tuyến tính cho ra chuỗi hằng (loại bỏ trend).
3. Sai phân mùa vụ chu kỳ 12 làm mất 12 quan sát, giá trị bằng y_t - y_(t-12).
4. difference_both (d = 1, D = 1) làm mất 13 quan sát.
5. Chia train/test: tỷ lệ 80/20, giữ thứ tự thời gian, không trùng lặp, ghép lại bằng chuỗi gốc,
   tỷ lệ không hợp lệ phải báo lỗi.
6. Các hàm không làm thay đổi chuỗi gốc.
"""
import pandas as pd
import numpy as np
import pytest

from src.preprocessing.differencing import (
    difference,
    seasonal_difference,
    difference_both
)
from src.preprocessing.split import train_test_split_ts

# Kiểm tra sai phân bậc 1
def test_difference_first_order(sample_series):
    result = difference(sample_series, d=1)

    assert len(result) == len(sample_series) - 1
    assert (result == 1).all()


# Kiểm tra sai phân bậc 2
def test_difference_second_order(sample_series):
    result = difference(sample_series, d=2)

    assert len(result) == len(sample_series) - 2
    assert (result == 0).all()


# Kiểm tra sai phân mùa vụ
def test_seasonal_difference(sample_series):
    result = seasonal_difference(sample_series, s=12)

    assert len(result) == len(sample_series) - 12
    assert (result == 12).all()


# Kiểm tra kết hợp hai loại sai phân
def test_difference_both(sample_series):
    result = difference_both(sample_series, d=1, D=1, s=12)

    assert len(result) == len(sample_series) - 13


# Kiểm tra không thay đổi dữ liệu gốc
def test_original_unchanged(sample_series):
    original = sample_series.copy()

    difference(sample_series)
    seasonal_difference(sample_series)
    difference_both(sample_series)

    pd.testing.assert_series_equal(sample_series, original)


# Kiểm tra trường hợp d = 0
def test_difference_zero(sample_series):
    result = difference(sample_series, d=0)

    pd.testing.assert_series_equal(result, sample_series)

# Chia train/test: tỷ lệ 80/20
@pytest.fixture
def series_100():
    index = pd.date_range("2000-01-01", periods=100, freq="MS")
    return pd.Series(np.arange(100, dtype=float), index=index, name="y")


def test_split_80_20(series_100):
    train, test = train_test_split_ts(series_100, 0.8)

    assert len(train) == 80
    assert len(test) == 20


def test_split_default_ratio_is_80_20(series_100):
    train, test = train_test_split_ts(series_100)

    assert len(train) == 80 and len(test) == 20


def test_split_keeps_time_order_without_overlap(series_100):
    train, test = train_test_split_ts(series_100, 0.8)

    assert train.index.is_monotonic_increasing
    assert test.index.is_monotonic_increasing
    assert train.index.max() < test.index.min()
    assert len(train.index.intersection(test.index)) == 0


def test_split_concat_gives_original(series_100):
    train, test = train_test_split_ts(series_100, 0.8)

    pd.testing.assert_series_equal(pd.concat([train, test]), series_100)


def test_split_keeps_frequency(series_100):
    train, test = train_test_split_ts(series_100, 0.8)

    assert train.index.freqstr == "MS"
    assert test.index.freqstr == "MS"


def test_split_does_not_modify_original(series_100):
    original = series_100.copy()
    train, _ = train_test_split_ts(series_100, 0.8)
    train.iloc[0] = -999

    pd.testing.assert_series_equal(series_100, original)


@pytest.mark.parametrize("ratio", [0, 1, -0.2, 1.5])
def test_split_rejects_invalid_ratio(series_100, ratio):
    with pytest.raises(ValueError):
        train_test_split_ts(series_100, ratio)


def test_split_rejects_too_short_series():
    tiny = pd.Series([1.0], index=pd.date_range("2000-01-01", periods=1, freq="MS"))

    with pytest.raises(ValueError):
        train_test_split_ts(tiny, 0.8)


def test_split_rejects_non_series():
    with pytest.raises(TypeError):
        train_test_split_ts([1, 2, 3, 4, 5], 0.8)
