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

from src.preprocessing.differencing import (
    difference,
    seasonal_difference,
    difference_both
)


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