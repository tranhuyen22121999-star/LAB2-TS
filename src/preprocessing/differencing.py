"""
differencing.py - Sai phân thường và sai phân mùa vụ
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 3 và bài nâng cao)
====================================================================================
Đề bài yêu cầu sai phân bậc 1 để làm dừng chuỗi và (bài nâng cao) sai phân mùa vụ:
1. difference(y, d): sai phân thường bậc d, y_t - y_(t-1), loại bỏ xu hướng (trend).
   Số lần sai phân dừng được chính là tham số d của ARIMA(p,d,q).
2. seasonal_difference(y, s, D): sai phân mùa vụ, y_t - y_(t-s), loại bỏ mùa vụ chu kỳ s.
   Với dữ liệu tháng s = 12, D = 1 (tham số D của SARIMA).
3. difference_both: kết hợp d và D, dùng cho SARIMA (gợi ý đề: d = 1, D = 1).
Lưu ý: sai phân làm mất d + D*s quan sát đầu; hàm trả về chuỗi đã bỏ NaN, không sửa chuỗi gốc.
"""
import pandas as pd


def difference(y: pd.Series, d: int = 1) -> pd.Series:
    if d < 0:
        raise ValueError("d phải >= 0")

    result = y.copy()

    for _ in range(d):
        result = result.diff().dropna()

    return result


def seasonal_difference(
    y: pd.Series, s: int = 12, D: int = 1
) -> pd.Series:
    if s <= 0 or D < 0:
        raise ValueError("s hoặc D không hợp lệ")

    result = y.copy()

    for _ in range(D):
        result = result.diff(s).dropna()

    return result


def difference_both(
    y: pd.Series, d: int = 1, D: int = 1, s: int = 12
) -> pd.Series:
    result = difference(y, d)
    return seasonal_difference(result, s, D)