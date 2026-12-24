"""
stationarity.py - Kiểm định tính dừng bằng ADF và xác định d
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 2 và Bài 3)
====================================================================================
Đề bài yêu cầu thực hiện và diễn giải kiểm định ADF, xác định tham số d của ARIMA:
1. ADF (Augmented Dickey-Fuller):
   - H0: chuỗi có nghiệm đơn vị (unit root), tức KHÔNG dừng.
   - H1: chuỗi dừng.
   - p-value < alpha (0.05): bác bỏ H0, kết luận chuỗi dừng; ngược lại không dừng.
   - So sánh ADF statistic với giá trị tới hạn (1%, 5%, 10%): statistic càng âm càng dừng.
2. adf_test: trả về ADF statistic, p-value, số lag, số quan sát, critical values, kết luận.
3. interpret_adf: câu kết luận "Dừng / Không dừng" để dán vào báo cáo.
4. find_d: sai phân lặp lại và kiểm định lại đến khi chuỗi dừng -> d trong ARIMA(p,d,q).
5. adf_table: gộp kết quả ADF của chuỗi gốc và chuỗi sau sai phân thành một bảng.
"""
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from src.preprocessing.differencing import difference


def interpret_adf(p_value, alpha=0.05):
    return "Dừng" if p_value < alpha else "Không dừng"


def adf_test(y, alpha=0.05):
    result = adfuller(y.dropna(), autolag="AIC")

    return {
        "adf_statistic": result[0],
        "p_value": result[1],
        "used_lag": result[2],
        "n_obs": result[3],
        "critical_values": result[4],
        "is_stationary": result[1] < alpha,
        "conclusion": interpret_adf(result[1], alpha)
    }


def find_d(y, alpha=0.05, max_d=2):
    for d in range(max_d + 1):
        result = adf_test(difference(y, d), alpha)

        if result["is_stationary"]:
            return d

    raise ValueError("Chưa tìm được chuỗi dừng")


def adf_table(series_dict, alpha=0.05):
    rows = []

    for name, y in series_dict.items():
        result = adf_test(y, alpha)
        rows.append({"series": name, **result})

    return pd.DataFrame(rows)