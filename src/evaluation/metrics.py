"""
metrics.py - Chỉ số đánh giá dự báo
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 5 và bài nâng cao)
====================================================================================
Đề bài bắt buộc đánh giá bằng MAE, RMSE, MAPE (và so sánh ARIMA với SARIMA):
1. MAE: trung bình sai số tuyệt đối, cùng đơn vị với dữ liệu, dễ diễn giải.
2. RMSE: căn bậc hai sai số bình phương trung bình; phạt nặng sai số lớn nên NHẠY NHẤT
   với outlier. RMSE lớn hơn nhiều so với MAE cho thấy có vài điểm dự báo sai rất lớn.
3. MAPE: sai số phần trăm trung bình (%), tiện so sánh giữa các chuỗi nhưng không dùng
   được khi giá trị thực bằng 0 hoặc rất nhỏ.
4. compare_models: lập bảng MAE/RMSE/MAPE cho nhiều mô hình (ARIMA, SARIMA...).
5. largest_error: thời điểm có sai lệch lớn nhất (trả lời "sai lệch lớn nhất xảy ra ở đâu?").
"""
import numpy as np
import pandas as pd


def _align(y_true, y_pred) -> tuple:
    """Đưa hai dãy về mảng float, kiểm tra độ dài, index và giá trị thiếu."""
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if len(y_true) == len(y_pred) and not y_true.index.equals(y_pred.index):
            raise ValueError("y_true và y_pred phải có cùng index")
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("y_true và y_pred phải cùng độ dài")
    if actual.size == 0:
        raise ValueError("Dữ liệu rỗng")
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("Dữ liệu không được chứa giá trị thiếu")
    return actual, predicted


def mae(y_true, y_pred) -> float:
    actual, predicted = _align(y_true, y_pred)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(y_true, y_pred) -> float:
    actual, predicted = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(y_true, y_pred) -> float:
    """MAPE (%). Bỏ qua các điểm có giá trị thực bằng 0; trả về NaN nếu tất cả bằng 0."""
    actual, predicted = _align(y_true, y_pred)
    nonzero = actual != 0
    if not nonzero.any():
        return float("nan")
    error = (actual[nonzero] - predicted[nonzero]) / actual[nonzero]
    return float(np.mean(np.abs(error)) * 100)


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE (%)": mape(y_true, y_pred),
    }


def compare_models(y_true, predictions: dict) -> pd.DataFrame:
    """Bảng MAE/RMSE/MAPE cho {tên mô hình: dự báo}, RMSE tăng dần."""
    if not predictions:
        raise ValueError("predictions rỗng")
    rows = {name: evaluate(y_true, pred) for name, pred in predictions.items()}
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("RMSE")
    table.index.name = "model"
    return table


def largest_error(y_true: pd.Series, y_pred) -> dict:
    """Thời điểm có sai lệch tuyệt đối lớn nhất. error > 0 là dự báo thấp hơn thực tế."""
    actual, predicted = _align(y_true, y_pred)
    position = int(np.argmax(np.abs(actual - predicted)))
    return {
        "date": y_true.index[position],
        "actual": float(actual[position]),
        "predicted": float(predicted[position]),
        "error": float(actual[position] - predicted[position]),
        "abs_error": float(abs(actual[position] - predicted[position])),
    }
