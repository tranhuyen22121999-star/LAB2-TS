"""
base.py - Kiểu kết quả và hàm dự báo dùng chung cho ARIMA và SARIMA

Đặt riêng để arima.py và sarima.py cùng import, không phụ thuộc lẫn nhau:
    from src.models.base import ModelFit, forecast
"""
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelFit:
    name: str
    order: tuple
    seasonal_order: tuple
    aic: float
    bic: float
    converged: bool
    result: Any  # đối tượng kết quả của statsmodels
    log: bool = False  # True: mô hình được fit trên log(y)


def forecast(model: ModelFit, steps: int, index=None) -> pd.Series:
    """Dự báo `steps` bước, luôn trả về theo thang đo gốc của dữ liệu."""
    if steps < 1:
        raise ValueError("steps phải >= 1")
    if index is not None and len(index) != steps:
        raise ValueError("index phải có đúng steps phần tử")

    predicted = model.result.forecast(steps)
    if model.log:
        predicted = np.exp(predicted)
    if index is not None:
        predicted = pd.Series(np.asarray(predicted), index=index)
    return predicted.rename(model.name)
