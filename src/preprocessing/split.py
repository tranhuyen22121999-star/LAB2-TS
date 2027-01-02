"""
split.py - Chia dữ liệu train/test theo thời gian
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 1)
====================================================================================
Đề bài yêu cầu chia train 80% - test 20% và giữ nguyên thứ tự thời gian (không shuffle):
1. train_test_split_ts: cắt theo vị trí, phần đầu làm train, phần cuối làm test.
2. Vì sao không được shuffle: quan sát chuỗi thời gian phụ thuộc lẫn nhau theo thứ tự;
   xáo trộn làm mất cấu trúc tự tương quan và gây rò rỉ thông tin tương lai vào train.
3. Test set mô phỏng "tương lai chưa biết" để đánh giá khả năng dự báo thật của mô hình,
   không được dùng để chọn tham số hay fit.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

from configs.settings import TRAIN_RATIO


def train_test_split_ts(series: pd.Series, train_ratio: float = TRAIN_RATIO) -> Tuple[pd.Series, pd.Series]:
    """Chia chuỗi thành (train, test) theo thứ tự thời gian, không shuffle.

    Số quan sát của train là round(n * train_ratio); phần còn lại là test. Trả về hai bản sao,
    giữ nguyên index (và tần suất) để forecast nối tiếp đúng vào test.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series phải là pandas.Series")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio phải nằm trong khoảng (0, 1)")

    n_train = int(round(len(series) * train_ratio))
    if n_train < 1 or n_train >= len(series):
        raise ValueError(f"chuỗi {len(series)} điểm quá ngắn để chia theo tỷ lệ {train_ratio}")
    return series.iloc[:n_train].copy(), series.iloc[n_train:].copy()
