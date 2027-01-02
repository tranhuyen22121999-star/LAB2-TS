"""
sarima.py - Thiết lập, fit SARIMA
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - bài nâng cao)
====================================================================================
Đề bài nâng cao yêu cầu fit SARIMA trên Dataset 2 (AirPassengers) và so sánh với ARIMA:
1. SARIMA(p,d,q)(P,D,Q)s:
   - (p,d,q): phần không mùa vụ, giống ARIMA.
   - (P,D,Q): phần mùa vụ; D là số lần sai phân mùa vụ; s = 12 với dữ liệu tháng.
   - Gợi ý đề: s = 12, d = 1 (loại trend), D = 1 (loại mùa vụ); (p,q,P,Q) đọc từ ACF/PACF
     của chuỗi đã sai phân thường + mùa vụ (lag 12, 24 cho phần mùa vụ).
2. fit_sarima: fit trên train, trả về ModelFit (AIC, BIC, hội tụ) cùng định dạng với ARIMA
   để dùng chung forecast(), residual_summary() và compare_models().
3. Dùng enforce_stationarity=False và enforce_invertibility=False để việc fit ổn định hơn.
4. log=True: fit trên log(y) khi biên độ mùa vụ tăng theo mức của chuỗi; forecast() tự đổi
   về thang gốc.
5. compare_sarima_orders: chọn bậc bằng AIC trên train. compare_on_test: MAE/RMSE/MAPE trên test.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.base import ModelFit, forecast

NO_SEASON = (0, 0, 0, 0)


def fit_sarima(
    train: pd.Series,
    order: tuple = (0, 1, 1),
    seasonal_order: tuple = (0, 1, 1, 12),
    log: bool = False,
    enforce: bool = False,
) -> ModelFit:
    """Fit SARIMA(p,d,q)(P,D,Q)s trên train.

    seasonal_order=(0, 0, 0, 0) cho ra ARIMA thường. `enforce` được dùng cho cả
    enforce_stationarity và enforce_invertibility.
    """
    if train.isna().any():
        raise ValueError("train không được chứa giá trị thiếu")
    if log and (train <= 0).any():
        raise ValueError("log=True yêu cầu mọi giá trị > 0")

    model = SARIMAX(
        np.log(train) if log else train.astype(float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce,
        enforce_invertibility=enforce,
    )
    with warnings.catch_warnings():
        # Trạng thái hội tụ được trả về trong ModelFit.converged
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = model.fit(disp=False, maxiter=500)
        if not result.mle_retvals["converged"]:
            result = model.fit(disp=False, maxiter=2000, method="nm")

    if tuple(seasonal_order) == NO_SEASON:
        name = f"ARIMA{tuple(order)}"
    else:
        name = f"SARIMA{tuple(order)}{tuple(seasonal_order[:3])}{seasonal_order[3]}"
    if log:
        name += " log"

    return ModelFit(
        name=name,
        order=tuple(order),
        seasonal_order=tuple(seasonal_order),
        aic=float(result.aic),
        bic=float(result.bic),
        converged=bool(result.mle_retvals["converged"]),
        result=result,
        log=log,
    )


def compare_sarima_orders(
    train: pd.Series, candidates: list, log: bool = False
) -> pd.DataFrame:
    """Bảng AIC/BIC của các bậc ứng viên [(order, seasonal_order), ...], AIC tăng dần.

    AIC chỉ so được khi các mô hình cùng d, D, s và cùng số quan sát hiệu dụng. Với
    enforce=False, statsmodels bỏ số quan sát đầu khác nhau tùy bậc, nên bảng này
    dùng enforce=True.
    """
    if len({(o[1], s[1], s[3]) for o, s in candidates}) != 1:
        raise ValueError("Các ứng viên phải có cùng d, D và s để so sánh AIC/BIC")

    rows = []
    for order, seasonal_order in candidates:
        fitted = fit_sarima(train, order, seasonal_order, log=log, enforce=True)
        rows.append(
            {
                "order": fitted.order,
                "seasonal_order": fitted.seasonal_order,
                "AIC": fitted.aic,
                "BIC": fitted.bic,
                "converged": fitted.converged,
            }
        )
    return pd.DataFrame(rows).sort_values("AIC", ignore_index=True)


def compare_on_test(models: list, test: pd.Series) -> pd.DataFrame:
    """Bảng MAE/RMSE/MAPE trên cùng tập test (thang gốc), kèm AIC/BIC để tham khảo."""
    rows = []
    for model in models:
        error = test - forecast(model, len(test), test.index)
        rows.append(
            {
                "model": model.name,
                "MAE": error.abs().mean(),
                "RMSE": float(np.sqrt((error**2).mean())),
                "MAPE (%)": (error / test).abs().mean() * 100,
                "AIC": model.aic,
                "BIC": model.bic,
                "converged": model.converged,
            }
        )
    return pd.DataFrame(rows).set_index("model")
