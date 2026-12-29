from __future__ import annotations
"""
arima.py - Thiết lập, fit và dự báo ARIMA
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 2 và 4)
====================================================================================
Đề bài yêu cầu đề xuất 1-2 mô hình ARIMA từ ACF/PACF, fit trên tập train, ghi AIC/BIC, dự báo test:
1. ARIMA(p, d, q):
   - p: bậc tự hồi quy AR (số lag của chính chuỗi, đọc từ PACF).
   - d: số lần sai phân để chuỗi dừng (từ ADF).
   - q: bậc trung bình trượt MA (số lag của sai số, đọc từ ACF).
2. ModelFit: gói kết quả gồm tên, (p,d,q), AIC, BIC và cờ hội tụ (trả lời câu "Mô hình có
   hội tụ không?").
3. fit_arima: fit trên train. compare_orders: fit nhiều bậc và lập bảng AIC/BIC
   (AIC/BIC càng thấp càng tốt, BIC phạt mô hình phức tạp mạnh hơn).
4. forecast: dự báo `steps` bước, có thể gán index của tập test để so sánh trực tiếp.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ModelFit:
    """Container for a fitted time-series model and its key diagnostics.

    Attributes
    ----------
    name:
        Human-readable model name, for example ``ARIMA(1, 2, 1)``.
    order:
        Non-seasonal ARIMA order ``(p, d, q)``.
    aic, bic:
        Information criteria; lower values are preferred when comparing
        models fitted to the same response series.
    converged:
        Whether the maximum-likelihood optimizer reports convergence.
    result:
        Original statsmodels results object. It is retained so callers can
        inspect parameters, residuals, summaries and confidence intervals.
    seasonal_order:
        Optional SARIMA order ``(P, D, Q, s)``. It is ``None`` for ARIMA.
    """

    name: str
    order: Tuple[int, int, int]
    aic: float
    bic: float
    converged: bool
    result: Any = field(repr=False)
    # SARIMA can fill this while keeping the same common ModelFit container.
    seasonal_order: Optional[Tuple[int, int, int, int]] = None

    @property
    def fit_result(self) -> Any:
        """Alias that makes the contained statsmodels result explicit."""
        return self.result


def _validate_series(y: Any) -> pd.Series:
    """Convert input to a clean numeric Series and reject invalid data."""
    if isinstance(y, pd.Series):
        series = y.copy()
    else:
        series = pd.Series(y)

    if series.empty:
        raise ValueError("Chuỗi đầu vào không được rỗng.")

    series = pd.to_numeric(series, errors="coerce")
    if series.isna().any():
        raise ValueError("Chuỗi đầu vào chứa giá trị thiếu hoặc không phải số.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Chuỗi đầu vào phải chứa các giá trị hữu hạn.")
    return series.astype(float)


def _validate_order(order: Sequence[int]) -> Tuple[int, int, int]:
    """Validate and normalize an ARIMA order tuple."""
    if len(order) != 3:
        raise ValueError("order phải có đúng 3 phần tử (p, d, q).")

    normalized = tuple(order)
    if any(not isinstance(value, (int, np.integer)) for value in normalized):
        raise ValueError("Các bậc p, d, q phải là số nguyên không âm.")
    if any(int(value) < 0 for value in normalized):
        raise ValueError("Các bậc p, d, q phải là số nguyên không âm.")
    return tuple(int(value) for value in normalized)  # type: ignore[return-value]


def fit_arima(
    y: pd.Series,
    order: Sequence[int] = (1, 1, 1),
    *,
    trend: Optional[str] = None,
    enforce_stationarity: bool = False,
    enforce_invertibility: bool = False,
    **fit_kwargs: Any,
) -> ModelFit:
    """Fit an ARIMA model and return a reusable :class:`ModelFit` object.

    Parameters are passed to statsmodels where appropriate. By default,
    stationarity and invertibility constraints are disabled to make fitting
    more robust for teaching datasets; convergence is still reported rather
    than assumed.
    """
    series = _validate_series(y)
    arima_order = _validate_order(order)

    model_kwargs = {
        "order": arima_order,
        "enforce_stationarity": enforce_stationarity,
        "enforce_invertibility": enforce_invertibility,
    }
    # Omit trend when it is None so statsmodels can apply its own default.
    if trend is not None:
        model_kwargs["trend"] = trend

    model = ARIMA(series, **model_kwargs)
    fitted_result = model.fit(**deepcopy(fit_kwargs))

    mle_retvals = getattr(fitted_result, "mle_retvals", {}) or {}
    converged = bool(mle_retvals.get("converged", False))

    return ModelFit(
        name="ARIMA" + str(arima_order),
        order=arima_order,
        aic=float(fitted_result.aic),
        bic=float(fitted_result.bic),
        converged=converged,
        result=fitted_result,
    )


def compare_orders(
    y: pd.Series,
    orders: Iterable[Sequence[int]],
    *,
    trend: Optional[str] = None,
    enforce_stationarity: bool = False,
    enforce_invertibility: bool = False,
    **fit_kwargs: Any,
) -> pd.DataFrame:
    """Fit candidate ARIMA orders and return a table sorted by AIC then BIC.

    A failed candidate is retained in the table with its error message, so
    one unsuitable order does not prevent the remaining candidates running.
    The ``order`` column stores tuples and can be passed directly to
    :func:`fit_arima`.
    """
    candidate_orders = list(orders)
    if not candidate_orders:
        raise ValueError("Cần cung cấp ít nhất một order để so sánh.")

    rows = []
    for candidate in candidate_orders:
        try:
            normalized_order = _validate_order(candidate)
            fitted = fit_arima(
                y,
                normalized_order,
                trend=trend,
                enforce_stationarity=enforce_stationarity,
                enforce_invertibility=enforce_invertibility,
                **fit_kwargs,
            )
            rows.append(
                {
                    "model": fitted.name,
                    "order": fitted.order,
                    "p": fitted.order[0],
                    "d": fitted.order[1],
                    "q": fitted.order[2],
                    "AIC": fitted.aic,
                    "BIC": fitted.bic,
                    "converged": fitted.converged,
                    "error": None,
                }
            )
        except Exception as exc:  # Keep a failed candidate visible for review.
            try:
                order_label = tuple(candidate)
            except TypeError:
                order_label = candidate
            rows.append(
                {
                    "model": "ARIMA" + str(order_label),
                    "order": order_label,
                    "p": np.nan,
                    "d": np.nan,
                    "q": np.nan,
                    "AIC": np.nan,
                    "BIC": np.nan,
                    "converged": False,
                    "error": str(exc),
                }
            )

    table = pd.DataFrame(rows)
    table = table.sort_values(
        by=["AIC", "BIC"], na_position="last"
    ).reset_index(drop=True)
    return table


def _make_future_index(training_index: pd.Index, steps: int) -> pd.Index:
    """Build a sensible future index when the caller does not supply one."""
    if isinstance(training_index, pd.PeriodIndex):
        freq = training_index.freq
        if freq is not None:
            start = training_index[-1] + 1
            return pd.period_range(start=start, periods=steps, freq=freq)

    if isinstance(training_index, pd.DatetimeIndex):
        freq = training_index.freq or pd.infer_freq(training_index)
        if freq is not None:
            offset = pd.tseries.frequencies.to_offset(freq)
            start = training_index[-1] + offset
            return pd.date_range(start=start, periods=steps, freq=freq)

    if len(training_index) == 0:
        return pd.RangeIndex(steps)
    try:
        start_value = training_index[-1] + 1
        return pd.Index([start_value + position for position in range(steps)])
    except (TypeError, ValueError):
        return pd.RangeIndex(start=len(training_index), stop=len(training_index) + steps)


def forecast(
    fitted_model: Any,
    steps: int,
    index: Optional[Sequence[Any]] = None,
) -> pd.Series:
    """Forecast ``steps`` future observations as a pandas Series.

    ``fitted_model`` may be a ``ModelFit`` wrapper or a statsmodels fitted
    results object. Pass the test index to align the forecast exactly with
    the held-out observations; otherwise an index is inferred from training
    data when possible.
    """
    if not isinstance(steps, (int, np.integer)) or int(steps) <= 0:
        raise ValueError("steps phải là số nguyên dương.")
    result = fitted_model.result if isinstance(fitted_model, ModelFit) else fitted_model
    prediction = result.get_forecast(steps=int(steps))
    predicted_mean = prediction.predicted_mean

    if index is not None:
        future_index = pd.Index(index)
        if len(future_index) != int(steps):
            raise ValueError("Độ dài index phải bằng steps.")
    else:
        predicted_index = getattr(predicted_mean, "index", None)
        if predicted_index is not None and len(predicted_index) == int(steps):
            future_index = predicted_index
        else:
            training_index = getattr(result.model.data, "row_labels", None)
            if training_index is None:
                future_index = pd.RangeIndex(int(steps))
            else:
                future_index = _make_future_index(pd.Index(training_index), int(steps))

    values = np.asarray(predicted_mean, dtype=float).reshape(-1)
    return pd.Series(values, index=future_index, name="forecast")
