"""
diagnostics.py - Chẩn đoán phần dư (Residual Diagnostics)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 3)
====================================================================================
Đề bài yêu cầu vẽ residuals theo thời gian, ACF của residuals và kiểm tra mean, tự tương quan:
1. Mô hình tốt: residuals giống white noise (mean xấp xỉ 0, phương sai ổn định, không tự
   tương quan) -> mô hình đã khai thác hết cấu trúc của chuỗi.
2. residual_summary: mean, std, p-value Ljung-Box (H0: residuals không tự tương quan),
   cờ is_white_noise. Bỏ các residual đầu bị méo do sai phân (d + D*s quan sát).
3. interpret_residuals: diễn giải và gợi ý điều chỉnh khi residuals còn tự tương quan
   (tăng p hoặc q, thêm sai phân, thêm thành phần mùa vụ / chuyển sang SARIMA, xem lại outlier).
4. plot_residuals: residuals theo thời gian, histogram và ACF của residuals.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

def _as_residual_series(residuals: Any) -> pd.Series:
    """Convert residuals to a finite numeric Series and remove missing rows."""
    # Accept either a residual Series/array or a ModelFit-like object so the
    # same function can work with ARIMA and SARIMA results.
    if hasattr(residuals, "result") and hasattr(residuals.result, "resid"):
        residuals = residuals.result.resid
    if isinstance(residuals, pd.Series):
        series = residuals.copy()
    else:
        series = pd.Series(residuals)
    series = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(series) < 3:
        raise ValueError("Cần ít nhất 3 residuals hợp lệ để chẩn đoán.")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Residuals phải là các giá trị hữu hạn.")
    return series


def residual_summary(
    residuals: Any,
    *,
    lags: Optional[int] = None,
    alpha: float = 0.05,
    order: Optional[Sequence[int]] = None,
    seasonal_order: Optional[Sequence[int]] = None,
    burn_in: Optional[int] = None,
    model_df: Optional[int] = None,
) -> dict:
    """Summarize residual mean and Ljung-Box autocorrelation test.

    The first ``d + D*s`` observations can be excluded with the automatic
    burn-in when ``order`` and ``seasonal_order`` are supplied. This avoids
    judging the model using initial residuals affected by differencing.

    Ljung-Box H0: residuals have no autocorrelation up to the tested lag.
    A p-value above ``alpha`` means that H0 is not rejected.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha phải nằm trong khoảng (0, 1).")

    # When the caller passes ModelFit directly, infer its model orders. This
    # keeps residual diagnostics reusable by the SARIMA implementation.
    if hasattr(residuals, "result") and hasattr(residuals, "order"):
        fitted_model = residuals
        if order is None:
            order = fitted_model.order
        if seasonal_order is None:
            seasonal_order = getattr(fitted_model, "seasonal_order", None)

    series = _as_residual_series(residuals)

    p = q = d = 0
    if order is not None:
        if len(order) != 3:
            raise ValueError("order phải có dạng (p, d, q).")
        p, d, q = (int(value) for value in order)
        if min(p, d, q) < 0:
            raise ValueError("p, d, q phải không âm.")

    seasonal_D = seasonal_s = 0
    if seasonal_order is not None:
        if len(seasonal_order) != 4:
            raise ValueError("seasonal_order phải có dạng (P, D, Q, s).")
        seasonal_D = int(seasonal_order[1])
        seasonal_s = int(seasonal_order[3])
        if seasonal_D < 0 or seasonal_s < 1:
            raise ValueError("D phải không âm và s phải dương.")

    if burn_in is None:
        burn_in = d + seasonal_D * seasonal_s
    if not isinstance(burn_in, (int, np.integer)) or int(burn_in) < 0:
        raise ValueError("burn_in phải là số nguyên không âm.")
    if burn_in:
        series = series.iloc[int(burn_in):]
    if len(series) < 3:
        raise ValueError("Không đủ residuals sau khi loại burn-in.")

    if model_df is None:
        seasonal_P = seasonal_Q = 0
        if seasonal_order is not None:
            seasonal_P, _, seasonal_Q, _ = (int(value) for value in seasonal_order)
        model_df = p + q + seasonal_P + seasonal_Q
    if int(model_df) < 0:
        raise ValueError("model_df phải không âm.")

    # Ljung-Box requires a lag strictly greater than model_df.
    max_allowed_lag = len(series) - 1
    default_lags = min(10, max(1, len(series) // 5))
    used_lags = default_lags if lags is None else int(lags)
    used_lags = max(used_lags, int(model_df) + 1)
    used_lags = min(used_lags, max_allowed_lag)
    if used_lags <= int(model_df):
        # The sample is too short to adjust for all fitted AR/MA parameters.
        model_df = 0
        used_lags = min(default_lags, max_allowed_lag)
    if used_lags < 1:
        raise ValueError("Không thể chọn lag phù hợp cho kiểm định Ljung-Box.")

    lb = acorr_ljungbox(
        series,
        lags=[used_lags],
        model_df=int(model_df),
        return_df=True,
    )
    lb_stat = float(lb["lb_stat"].iloc[0])
    lb_pvalue = float(lb["lb_pvalue"].iloc[0])
    mean_value = float(series.mean())
    std_value = float(series.std(ddof=1))

    # Mean is considered approximately zero if its magnitude is small
    # relative to the residual standard deviation.
    mean_near_zero = abs(mean_value) <= 0.1 * max(std_value, np.finfo(float).eps)
    no_autocorrelation = bool(np.isfinite(lb_pvalue) and lb_pvalue > alpha)

    # ARCH-LM checks whether residual variance has predictable clustering.
    # A large p-value means no ARCH effect was detected; it is not a proof
    # that variance is perfectly constant.
    arch_lags = min(10, max(1, len(series) // 5))
    try:
        arch_stat, arch_pvalue, _, _ = het_arch(series, nlags=arch_lags)
        arch_stat = float(arch_stat)
        arch_pvalue = float(arch_pvalue)
    except (ValueError, ZeroDivisionError):
        arch_stat = float("nan")
        arch_pvalue = float("nan")
    variance_stable = bool(np.isfinite(arch_pvalue) and arch_pvalue > alpha)

    return {
        "n_obs": int(len(series)),
        "burn_in": int(burn_in),
        "mean": mean_value,
        "std": std_value,
        "lb_lags": int(used_lags),
        "lb_stat": lb_stat,
        "lb_pvalue": lb_pvalue,
        "ljung_box_statistic": lb_stat,
        "ljung_box_pvalue": lb_pvalue,
        "mean_near_zero": bool(mean_near_zero),
        "no_autocorrelation": no_autocorrelation,
        "arch_lags": int(arch_lags),
        "arch_stat": arch_stat,
        "arch_pvalue": arch_pvalue,
        "variance_stable": variance_stable,
        "is_white_noise": bool(mean_near_zero and no_autocorrelation and variance_stable),
        "alpha": float(alpha),
    }


def interpret_residuals(summary: Mapping[str, Any]) -> str:
    """Explain a diagnostics summary (or calculate one from residual values)."""
    if not isinstance(summary, Mapping):
        summary = residual_summary(summary)
    mean_value = float(summary.get("mean", np.nan))
    pvalue = float(summary.get("lb_pvalue", summary.get("ljung_box_pvalue", np.nan)))
    alpha = float(summary.get("alpha", 0.05))
    mean_near_zero = bool(
        summary.get("mean_near_zero", np.isfinite(mean_value) and abs(mean_value) < 1e-8)
    )

    comments = []
    if mean_near_zero:
        comments.append("Mean của residuals gần 0, chưa cho thấy sai lệch có hệ thống rõ rệt.")
    else:
        comments.append("Mean của residuals chưa gần 0; cần kiểm tra bias hoặc thành phần xu hướng còn thiếu.")

    if np.isfinite(pvalue) and pvalue > alpha:
        comments.append(
            f"Ljung-Box p-value = {pvalue:.4g} > {alpha:g}: chưa có đủ bằng chứng về tự tương quan ở các lag đã kiểm tra."
        )
    else:
        shown_p = "không xác định" if not np.isfinite(pvalue) else f"{pvalue:.4g}"
        comments.append(
            f"Ljung-Box p-value = {shown_p} không lớn hơn {alpha:g}: residuals còn dấu hiệu tự tương quan."
        )
        comments.append(
            "Xem ACF/PACF của residuals: cân nhắc tăng p nếu PACF còn spike, tăng q nếu ACF còn spike; "
            "nếu spike lặp lại theo chu kỳ (ví dụ lag 12, 24), cân nhắc SARIMA. Kiểm tra lại d và outlier trước khi tăng bậc."
        )

    arch_pvalue = float(summary.get("arch_pvalue", np.nan))
    if np.isfinite(arch_pvalue) and arch_pvalue > alpha:
        comments.append(
            f"ARCH-LM p-value = {arch_pvalue:.4g} > {alpha:g}: chưa phát hiện hiệu ứng ARCH rõ rệt."
        )
    elif np.isfinite(arch_pvalue):
        comments.append(
            f"ARCH-LM p-value = {arch_pvalue:.4g} <= {alpha:g}: có dấu hiệu phương sai thay đổi theo cụm; "
            "cần xem đồ thị residuals, cân nhắc biến đổi log/Box-Cox hoặc mô hình hóa phương sai nếu phù hợp."
        )

    if summary.get("is_white_noise"):
        comments.append("Các kiểm tra mean, Ljung-Box và ARCH-LM đều chưa phát hiện vấn đề ở mức ý nghĩa đã chọn.")
    else:
        comments.append("Chưa nên kết luận residuals là white noise hoàn toàn vì ít nhất một kiểm tra chưa đạt.")
    return "\n".join(comments)


def plot_residuals(
    residuals: Any,
    *,
    lags: Optional[int] = None,
    title: str = "Chẩn đoán phần dư của mô hình",
    order: Optional[Sequence[int]] = None,
    seasonal_order: Optional[Sequence[int]] = None,
    burn_in: Optional[int] = None,
) -> plt.Figure:
    """Plot residuals over time, their distribution and their ACF.

    Returns the matplotlib Figure so notebooks and scripts can save or show
    it as needed.
    """
    # Like residual_summary(), this plotter can receive a fitted ModelFit.
    if hasattr(residuals, "result") and hasattr(residuals, "order"):
        fitted_model = residuals
        if order is None:
            order = fitted_model.order
        if seasonal_order is None:
            seasonal_order = getattr(fitted_model, "seasonal_order", None)
        residuals = fitted_model.result.resid

    p = d = q = 0
    if order is not None:
        p, d, q = (int(value) for value in order)
    seasonal_D = seasonal_s = 0
    if seasonal_order is not None:
        seasonal_D = int(seasonal_order[1])
        seasonal_s = int(seasonal_order[3])
    if burn_in is None:
        burn_in = d + seasonal_D * seasonal_s

    series = _as_residual_series(residuals)
    if burn_in:
        series = series.iloc[int(burn_in):]
    if len(series) < 3:
        raise ValueError("Không đủ residuals sau khi loại burn-in để vẽ.")

    acf_lags = min(20 if lags is None else int(lags), len(series) // 2 - 1)
    acf_lags = max(1, acf_lags)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    axes[0].plot(series.index, series.values, linewidth=1.2)
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("Residuals theo thời gian")
    axes[0].set_xlabel("Thời gian")
    axes[0].set_ylabel("Residual")

    axes[1].hist(series.values, bins="auto", edgecolor="black", alpha=0.75)
    axes[1].axvline(series.mean(), color="red", linestyle="--", label=f"Mean = {series.mean():.4g}")
    axes[1].set_title("Phân phối residuals")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Tần suất")
    axes[1].legend()

    plot_acf(series, lags=acf_lags, ax=axes[2], zero=False)
    axes[2].set_title("ACF của residuals")
    axes[2].set_xlabel("Lag")

    fig.suptitle(title, y=1.01, fontsize=14)
    fig.tight_layout()
    return fig
