"""
acf_pacf.py - Phân tích ACF/PACF để đề xuất (p, q)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 4)
====================================================================================
Đề bài yêu cầu vẽ ACF/PACF của chuỗi ĐÃ DỪNG, xác định điểm cắt cụt và đề xuất (p, d, q):
1. Quy tắc nhận diện (chuỗi đã dừng):
   - PACF cắt cụt sau lag p và ACF giảm dần -> AR(p).
   - ACF cắt cụt sau lag q và PACF giảm dần -> MA(q).
   - Cả hai giảm dần -> ARMA(p, q), thử các mô hình nhỏ như (1,1), (2,1).
2. compute_acf_pacf: tính ACF, PACF đến N_LAGS lag.
3. conf_bound: ngưỡng tin cậy 95% (1.96/sqrt(n)) để xác định lag có ý nghĩa.
4. find_cutoff: lag cuối cùng có ý nghĩa trước khi giá trị đầu tiên rơi vào vùng tin cậy.
5. suggest_pq: gợi ý p (từ PACF) và q (từ ACF). Chỉ là điểm xuất phát, cần đối chiếu
   với biểu đồ và so sánh AIC/BIC; các đỉnh mùa vụ (lag 12, 24) thuộc phần SARIMA.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from statsmodels.tsa.stattools import acf, pacf

from configs.settings import ALPHA, N_LAGS, S

PACF_METHOD = "ywm"      # Yule-Walker (MLE): ổn định, |PACF| <= 1
COLOR = "#257de0"


# ---------------------------------------------------------------- tính ACF/PACF
def conf_bound(n: int, alpha: float = ALPHA) -> float:
    """Ngưỡng tin cậy +-z/sqrt(n) (95% khi alpha = 0.05 thì z = 1.96)."""
    if n < 2:
        raise ValueError("n phải >= 2")
    return NormalDist().inv_cdf(1 - alpha / 2) / np.sqrt(n)


def compute_acf_pacf(series: pd.Series, nlags: int = N_LAGS) -> pd.DataFrame:
    """ACF và PACF từ lag 0 đến nlags (nlags + 1 dòng).

    Trả về DataFrame có index tên ``lag`` và hai cột ``acf``, ``pacf`` (lag 0 luôn bằng 1).
    ``df.attrs["n"]`` là số quan sát dùng để tính (để tính ngưỡng tin cậy).
    Chuỗi phải không có NaN và dài hơn 2 * nlags (PACF yêu cầu nlags < n / 2).
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series phải là pandas.Series")
    if series.isna().any():
        raise ValueError("series còn giá trị thiếu, hãy xử lý trước khi tính ACF/PACF")
    if nlags < 1:
        raise ValueError("nlags phải >= 1")
    if len(series) <= 2 * nlags:
        raise ValueError(f"chuỗi quá ngắn ({len(series)} điểm) để tính {nlags} lags, cần > {2 * nlags}")

    x = series.to_numpy(dtype=float)
    table = pd.DataFrame(
        {"acf": acf(x, nlags=nlags, fft=True), "pacf": pacf(x, nlags=nlags, method=PACF_METHOD)},
        index=pd.RangeIndex(nlags + 1, name="lag"),
    )
    table.attrs["n"] = len(x)
    return table


# ---------------------------------------------------------------- cắt cụt và gợi ý (p, q)
def find_cutoff(values: Sequence[float], bound: float) -> int:
    """Lag cuối cùng có ý nghĩa trước khi giá trị đầu tiên rơi vào vùng tin cậy.

    ``values[0]`` là lag 0 (luôn bằng 1) và bị bỏ qua. Duyệt lag 1, 2, ... đến lag đầu tiên có
    |giá trị| <= bound, trả về lag liền trước đó. Trả về 0 nếu lag 1 đã không có ý nghĩa, và
    trả về lag lớn nhất nếu mọi lag đều có ý nghĩa.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        raise ValueError("values cần có ít nhất lag 0 và lag 1")
    for lag in range(1, arr.size):
        if abs(arr[lag]) <= bound:
            return lag - 1
    return arr.size - 1


def _cuts_off(values: np.ndarray, bound: float, cutoff: int, max_order: int, period: Optional[int]) -> bool:
    """True nếu chuỗi hệ số "cắt cụt": cắt ở bậc nhỏ và sau đó hầu như không còn lag nào vượt ngưỡng.

    Các lag mùa vụ (bội của period và hai lag kề) được bỏ qua vì thuộc phần SARIMA.
    Cho phép tối đa ~5% số lag vượt ngưỡng do ngẫu nhiên.
    """
    if cutoff > max_order:
        return False
    lags = np.arange(values.size)
    beyond = (lags > cutoff + 1) & (np.abs(values) > bound)
    if period and period > 2:
        r = lags % period
        beyond &= ~(((r == 0) | (r == 1) | (r == period - 1)) & (lags >= period - 1))
    tolerance = max(1, int(round(0.05 * (values.size - 1))))
    return int(beyond.sum()) <= tolerance


def suggest_pq(
    acf_values: Sequence[float],
    pacf_values: Sequence[float],
    bound: float,
    max_order: int = 5,
    period: Optional[int] = S,
) -> dict:
    """Gợi ý p (từ PACF) và q (từ ACF) của chuỗi đã dừng. Chỉ là điểm xuất phát.

    Quy tắc: PACF cắt cụt + ACF giảm dần -> AR(p); ACF cắt cụt + PACF giảm dần -> MA(q);
    cả hai giảm dần -> ARMA, thử (1,1) và (2,1); cả hai cùng cắt cụt -> chọn mô hình bậc nhỏ hơn.

    Trả về dict gồm: p, q, p_cutoff, q_cutoff, acf_pattern, pacf_pattern ("cắt cụt" hoặc
    "giảm dần"), model_type, candidates (danh sách (p, q) để thử) và note.
    """
    a, pa = np.asarray(acf_values, float), np.asarray(pacf_values, float)
    q_cut, p_cut = find_cutoff(a, bound), find_cutoff(pa, bound)
    acf_cuts = _cuts_off(a, bound, q_cut, max_order, period)
    pacf_cuts = _cuts_off(pa, bound, p_cut, max_order, period)

    if pacf_cuts and acf_cuts:
        if p_cut <= q_cut:
            p, q, kind = p_cut, 0, "AR"
        else:
            p, q, kind = 0, q_cut, "MA"
        note = "Cả ACF và PACF đều cắt cụt, chọn mô hình có bậc nhỏ hơn."
    elif pacf_cuts:
        p, q, kind = p_cut, 0, "AR"
        note = f"PACF cắt cụt sau lag {p_cut}, ACF giảm dần."
    elif acf_cuts:
        p, q, kind = 0, q_cut, "MA"
        note = f"ACF cắt cụt sau lag {q_cut}, PACF giảm dần."
    else:
        p, q, kind = 1, 1, "ARMA"
        note = "Cả ACF và PACF đều giảm dần, bắt đầu từ ARMA(1,1) và thử (2,1); đối chiếu AIC/BIC."

    if p == 0 and q == 0:
        model_type, candidates = "Không có cấu trúc (white noise)", [(0, 0)]
    elif kind == "ARMA":
        model_type, candidates = "ARMA(p, q)", [(1, 1), (2, 1)]
    else:
        model_type = f"AR({p})" if kind == "AR" else f"MA({q})"
        candidates = [(p, q)]
    return {
        "p": p, "q": q, "p_cutoff": p_cut, "q_cutoff": q_cut,
        "acf_pattern": "cắt cụt" if acf_cuts else "giảm dần",
        "pacf_pattern": "cắt cụt" if pacf_cuts else "giảm dần",
        "model_type": model_type, "candidates": candidates, "note": note,
    }


# ---------------------------------------------------------------- vẽ
def plot_acf_pacf(
    series: pd.Series,
    nlags: int = N_LAGS,
    alpha: float = ALPHA,
    title: Optional[str] = None,
    period: Optional[int] = S,
) -> Figure:
    """Vẽ ACF (trái) và PACF (phải) với vùng tin cậy 95%. Trả về Figure gồm 2 biểu đồ.

    period != None thì kẻ đường nét đứt mờ tại lag 12, 24, 36... để nhận ra đỉnh mùa vụ.
    """
    table = compute_acf_pacf(series, nlags)
    bound = conf_bound(table.attrs["n"], alpha)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, column, name in zip(axes, ("acf", "pacf"), ("ACF", "PACF")):
        values = table[column]
        ax.vlines(table.index, 0, values, color=COLOR, lw=1.4)
        ax.plot(table.index, values, "o", color=COLOR, ms=3)
        ax.axhspan(-bound, bound, color=COLOR, alpha=0.15, label=f"Vùng tin cậy 95% (±{bound:.3f})")
        ax.axhline(0, color="black", lw=0.8)
        if period:
            for lag in range(period, nlags + 1, period):
                ax.axvline(lag, color="gray", ls="--", lw=0.8, alpha=0.4)
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xlabel("Lag (tháng)")
        ax.set_ylim(-1.05, 1.05)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig
