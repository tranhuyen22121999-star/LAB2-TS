"""
plots.py - Các hàm vẽ biểu đồ
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 1, 3, 5 và bài nâng cao)
====================================================================================
Gom các hàm vẽ dùng chung cho notebook và báo cáo (mỗi hàm trả về Figure):
1. plot_series: đồ thị chuỗi thời gian, có thể kèm rolling mean/std (Bài 1) để nhận xét
   xu hướng, mùa vụ và khả năng dừng bằng mắt.
2. plot_differenced: so sánh chuỗi gốc và chuỗi sau sai phân (Bài 3).
3. plot_train_test_forecast: Train, Test (thực tế) và Forecast của một hoặc nhiều mô hình
   (Bài 5, bước 4; bài nâng cao khi so sánh ARIMA với SARIMA).
4. save_fig: lưu hình vào results/figures/ để chèn vào báo cáo.
Hình residuals và ACF/PACF nằm ở models/diagnostics.py và analysis/acf_pacf.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from configs.settings import FIG_DIR

try:
    from configs.settings import WINDOW
except ImportError:
    WINDOW = 12

COLOR = "#257de0"
PALETTE = ["#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]


def _style(ax, title: Optional[str] = None, ylabel: Optional[str] = None) -> None:
    ax.grid(color="#e7e7e7", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)


def save_fig(fig: Figure, name: str, dpi: int = 150, fig_dir: Optional[Path] = None) -> Path:
    """Lưu hình vào results/figures/ (tự thêm .png, tự tạo thư mục), trả về đường dẫn file."""
    folder = Path(fig_dir) if fig_dir is not None else Path(FIG_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name if Path(name).suffix else f"{name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def plot_series(series: pd.Series, title: str = "Chuỗi thời gian", ylabel: str = "Giá trị",
                rolling_window: Optional[int] = None) -> Figure:
    """Đồ thị chuỗi thời gian, có thể kèm rolling mean và rolling std."""
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(series.index, series, color=COLOR, lw=1.6, label=series.name or "Chuỗi")
    if rolling_window:
        ax.plot(series.rolling(rolling_window).mean(), color="#d62728", lw=2, label=f"Rolling mean ({rolling_window})")
        ax.plot(series.rolling(rolling_window).std(), color="#ff7f0e", lw=1.5, label=f"Rolling std ({rolling_window})")
    ax.legend(frameon=False)
    _style(ax, title, ylabel)
    return fig


def plot_differenced(original: pd.Series, differenced: Mapping[str, pd.Series]) -> Figure:
    """Chuỗi gốc ở trên, các chuỗi sau sai phân (mỗi chuỗi một biểu đồ) ở dưới."""
    fig, axes = plt.subplots(1 + len(differenced), 1, figsize=(12, 3 * (1 + len(differenced))),
                             sharex=True, constrained_layout=True)
    axes[0].plot(original.index, original, color=COLOR, lw=1.5)
    _style(axes[0], "Chuỗi gốc")
    for ax, (label, series) in zip(axes[1:], differenced.items()):
        ax.plot(series.index, series, color="#2ca02c", lw=1.3)
        ax.axhline(0, color="red", ls="--", lw=1)
        _style(ax, label)
    return fig


def plot_train_test_forecast(train: pd.Series, test: pd.Series, forecasts: Mapping[str, pd.Series],
                             title: str = "Train, Test và Forecast", ylabel: str = "Giá trị") -> Figure:
    """Train, Test (thực tế) và Forecast của một hoặc nhiều mô hình."""
    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    ax.plot(train.index, train, color=COLOR, lw=1.5, label="Train")
    ax.plot(test.index, test, color="black", lw=1.5, label="Test (thực tế)")
    for (label, series), color in zip(forecasts.items(), PALETTE):
        ax.plot(series.index, series, color=color, lw=1.8, ls="--", label=f"Forecast: {label}")
    ax.axvline(test.index[0], color="gray", ls=":", lw=1)
    ax.legend(frameon=False, ncol=2)
    _style(ax, title, ylabel)
    return fig
