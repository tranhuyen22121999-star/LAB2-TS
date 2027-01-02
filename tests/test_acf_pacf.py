"""
test_acf_pacf.py - Kiểm thử ACF/PACF và gợi ý (p, q) (src/analysis/acf_pacf.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 4)
====================================================================================
Các nhóm kiểm thử:
1. find_cutoff: xác định đúng lag cắt cụt trên mảng ACF/PACF dựng sẵn (không cần mô hình).
2. conf_bound: ngưỡng 95% đúng công thức 1.96/sqrt(n).
3. compute_acf_pacf: đúng kích thước, ACF lag 0 bằng 1.
4. suggest_pq trên AR(1): PACF cắt cụt sau lag 1 nên p = 1.
"""

import matplotlib

matplotlib.use("Agg")  # không mở cửa sổ đồ họa khi chạy test

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.analysis.acf_pacf import (
    compute_acf_pacf,
    conf_bound,
    find_cutoff,
    plot_acf_pacf,
    suggest_pq,
)


# ---------- 1. find_cutoff trên mảng dựng sẵn ----------
def test_find_cutoff_basic():
    values = [1.0, 0.8, 0.5, 0.3, 0.05, 0.02, 0.01]
    assert find_cutoff(values, bound=0.2) == 3


def test_find_cutoff_ignores_lag0():
    # lag 0 luôn bằng 1 nhưng không được tính; lag 1 nằm trong vùng tin cậy -> cắt cụt ở 0
    assert find_cutoff([1.0, 0.05, 0.4, 0.5], bound=0.2) == 0


def test_find_cutoff_uses_absolute_value():
    assert find_cutoff([1.0, -0.6, -0.4, 0.1, 0.0], bound=0.2) == 2


def test_find_cutoff_all_significant_returns_last_lag():
    assert find_cutoff([1.0, 0.9, 0.8, 0.7], bound=0.2) == 3


def test_find_cutoff_requires_at_least_two_values():
    with pytest.raises(ValueError):
        find_cutoff([1.0], bound=0.2)


# ---------- 2. conf_bound ----------
def test_conf_bound_formula():
    assert conf_bound(100) == pytest.approx(1.96 / np.sqrt(100), rel=1e-3)
    assert conf_bound(144) == pytest.approx(1.96 / 12, rel=1e-3)


def test_conf_bound_decreases_with_n():
    assert conf_bound(400) < conf_bound(100)


def test_conf_bound_rejects_tiny_n():
    with pytest.raises(ValueError):
        conf_bound(1)


# ---------- 3. compute_acf_pacf ----------
def test_compute_size_and_lag0(ar1_series):
    table = compute_acf_pacf(ar1_series, nlags=40)
    assert len(table) == 41
    assert list(table.index) == list(range(41))
    assert table.loc[0, "acf"] == pytest.approx(1.0)
    assert table.loc[0, "pacf"] == pytest.approx(1.0)
    assert table.attrs["n"] == len(ar1_series)


def test_compute_values_within_unit_interval(ar1_series):
    table = compute_acf_pacf(ar1_series, nlags=30)
    assert table[["acf", "pacf"]].abs().max().max() <= 1.0 + 1e-8


def test_compute_ar1_has_positive_lag1(ar1_series):
    table = compute_acf_pacf(ar1_series, nlags=30)
    assert table.loc[1, "acf"] > 0.5      # phi = 0.7


def test_compute_rejects_too_short(random_walk):
    with pytest.raises(ValueError):
        compute_acf_pacf(random_walk.iloc[:50], nlags=40)


def test_compute_rejects_missing(ar1_series):
    bad = ar1_series.copy()
    bad.iloc[3] = np.nan
    with pytest.raises(ValueError):
        compute_acf_pacf(bad, nlags=20)


def test_compute_rejects_non_series():
    with pytest.raises(TypeError):
        compute_acf_pacf([1.0, 2.0, 3.0])


def test_compute_does_not_modify_input(ar1_series):
    before = ar1_series.copy()
    compute_acf_pacf(ar1_series, nlags=20)
    pd.testing.assert_series_equal(ar1_series, before)


# ---------- 4. suggest_pq ----------
def test_suggest_pq_ar1_gives_p_equal_1(ar1_series):
    table = compute_acf_pacf(ar1_series, nlags=30)
    bound = conf_bound(table.attrs["n"])
    suggestion = suggest_pq(table["acf"], table["pacf"], bound)
    assert suggestion["p"] == 1
    assert suggestion["q"] == 0
    assert suggestion["pacf_pattern"] == "cắt cụt"
    assert suggestion["model_type"] == "AR(1)"


def test_suggest_pq_ma1_from_constructed_arrays():
    acf_values = [1.0, 0.6] + [0.02] * 20       # ACF cắt cụt sau lag 1
    pacf_values = [1.0, 0.5, -0.3, 0.25, -0.2, 0.2, -0.18, 0.16] + [0.15, 0.1, 0.08] * 4 + [0.05] * 2
    result = suggest_pq(acf_values, pacf_values, bound=0.1, period=None)
    assert result["acf_pattern"] == "cắt cụt"
    assert (result["p"], result["q"]) == (0, 1)


def test_suggest_pq_both_decaying_gives_arma_candidates():
    decaying = [1.0] + [0.9 ** k for k in range(1, 30)]
    result = suggest_pq(decaying, decaying, bound=0.1, max_order=3, period=None)
    assert result["model_type"] == "ARMA(p, q)"
    assert result["candidates"] == [(1, 1), (2, 1)]


def test_suggest_pq_white_noise_has_no_structure():
    flat = [1.0] + [0.01] * 30
    result = suggest_pq(flat, flat, bound=0.2)
    assert (result["p"], result["q"]) == (0, 0)
    assert result["candidates"] == [(0, 0)]


def test_suggest_pq_returns_all_fields(ar1_series):
    table = compute_acf_pacf(ar1_series, nlags=30)
    result = suggest_pq(table["acf"], table["pacf"], conf_bound(table.attrs["n"]))
    expected = {"p", "q", "p_cutoff", "q_cutoff", "acf_pattern", "pacf_pattern", "model_type", "candidates", "note"}
    assert expected <= set(result)


# ---------- Hàm vẽ ----------
def test_plot_returns_figure_with_two_axes(ar1_series):
    fig = plot_acf_pacf(ar1_series, nlags=30)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    plt.close(fig)
