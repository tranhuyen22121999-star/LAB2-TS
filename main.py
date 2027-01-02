"""
main.py - Entry point điều phối toàn bộ pipeline Lab 2
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - toàn bộ đề)
====================================================================================
Quy trình thực thi gồm 4 giai đoạn, ứng với 5 bài tập và bài nâng cao của đề:

GIAI ĐOẠN 1: DATA LOADING & EDA (TẢI & KHÁM PHÁ DỮ LIỆU) - Bài 1
  - Bước 1.1: Khởi tạo thư mục kết quả, nạp Dataset 1 (Monthly Retail Sales).
  - Bước 1.2: Chuyển date thành index thời gian, thống kê mô tả, vẽ chuỗi thời gian.
  - Bước 1.3: Chỉ số xu hướng và mùa vụ, gợi ý nhận xét 3 câu hỏi của Bài 1.

GIAI ĐOẠN 2: STATIONARITY & ORDER SELECTION (TÍNH DỪNG & CHỌN BẬC) - Bài 2, 3, 4
  - Bước 2.1: Kiểm định ADF trên chuỗi gốc (statistic, p-value, kết luận).
  - Bước 2.2: Sai phân bậc 1, vẽ lại, ADF lần 2, xác định d.
  - Bước 2.3: Vẽ ACF/PACF của chuỗi đã dừng, tìm điểm cắt cụt, đề xuất (p, d, q).

GIAI ĐOẠN 3: ARIMA MODELING & EVALUATION (MÔ HÌNH ARIMA & ĐÁNH GIÁ) - Bài 5
  - Bước 3.1: Chia train 80% - test 20%, giữ thứ tự thời gian.
  - Bước 3.2: Fit 1-2 mô hình ARIMA trên train, ghi AIC/BIC, kiểm tra hội tụ.
  - Bước 3.3: Chẩn đoán phần dư (residuals, ACF residuals, Ljung-Box).
  - Bước 3.4: Dự báo trên test, vẽ Train / Test / Forecast.
  - Bước 3.5: Đánh giá bằng MAE, RMSE, MAPE; tìm điểm sai lệch lớn nhất.

GIAI ĐOẠN 4: SARIMA ADVANCED (BÀI NÂNG CAO) - Dataset 2 (AirPassengers)
  - Bước 4.1: Vẽ chuỗi, nhận diện mùa vụ; ADF chuỗi gốc (không dừng).
  - Bước 4.2: Sai phân thường + mùa vụ (d = 1, D = 1, s = 12), ADF lại, ACF/PACF.
  - Bước 4.3: Fit SARIMA, dự báo, đánh giá MAE/RMSE/MAPE.
  - Bước 4.4: So sánh SARIMA với ARIMA trên cùng tập test; lưu bảng và hình vào results/.
"""
import sys
import warnings

import matplotlib

matplotlib.use("Agg")  # chỉ lưu hình ra file, không mở cửa sổ

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import EstimationWarning

from configs.settings import ALPHA, DATA_PROCESSED, FIG_DIR, MAX_D, N_LAGS, S, TABLE_DIR
from src.analysis.acf_pacf import compute_acf_pacf, conf_bound, plot_acf_pacf, suggest_pq
from src.analysis.eda import eda_summary
from src.analysis.stationarity import adf_table, find_d
from src.data.loader import load_airpassengers, load_retail
from src.evaluation.metrics import compare_models, largest_error
from src.models import arima as arima_model
from src.models.base import forecast
from src.models.diagnostics import interpret_residuals, plot_residuals, residual_summary
from src.models.sarima import NO_SEASON, compare_on_test, compare_sarima_orders, fit_sarima
from src.preprocessing.differencing import difference, difference_both
from src.preprocessing.split import train_test_split_ts
from src.visualization.plots import (
    plot_differenced,
    plot_series,
    plot_train_test_forecast,
    save_fig,
)

ADF_COLUMNS = ["series", "adf_statistic", "p_value", "conclusion"]


def save_and_close(fig, name):
    save_fig(fig, name)
    plt.close(fig)


def stage_1_eda():
    print("\n=== GIAI ĐOẠN 1: DỮ LIỆU & EDA (Bài 1) ===")
    retail = load_retail()
    summary = eda_summary(retail)
    profile = summary["seasonal_profile"]

    print(f"Số quan sát: {len(retail)} ({retail.index[0]:%m/%Y} - {retail.index[-1]:%m/%Y})")
    print(summary["statistics"].round(3).to_string())
    print(f"Hệ số xu hướng: {summary['trend_slope']:.4f} mỗi tháng")
    print(
        f"Trung bình cao nhất: tháng {profile['mean'].idxmax()}, "
        f"thấp nhất: tháng {profile['mean'].idxmin()}"
    )

    profile.to_csv(TABLE_DIR / "retail_seasonal_profile.csv")
    fig = plot_series(retail, "Doanh số bán lẻ theo tháng", rolling_window=S)
    save_and_close(fig, "retail_series")
    return retail


def stage_2_stationarity(retail):
    print("\n=== GIAI ĐOẠN 2: ADF, SAI PHÂN & ACF/PACF (Bài 2, 3, 4) ===")
    d = find_d(retail, ALPHA, MAX_D)
    differenced = {f"Sai phân bậc {i}": difference(retail, i) for i in range(1, d + 1)}
    table = adf_table({"Chuỗi gốc": retail, **differenced}, ALPHA)
    print(table[ADF_COLUMNS].round(4).to_string(index=False))
    print(f"d theo ADF: {d}")

    table.to_csv(TABLE_DIR / "adf_results.csv", index=False)
    difference(retail, d).to_csv(DATA_PROCESSED / "retail_stationary.csv")
    save_and_close(plot_differenced(retail, differenced), "differencing_comparison")

    # ACF/PACF chỉ tính trên train để tập test không ảnh hưởng đến việc chọn bậc
    train, test = train_test_split_ts(retail)
    stationary = difference(train, d)
    acf_table = compute_acf_pacf(stationary, N_LAGS)
    bound = conf_bound(acf_table.attrs["n"], ALPHA)
    suggestion = suggest_pq(acf_table["acf"], acf_table["pacf"], bound)
    p, q = suggestion["p"], suggestion["q"]
    print(f"\nACF/PACF trên train, ngưỡng 95%: ±{bound:.3f}")
    print(f"{suggestion['note']} Gợi ý: ARIMA({p}, {d}, {q})")

    acf_table.round(4).to_csv(TABLE_DIR / "acf_pacf_values.csv")
    fig = plot_acf_pacf(stationary, title=f"ACF và PACF của train sau sai phân bậc {d}")
    save_and_close(fig, "acf_pacf_stationary")
    return train, test, (p, d, q)


def stage_3_arima(train, test, suggested_order):
    print("\n=== GIAI ĐOẠN 3: ARIMA (Bài 5) ===")
    print(f"Train: {len(train)} tháng, Test: {len(test)} tháng")

    # Bậc gợi ý từ ACF/PACF và các bậc lân cận
    d = suggested_order[1]
    neighbours = [(0, d, 1), (0, d, 2), (1, d, 1), (2, d, 1), (1, d, 2)]
    orders = arima_model.compare_orders(train, dict.fromkeys([suggested_order, *neighbours]))
    orders.to_csv(TABLE_DIR / "arima_aic_bic.csv", index=False)
    print(orders[["model", "AIC", "BIC", "converged"]].round(2).to_string(index=False))

    best_order = orders.loc[orders["converged"], "order"].iloc[0]
    fitted = arima_model.fit_arima(train, best_order)
    print(f"Chọn theo AIC: {fitted.name}")

    summaries = [residual_summary(fitted, lags=lag) for lag in (10, S)]
    diagnostics = pd.DataFrame(
        [
            {"lag": r["lb_lags"], **r, "white_noise_approx": r["is_white_noise"]}
            for r in summaries
        ]
    )
    diagnostics.to_csv(TABLE_DIR / "arima_residual_summary.csv", index=False)
    print(f"\nChẩn đoán phần dư (lag {S}):\n{interpret_residuals(summaries[-1])}")
    save_and_close(plot_residuals(fitted), "arima_residuals")

    predicted = arima_model.forecast(fitted, len(test), test.index)
    metrics = compare_models(test, {fitted.name: predicted})
    metrics.to_csv(TABLE_DIR / "arima_metrics.csv")
    print("\nĐánh giá trên tập test:")
    print(metrics.round(2).to_string())
    worst = largest_error(test, predicted)
    print(
        f"Sai lệch lớn nhất: {worst['date']:%m/%Y}, "
        f"thực tế {worst['actual']:.2f}, dự báo {worst['predicted']:.2f}"
    )
    save_and_close(
        plot_train_test_forecast(train, test, {fitted.name: predicted}), "arima_forecast"
    )


def stage_4_sarima():
    print("\n=== GIAI ĐOẠN 4: SARIMA TRÊN AIRPASSENGERS (nâng cao) ===")
    air = load_airpassengers()
    log_air = np.log(air)
    save_and_close(plot_differenced(air, {"Sau khi lấy log": log_air}), "air_series")

    adf = adf_table(
        {
            "Chuỗi gốc": air,
            "log": log_air,
            "log, d=1": difference(log_air, 1),
            f"log, d=1, D=1, s={S}": difference_both(log_air, 1, 1, S),
        },
        ALPHA,
    )
    print(adf[ADF_COLUMNS].round(4).to_string(index=False))
    adf.to_csv(TABLE_DIR / "air_adf_results.csv", index=False)

    # Từ đây chỉ dùng train để chọn bậc và fit
    train, test = train_test_split_ts(air)
    print(f"\nTrain: {len(train)} tháng, Test: {len(test)} tháng")

    stationary = difference_both(np.log(train), 1, 1, S)
    fig = plot_acf_pacf(stationary, nlags=3 * S, title="ACF và PACF của log(train), d=1, D=1")
    save_and_close(fig, "air_acf_pacf")

    candidates = [
        ((p, 1, q), (P, 1, Q, S))
        for p, q in [(0, 1), (1, 0), (1, 1)]
        for P, Q in [(0, 1), (1, 0), (1, 1)]
    ]
    orders = compare_sarima_orders(train, candidates, log=True)
    orders.to_csv(TABLE_DIR / "sarima_aic_bic.csv", index=False)
    print("\n3 mô hình SARIMA có AIC thấp nhất:")
    print(orders.head(3).round(2).to_string(index=False))

    best = orders.iloc[0]
    sarima = fit_sarima(train, best["order"], best["seasonal_order"], log=True)
    arima_orders = compare_sarima_orders(
        train, [(order, NO_SEASON) for order in [(1, 1, 1), (2, 1, 1), (2, 1, 2)]], log=True
    )
    arima = fit_sarima(train, arima_orders.iloc[0]["order"], NO_SEASON, log=True)

    residuals = residual_summary(sarima, lags=2 * S)
    print(
        f"\nPhần dư {sarima.name}: mean = {residuals['mean']:.4f}, "
        f"Ljung-Box p = {residuals['lb_pvalue']:.4f} (lag {2 * S}), "
        f"white noise: {residuals['is_white_noise']}"
    )
    save_and_close(plot_residuals(sarima, title="Phần dư SARIMA (thang log)"), "sarima_residuals")

    comparison = compare_on_test([arima, sarima], test)
    comparison.to_csv(TABLE_DIR / "sarima_vs_arima.csv")
    print("\nSo sánh trên cùng tập test:")
    print(comparison[["MAE", "RMSE", "MAPE (%)"]].round(2).to_string())

    forecasts = {m.name: forecast(m, len(test), test.index) for m in (arima, sarima)}
    fig = plot_train_test_forecast(
        train, test, forecasts, "AirPassengers: dự báo ARIMA và SARIMA", "Hành khách (nghìn)"
    )
    save_and_close(fig, "sarima_vs_arima")


def main():
    # Terminal Windows có thể không mặc định dùng UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=EstimationWarning)
    for folder in (FIG_DIR, TABLE_DIR, DATA_PROCESSED):
        folder.mkdir(parents=True, exist_ok=True)

    retail = stage_1_eda()
    train, test, suggested_order = stage_2_stationarity(retail)
    stage_3_arima(train, test, suggested_order)
    stage_4_sarima()
    print(f"\nĐã lưu hình vào {FIG_DIR}\nĐã lưu bảng vào {TABLE_DIR}")


if __name__ == "__main__":
    main()
