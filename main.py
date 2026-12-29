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
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

from configs.settings import ALPHA, DATA_PROCESSED, FIG_DIR, MAX_D, S, TABLE_DIR, TRAIN_RATIO
from src.analysis.eda import eda_summary
from src.analysis.stationarity import adf_table, find_d
from src.data.loader import load_airpassengers, load_retail
from src.models.base import forecast
from src.models.sarima import NO_SEASON, compare_on_test, compare_sarima_orders, fit_sarima
from src.preprocessing.differencing import difference, difference_both

ADF_COLUMNS = ["series", "adf_statistic", "p_value", "conclusion"]


# TODO: thay save_fig và plot_lines bằng hàm trong src/visualization/plots.py khi T4.1 xong
def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def plot_lines(panels, name):
    """Vẽ mỗi chuỗi trong {tiêu đề: chuỗi} trên một khung, xếp dọc."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.5 * len(panels)), squeeze=False)
    for ax, (title, series) in zip(axes[:, 0], panels.items()):
        ax.plot(series)
        ax.set_title(title)
    save_fig(fig, name)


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
    plot_lines({"Doanh số bán lẻ theo tháng": retail}, "retail_series.png")
    return retail


def stage_2_stationarity(retail):
    print("\n=== GIAI ĐOẠN 2: ADF & SAI PHÂN (Bài 2, 3) ===")
    d = find_d(retail, ALPHA, MAX_D)
    panels = {"Chuỗi gốc": retail}
    for order in range(1, d + 1):
        panels[f"Sai phân bậc {order}"] = difference(retail, order)

    table = adf_table(panels, ALPHA)
    print(table[ADF_COLUMNS].round(4).to_string(index=False))
    print(f"d theo ADF: {d}")

    table.to_csv(TABLE_DIR / "adf_results.csv", index=False)
    difference(retail, d).to_csv(DATA_PROCESSED / "retail_stationary.csv")
    plot_lines(panels, "differencing_comparison.png")


def stage_4_sarima():
    print("\n=== GIAI ĐOẠN 4: SARIMA TRÊN AIRPASSENGERS (nâng cao) ===")
    air = load_airpassengers()
    log_air = np.log(air)
    plot_lines(
        {"AirPassengers: chuỗi gốc": air, "AirPassengers: sau khi lấy log": log_air},
        "air_series.png",
    )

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
    n_train = int(len(air) * TRAIN_RATIO)
    train, test = air.iloc[:n_train], air.iloc[n_train:]
    print(f"\nTrain: {len(train)} tháng, Test: {len(test)} tháng")

    stationary = difference_both(np.log(train), 1, 1, S)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    plot_acf(stationary, lags=3 * S, ax=axes[0], title="ACF (log, d=1, D=1)")
    plot_pacf(stationary, lags=3 * S, ax=axes[1], title="PACF (log, d=1, D=1)")
    save_fig(fig, "air_acf_pacf.png")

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

    # Bỏ d + D*s phần dư đầu bị méo do sai phân
    residuals = sarima.result.resid.iloc[1 + S :]
    n_params = sum(sarima.order[::2]) + sum(sarima.seasonal_order[:3:2])
    ljung_box = acorr_ljungbox(residuals, lags=[S, 2 * S], model_df=n_params)
    print(f"\nPhần dư {sarima.name}: mean = {residuals.mean():.4f}")
    print(ljung_box.round(4).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(residuals)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_title("Phần dư SARIMA (thang log)")
    plot_acf(residuals, lags=2 * S, ax=axes[1], title="ACF phần dư")
    save_fig(fig, "sarima_residuals.png")

    comparison = compare_on_test([arima, sarima], test)
    comparison.to_csv(TABLE_DIR / "sarima_vs_arima.csv")
    print("\nSo sánh trên cùng tập test:")
    print(comparison[["MAE", "RMSE", "MAPE (%)"]].round(2).to_string())

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train, color="gray", label="Train")
    ax.plot(test, color="black", linewidth=2, label="Test (thực tế)")
    for model, color in [(arima, "tab:orange"), (sarima, "tab:blue")]:
        ax.plot(forecast(model, len(test), test.index), "--", color=color, label=model.name)
    ax.set_title("AirPassengers: dự báo ARIMA và SARIMA")
    ax.set_ylabel("Hành khách (nghìn)")
    ax.legend()
    save_fig(fig, "sarima_vs_arima.png")


def main():
    # Terminal Windows có thể không mặc định dùng UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=FutureWarning, module="src")
    for folder in (FIG_DIR, TABLE_DIR, DATA_PROCESSED):
        folder.mkdir(parents=True, exist_ok=True)

    retail = stage_1_eda()
    stage_2_stationarity(retail)
    stage_4_sarima()
    print(f"\nĐã lưu hình vào {FIG_DIR}\nĐã lưu bảng vào {TABLE_DIR}")


if __name__ == "__main__":
    main()
