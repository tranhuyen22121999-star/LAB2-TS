"""
test_stationarity.py - Kiểm thử ADF và xác định d (src/analysis/stationarity.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 2 và Bài 3)
====================================================================================
Các nhóm kiểm thử dựa trên chuỗi có tính chất đã biết:
1. Cấu trúc kết quả: có ADF statistic, p-value, critical values, cờ is_stationary.
2. Bước ngẫu nhiên (random walk) -> không dừng; nhiễu trắng và AR(1) -> dừng.
3. Sai phân bậc 1 của random walk là nhiễu trắng -> find_d trả về d = 1.
4. Chuỗi đã dừng thì find_d trả về d = 0.
5. interpret_adf kết luận đúng "Dừng" / "Không dừng" theo p-value và alpha.
"""
from src.analysis.stationarity import (
    adf_test,
    interpret_adf,
    find_d,
    adf_table
)


def test_adf_structure(white_noise_series):
    result = adf_test(white_noise_series)

    assert "adf_statistic" in result
    assert "p_value" in result
    assert "critical_values" in result
    assert "is_stationary" in result


def test_random_walk(random_walk):
    assert not adf_test(random_walk)["is_stationary"]


def test_white_noise(white_noise_series):
    assert adf_test(white_noise_series)["is_stationary"]


def test_ar1(ar1_series):
    assert adf_test(ar1_series)["is_stationary"]


def test_find_d_random_walk(random_walk):
    assert find_d(random_walk) == 1


def test_find_d_stationary(white_noise_series):
    assert find_d(white_noise_series) == 0


def test_interpret_adf():
    assert interpret_adf(0.01) == "Dừng"
    assert interpret_adf(0.10) == "Không dừng"
    assert interpret_adf(0.05) == "Không dừng"


def test_adf_table(random_walk, white_noise_series):
    table = adf_table({
        "Random walk": random_walk,
        "White noise": white_noise_series
    })

    assert len(table) == 2
    assert "p_value" in table.columns
    assert "conclusion" in table.columns