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
