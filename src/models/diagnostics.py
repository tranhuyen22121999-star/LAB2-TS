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
