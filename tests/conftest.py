"""
conftest.py - Fixture dùng chung cho bộ test
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - mọi bài)
====================================================================================
Các test không phụ thuộc đường dẫn file hay Internet, nên dùng dữ liệu tự sinh có cấu trúc đã biết:
1. sample_series: 144 tháng, xu hướng tăng + mùa vụ chu kỳ 12 + nhiễu (giống AirPassengers).
2. random_walk: bước ngẫu nhiên (có nghiệm đơn vị) -> không dừng, sai phân bậc 1 thì dừng (d = 1).
3. white_noise_series: nhiễu trắng -> dừng.
4. ar1_series: quá trình AR(1) với phi = 0.7 -> dừng, PACF cắt cụt sau lag 1.
Tất cả dùng seed cố định để kết quả luôn tái lập.
"""
