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
