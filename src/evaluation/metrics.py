"""
metrics.py - Chỉ số đánh giá dự báo
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 5 và bài nâng cao)
====================================================================================
Đề bài bắt buộc đánh giá bằng MAE, RMSE, MAPE (và so sánh ARIMA với SARIMA):
1. MAE: trung bình sai số tuyệt đối, cùng đơn vị với dữ liệu, dễ diễn giải.
2. RMSE: căn bậc hai sai số bình phương trung bình; phạt nặng sai số lớn nên NHẠY NHẤT
   với outlier. RMSE lớn hơn nhiều so với MAE cho thấy có vài điểm dự báo sai rất lớn.
3. MAPE: sai số phần trăm trung bình (%), tiện so sánh giữa các chuỗi nhưng không dùng
   được khi giá trị thực bằng 0 hoặc rất nhỏ.
4. compare_models: lập bảng MAE/RMSE/MAPE cho nhiều mô hình (ARIMA, SARIMA...).
5. largest_error: thời điểm có sai lệch lớn nhất (trả lời "sai lệch lớn nhất xảy ra ở đâu?").
"""
