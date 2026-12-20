"""
test_metrics.py - Kiểm thử chỉ số đánh giá (src/evaluation/metrics.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 5)
====================================================================================
Các nhóm kiểm thử với số liệu tính tay:
1. MAE, RMSE, MAPE đúng giá trị trên ví dụ nhỏ; dự báo hoàn hảo cho sai số bằng 0.
2. RMSE >= MAE (bất đẳng thức luôn đúng).
3. RMSE nhạy với outlier hơn MAE: thêm một sai số rất lớn thì RMSE tăng nhiều hơn MAE.
4. MAPE không lỗi khi giá trị thực bằng 0; độ dài khác nhau phải báo lỗi.
5. compare_models trả về bảng đủ 3 chỉ số; largest_error trả về đúng thời điểm sai lệch lớn nhất.
"""
