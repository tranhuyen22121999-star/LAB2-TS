"""
plots.py - Các hàm vẽ biểu đồ
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 1, 3, 5 và bài nâng cao)
====================================================================================
Gom các hàm vẽ dùng chung cho notebook và báo cáo (mỗi hàm trả về Figure):
1. plot_series: đồ thị chuỗi thời gian, có thể kèm rolling mean/std (Bài 1) để nhận xét
   xu hướng, mùa vụ và khả năng dừng bằng mắt.
2. plot_differenced: so sánh chuỗi gốc và chuỗi sau sai phân (Bài 3).
3. plot_train_test_forecast: Train, Test (thực tế) và Forecast của một hoặc nhiều mô hình
   (Bài 5, bước 4; bài nâng cao khi so sánh ARIMA với SARIMA).
4. save_fig: lưu hình vào results/figures/ để chèn vào báo cáo.
Hình residuals và ACF/PACF nằm ở models/diagnostics.py và analysis/acf_pacf.py.
"""
