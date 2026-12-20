"""
loader.py - Tải dữ liệu chuỗi thời gian
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 1)
====================================================================================
Đề bài yêu cầu "Load dữ liệu" và "Chuyển date thành index thời gian":
1. load_retail: Dataset 1 - Monthly Retail Sales (a10.csv), dùng cho Bài 1 đến Bài 5.
2. load_airpassengers: Dataset 2 - AirPassengers (144 quan sát, 1949-1960), dùng cho SARIMA.
3. Cả hai hàm: đọc 2 cột đầu (ngày, giá trị), chuyển cột ngày sang datetime, đặt làm
   index, ép tần suất tháng (asfreq("MS")) để ADF, sai phân, ARIMA/SARIMA hoạt động đúng.
4. Nếu chưa có file trong data/raw/, tự tải từ link của đề (cần Internet).
Lưu ý: nên chạy head() kiểm tra nguồn và ý nghĩa cột trước khi viết nhận xét trong báo cáo.
"""
