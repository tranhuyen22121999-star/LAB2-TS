"""
test_loader.py - Kiểm thử tải dữ liệu (src/data/loader.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 1)
====================================================================================
Các nhóm kiểm thử:
1. Index là DatetimeIndex tần suất tháng (MS) cho cả hai dataset.
2. Số quan sát và giá trị được giữ nguyên khi đọc.
3. Không phụ thuộc tên cột (a10.csv dùng date,value; AirPassengers dùng Month,Passengers).
4. Dữ liệu được sắp xếp theo thời gian và không có giá trị thiếu.
"""
