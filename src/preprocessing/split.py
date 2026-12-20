"""
split.py - Chia dữ liệu train/test theo thời gian
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 1)
====================================================================================
Đề bài yêu cầu chia train 80% - test 20% và giữ nguyên thứ tự thời gian (không shuffle):
1. train_test_split_ts: cắt theo vị trí, phần đầu làm train, phần cuối làm test.
2. Vì sao không được shuffle: quan sát chuỗi thời gian phụ thuộc lẫn nhau theo thứ tự;
   xáo trộn làm mất cấu trúc tự tương quan và gây rò rỉ thông tin tương lai vào train.
3. Test set mô phỏng "tương lai chưa biết" để đánh giá khả năng dự báo thật của mô hình,
   không được dùng để chọn tham số hay fit.
"""
