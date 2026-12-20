"""
test_differencing_split.py - Kiểm thử sai phân và chia train/test
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 3 và Bài 5)
====================================================================================
Các nhóm kiểm thử (src/preprocessing/differencing.py và split.py):
1. Sai phân bậc d làm mất đúng d quan sát; giá trị bằng y_t - y_(t-1).
2. Sai phân chuỗi xu hướng tuyến tính cho ra chuỗi hằng (loại bỏ trend).
3. Sai phân mùa vụ chu kỳ 12 làm mất 12 quan sát, giá trị bằng y_t - y_(t-12).
4. difference_both (d = 1, D = 1) làm mất 13 quan sát.
5. Chia train/test: tỷ lệ 80/20, giữ thứ tự thời gian, không trùng lặp, ghép lại bằng chuỗi gốc,
   tỷ lệ không hợp lệ phải báo lỗi.
6. Các hàm không làm thay đổi chuỗi gốc.
"""
