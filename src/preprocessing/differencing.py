"""
differencing.py - Sai phân thường và sai phân mùa vụ
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 3 và bài nâng cao)
====================================================================================
Đề bài yêu cầu sai phân bậc 1 để làm dừng chuỗi và (bài nâng cao) sai phân mùa vụ:
1. difference(y, d): sai phân thường bậc d, y_t - y_(t-1), loại bỏ xu hướng (trend).
   Số lần sai phân dừng được chính là tham số d của ARIMA(p,d,q).
2. seasonal_difference(y, s, D): sai phân mùa vụ, y_t - y_(t-s), loại bỏ mùa vụ chu kỳ s.
   Với dữ liệu tháng s = 12, D = 1 (tham số D của SARIMA).
3. difference_both: kết hợp d và D, dùng cho SARIMA (gợi ý đề: d = 1, D = 1).
Lưu ý: sai phân làm mất d + D*s quan sát đầu; hàm trả về chuỗi đã bỏ NaN, không sửa chuỗi gốc.
"""
