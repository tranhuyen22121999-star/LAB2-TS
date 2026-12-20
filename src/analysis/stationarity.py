"""
stationarity.py - Kiểm định tính dừng bằng ADF và xác định d
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 2 và Bài 3)
====================================================================================
Đề bài yêu cầu thực hiện và diễn giải kiểm định ADF, xác định tham số d của ARIMA:
1. ADF (Augmented Dickey-Fuller):
   - H0: chuỗi có nghiệm đơn vị (unit root), tức KHÔNG dừng.
   - H1: chuỗi dừng.
   - p-value < alpha (0.05): bác bỏ H0, kết luận chuỗi dừng; ngược lại không dừng.
   - So sánh ADF statistic với giá trị tới hạn (1%, 5%, 10%): statistic càng âm càng dừng.
2. adf_test: trả về ADF statistic, p-value, số lag, số quan sát, critical values, kết luận.
3. interpret_adf: câu kết luận "Dừng / Không dừng" để dán vào báo cáo.
4. find_d: sai phân lặp lại và kiểm định lại đến khi chuỗi dừng -> d trong ARIMA(p,d,q).
5. adf_table: gộp kết quả ADF của chuỗi gốc và chuỗi sau sai phân thành một bảng.
"""
