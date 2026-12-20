"""
arima.py - Thiết lập, fit và dự báo ARIMA
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5, bước 2 và 4)
====================================================================================
Đề bài yêu cầu đề xuất 1-2 mô hình ARIMA từ ACF/PACF, fit trên tập train, ghi AIC/BIC, dự báo test:
1. ARIMA(p, d, q):
   - p: bậc tự hồi quy AR (số lag của chính chuỗi, đọc từ PACF).
   - d: số lần sai phân để chuỗi dừng (từ ADF).
   - q: bậc trung bình trượt MA (số lag của sai số, đọc từ ACF).
2. ModelFit: gói kết quả gồm tên, (p,d,q), AIC, BIC và cờ hội tụ (trả lời câu "Mô hình có
   hội tụ không?").
3. fit_arima: fit trên train. compare_orders: fit nhiều bậc và lập bảng AIC/BIC
   (AIC/BIC càng thấp càng tốt, BIC phạt mô hình phức tạp mạnh hơn).
4. forecast: dự báo `steps` bước, có thể gán index của tập test để so sánh trực tiếp.
"""
