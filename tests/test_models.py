"""
test_models.py - Kiểm thử mô hình và chẩn đoán phần dư
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 5 và bài nâng cao)
====================================================================================
Các nhóm kiểm thử (src/models/arima.py, sarima.py, diagnostics.py):
1. fit_arima trả về ModelFit có AIC, BIC hữu hạn và cờ hội tụ.
2. compare_orders lập bảng đủ các bậc; forecast trả về đúng số bước và nối tiếp index của train.
3. fit_sarima (s = 12) chạy được trên chuỗi có mùa vụ và dự báo đủ bước, giá trị hữu hạn.
4. residual_summary: đủ các trường; mô hình AR(1) đúng bậc cho residuals không tự tương quan.
5. interpret_residuals: đưa ra gợi ý điều chỉnh khi residuals còn tự tương quan.
"""
