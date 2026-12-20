"""
sarima.py - Thiết lập, fit SARIMA
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - bài nâng cao)
====================================================================================
Đề bài nâng cao yêu cầu fit SARIMA trên Dataset 2 (AirPassengers) và so sánh với ARIMA:
1. SARIMA(p,d,q)(P,D,Q)s:
   - (p,d,q): phần không mùa vụ, giống ARIMA.
   - (P,D,Q): phần mùa vụ; D là số lần sai phân mùa vụ; s = 12 với dữ liệu tháng.
   - Gợi ý đề: s = 12, d = 1 (loại trend), D = 1 (loại mùa vụ); (p,q,P,Q) đọc từ ACF/PACF
     của chuỗi đã sai phân thường + mùa vụ (lag 12, 24 cho phần mùa vụ).
2. fit_sarima: fit trên train, trả về ModelFit (AIC, BIC, hội tụ) cùng định dạng với ARIMA
   để dùng chung forecast(), residual_summary() và compare_models().
3. Dùng enforce_stationarity=False và enforce_invertibility=False để việc fit ổn định hơn.
"""
