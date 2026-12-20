"""
acf_pacf.py - Phân tích ACF/PACF để đề xuất (p, q)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 4)
====================================================================================
Đề bài yêu cầu vẽ ACF/PACF của chuỗi ĐÃ DỪNG, xác định điểm cắt cụt và đề xuất (p, d, q):
1. Quy tắc nhận diện (chuỗi đã dừng):
   - PACF cắt cụt sau lag p và ACF giảm dần -> AR(p).
   - ACF cắt cụt sau lag q và PACF giảm dần -> MA(q).
   - Cả hai giảm dần -> ARMA(p, q), thử các mô hình nhỏ như (1,1), (2,1).
2. compute_acf_pacf: tính ACF, PACF đến N_LAGS lag.
3. conf_bound: ngưỡng tin cậy 95% (1.96/sqrt(n)) để xác định lag có ý nghĩa.
4. find_cutoff: lag cuối cùng có ý nghĩa trước khi giá trị đầu tiên rơi vào vùng tin cậy.
5. suggest_pq: gợi ý p (từ PACF) và q (từ ACF). Chỉ là điểm xuất phát, cần đối chiếu
   với biểu đồ và so sánh AIC/BIC; các đỉnh mùa vụ (lag 12, 24) thuộc phần SARIMA.
"""
