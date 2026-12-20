"""
test_acf_pacf.py - Kiểm thử ACF/PACF và gợi ý (p, q) (src/analysis/acf_pacf.py)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 4)
====================================================================================
Các nhóm kiểm thử:
1. find_cutoff: xác định đúng lag cắt cụt trên mảng ACF/PACF dựng sẵn (không cần mô hình).
2. conf_bound: ngưỡng 95% đúng công thức 1.96/sqrt(n).
3. compute_acf_pacf: đúng kích thước, ACF lag 0 bằng 1.
4. suggest_pq trên AR(1): PACF cắt cụt sau lag 1 nên p = 1.
"""
