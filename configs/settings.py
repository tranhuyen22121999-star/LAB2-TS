"""
settings.py - Cấu hình chung cho toàn bộ Lab 2
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - mọi bài)
====================================================================================
Gom hằng số vào một nơi để notebook, src/ và main.py dùng chung, không "hard-code":
1. Đường dẫn và nguồn dữ liệu:
   - RETAIL_PATH (Dataset 1: Monthly Retail Sales, a10.csv) cho Bài 1 đến Bài 5.
   - AIR_PATH (Dataset 2: AirPassengers, 144 quan sát) cho bài nâng cao SARIMA.
   - RETAIL_URL, AIR_URL: link tải dữ liệu theo đề (loader tự tải nếu thiếu file).
   - FIG_DIR, TABLE_DIR, DATA_PROCESSED: nơi lưu hình, bảng và dữ liệu đã xử lý.
2. Tham số theo đề bài:
   - ALPHA = 0.05: mức ý nghĩa cho ADF và Ljung-Box.
   - N_LAGS = 40: số lag khi vẽ ACF/PACF (Bài 4).
   - TRAIN_RATIO = 0.8: chia train 80% - test 20%, giữ thứ tự thời gian (Bài 5).
   - ARIMA_CANDIDATES: các mô hình ví dụ của đề, ARIMA(1,1,1) và ARIMA(2,1,1).
   - S = 12, SARIMA_ORDER, SEASONAL_ORDER: d=1 (loại trend), D=1 (loại mùa vụ) (bài nâng cao).
3. Tham số kỹ thuật: SEED, MAX_D (số lần sai phân tối đa khi tìm d), WINDOW (rolling).
"""
