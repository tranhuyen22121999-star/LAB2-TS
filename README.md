# Lab 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA

Đây là **khung dự án chỉ gồm docstring**: mỗi file `.py` mô tả vai trò, yêu cầu theo đề và các hàm cần viết;
các notebook chỉ có phần tiêu đề và câu hỏi cần trả lời. Các thành viên tự triển khai code theo phân công.

## Cấu trúc
- `configs/settings.py`: tham số chung (ALPHA, TRAIN_RATIO, S...)
- `src/`: logic (data, analysis, preprocessing, models, evaluation, visualization)
- `notebooks/`: mỗi bài một notebook, chỉ gọi hàm từ `src/` và viết nhận xét
- `tests/`: kiểm tra phần `src/`
- `main.py`: điều phối toàn bộ pipeline
- `results/`: hình và bảng xuất ra; `docs/bao_cao.md`: báo cáo

## Dữ liệu
- Dataset 1 (Monthly Retail Sales): https://raw.githubusercontent.com/selva86/datasets/master/a10.csv
- Dataset 2 (AirPassengers): https://raw.githubusercontent.com/jbrownlee/Datasets/master/airlinepassengers.csv
Đặt vào `data/raw/` (retail_sales.csv, airpassengers.csv).
