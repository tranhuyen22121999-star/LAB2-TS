"""
eda.py - Khám phá dữ liệu (EDA)
Chuẩn hóa theo yêu cầu đề bài (Bài tập thực hành 2 - Kiểm định ADF & Chuẩn bị mô hình ARIMA/SARIMA - Bài 1)
====================================================================================
Đề bài yêu cầu vẽ chuỗi và trả lời 3 câu hỏi: có xu hướng không, có mùa vụ không, có khả
năng dừng không. Module này cung cấp các chỉ số định lượng hỗ trợ nhận xét bằng mắt:
1. describe_series: thống kê mô tả, số quan sát, số giá trị thiếu, khoảng thời gian, tần suất.
2. trend_slope, relative_trend: độ dốc đường xu hướng tuyến tính (tăng/giảm bao nhiêu
   so với mức trung bình).
3. seasonal_profile, seasonal_amplitude: chỉ số mùa vụ theo tháng (sau khi chia cho
   trung bình trượt 12 tháng) và biên độ dao động mùa vụ.
4. eda_summary: gộp kết quả để điền nhanh vào báo cáo.
Lưu ý: đây chỉ là chỉ số gợi ý. Kết luận "dừng hay không" phải dựa vào kiểm định ADF (Bài 2).
"""
