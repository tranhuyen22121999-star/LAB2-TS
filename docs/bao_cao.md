# Báo cáo Lab 2: Kiểm định ADF & ARIMA/SARIMA

## 1. Mô tả dataset và EDA (Bài 1)

Dataset A10 gồm doanh số bán lẻ theo tháng, có 204 quan sát từ tháng 07/1991 đến tháng 06/2008. Dữ liệu gốc được đọc từ `data/raw/a10.csv`, với thời gian làm chỉ mục và tần suất tháng (`MS`). Thống kê mô tả cho thấy giá trị trung bình là 10.694, độ lệch chuẩn 5.957, giá trị nhỏ nhất 2.815 và lớn nhất 29.665 (đơn vị theo dataset).

Đồ thị chuỗi cho thấy xu hướng tăng rõ rệt và mức tăng có vẻ mạnh hơn về cuối giai đoạn. Hệ số dốc tuyến tính ước lượng là khoảng 0.0933 đơn vị mỗi tháng. Dữ liệu cũng có biến động theo chu kỳ năm; thống kê theo tháng trong năm cho thấy trung bình tháng 1 cao nhất (14.172), còn tháng 2 thấp nhất (8.613). Vì trung bình theo tháng cũng chịu ảnh hưởng của xu hướng dài hạn, đây là dấu hiệu mô tả mùa vụ chứ không phải kiểm định riêng về mùa vụ.

Do xu hướng tăng và biến động mùa vụ còn hiện diện, chuỗi gốc có khả năng không dừng. Nhận định trực quan này được kiểm tra bằng ADF ở mục 2.

## 2. Kiểm định ADF trên chuỗi gốc (Bài 2)

Kiểm định Augmented Dickey–Fuller (ADF) được thực hiện với mức ý nghĩa α = 0.05, tự chọn độ trễ theo AIC.

- **H₀:** chuỗi có nghiệm đơn vị, tức không dừng.
- **H₁:** chuỗi dừng.
- **p-value:** nếu nhỏ hơn 0.05 thì bác bỏ H₀; nếu lớn hơn hoặc bằng 0.05 thì chưa đủ bằng chứng bác bỏ H₀.

Với chuỗi gốc, ADF statistic bằng **3.1452**, p-value bằng **1.0000**, độ trễ sử dụng là 15 và số quan sát hiệu dụng trong phép kiểm định là 188. Giá trị tới hạn 5% là **-2.8770**. Vì p-value lớn hơn 0.05 và ADF statistic không nhỏ hơn giá trị tới hạn, không bác bỏ H₀. Kết luận: **chuỗi gốc không dừng**, phù hợp với xu hướng và mùa vụ quan sát được ở mục 1.

## 3. Sai phân và kiểm định lại (Bài 3)

Sai phân thường được áp dụng trên bản sao của chuỗi gốc; mỗi lần sai phân làm giảm một quan sát ở đầu chuỗi. Kết quả ADF được tổng hợp dưới đây:

| Chuỗi | ADF statistic | p-value | Giá trị tới hạn 5% | Kết luận |
|---|---:|---:|---:|---|
| Chuỗi gốc | 3.1452 | 1.0000 | -2.8770 | Không dừng |
| Sai phân bậc 1 | -2.4952 | 0.1167 | -2.8771 | Chưa dừng |
| Sai phân bậc 2 | -10.2923 | 3.54 × 10⁻¹⁸ | -2.8771 | Dừng |

Sau sai phân bậc 1, p-value vẫn lớn hơn 0.05 nên chưa bác bỏ H₀; chuỗi chưa đủ bằng chứng để kết luận dừng. Sau sai phân bậc 2, p-value nhỏ hơn 0.05 và ADF statistic nhỏ hơn giá trị tới hạn 5%, do đó bác bỏ H₀ và kết luận chuỗi đã dừng theo kiểm định ADF.

Theo quy trình ADF với độ trễ tự chọn theo AIC, cần sai phân thường hai lần để đạt tính dừng; do đó kết quả chính thức của bước này là **d = 2**. Chuỗi sau sai phân bậc 2 được lưu tại `data/processed/retail_stationary.csv`.

Tuy nhiên, kết luận d = 2 cần được xem xét thận trọng. Bảng dưới đây kiểm tra độ nhạy của ADF trên chuỗi sai phân bậc 1 khi thay đổi số độ trễ:

| Số độ trễ / cấu hình | ADF statistic | p-value |
|---|---:|---:|
| 15 (autolag AIC) | -2.4952 | 0.1167 |
| 12 | -4.6427 | 0.0001 |
| 11 | -8.3301 | < 0.0001 |
| 5 | -8.4217 | < 0.0001 |
| 0 | -20.6999 | < 0.0001 |

Sai phân bậc 1 vẫn còn tự tương quan mùa vụ ở lag 12 (ACF khoảng 0.76). Phương sai tăng từ khoảng 5.03 sau sai phân bậc 1 lên 13.73 sau bậc 2, trong khi ACF lag 1 sau bậc 2 khoảng -0.635. Các dấu hiệu này gợi ý khả năng sai phân bậc 2 là quá mức và phần mùa vụ chưa được xử lý phù hợp; riêng phương sai tăng hay ACF âm không đủ để kết luận chắc chắn có sai phân thừa. Các bảng kiểm tra độ nhạy và chẩn đoán này có thể tái tạo trong notebook `03_differencing.ipynb`.

Một phép đối chiếu khác là sai phân thường bậc 1 kết hợp sai phân mùa vụ bậc 1 (d = 1, D = 1, s = 12); ADF cho p-value xấp xỉ 0.00006 với độ trễ tự chọn theo AIC. Đây là hướng xử lý mùa vụ cần được đánh giá riêng, không thay đổi kết quả d = 2 của quy trình ADF chính trong mục này.

Vì đề yêu cầu xác định d bằng ADF, báo cáo giữ d = 2 theo cấu hình kiểm định đã dùng (autolag AIC), đồng thời ghi nhận hạn chế trên. Khi chọn mô hình, cần đối chiếu thêm ACF/PACF và chẩn đoán phần dư; với cấu trúc mùa vụ, nên cân nhắc xử lý mùa vụ riêng (D = 1, s = 12) thay vì tăng sai phân thường một cách máy móc. Nếu nhóm đổi cấu hình ADF hoặc chọn d = 1, cần chạy lại các mục ACF/PACF và ARIMA để đảm bảo nhất quán.

![Chuỗi gốc và chuỗi sau sai phân bậc 1, bậc 2](../results/figures/differencing_comparison.png)

## 4. ACF/PACF và đề xuất (p, d, q) (Bài 4)
- ACF cắt cụt ở lag: ...  PACF cắt cụt ở lag: ...
- Mô hình đề xuất ARIMA(p, d, q): ...

## 5. ARIMA: fit, chẩn đoán, dự báo, đánh giá (Bài 5)
- Chia train/test, vì sao không shuffle: ...
- Bảng AIC/BIC, hội tụ: ...
- Chẩn đoán residuals (mean, Ljung-Box), có phải white noise? Nếu còn tự tương quan thì điều chỉnh gì? ...
- Dự báo có bám sát xu hướng không? Sai lệch lớn nhất ở đâu? ...
- MAE, RMSE, MAPE; chỉ số nhạy với outlier nhất; ý nghĩa RMSE: ...

## 6. Bài nâng cao: SARIMA trên AirPassengers
- ADF, sai phân thường + mùa vụ (d = 1, D = 1, s = 12), (p, q, P, Q): ...
- So sánh SARIMA với ARIMA (MAE, RMSE, AIC/BIC): ...

## 7. Kết luận
- Mô hình tốt nhất, hạn chế, hướng cải thiện: ...
