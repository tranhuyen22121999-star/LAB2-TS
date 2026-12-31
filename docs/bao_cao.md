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

### Đánh giá trên tập test

Tập test gồm 41 tháng cuối (02/2005 - 06/2008). Hai mô hình có AIC thấp nhất trên train (d = 2, p và q từ 0 đến 2) được đánh giá:

| Mô hình | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| ARIMA(0, 2, 2) | 3.10 | 3.76 | 17.92% |
| ARIMA(2, 2, 1) | 3.64 | 4.30 | 21.51% |

ARIMA(0, 2, 2) tốt hơn ở cả ba chỉ số.

- **Bám sát xu hướng:** dự báo đi theo hướng tăng chung nhưng gần như là đường thẳng, không tái hiện được các đỉnh và đáy hằng năm.
- **Sai lệch lớn nhất:** tháng 02/2006, thực tế 12.54, ARIMA(0, 2, 2) dự báo 20.21 (cao hơn 7.68). Đây là đáy mùa vụ mà mô hình không mùa vụ không dự báo được.
- **Chỉ số nhạy với outlier nhất:** RMSE, do sai số được bình phương. MAPE cũng nhạy khi giá trị thực gần 0.
- **Ý nghĩa RMSE:** RMSE cùng đơn vị với dữ liệu, càng nhỏ càng tốt khi so trên cùng tập test. RMSE 3.76 cao hơn MAE 3.10 cho thấy sai số không đều, một số tháng sai nhiều hơn hẳn.
- **Lưu ý:** MAPE gần 18% và thiếu mùa vụ cho thấy ARIMA thường chưa phù hợp với A10; hướng cải thiện là thử SARIMA với s = 12.

![Dự báo ARIMA trên tập test](../results/figures/arima_forecast.png)

## 6. Bài nâng cao: SARIMA trên AirPassengers

Dataset AirPassengers gồm 144 tháng (01/1949 - 12/1960). Chuỗi có xu hướng tăng, mùa vụ 12 tháng và biên độ lớn dần, nên mô hình được fit trên log rồi đổi dự báo về thang gốc.

### ADF và sai phân

| Chuỗi | ADF statistic | p-value | Kết luận |
|---|---:|---:|---|
| Chuỗi gốc | 0.8154 | 0.9919 | Không dừng |
| log | -1.7170 | 0.4224 | Không dừng |
| log, d = 1 | -2.7171 | 0.0711 | Không dừng |
| log, d = 1, D = 1, s = 12 | -4.4433 | 0.0002 | Dừng |

Chọn **d = 1, D = 1, s = 12**.

### Chọn (p, q, P, Q)

Chia train 115 tháng, test 29 tháng (08/1958 - 12/1960). ACF/PACF chỉ tính trên train: đỉnh âm ở lag 1 gợi ý q = 1 hoặc p = 1; đỉnh âm ở lag 12 của ACF gợi ý Q = 1. Trong 9 bậc ứng viên, **SARIMA(0,1,1)(0,1,1)₁₂** có AIC (-372.17) và BIC (-364.30) thấp nhất; SARIMA(1,1,0)(0,1,1)₁₂ gần tương đương (AIC -371.87).

Phần dư có mean 0.0008; Ljung-Box p = 0.76 (lag 12) và 0.66 (lag 24), phù hợp với white noise.

![ACF/PACF sau sai phân](../results/figures/air_acf_pacf.png)

### So sánh với ARIMA trên cùng tập test

| Mô hình (fit trên log) | MAE | RMSE | MAPE | AIC | BIC |
|---|---:|---:|---:|---:|---:|
| ARIMA(2, 1, 1) | 61.27 | 83.70 | 12.99% | -194.35 | -183.47 |
| SARIMA(0,1,1)(0,1,1)₁₂ | 12.95 | 16.16 | 2.89% | -323.75 | -316.32 |

SARIMA phù hợp hơn: RMSE giảm khoảng 81% vì sai phân mùa vụ và MA mùa vụ giúp lặp lại được hình dạng chu kỳ năm, còn ARIMA bỏ lỡ các đỉnh mùa hè. Sai lệch lớn nhất của SARIMA ở tháng 07/1960 (thực tế 622, dự báo 589.9).

Không dùng AIC/BIC để kết luận giữa hai mô hình này vì D khác nhau, likelihood được tính trên dữ liệu sai phân khác nhau. Kết luận dựa trên sai số tập test. Hạn chế: chỉ một lần chia train/test, và ARIMA đối chứng chỉ được chọn trong ba bậc nhỏ.

![Dự báo ARIMA và SARIMA](../results/figures/sarima_vs_arima.png)


## 7. Kết luận
- Mô hình tốt nhất, hạn chế, hướng cải thiện: ...
