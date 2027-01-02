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

Bậc mô hình được chọn chỉ dựa trên **tập train** (80% đầu chuỗi, 163 quan sát) để tránh rò rỉ thông tin từ tập test. Theo ADF trên train, chuỗi sai phân bậc 1 chưa dừng (p = 0.428), chuỗi sai phân bậc 2 thì dừng (p < 0.05). Do đó chọn **d = 2**. ACF và PACF được tính trên chuỗi sai phân bậc 2 (161 quan sát), ngưỡng tin cậy 95% là ±0.154.

| Lag | ACF | PACF |
|---:|---:|---:|
| 1 | -0.592 | -0.592 |
| 2 | 0.067 | -0.435 |
| 3 | 0.039 | -0.307 |
| 12 | 0.821 | -0.124 |
| 24 | 0.650 | -0.005 |

![ACF và PACF của chuỗi train sau sai phân bậc 2](../results/figures/acf_pacf_stationary.png)

- **ACF cắt cụt ở lag nào?** Sau lag 1 (chưa xét các đỉnh mùa vụ quanh lag 12, 24, 36).
- **PACF cắt cụt ở lag nào?** Không cắt cụt rõ ở bậc nhỏ; các giá trị giảm dần về độ lớn ở những lag đầu.
- **Mô hình đề xuất:** ACF cắt cụt và PACF giảm dần gợi ý thành phần MA(1), tức **ARIMA(0, 2, 1)**. Đây là điểm xuất phát, cần so sánh AIC/BIC và kiểm tra phần dư với các mô hình lân cận.

**Hạn chế:** sau sai phân bậc 2, phương sai tăng từ 2.54 lên 6.73 và ACF lag 1 âm mạnh (-0.59), gợi ý khả năng sai phân quá mức. ACF tại lag 12 còn rất cao (0.82), cho thấy mùa vụ chưa được xử lý; nên xét SARIMA.
## 5. ARIMA: Fit, chẩn đoán, dự báo và đánh giá (Bài 5)

### 5.1. Chia Train/Test và thiết lập mô hình

Dataset A10 có **204 quan sát theo tháng**, từ `1991-07-01` đến `2008-06-01`. Dữ liệu được chia theo đúng thứ tự thời gian, không shuffle, với tỷ lệ 80% Train và 20% Test:

- **Tập Train:** 163 quan sát, từ `1991-07-01` đến `2005-01-01`, chiếm 80% dữ liệu. Tập này được sử dụng để kiểm định tính dừng, lựa chọn bậc mô hình và ước lượng tham số.
- **Tập Test:** 41 quan sát, từ `2005-02-01` đến `2008-06-01`, chiếm 20% dữ liệu. Tập này được giữ riêng để đánh giá khả năng dự báo trên dữ liệu chưa được mô hình quan sát.

Không shuffle dữ liệu chuỗi thời gian vì các quan sát có mối quan hệ với nhau theo thứ tự thời gian, bao gồm xu hướng, mùa vụ và tự tương quan. Việc xáo trộn có thể phá vỡ cấu trúc này, đồng thời gây rò rỉ thông tin tương lai (*data leakage*) vào quá trình huấn luyện. Test set đóng vai trò mô phỏng giai đoạn tương lai chưa biết, giúp đánh giá khách quan khả năng dự báo ngoài mẫu (*out-of-sample*) của mô hình.

Theo kết quả kiểm định ADF trên tập Train, chuỗi gốc có p-value = `0.998907` và chuỗi sai phân bậc 1 có p-value = `0.427986`, đều lớn hơn 0.05 nên chưa đạt tính dừng. Sau khi sai phân bậc 2, p-value giảm xuống `0.000000`, nhỏ hơn 0.05. Vì vậy, bậc sai phân được lựa chọn là **d = 2**.

Notebook 04 đề xuất ARIMA(0, 2, 1) từ ACF/PACF. Mô hình này và các mô hình lân cận, tổng cộng năm cấu hình ARIMA ứng viên được thiết lập và fit trên tập Train. Kết quả so sánh như sau:

| Mô hình | AIC | BIC | Hội tụ |
|---|---:|---:|:---:|
| ARIMA(0, 2, 2) | 590.32 | 599.56 | Có |
| ARIMA(2, 2, 1) | 597.03 | 609.35 | Có |
| ARIMA(1, 2, 1) | 601.56 | 610.81 | Có |
| ARIMA(1, 2, 2) | 607.79 | 620.12 | Có |
| ARIMA(0, 2, 1) | 616.35 | 622.51 | Có |

ARIMA(0,2,2) có AIC và BIC thấp nhất trong 5 mô hình nên được chọn. p = 0, d = 2, q = 2. Hệ số `ma.L1 = -1.60` và `ma.L2 = 0.60` đều có ý nghĩa thống kê, nhưng tổng gần -1 cho thấy có thể đã sai phân quá mức. Cả năm mô hình đều hội tụ thành công (`Converged = True`).

### 5.2. Chẩn đoán phần dư (Residual Diagnostics)

Do mô hình sử dụng sai phân bậc 2, hai quan sát residual đầu tiên được loại khỏi phần tổng hợp chẩn đoán. Kết quả được tính trên **161 residuals** còn lại như sau:

| Chỉ tiêu | Giá trị | Diễn giải |
|---|---:|---|
| Mean | 0.1047 | Trung bình phần dư gần 0 |
| Độ lệch chuẩn (Std) | 1.4659 | Mức độ dao động của phần dư |
| Ljung–Box Q (lag 10) | 24.702 | Thống kê kiểm định tự tương quan |
| Ljung–Box p-value (lag 10) | 0.0017 | Nhỏ hơn 0.05, có bằng chứng về tự tương quan |
| Ljung–Box Q (lag 12) | 154.451 | Thống kê kiểm định tự tương quan |
| Ljung–Box p-value (lag 12) | 4.5e-28 | Rất nhỏ, có bằng chứng rõ rệt về tự tương quan |
| ARCH-LM p-value (lag 10) | 0.013 | Nhỏ hơn 0.05, có hiệu ứng ARCH, phương sai phần dư chưa ổn định |

Kết quả cho thấy:

- **Mean residuals = 0.1047**, tương đối gần 0 so với độ lệch chuẩn 1.4659. Điều này cho thấy phần dư không có độ lệch trung bình lớn.
- **Ljung–Box tại lag 10 có p-value = 0.0017 < 0.05** và tại lag 12 có p-value = 4.5e-28 < 0.05. Do đó, bác bỏ giả thuyết không có tự tương quan. Phần dư vẫn còn tự tương quan đáng kể, đặc biệt rất mạnh tại lag 12.
- **ARCH-LM p-value = 0.013 < 0.05:** Có hiệu ứng ARCH, phương sai phần dư chưa ổn định theo thời gian.

Như vậy, **residuals không phải white noise** (`white_noise_approx = False`). Phần dư vừa còn tự tương quan mạnh (đặc biệt ở độ trễ mùa vụ 12), vừa có phương sai chưa ổn định. Do đó, mô hình ARIMA thuần chưa giải thích đầy đủ cấu trúc phụ thuộc theo thời gian của chuỗi.

Nếu residuals còn tự tương quan, có thể điều chỉnh mô hình theo các hướng sau:

- Quan sát ACF/PACF của residuals: tăng bậc AR (`p`) nếu PACF còn các spike đáng kể; tăng bậc MA (`q`) nếu ACF còn các spike đáng kể.
- Do tự tương quan rất mạnh xuất hiện tại độ trễ mùa vụ 12, cần chuyển sang **SARIMA** (`s = 12`) để mô hình hóa thành phần mùa vụ.
- Kiểm tra lại bậc sai phân `d` nhằm tránh sai phân quá mức; với chuỗi có xu hướng và mùa vụ, nên kết hợp sai phân thường và sai phân mùa vụ.
- Cân nhắc áp dụng **biến đổi log** để ổn định phương sai phần dư trước khi lựa chọn mô hình cuối cùng.

![Chẩn đoán phần dư](../results/figures/arima_residuals.png)

### 5.3. Dự báo trên tập Test và phân tích xu hướng

Sau khi lựa chọn ARIMA(0, 2, 2), mô hình được sử dụng để dự báo **41 tháng thuộc tập Test**. Giá trị dự báo được gắn với chỉ mục thời gian của tập Test để bảo đảm so sánh chính xác giữa giá trị dự báo và giá trị thực tế. Biểu đồ thể hiện đồng thời ba thành phần: Train, Test (thực tế) và Forecast.

![Dự báo trên tập Test](../results/figures/arima_forecast.png)

Kết quả phân tích xu hướng trong giai đoạn Test:

| Chỉ tiêu | Giá trị |
|---|---:|
| Độ dốc xu hướng thực tế | +0.2375 đơn vị/tháng |
| Độ dốc xu hướng dự báo | +0.0980 đơn vị/tháng |
| Tương quan giữa thực tế và dự báo | 0.6800 |

Độ dốc của cả chuỗi thực tế và chuỗi dự báo đều dương, cho thấy mô hình **có dự báo cùng chiều tăng với dữ liệu thực tế**. Tuy nhiên, độ dốc dự báo chỉ đạt +0.0980 đơn vị/tháng, thấp hơn đáng kể so với độ dốc thực tế +0.2375 đơn vị/tháng. Hệ số tương quan giữa hai chuỗi đạt 0.6800, thể hiện mối quan hệ cùng chiều tương đối rõ.

Như vậy, mô hình nắm bắt được xu hướng tăng chung nhưng dự báo tăng chậm hơn diễn biến thực tế và không bám được dao động mùa vụ của chuỗi. Điều này cho thấy ARIMA thuần vẫn còn hạn chế khi xử lý những biến động mạnh hoặc thành phần mùa vụ trong dữ liệu.

Sai lệch tuyệt đối lớn nhất trong tập Test là **7.6758**, xảy ra tại thời điểm **2006-02-01**, với các giá trị:

- Giá trị thực tế (Actual): `12.5370`.
- Giá trị dự báo (Forecast): `20.2128`.
- Sai lệch tuyệt đối (Absolute Error): `7.6758`.

Tại thời điểm này, mô hình dự báo cao hơn đáng kể so với giá trị thực tế. Đây là thời điểm có sai số lớn nhất trong 41 quan sát của tập Test, cho thấy mô hình chưa phản ánh tốt những biến động giảm mạnh mang tính mùa vụ của chuỗi.

### 5.4. Đánh giá mô hình bằng MAE, RMSE và MAPE

Kết quả đánh giá trên 41 quan sát của tập Test:

| Chỉ số | Giá trị |
|---|---:|
| MAE | 3.0999 |
| RMSE | 3.7565 |
| MAPE | 17.92% |

Ý nghĩa các chỉ số:

- **MAE (Mean Absolute Error):** Đo sai số tuyệt đối trung bình giữa giá trị dự báo và giá trị thực tế. MAE càng nhỏ thì dự báo càng gần với dữ liệu thực tế.
- **RMSE (Root Mean Squared Error):** Đo căn bậc hai của sai số bình phương trung bình. RMSE có cùng đơn vị với dữ liệu gốc và nhạy với những sai số lớn.
- **MAPE (Mean Absolute Percentage Error):** Đo sai số tuyệt đối trung bình dưới dạng phần trăm, giúp đánh giá mức độ sai lệch tương đối giữa giá trị dự báo và thực tế.

Trong ba chỉ số trên, **RMSE nhạy với outlier nhất** vì các sai số được bình phương trước khi tính trung bình. Do đó, những thời điểm có sai lệch lớn sẽ tác động mạnh hơn đến RMSE so với MAE. MAPE cũng cần được sử dụng thận trọng khi giá trị thực tế bằng 0 hoặc rất gần 0.

Với kết quả **RMSE = 3.7565**, có thể hiểu rằng sai số theo thước đo bình phương trung bình của mô hình vào khoảng 3.76 đơn vị trên thang đo dữ liệu gốc. RMSE càng nhỏ thì dự báo nhìn chung càng chính xác; ngược lại, RMSE lớn cho thấy sai số dự báo đáng kể, đặc biệt khi xuất hiện những thời điểm có độ lệch lớn.

So sánh RMSE = 3.7565 với MAE = 3.0999 cho thấy các sai số lớn có tác động làm tăng RMSE. Tỷ lệ RMSE/MAE = 1.2118 cũng cho thấy thước đo bình phương đang phản ánh tác động của những thời điểm dự báo sai lệch lớn.

MAPE = 17.92% phản ánh mức sai số tuyệt đối theo tỷ lệ phần trăm trung bình của dự báo trên tập Test. Kết quả này cho thấy mô hình vẫn còn hạn chế về độ chính xác và cần được cải thiện để dự báo sát hơn với dữ liệu thực tế.

### 5.5. Kết luận Bài 5

Qua quá trình thử nghiệm năm cấu hình ARIMA, **ARIMA(0, 2, 2)** được lựa chọn vì có AIC = 590.32 và BIC = 599.56 thấp nhất trên tập Train trong nhóm mô hình được so sánh. Cả năm mô hình đều hội tụ thành công; các hệ số `ma.L1 = -1.60` và `ma.L2 = 0.60` đều có ý nghĩa thống kê, tuy nhiên tổng gần -1 cho thấy có thể đã sai phân quá mức.

Kết quả chẩn đoán phần dư cho thấy mean gần 0 (`0.1047`), nhưng kiểm định Ljung–Box tại lag 10 (`p = 0.0017`) và lag 12 (`p = 4.5e-28`) đều nhỏ hơn 0.05, đồng thời kiểm định ARCH-LM cho `p = 0.013 < 0.05`. Điều này chứng tỏ phần dư vẫn còn tự tương quan mạnh, phương sai chưa ổn định và không phải white noise.

Trên tập Test, mô hình dự báo được xu hướng tăng chung nhưng tốc độ tăng dự báo (`0.0980`/tháng) thấp hơn tốc độ tăng thực tế (`0.2375`/tháng) và không bám được dao động mùa vụ. Sai lệch tuyệt đối lớn nhất là 7.6758 tại tháng 02/2006. Các chỉ số đánh giá đạt MAE = 3.0999, RMSE = 3.7565 và MAPE = 17.92%, cho thấy mô hình vẫn còn sai số dự báo đáng kể.

**Nhìn chung, ARIMA(0, 2, 2) là cấu hình có kết quả tốt nhất trong năm mô hình đã thử nghiệm, nhưng chưa đáp ứng tốt yêu cầu mô hình hóa toàn bộ cấu trúc của chuỗi A10.** Ở bước tiếp theo, cần chuyển sang SARIMA (`s = 12`) để xử lý thành phần mùa vụ và thử biến đổi log nhằm ổn định phương sai phần dư.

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
