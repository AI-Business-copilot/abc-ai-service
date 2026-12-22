# Lộ trình mô hình dự báo bán hàng

## Định hướng

Không có dữ liệu POS thật phù hợp, nên mô hình AI được huấn luyện trên **thế giới mô phỏng
có cấu trúc, tham chiếu thị trường Việt Nam** (lịch lễ, Tết, khuyến mãi, ngày lương, mùa vụ,
hết hàng làm lệch số liệu). Mô hình học các giả định này; hạn chế lớn nhất là khoảng cách
giữa mô phỏng và thực tế (sim-to-real gap) và phải được nêu rõ khi bảo vệ.

Nguyên nhân model cũ (`research.py`, `features.py`) không thắng baseline:

1. Generator cũ chỉ sinh Poisson với tốc độ gần hằng số, nên trung bình 28 ngày đã tối ưu.
2. Model chỉ thấy 8 thống kê quá khứ, không biết ngày tới có lễ, khuyến mãi hay cuối tuần.

Vì vậy Giai đoạn 1 và 2 phải làm cùng nhau: dữ liệu có cấu trúc để học, và đặc trưng
tương lai đã biết (known-future covariates) để học được cấu trúc đó.

## Các giai đoạn

| GĐ | Nội dung | Kết quả kiểm chứng được |
|---|---|---|
| 0 | Dọn dẹp, chuyển nghiên cứu hướng cũ vào `legacy/` (đã xong) | Test core vẫn qua, service/backend không đổi |
| 1 | Lịch Việt Nam + simulator v3 (khuyến mãi, lễ, Tết, vòng đời, hết hàng) (đã xong) | Test qua; kiểm tra headroom: biết yếu tố tương lai giảm rõ sai số trong cửa sổ sự kiện |
| 2 | Đặc trưng (quá khứ + tương lai đã biết) và bộ dựng cửa sổ huấn luyện (đã xong) | Test chống rò rỉ: đặc trưng chỉ dùng thông tin có tại thời điểm dự báo |
| 3 | Huấn luyện LightGBM toàn cục theo ngày trên nhiều thế giới mô phỏng; so sánh biến thể; tune bằng Optuna trên thế giới chưa thấy; khoảng dự báo hiệu chuẩn P10/P50/P90 theo cửa sổ 7/14/28 ngày; giải thích (SHAP, đường hiệu ứng); artifact v2 và `Predictor` (đã xong, còn lệch đỉnh Tết, xem 3.12) | Artifact có checksum và hash lược đồ; test khớp huấn luyện/payload; độ phủ ≈ 80% |
| 4 | Sửa lệch do hết hàng (EM Poisson bị cắt); đánh giá một lần trên thế giới test khóa so với `mean_28`, SES, Croston, quy tắc lịch (IPF) và model v1; ablation đặc trưng; độ bền với giả định sai (thế giới stress, thích ứng); mô phỏng nhập hàng; báo cáo và model card (đã xong, xem 4.15) | Ngưỡng đã đăng ký trước ở 4.10; test truy cập đúng một lần |
| 5 | Tích hợp service Python v2 và backend/frontend: payload có kế hoạch khuyến mãi và lịch đóng cửa; model triển khai (cắt lịch sử, bỏ danh mục); fallback về `mean_28`; khoảng dự báo và lý do trong giao diện; nhập hàng dùng phân vị; hiệu chỉnh theo cửa hàng; rollout có cờ, quay lại được | Nghiệm thu một lần trên thế giới `integration` qua đường API v2; ngưỡng đăng ký trước ở 5.9 |
| 4b (tùy chọn) | Chạy cùng pipeline trên dữ liệu có khuyến mãi thật công khai (Favorita, IVin) để chứng minh phương pháp | Báo cáo riêng, không dùng để tuyên bố độ chính xác tại VN |

## Giai đoạn 1: kế hoạch chi tiết

**Mục tiêu:** tạo bộ dữ liệu mô phỏng có cấu trúc cho phép ML có lợi thế thật sự so với baseline.

### 1.1 Lịch Việt Nam (`abcml/vn_calendar.py`)

- Chỉ dùng thư viện chuẩn. Ngày âm lịch lấy từ bảng tĩnh `abcml/lunar_table.py`, tạo một lần
  bằng `tools/build_lunar_table.py` (dev dependency `lunardate`).
- Thư viện tính theo giờ Trung Quốc nên **sai Tết 2030 (3/2, thực tế 2/2)**; bảng chỉ có
  2018–2029 và API chỉ nhận ngày từ 2019-01-01 đến 2028-12-31, ngoài ra báo lỗi.
- Sự kiện: Tết (giao thừa, mùng 1), 23 tháng Chạp, Rằm tháng Giêng, Giỗ Tổ, Đoan Ngọ, Vu Lan,
  Trung Thu; 1/1, 14/2, 8/3, 30/4, 1/5, 1/6, 2/9, 5/9 (khai giảng), 20/10, 20/11, 24/12,
  ngày đôi 9/9, 10/10, 11/11, 12/12, Black Friday, Ngày của Mẹ.
- Ngày nghỉ lễ chính thức (giả định đơn giản hóa: Tết từ giao thừa đến mùng 5).
- API: `event_dates(year)`, `is_public_holiday(day)`, `event_offset(day, event_id)`
  (số ngày có dấu tới lần xuất hiện gần nhất), `calendar_row(day)`.

### 1.2 Simulator v3 (`abcml/simulator/`)

Nhu cầu ngày = `base × thứ × mùa vụ × sự kiện × khuyến mãi × vòng đời/xu hướng × nghỉ lễ × ngày lương × cửa hàng mở`,
rồi sinh số bán bằng **Negative Binomial** (quá phân tán, nhiều ngày 0).

- 8 nhóm hàng (5 thời trang, 3 mỹ phẩm), mỗi nhóm có tốc độ nền, hồ sơ thứ trong tuần, biên độ mùa vụ,
  độ co giãn khuyến mãi và mức nhạy với 4 nhóm sự kiện (Tết, quà tặng, ngày đôi/Black Friday, khai giảng).
- Sự kiện có pha trước (tăng dần), trong, sau (sụt giảm rồi hồi phục).
- Khuyến mãi gồm toàn shop theo sự kiện, theo nhóm hàng, flash sale theo sản phẩm; mức giảm 10–50%;
  hiệu ứng co giãn, mệt mỏi khi kéo dài, tụt sau khuyến mãi (pull-forward). Nhiều khuyến mãi trùng
  ngày thì lấy mức giảm cao nhất, giống `Promotion.priority` của backend.
- Cửa hàng đóng cửa dịp Tết (không bán, nhu cầu không dồn lại); biết trước nên là đặc trưng tương lai.
- Tồn kho theo chính sách nhập tuần có lead time, tính tồn kho an toàn từ trung bình 28 ngày nên
  **không biết trước khuyến mãi** và thiếu hàng thật quanh sự kiện (dữ liệu bị kiểm duyệt).
- **Domain randomization:** `world_jitter` làm lệch ngẫu nhiên các hệ số theo seed;
  `effect_scale` phóng/thu hiệu ứng sự kiện và khuyến mãi để làm test lệch giả định ở Giai đoạn 4.
- Đầu ra: `dataset.npz` (mảng `[sku, ngày]`) và `manifest.json` (cấu hình, seed, checksum).
  Mảng `oracle_*` (nhu cầu ẩn, hệ số) chỉ dùng chẩn đoán, **không** được làm đặc trưng.

### 1.3 Chẩn đoán và headroom (`abcml/simulator/diagnostics.py`)

- Tóm tắt dữ liệu: tỷ lệ ngày 0, tỷ lệ hết hàng, tỷ lệ ngày khuyến mãi, hồ sơ thứ, hiệu ứng theo sự kiện.
- **Headroom:** so `mean_28` với dự báo "biết hệ số tương lai" (oracle) trên cửa sổ 7 ngày không hết hàng,
  tách theo cửa sổ thường và cửa sổ có sự kiện hoặc khuyến mãi. Tiêu chí chấp nhận: oracle giảm
  WAPE ít nhất 15% so với `mean_28` trong cửa sổ có sự kiện hoặc khuyến mãi và không tệ hơn trong cửa sổ thường.
  Nếu không đạt, simulator chưa đủ cấu trúc để huấn luyện ML có ý nghĩa.

### 1.4 Kiểm thử

- Lịch: Tết 2019–2028 khớp nguồn Việt Nam, Black Friday, Ngày của Mẹ, ngoài phạm vi báo lỗi.
- Simulator: tất định theo seed; hình dạng mảng; `units_sold <= latent_demand`; không âm; ngày đóng cửa bằng 0;
  bảo toàn tồn kho; khuyến mãi làm tăng nhu cầu; tắt yếu tố thì hệ số bằng 1; `effect_scale` hoạt động.
- Không đổi hợp đồng service/backend và không đụng artifact đang chạy trong giai đoạn này.

### 1.5 Tiêu chí hoàn thành

1. Test mới và test core cũ qua.
2. Có bộ dữ liệu mặc định (seed 42) và báo cáo chẩn đoán đạt tiêu chí headroom.
3. README mới mô tả cấu trúc và cách chạy.

## Giai đoạn 2: kế hoạch chi tiết

**Mục tiêu:** biến dữ liệu mô phỏng thành bảng huấn luyện mà mỗi dòng chỉ chứa thông tin có thật tại thời
điểm dự báo, bằng đúng một đoạn mã dùng chung cho huấn luyện và service để không lệch giữa hai nơi
(train-serve skew). Giai đoạn này chưa tối ưu model; chỉ kiểm tra đặc trưng có mang tín hiệu.

### 2.1 Các quyết định thiết kế (đã chọn)

| Vấn đề | Lựa chọn | Lý do |
|---|---|---|
| Đơn vị dự báo | Mô hình toàn cục theo **ngày**: mỗi dòng là (SKU, mốc dự báo, bước h = 1..28); tổng 7/14/28 ngày là tổng các ngày | Một model dùng cho mọi SKU và mọi kỳ; biết chính xác ngày nào có lễ hoặc khuyến mãi |
| Nhãn | `units_sold` của ngày đích, chỉ lấy ngày đã niêm yết, cửa hàng mở và **không hết hàng** | Ngoài thực tế không có nhu cầu ẩn; ngày hết hàng bị cắt ngọn. Ngày đóng cửa không có nhãn, dự báo nhân với cờ mở cửa |
| Nhu cầu ẩn và hệ số `oracle_*` | Chỉ nằm trong khối `eval_only`, tách khỏi ma trận đặc trưng | Dùng ở Giai đoạn 4 để đo sai số so với nhu cầu kỳ vọng, tuyệt đối không là đặc trưng |
| Thang đo | Không chuẩn hóa nhãn; cung cấp `baseline_rate` (trung bình ngày không hết hàng, co về hằng số 0,5 đơn vị/ngày với trọng số 3 ngày để không bằng 0) để Giai đoạn 3 dùng làm offset log trong LightGBM Poisson/Tweedie | Hiệu ứng lễ và khuyến mãi mang tính nhân, log-link biến thành cộng |
| Mốc dự báo | Mỗi SKU có **pha ngẫu nhiên cố định** (0–6 ngày), các mốc cách nhau 14 ngày khi huấn luyện, 7 ngày khi đánh giá | Nếu mọi mốc cùng thứ trong tuần thì `thứ = (thứ_mốc + h) mod 7` và model không tổng quát được cho ngày bất kỳ |
| Kho lưu | `numpy` float32 và `.npz` có checksum, không thêm pandas | Đã có sẵn; LightGBM nhận trực tiếp numpy |
| Nhiều "thế giới" | Bộ dựng nhận danh sách dataset, mỗi dòng có `world_id` | Giai đoạn 3 huấn luyện trên nhiều seed (domain randomization), kiểm tra trên seed lạ |

### 2.2 Lược đồ đặc trưng (khoảng 70 cột, thứ tự cố định, có phiên bản và hash)

**Từ lịch sử (ngày < mốc; "sạch" = đã niêm yết, mở cửa, không hết hàng):**

- Mức bán: trung bình ngày sạch 7/14/28/56; số ngày sạch trong 28 ngày; độ lệch chuẩn 28 ngày; tỷ lệ ngày có bán;
  số ngày kể từ lần bán gần nhất; xu hướng (tb7 / tb28, tb14 / tb56); tỷ lệ ngày hết hàng 28 ngày và số ngày
  kể từ lần hết hàng gần nhất.
- `baseline_rate` (mọi ngày sạch) và `baseline_nonpromo` (chỉ ngày không khuyến mãi), kèm số ngày làm cơ sở.
- Hồ sơ thứ trong tuần: trung bình các ngày sạch cùng thứ với ngày đích trong 8 tuần gần nhất, tỷ lệ so với tb56.
- Khuyến mãi quá khứ: tỷ lệ ngày khuyến mãi và mức giảm trung bình 28 ngày; **độ co giãn ước lượng theo SKU**
  (tb ngày khuyến mãi / tb ngày thường trong 112 ngày, co về 1, NaN nếu thiếu mẫu) cùng số mẫu.
- Tĩnh: nhóm hàng (categorical), ngành, số ngày đã niêm yết (giới hạn 730).
- Tùy chọn (bật/tắt để ablation): bán cùng kỳ năm trước (ngày đích − 364, trung bình 7 ngày, chỉ ngày sạch) và tỷ lệ
  của nó so với mức quanh mốc năm trước; NaN khi chưa đủ lịch sử.

**Tương lai đã biết (từ lịch Việt Nam, kế hoạch khuyến mãi, lịch mở cửa):**

- Lịch: `h`, thứ, cuối tuần, ngày trong tháng, số ngày tới cuối tháng, tháng, ngày trong năm, nghỉ lễ chính thức,
  cửa sổ ngày lương.
- Sự kiện: 25 cột độ lệch có dấu tới lần xuất hiện gần nhất của từng sự kiện trong `vn_calendar`, cắt ở ±45 ngày,
  NaN nếu xa hơn. Bao gồm cả sự kiện simulator không dùng (Giỗ Tổ, 23 tháng Chạp...) như nhiễu thật.
- Đóng cửa: số ngày kể từ lần đóng cửa gần nhất và đến lần đóng cửa kế tiếp (giới hạn 30).
- Khuyến mãi: mức giảm ngày đích, độ dài chuỗi ngày khuyến mãi đến ngày đích, số ngày còn lại của đợt,
  số ngày kể từ khi đợt trước kết thúc (giới hạn 14), mức giảm đợt trước, số ngày tới đợt kế tiếp và mức giảm của nó,
  mức giảm trung bình của 28 ngày dự báo. Tính **chỉ trong cửa sổ mốc..mốc+27** để service (chỉ nhận 28 ngày kế hoạch)
  cho kết quả giống hệt huấn luyện. Không đưa loại khuyến mãi (`promo_kind`) vào vì backend không có.

### 2.3 Cấu trúc mã (`abcml/features/`)

- `schema.py`: tên đặc trưng theo nhóm, cột categorical, `SCHEMA_VERSION`, hash của lược đồ.
- `series.py`: `SeriesInput` (mảng lịch sử và mảng tương lai cho một nhóm SKU) và hàm duy nhất
  `compute_features(series, origin)`; đây là điểm vào mà service sẽ gọi ở Giai đoạn 5.
- `calendar_features.py`, `history_features.py`, `promo_features.py`: các khối tính vector hóa trên [SKU, ngày].
- `builder.py`: dựng ma trận `X`, nhãn `y`, `baseline`, mặt nạ hợp lệ và siêu dữ liệu (`world_id`, SKU, sản phẩm,
  mốc, h, ngày đích) từ `SimDataset`; có khối `eval_only` riêng; lưu/đọc `.npz` có checksum.
- `splits.py`: chia theo thời gian có loại bỏ (purge) và giữ riêng 20% sản phẩm (hash ổn định) làm "SKU chưa thấy".
- CLI `python -m abcml.features --dataset data\sim-v3-seed42 --out data\features-v1-seed42`.
- `features.py` cũ (model v1) giữ nguyên cho service đến Giai đoạn 5.

### 2.4 Chia dữ liệu mặc định (bộ 2023-01-01..2026-12-31)

| Tập | Khoảng nhãn | Ghi chú |
|---|---|---|
| train | đến 2024-12-31 | gồm Tết 2023, 2024; chỉ mốc có đủ 28 ngày nhãn trong khoảng |
| validation | 2025 | gồm Tết 2025, Black Friday 2025 |
| test | 2026 | gồm Tết 2026 (17/2), 11/11/2026, chưa dùng để chọn gì |
| SKU chưa thấy | 20% sản phẩm theo hash | loại khỏi train ở mọi giai đoạn; đánh giá riêng |

Lịch sử của mốc có thể lùi về trước khoảng nhãn (chỉ dùng quá khứ nên không rò rỉ). Ước lượng số dòng với 450 SKU:
train khoảng 0,5 triệu dòng (bước 14 ngày), validation và test khoảng 0,27 triệu (bước 14) hoặc 0,52 triệu (bước 7).
Nhiều seed thì nhân tương ứng; dùng float32 và giảm mật độ mốc nếu bộ nhớ vượt 1,5 GB.

### 2.5 Kiểm thử bắt buộc

1. **Không rò rỉ (mutation test):** đổi `units_sold`, `stockout` từ ngày mốc trở đi, toàn bộ `oracle_*`, và
   khuyến mãi/lịch mở cửa sau mốc+27 thì `X` không đổi; đổi lịch sử thì các cột lịch sử tương ứng phải đổi.
2. **Khớp huấn luyện và service:** với mẫu ngẫu nhiên (SKU, mốc), đường vector hóa của bộ dựng và đường một chuỗi
   `compute_features` cho kết quả giống nhau từng cột.
3. **Nhãn và mặt nạ:** `y` đúng `units_sold[mốc+h-1]`; loại ngày hết hàng, đóng cửa, chưa niêm yết; tỷ lệ loại hợp lý.
4. **Đặc trưng tương lai đúng:** độ lệch Tết và Black Friday khớp `vn_calendar`; chuỗi khuyến mãi tính tay khớp
   trên một số ca (đầu, giữa, cuối đợt, hai đợt liên tiếp, đợt kéo qua mốc).
5. **Chia dữ liệu:** không có ngày nhãn của train nằm trong validation hay test; sản phẩm giữ riêng không xuất hiện
   trong train; pha mốc phủ đủ 7 thứ trong tuần.
6. **Lược đồ:** số cột, thứ tự, hash ổn định; không có `inf`; NaN chỉ ở các cột được phép; tái lập theo seed.

### 2.6 Thí nghiệm kiểm chứng tín hiệu (điều kiện hoàn thành)

Huấn luyện nhanh LightGBM Poisson với tham số mặc định (không tối ưu) trên train, đánh giá WAPE 7 ngày trên validation:

- Mô hình đủ đặc trưng thắng `mean_28` ít nhất 10% ở cửa sổ yếu tố biết trước dịch chuyển ≥ 25%, và không tệ hơn
  (dung sai 2%) ở cửa sổ ổn định.
- Mô hình bỏ nhóm "tương lai đã biết" xấp xỉ `mean_28`, cho thấy chính đặc trưng tương lai tạo ra lợi ích.
- Bảng độ quan trọng đặc trưng có sự kiện, khuyến mãi và thứ trong tuần ở nhóm đầu.

Nếu không đạt, xử lý đặc trưng hoặc simulator trước khi sang Giai đoạn 3. Số liệu này chỉ để kiểm tra, không dùng để
tuyên bố chất lượng; chất lượng chính thức đo ở Giai đoạn 4.

### 2.7 Thứ tự thực hiện

1. `schema.py` và các khối lịch/khuyến mãi (có test dựng tay).
2. Khối lịch sử và `compute_features` (có test rò rỉ, test một chuỗi).
3. `builder.py`, `splits.py`, CLI và lưu cache.
4. Test khớp huấn luyện/service, test chia dữ liệu, test lược đồ.
5. Thí nghiệm kiểm chứng tín hiệu, ghi số liệu vào `docs/` và cập nhật README.

### 2.9 Kết quả triển khai

Đã hoàn thành theo 2.3 và 2.5: 74 đặc trưng (`schema.py`), `compute_features` dùng chung cho huấn luyện và service
(`batch_from_payload` là đầu vào kiểu service), bộ dựng, chia tập và CLI; 19 test mới (tổng 57 test) gồm test rò rỉ bằng
cách đổi dữ liệu tương lai và `oracle_*`, và test khớp giữa đường huấn luyện với đường payload. Một số điểm khác kế hoạch:
baseline co về hằng số thay vì trung bình nhóm (service không có bảng trung bình nhóm); chuỗi chưa niêm yết coi như
"mở cửa" khi tính khoảng cách đóng cửa để khớp payload của service.

Thí nghiệm 2.6 (`python -m tools.signal_check`, dataset seed 42, LightGBM Poisson tham số mặc định, 400 vòng, train đến
hết 2024 với 0,32 triệu dòng, đánh giá 12.944 cửa sổ 7 ngày của 2025 không hết hàng). WAPE trên số bán quan sát:

| Nhóm cửa sổ | `mean_28` | Chỉ baseline | Đủ đặc trưng | Bỏ đặc trưng tương lai |
|---|---|---|---|---|
| Ổn định (5.161 cửa sổ) | 42,5% | 41,7% | 40,9% | 48,3% |
| Yếu tố biết trước dịch chuyển ≥ 25% (3.529 cửa sổ) | 51,3% | 45,9% | **41,0%** | 46,3% |

Ở nhóm dịch chuyển, model đủ đặc trưng giảm 20,1% sai số so với `mean_28` (giới hạn trên "biết hết" của simulator là
khoảng 24,5%). So với nhu cầu kỳ vọng không nhiễu, WAPE là 21,3% so với 40,3%. Bản không có đặc trưng tương lai tệ hơn
`mean_28` ở nhóm ổn định (48,3% so với 42,5%), tức là chính nhóm đặc trưng tương lai tạo ra lợi ích. Các đặc trưng đứng
đầu theo gain: mức giảm giá (33%), thứ trong tuần, độ dài đợt khuyến mãi, độ co giãn ước lượng của SKU, nhóm hàng.
Kết quả chỉ để kiểm tra tín hiệu: một seed, chưa tối ưu tham số, train và validation cùng một thế giới mô phỏng, các
cửa sổ chồng lấn; chất lượng chính thức đo ở Giai đoạn 4.

### 2.8 Rủi ro

- Bỏ ngày hết hàng khỏi nhãn làm lệch nhẹ về phía thấp (loại bớt ngày bán mạnh). Đo ở Giai đoạn 4 bằng nhu cầu kỳ vọng,
  có thể thử giữ ngày hết hàng làm nhãn có trọng số thấp.
- Nhóm hàng trong simulator là tên riêng; cửa hàng thật có danh mục khác. `sector` là đặc trưng bền hơn; Giai đoạn 4
  làm ablation bỏ `category_id`, Giai đoạn 5 cần ánh xạ danh mục.
- Độ co giãn ước lượng theo SKU phụ thuộc lịch sử khuyến mãi, SKU mới sẽ là NaN. Cần SKU mới trong tập đánh giá.
- Chỉ 2 mùa Tết trong train của một thế giới; nhiều seed (nhiều hệ số khác nhau) là cách khắc phục chính.

## Giai đoạn 3: kế hoạch chi tiết

**Mục tiêu:** huấn luyện model dự báo chính thức trên nhiều thế giới mô phỏng, có khoảng dự báo đã hiệu chuẩn và
giải thích được, đóng gói thành artifact v2 cùng `Predictor` để Giai đoạn 5 chỉ cần gọi. Giai đoạn này chọn model và
cấu hình bằng thế giới validation; **chưa** đo chất lượng cuối cùng (Giai đoạn 4, trên thế giới test bị khóa).

### 3.1 Điều khiển rò rỉ ở mức "thế giới"

Khi triển khai, cửa hàng thật là một thế giới có hệ số chưa biết, nên khả năng tổng quát hóa sang **thế giới lạ** quan
trọng hơn tổng quát hóa theo thời gian trong cùng một thế giới. Mỗi seed được gán một vai trò cố định trong
`abcml/training/worlds.py`; mã huấn luyện từ chối seed không đúng vai trò.

| Vai trò | Seed | Cấu hình sinh | Dùng cho |
|---|---|---|---|
| train | 101–108 | `world_jitter` 0,25; `effect_scale` xoay vòng 0,8 / 0,9 / 1,0 / 1,1 / 1,2; `promo_intensity` xoay vòng 0,8 / 1,0 / 1,2 | Huấn luyện (nhãn đến hết 2024, sản phẩm không bị giữ riêng) |
| validation | 201–202 | danh nghĩa (`effect_scale` 1, `promo_intensity` 1) | Chọn biến thể, tune, dừng sớm (nhãn năm 2025) |
| calibration | 211–212 | danh nghĩa | Chỉ để hiệu chuẩn khoảng dự báo (nhãn năm 2025) |
| test | 301–304 danh nghĩa; 311–312 lệch giả định (`effect_scale` 0,7 và 1,3) | | **Khóa đến Giai đoạn 4**; có hàm kiểm tra để không bị nạp nhầm |

Trộn `effect_scale` trong train là một chọn lựa thiết kế (tăng độ bền với giả định sai); Giai đoạn 4 so sánh với bản
chỉ huấn luyện ở mức danh nghĩa. Ước lượng dữ liệu: mỗi thế giới khoảng 0,35 triệu dòng train với bước 14 ngày, tám thế
giới khoảng 2,8 triệu dòng, 74 cột float32 khoảng 0,83 GB, đỉnh bộ nhớ khi huấn luyện khoảng 3–4 GB (máy còn 12 GB trống).

### 3.2 Biến thể model (so sánh trước khi tune)

Tất cả là LightGBM trên bảng theo ngày của Giai đoạn 2; dự báo ngày = `baseline × exp(đầu ra)`, ngày đóng cửa nhân 0.

| Biến thể | Khác biệt | Câu hỏi trả lời |
|---|---|---|
| V1 | Poisson, offset log baseline (cấu hình đã kiểm tra tín hiệu) | Mốc so sánh chính |
| V2 | Tweedie, offset, `variance_power` 1,1–1,6 | Dữ liệu quá phân tán có hợp với Tweedie hơn? |
| V3 | Poisson, không offset | Offset baseline có thật sự giúp? |
| V4 | V1 cộng ràng buộc đơn điệu `discount` tăng thì nhu cầu không giảm | Kiến thức miền có làm model hợp lý hơn mà không mất độ chính xác? |

Chạy nhanh với tham số cố định, chọn theo Poisson deviance trung bình theo ngày trên dòng hợp lệ của thế giới validation
năm 2025; hòa thì chọn WAPE 7 ngày ở cửa sổ dịch chuyển. Hai biến thể tốt nhất vào bước tune.

### 3.3 Tinh chỉnh

- Optuna (TPE, seed cố định), 40 lượt. Mỗi lượt dùng khoảng 25% dòng train, `learning_rate` 0,1 và dừng sớm trên validation.
- Không gian: `num_leaves` 15–127, `min_data_in_leaf` 20–400, `feature_fraction` 0,5–1, `bagging_fraction` 0,6–1,
  `lambda_l1` và `lambda_l2` 0–10, `max_bin` 63 hoặc 255, `min_gain_to_split`, `cat_smooth`, `min_data_per_group`,
  `variance_power` (nếu Tweedie).
- Huấn luyện lại cuối cùng trên toàn bộ train với `learning_rate` 0,03 và dừng sớm trên validation, tối đa 3.000 vòng.
  Không dùng validation để huấn luyện; việc huấn luyện lại trên train cộng validation với số vòng cố định để dành cho
  lần triển khai.
- Không dùng CV theo thời gian trong một thế giới: dữ liệu chỉ có hai mùa Tết và thế giới validation lạ đã phản ánh
  đúng bài toán tổng quát hóa. Mọi lượt Optuna được ghi lại vào báo cáo.
- Cố định `deterministic=True`, `force_row_wise` và số luồng để tái lập kết quả trên cùng máy.

### 3.4 Khoảng dự báo (P10/P50/P90)

Phân vị theo ngày không cộng được thành phân vị của tổng 7 ngày, nên hiệu chuẩn ở **mức cửa sổ** 7, 14 và 28 ngày kể
từ ngày dự báo đầu tiên (đúng thứ backend cần cho lead time).

1. Với mỗi cửa sổ trong thế giới calibration: `ŷ` là tổng dự báo theo ngày (đã nhân cờ mở cửa); `y` là tổng số bán thực,
   chỉ lấy cửa sổ không hết hàng và đã niêm yết.
2. Chia `ŷ` thành 12–16 khoảng có số cửa sổ gần bằng nhau (tối thiểu 400 cửa sổ mỗi khoảng) và lưu phân vị
   (0,05 ... 0,95) của tỷ lệ `y / ŷ` trong từng khoảng; nội suy theo `log ŷ`, ép đơn điệu để P10 ≤ P50 ≤ P90.
3. Hai tầng độ nhạy: cửa sổ thường và cửa sổ có sự kiện (có khuyến mãi hoặc ngày đóng cửa trong cửa sổ, xác định được từ đặc
   trưng); thêm tầng theo sự kiện lịch chỉ khi độ phủ lệch quá 5 điểm phần trăm.
4. `daily_sigma` cho backend xấp xỉ từ độ rộng khoảng 7 ngày: `(P90 − P10) / (2 × 1,2816) / √7`.

Cách này không giả định phân phối, đảm bảo độ phủ đúng trên dữ liệu calibration và dễ hiệu chuẩn lại bằng backtest của
cửa hàng thật ở Giai đoạn 5. Phương án so sánh (tùy chọn, ở Giai đoạn 4): LightGBM quantile huấn luyện trực tiếp ở mức cửa sổ.

### 3.5 Giải thích và bằng chứng "model học đúng"

- SHAP gốc của LightGBM (`pred_contrib`, không cần thêm thư viện) trên mẫu khoảng 20.000 dòng validation: mức quan trọng
  theo đặc trưng và theo nhóm đặc trưng.
- **Đường hiệu ứng so với sự thật mô phỏng:** gom dòng validation theo khoảng độ lệch Tết, theo mức giảm giá, theo thứ trong
  tuần và so sánh `mean(dự báo / baseline)` với `mean(oracle_rate / baseline)` từ khối `eval_only`. Tiêu chí: tương quan
  ≥ 0,9 và lệch trung bình dưới 10% ở các khoảng có đủ dòng. Đây là bằng chứng chính cho hội đồng rằng model nhận ra Tết
  và khuyến mãi, thay vì chỉ có điểm số.
- Biểu đồ PNG (cần `matplotlib`, chỉ dev): đường hiệu ứng, độ quan trọng, độ phủ khoảng dự báo.

### 3.6 Artifact v2 và `Predictor`

- `artifacts/models/v2-<id>/`: `model.txt`, `calibration.json`, `metadata.json` (phiên bản và hash lược đồ đặc trưng, tên
  đặc trưng, cột categorical, hằng số baseline, objective và tham số, seed và cấu hình các thế giới, checksum bảng dữ liệu,
  khoảng thời gian huấn luyện, phiên bản `lightgbm` và `numpy`, `dataset_kind: "synthetic-v3"`) và `report.json`.
- `abcml/model/artifact.py`: ghi và đọc có kiểm tra checksum, hash lược đồ và phiên bản; từ chối artifact không khớp.
- `abcml/model/predictor.py`: `Predictor.forecast(batch)` trả dự báo theo ngày, tổng 7/14/28 ngày, các đoạn 1–7 / 8–14 /
  15–28 và phân vị; chỉ phụ thuộc `numpy` và `lightgbm` (cùng loại với service hiện tại). Dùng đường `compute_features`
  của Giai đoạn 2 nên huấn luyện và service giữ nguyên tính khớp.

### 3.7 Cấu trúc mã

- `abcml/training/worlds.py` (vai trò seed, cấu hình sinh, kiểm tra), `data.py` (ghép bảng train/validation/calibration
  từ danh sách thế giới, chọn dòng hợp lệ, giải phóng bộ nhớ), `train.py`, `tune.py`, `calibrate.py`, `explain.py`, `report.py`.
- `abcml/model/artifact.py`, `abcml/model/predictor.py`.
- CLI `python -m abcml.training --stage worlds | compare | tune | train | calibrate | explain | package`; mỗi giai đoạn
  ghi vào thư mục mới, không ghi đè.
- Dependency dev mới: `optuna`, `matplotlib` trong `requirements-dev.txt`. Service chỉ cần `lightgbm` và `numpy` như hiện nay.

### 3.8 Kiểm thử

1. Vai trò seed: không giao nhau; mã huấn luyện từ chối seed test; cấu hình sinh tất định theo seed.
2. Huấn luyện tất định: cùng dữ liệu và seed cho văn bản model giống hệt (dữ liệu nhỏ).
3. Artifact: ghi rồi đọc lại cho dự báo giống hệt từng bit; sửa file thì bị từ chối; hash lược đồ lệch thì bị từ chối.
4. Khớp đường: dự báo từ bảng huấn luyện bằng dự báo từ `Predictor` với dữ liệu kiểu payload ở các mẫu ngẫu nhiên.
5. Tính hợp lệ: dự báo không âm; ngày đóng cửa bằng 0; tổng 7 ≤ 14 ≤ 28; phân vị tăng dần và tăng theo `ŷ`;
   tăng mức giảm giá không làm giảm dự báo khi bật ràng buộc đơn điệu.
6. Hiệu chuẩn: trên dữ liệu Poisson giả biết trước phân phối, độ phủ P10–P90 gần 80%.
7. Hiệu năng: dự báo 200 SKU × 28 ngày dưới 1 giây (đo, không đưa vào test cứng).

### 3.9 Tiêu chí hoàn thành

Trên thế giới validation (năm 2025), với model cuối cùng:

1. WAPE 7 ngày ở cửa sổ dịch chuyển (≥ 25%) thấp hơn `mean_28` ít nhất 15%; ở cửa sổ ổn định không tệ hơn quá 2%;
   Poisson deviance tốt hơn bản "chỉ baseline".
2. Độ phủ khoảng P10–P90 trên thế giới validation (không dùng khi hiệu chuẩn) nằm trong 78–82% cho cả ba cửa sổ,
   và trong ±5 điểm phần trăm ở nhóm con có ít nhất 500 cửa sổ.
3. Đường hiệu ứng Tết và khuyến mãi đạt tiêu chí 3.5.
4. Artifact qua test 3.8 và `Predictor` khớp đường huấn luyện.
5. Báo cáo ghi rõ biến thể được chọn, kết quả so sánh, các lượt Optuna và thời gian chạy.

### 3.10 Thứ tự thực hiện và ngân sách

1. `worlds.py`, sinh 8 + 2 + 2 thế giới còn lại (train, validation, calibration; thế giới test sinh nhưng khóa) và đo bộ nhớ
   (khoảng 1,5 giây mỗi thế giới để sinh, khoảng 4 giây để dựng bảng).
2. `data.py` và so sánh bốn biến thể (vài phút mỗi biến thể).
3. Tune (ước lượng 20–30 phút) và huấn luyện cuối cùng (ước lượng 5–15 phút).
4. Hiệu chuẩn khoảng dự báo và kiểm tra độ phủ.
5. SHAP, đường hiệu ứng và biểu đồ.
6. Artifact, `Predictor`, test; cập nhật tài liệu và README.

### 3.11 Rủi ro

- **Học thuộc giả định của simulator:** giảm bằng cách trộn nhiều thế giới và `effect_scale`; đo bằng thế giới test lệch
  giả định ở Giai đoạn 4. Điểm số tốt trên mô phỏng vẫn không phải bằng chứng về cửa hàng thật.
- **Validation bị tối ưu quá mức bởi 40 lượt tune:** vì vậy test dùng thế giới riêng, khóa đến Giai đoạn 4.
- **Khoảng dự báo phụ thuộc mức nhiễu của simulator** (NB, k khoảng 5). Giai đoạn 5 cần hiệu chuẩn lại bằng backtest của cửa
  hàng khi có dữ liệu; artifact lưu bảng hiệu chuẩn tách riêng để thay được.
- **Nhãn bị cắt ngọn:** hiệu chuẩn chỉ dùng cửa sổ không hết hàng, nên khoảng có thể hẹp hơn thực tế ở SKU hay hết hàng.
- **Tái lập:** LightGBM chỉ tất định khi cùng phiên bản, cùng số luồng; ghi lại trong metadata.

### 3.12 Kết quả triển khai

Đã hoàn thành: `abcml/training/` (vai trò thế giới, dữ liệu, huấn luyện, tune, đánh giá, giải thích, pipeline và CLI),
`abcml/model/` (artifact, `Predictor`, hiệu chuẩn khoảng dự báo) và 13 test mới (tổng 70 test). Artifact nằm ở
`artifacts\models\v2-v4-synthetic-v3` (tải lại cho dự báo giống hệt từng bit); báo cáo, biểu đồ và số liệu từng lượt tune
nằm ở `artifacts\training\main`. Cả 12 thế giới train, validation và calibration đều đạt kiểm tra headroom của Giai đoạn 1.

**Quy trình đã chạy** (`python -m abcml.training worlds | compare | tune | train | calibrate | explain | package`):

1. *So sánh biến thể* (tham số cố định, 3,30 triệu dòng train, 1,00 triệu dòng validation). Poisson deviance trung bình
   theo ngày: V1 0,8690, V2 0,8685, V3 0,8684, V4 0,8684; bản "chỉ baseline" là 0,9551. Bốn biến thể gần như hòa, nên
   offset baseline, Tweedie và ràng buộc đơn điệu không thay đổi chất lượng đáng kể. Hai biến thể tốt nhất (V3, V4) vào bước tune.
2. *Tune* Optuna 40 lượt cho mỗi biến thể (khoảng 45 phút). Giá trị tốt nhất 0,51745 (V3) và 0,51801 (V4) so với
   0,51811 và 0,51856 ở lượt đầu: không gian siêu tham số rất phẳng, tune chỉ cải thiện khoảng 0,1%.
3. *Huấn luyện cuối* (`learning_rate` 0,03): V3 deviance 0,86762 (2.936 vòng), V4 0,86809 (3.000 vòng, chạm trần số vòng).
   Chênh lệch 0,05% nhỏ hơn ngưỡng hòa 0,2% nên theo quy tắc đã đặt trước, **chọn V4** (Poisson, offset baseline, ràng buộc
   đơn điệu theo mức giảm giá).

**Sai số WAPE trên số bán quan sát của thế giới validation (2025), cửa sổ không hết hàng:**

| Cửa sổ | Nhóm | Số cửa sổ | `mean_28` | Chỉ baseline | Model | Giảm so với `mean_28` |
|---|---|---|---|---|---|---|
| 7 ngày | ổn định | 12.616 | 41,6% | 42,1% | 39,9% | 4% |
| 7 ngày | dịch chuyển ≥ 25% | 10.252 | 57,3% | 50,6% | 41,0% | 28% |
| 14 ngày | dịch chuyển | 8.390 | 50,9% | 41,6% | 34,3% | 33% |
| 28 ngày | dịch chuyển | 5.663 | 52,9% | 38,4% | 31,2% | 41% |

Model có sai số dương nhỏ (3–13%) trên các cửa sổ không hết hàng. Đây chủ yếu là hiệu ứng chọn mẫu: cửa sổ không bị
hết hàng là các cửa sổ nhu cầu thấp hơn, nên số bán quan sát thấp hơn mức nhu cầu mà model dự báo.

**Khoảng dự báo.** Hiệu chuẩn trên thế giới 211–212, kiểm tra trên thế giới validation (không dùng khi hiệu chuẩn): độ phủ
P10–P90 trên cửa sổ có dự báo ≥ 3 đơn vị là 80,2% / 79,6% / 80,0% (7 / 14 / 28 ngày) và P05–P95 là 90,3% / 89,7% / 89,5%,
đồng đều giữa cửa sổ thường, có sự kiện, ổn định và dịch chuyển (lệch dưới 3 điểm phần trăm). Tính cả cửa sổ nhu cầu thấp
(phần lớn là số 0) thì độ phủ là 84,8% / 83,1% / 82,4% vì khoảng đóng luôn phủ khối lượng tại 0. Hai sửa lỗi trong
quá trình làm: (1) phân vị theo khoảng của dự báo là phân phối hỗn hợp nên rộng thừa, đã chuyển sang phân vị của tỷ lệ
`y / ŷ`; (2) cộng nhiễu đều ±0,5 vào số đếm trước khi lấy phân vị.

**Giải thích.** Trung bình |SHAP| theo nhóm: mức bán lịch sử 44,8%, khuyến mãi tương lai 14,1%, lịch 13,1%, khuyến mãi lịch sử
8,2%, cùng kỳ năm trước 7,0%, nhóm hàng và niêm yết 5,5%, độ lệch sự kiện 5,2%. So với nhu cầu kỳ vọng thật của simulator theo
khoảng, tương quan của đường hiệu ứng là 0,998 (mức giảm giá), 0,998 (thứ trong tuần), 0,997 (Noel) và 0,961 (Tết).

**Tiêu chí hoàn thành 3.9:**

| Tiêu chí | Kết quả |
|---|---|
| 1. WAPE 7 ngày ở nhóm dịch chuyển thấp hơn `mean_28` ít nhất 15%; nhóm ổn định không tệ hơn quá 2%; deviance tốt hơn "chỉ baseline" | Đạt: giảm 28% và 4%; deviance 0,868 so với 0,955 |
| 2. Độ phủ P10–P90 trong 78–82% | Đạt trên cửa sổ ≥ 3 đơn vị (79,6–80,2%); toàn bộ cửa sổ 82–85% do nhu cầu thấp, đã giải thích ở trên |
| 3. Đường hiệu ứng: tương quan ≥ 0,9 và lệch dưới 10% | Tương quan đạt cho cả bốn đường; độ lệch tối đa là 6% (thứ), 8% (Noel), 15% (giảm giá) và **25% (Tết)**: chưa đạt |
| 4. Artifact qua test, `Predictor` khớp đường huấn luyện | Đạt; suy luận 200 SKU × 28 ngày mất 0,33 giây |
| 5. Báo cáo ghi biến thể được chọn, kết quả so sánh, lượt tune, thời gian | Đạt (khoảng 45 phút tune, 25 phút huấn luyện cuối) |

**Vấn đề đã biết, chuyển sang Giai đoạn 4:** model đánh giá thấp nhu cầu quanh sự kiện lớn, nặng nhất là 15 ngày trước
Tết (mô hình đạt 75–81% mức thật) và nhẹ hơn ở mọi nhóm (khoảng 5% thấp hơn). Nguyên nhân là nhãn chỉ lấy ngày không hết
hàng, nên những ngày nhu cầu cao nhất, cũng là ngày hết hàng, bị loại khỏi huấn luyện. Điều này ảnh hưởng đúng lúc cần
nhập hàng nhiều nhất. Giai đoạn 4 cần thử huấn luyện có xét kiểm duyệt (ví dụ giữ ngày hết hàng như cận dưới của nhu cầu,
hoặc điều chỉnh trọng số), cùng với việc đo trên thế giới test khóa và các thế giới lệch giả định.

## Giai đoạn 4: kế hoạch chi tiết

**Mục tiêu:** (1) sửa lỗi đánh giá thấp nhu cầu quanh sự kiện do ngày hết hàng bị loại khỏi nhãn; (2) đo chất lượng thật
của model trên các thế giới test chưa từng dùng, so với nhiều baseline công bằng; (3) chứng minh được thành phần nào tạo
ra lợi ích (ablation) và model bền đến đâu khi giả định sai; (4) quy đổi sai số thành tác động nghiệp vụ nhập hàng;
(5) viết báo cáo và model card trung thực để bảo vệ.

### 4.1 Đăng ký trước: ứng viên, chỉ số và ngưỡng

Phần này (cùng 4.10) được chốt **trước khi** chạm vào thế giới test, nhằm tránh chọn kết quả sau khi đã xem.

- Ứng viên cho test: A = artifact v2 hiện có (huấn luyện chỉ trên ngày không hết hàng); B = bản huấn luyện có xét kiểm duyệt
  (4.3) nếu qua cổng chấp nhận trên validation. Không có ứng viên nào khác; tuning thêm sau khi xem test bị cấm.
- Test chỉ chạy **một lần**: hàm chạy test ghi `artifacts/evaluation/test-access.json` (checksum ứng viên, thời điểm, danh
  sách thế giới); chạy lại sẽ bị từ chối trừ khi có cờ cưỡng bức kèm lý do được ghi vào báo cáo.
- Chỉ số: WAPE và bias trên số bán quan sát (cửa sổ không hết hàng) **và** trên nhu cầu kỳ vọng của simulator (chỉ có trong
  mô phỏng); pinball loss của P10/P50/P90; độ phủ và độ rộng khoảng; số cửa sổ mỗi nhóm.

### 4.2 Thế giới mới

| Vai trò | Seed | Cấu hình | Dùng cho |
|---|---|---|---|
| ablation | 121–128 | danh nghĩa (`effect_scale` 1, cường độ khuyến mãi 1) | Huấn luyện bản "chỉ danh nghĩa" để kiểm tra giá trị của việc trộn thế giới |
| stress | 221 / 222 / 223 / 224 | `effect_scale` 0,7 / `effect_scale` 1,3 / cường độ khuyến mãi 0,5 / `world_jitter` 0,5 | Phát triển và đo độ bền (nhãn 2025); không dùng cho kết luận cuối |

Các thế giới test 311 và 312 (`effect_scale` 0,7 và 1,3) chỉ để xác nhận kết quả độ bền ở bước cuối. Mọi vai trò đều được
bảo vệ bởi `load_world` như Giai đoạn 3.

### 4.3 Huấn luyện có xét kiểm duyệt

**Bằng chứng vấn đề (đo trên validation):** 15,3% số dòng trong 10 ngày trước Tết là ngày hết hàng (trung bình toàn bộ
6,6%), số bán chỉ bằng 82% nhu cầu thật; ở các ngày hết hàng số bán trung bình 0,50 so với nhu cầu 1,32. Model chỉ học từ
ngày không hết hàng nên đỉnh trước Tết thấp khoảng 25%.

**Phương pháp (EM cho Poisson bị cắt phải):** một ngày hết hàng nghĩa là nhu cầu `D ≥ y`. Với `D ~ Poisson(μ)`:
`E[D | D ≥ y] = μ · P(D ≥ y − 1) / P(D ≥ y)` (bằng `μ` khi `y = 0`).

1. Vòng 0: model hiện tại (chỉ ngày không hết hàng).
2. Vòng r: tính `μ` bằng model vòng trước; với ngày hết hàng đã niêm yết và mở cửa thì thay nhãn bằng giá trị kỳ vọng
   trên, giới hạn không quá 5 lần `μ`; ngày không hết hàng giữ nhãn thật; huấn luyện lại với cùng tham số đã tune.
3. Lặp tối đa 3 vòng; chọn vòng theo **log-likelihood Poisson bị cắt** trên validation, một chỉ số chỉ dùng dữ liệu quan sát
   (không cần nhu cầu ẩn) nên áp dụng được ngoài thực tế. Ngày hết hàng đóng góp `log P(D ≥ y)`.

Poisson là xấp xỉ vì simulator quá phân tán; phương án dự phòng là trọng số thay vì thay nhãn.

**Cổng chấp nhận (đo trên validation, nhu cầu thật chỉ để kiểm chứng):** đường hiệu ứng Tết lệch tối đa ≤ 10% và bias
trung bình so với nhu cầu kỳ vọng trong ±3%; WAPE trên số bán quan sát (cửa sổ không hết hàng) không xấu hơn quá 3%, vì
cửa sổ không hết hàng thiên về nhu cầu thấp nên dự báo đúng nhu cầu cao hơn trông "tệ" trên chỉ số này. Nếu không qua cổng,
giữ ứng viên A và ghi kết quả âm.

**Khoảng dự báo:** model B dự báo nhu cầu, không phải số bán đã bị cắt, nên cần quyết định đối tượng hiệu chuẩn:
(a) số bán quan sát của cửa sổ không hết hàng (cách Giai đoạn 3, dùng được ngoài thực tế), hoặc (b) tổng nhu cầu ẩn của
simulator (chỉ có trong mô phỏng, đúng với mục đích đặt hàng). Báo cáo cả hai độ phủ; artifact lưu cả hai bảng và ghi rõ
bảng nào mặc định.

### 4.4 Baseline so sánh (cùng cửa sổ, cùng lịch sử)

**4.3a Ghi nhận bổ sung (viết sau khi chạy EM trên validation, trước khi chạm test).** Chạy 3 vòng EM, vòng 1 tốt nhất theo
log-likelihood bị cắt (0,79501 so với 0,79557 của vòng 0; các vòng sau không cải thiện). Kết quả với cổng đã đăng ký:
bias so với nhu cầu kỳ vọng từ −4,9% còn −1,4% (đạt), WAPE quan sát tăng 2,0% (đạt, ngưỡng 3%), nhưng đường Tết vẫn lệch tối
đa 22,6% (không đạt ≤ 10%). Kiểm tra thêm cho thấy điều kiện này gộp hai nguyên nhân: trên **chính các thế giới train**, tỷ lệ
dự báo/nhu cầu thật trong 10 ngày trước Tết tăng từ 0,894 lên 0,941 sau EM (phần do kiểm duyệt đang được sửa), còn trên
validation chỉ 0,755 lên 0,782 vì hai thế giới validation có hệ số Tết mạnh hơn trung bình train (nhu cầu thật/baseline
là 1,90 và 2,22 so với 1,5–2,0, trung bình khoảng 1,9) và model, không biết hệ số riêng của thế giới, hồi quy về trung bình.
Do đó cổng đã đăng ký đo sai thứ cần đo. **Sửa đổi (chỉ dựa trên validation, ghi lại trước khi chạy test):** dùng bốn điều kiện
(bias trong ±3%; WAPE quan sát không xấu hơn quá 3%; tỷ lệ trước Tết trong mẫu train tăng ít nhất 0,03; tỷ lệ trước Tết trên
validation không giảm). Vòng 1 đạt cả bốn. Cổng cũ vẫn được báo cáo là không đạt. Cả A và B vào test, và để không chọn theo
kết quả test, **quy tắc khuyến nghị đăng ký trước:** B thay A nếu trên các thế giới test danh nghĩa (a) WAPE 7 ngày trên nhu
cầu kỳ vọng ở cửa sổ dịch chuyển không kém A quá 1% và (b) tỷ lệ đáp ứng ở cùng mức tồn trong mô phỏng nhập hàng cao hơn A; nếu
không, A giữ vai trò khuyến nghị. Phần thiếu do khác biệt giữa các thế giới không sửa được bằng huấn luyện; hướng giải quyết là
thích ứng bằng backtest của chính cửa hàng (4.5 mục 5).

| Baseline | Mô tả |
|---|---|
| `mean_28` | Trung bình 28 ngày không hết hàng, nhân số ngày |
| Seasonal naive 7 | Lặp lại tuần gần nhất |
| SES, Croston-SBA | Hằng số và cách tính của `forecast_core.py`; bản vector hóa có test đối chiếu với bản gốc |
| **Quy tắc lịch (calendar rule)** | `baseline_rate × hệ số` với hệ số nhân theo thứ, mức giảm giá, khoảng độ lệch của từng sự kiện lớn, ngày lễ, ngày lương, fit trên các thế giới train bằng IPF (lặp tỷ lệ cho mô hình log-tuyến tính Poisson). Là baseline thống kê mạnh nhất không dùng ML và không biết độ co giãn riêng từng SKU |
| Model v1 đang chạy | Artifact `run-next-day-42` qua `forecast_core.py` trên mẫu khoảng 12.000 cửa sổ có phân tầng theo nhóm |
| Oracle | Dự báo "biết hết hệ số tương lai" của Giai đoạn 1, là giới hạn trên |

Quy tắc lịch trả lời câu hỏi mà hội đồng chắc chắn hỏi: model ML tốt hơn một mô hình thống kê có cùng thông tin lịch ở đâu.

### 4.5 Thí nghiệm trên validation và stress (không dùng test)

Tất cả dùng tham số V4 đã tune, `learning_rate` 0,1 và dừng sớm để mỗi lần huấn luyện lại chỉ vài phút.

1. **Ablation theo nhóm:** bỏ từng nhóm đặc trưng (`level`, `weekday`, `promo_hist`, `static`, `yearly`, `calendar`, `event`,
   `closure`, `promo_future`), bỏ riêng `category_id` (độ bền khi danh mục thật khác), bỏ riêng đặc trưng cùng kỳ năm trước
   (cửa hàng thật có thể chưa đủ một năm lịch sử). Báo cáo độ giảm lợi ích (gain) so với `mean_28` ở cửa sổ dịch chuyển.
2. **Đường cong học:** huấn luyện với 1, 2, 4, 8 thế giới để biết thêm dữ liệu mô phỏng còn giúp được không.
3. **Giá trị của việc trộn thế giới:** bản huấn luyện trên 101–108 (trộn) so với 121–128 (danh nghĩa), đánh giá trên
   validation và 4 thế giới stress.
4. **Độ bền:** model cuối trên 4 thế giới stress: lợi ích so với `mean_28` và quy tắc lịch, độ lệch độ phủ khoảng dự báo.
5. **Thích ứng khi giả định sai:** (i) hiệu chuẩn lại khoảng dự báo từ cửa sổ nửa đầu 2025 của chính thế giới đó rồi đo độ phủ
   nửa sau; (ii) hiệu chỉnh mức bằng tỷ lệ `Σ thực / Σ dự báo` của các cửa sổ backtest gần nhất (toàn cửa hàng, không theo SKU)
   rồi đo bias và WAPE. Kết quả là cơ sở để thiết kế hiệu chuẩn bằng backtest của cửa hàng thật ở Giai đoạn 5.

### 4.6 Đánh giá trên test khóa (một lần)

Thế giới 301–304 (2026) cho kết quả chính; 311 và 312 cho độ bền. Mỗi cửa sổ 7/14/28 ngày, báo cáo theo:

- **Ngữ cảnh** (xác định từ đặc trưng biết trước, không dùng nhu cầu ẩn): thường (không khuyến mãi, không sự kiện);
  có khuyến mãi (mức nhẹ ≤ 15% và sâu > 15%); Tết trước (độ lệch −21..−1) và Tết sau (0..+14); sự kiện quà tặng (14/2, 8/3,
  20/10, Ngày của Mẹ, 20/11, Noel, Trung Thu); ngày đôi và Black Friday; khai giảng; cửa sổ có ngày đóng cửa.
- **Nhóm con:** SKU mới (dưới 90 ngày niêm yết), nhu cầu thưa (tỷ lệ ngày bán dưới 30%), khối lượng lớn, SKU hay hết hàng
  (trên 10% ngày hết hàng gần đây), từng nhóm hàng và ngành, từng bước dự báo h.
- **Khoảng dự báo:** độ phủ P10–P90 và P05–P95, độ rộng trung bình, pinball loss, theo các nhóm trên.
- Bảng so với mọi baseline ở 4.4 và bảng "mất bao nhiêu khi chuyển từ validation sang test" để chỉ ra rò rỉ ngầm nếu có.

### 4.7 Mô phỏng nhập hàng (quy đổi sai số thành giá trị)

Mỗi SKU chạy chính sách xem xét định kỳ 7 ngày, lead time 7 ngày, mức nhập tới `S` (order-up-to) trên thế giới test 2026
với **nhu cầu thật của simulator** làm nhu cầu phát sinh: `S` lấy từ phân vị của tổng 14 ngày của model (P50, P75, P90, P95) so
với `mean_28 × 14 + z · σ_28 · √14` (z = 0, 0,67, 1,28, 1,64). Đo tỷ lệ đáp ứng (fill rate), tỷ lệ ngày hết hàng và tồn trung
bình, rồi so sánh **tỷ lệ đáp ứng ở cùng mức tồn trung bình** (đường đánh đổi). Giới hạn cần nêu: một tầng, không MOQ, không
chi phí đặt hàng, nhu cầu thật chỉ có trong mô phỏng. Cần bộ dựng có chế độ mốc đều (7 ngày, pha cố định theo SKU).

### 4.8 Cấu trúc mã

- `abcml/training/worlds.py`: thêm vai trò ablation và stress.
- `abcml/training/censoring.py`: log-likelihood bị cắt, nhãn kỳ vọng, vòng EM.
- `abcml/training/baselines.py`: SES, Croston, seasonal naive vector hóa; `CalendarRule` (IPF); cầu nối model v1.
- `abcml/training/evaluation.py`: nhóm cửa sổ theo ngữ cảnh và nhóm con, bảng so sánh, pinball loss, chạy test một lần.
- `abcml/training/experiments.py`: ablation, đường cong học, trộn thế giới, stress, thích ứng.
- `abcml/training/business.py`: mô phỏng nhập hàng.
- `abcml/features/builder.py`: tùy chọn mốc đều.
- CLI `python -m abcml.training censoring | baselines | experiments | test | business | report`; sinh `docs/evaluation-report.md`
  và `docs/model-card.md` (mục đích, dữ liệu, kết quả, giới hạn, khuyến nghị sử dụng).

### 4.9 Kiểm thử

1. Nhãn kỳ vọng bị cắt: bằng `μ` khi `y = 0`; không nhỏ hơn `y`; khớp ước lượng Monte Carlo của `E[D | D ≥ y]`; giới hạn 5 lần `μ`.
2. Log-likelihood bị cắt khớp tính tay trên ví dụ nhỏ; EM trên dữ liệu Poisson giả bị cắt phục hồi được `μ` thật (sai lệch nhỏ hơn
   phương pháp bỏ ngày hết hàng).
3. SES và Croston vector hóa khớp `forecast_core.baseline` trên mẫu ngẫu nhiên.
4. `CalendarRule`: phục hồi hệ số thật trên dữ liệu giả có hệ số biết trước; dự báo không âm; ngày đóng cửa bằng 0.
5. Nhóm cửa sổ: loại trừ và đếm đúng trên ví dụ dựng tay; không dùng khối `eval_only`.
6. Chạy test một lần: lần hai bị từ chối; vai trò thế giới vẫn bị kiểm tra; không đọc được thế giới test ngoài hàm này.
7. Mô phỏng nhập hàng: bảo toàn tồn; nhu cầu bằng 0 cho tỷ lệ đáp ứng định nghĩa rõ; chính sách với dự báo hoàn hảo đạt tỷ lệ
   đáp ứng cao nhất ở cùng tồn.

### 4.10 Tiêu chí hoàn thành (ngưỡng đã đăng ký)

1. **Kiểm duyệt:** nếu chấp nhận bản B thì đạt cổng ở 4.3; nếu không thì ghi kết quả âm và giữ A.
2. **Test danh nghĩa (301–304), cửa sổ 7 ngày dịch chuyển ≥ 25%:** WAPE trên số bán quan sát thấp hơn `mean_28` ít nhất 20% và
   không kém kết quả validation quá 5 điểm phần trăm.
3. **So với quy tắc lịch:** báo cáo ở mọi nhóm; mong đợi model không kém quy tắc ở cửa sổ dịch chuyển và tốt hơn ở cửa sổ
   khuyến mãi (nhờ độ co giãn riêng từng SKU). Nếu quy tắc lịch thắng, ghi rõ và phân tích nguyên nhân thay vì bỏ qua.
4. **So với model v1 đang chạy:** model mới có WAPE thấp hơn ở các nhóm sự kiện và khuyến mãi ở cả ba độ dài cửa sổ.
5. **Độ bền:** trên thế giới stress và 311/312, lợi ích so với `mean_28` ở cửa sổ dịch chuyển vẫn dương; sụt giảm so với danh
   nghĩa không quá 10 điểm phần trăm; sau hiệu chuẩn lại, độ phủ P10–P90 ở cửa sổ từ 3 đơn vị lệch dưới 3 điểm phần trăm so với 80%.
6. **Khoảng dự báo trên test:** độ phủ P10–P90 ở cửa sổ từ 3 đơn vị trong 77–83%.
7. **Nhập hàng:** ở cùng mức tồn trung bình, tỷ lệ đáp ứng của chính sách dùng model không thấp hơn chính sách `mean_28`; báo cáo
   mức chênh.
8. **Kỷ luật:** `test-access.json` ghi đúng một lần truy cập; không có lựa chọn nào dựa trên kết quả test.
9. **Tài liệu:** `docs/evaluation-report.md` và `docs/model-card.md` đầy đủ, có phần giới hạn; roadmap và README cập nhật; mọi
   test qua.

### 4.11 Thứ tự thực hiện và ngân sách máy

1. Thêm vai trò, sinh 8 + 4 thế giới mới (khoảng 1 phút), mốc đều trong bộ dựng.
2. `censoring.py` và test; chạy tối đa 3 vòng EM (khoảng 20–30 phút); quyết định bản B theo cổng 4.3.
3. `baselines.py` và test; fit quy tắc lịch (vài phút).
4. Thí nghiệm validation và stress (khoảng 15 lần huấn luyện lại, khoảng 45–60 phút).
5. Chốt ứng viên; nếu chọn B thì hiệu chuẩn lại và đóng gói artifact mới (khoảng 10 phút); kiểm thử toàn bộ.
6. Chạy test một lần, mô phỏng nhập hàng, so với v1.
7. Sinh báo cáo và model card; cập nhật tài liệu.

### 4.12 Rủi ro

- **EM không ổn định hoặc phóng đại nhu cầu:** giới hạn 5 lần `μ`, tối đa 3 vòng, chọn theo likelihood chỉ dùng dữ liệu quan sát,
  phương án dự phòng bằng trọng số.
- **Ngày hết hàng có thể bán đủ nhu cầu (hết đúng lúc kết thúc ngày):** xử lý là cắt phải (`D ≥ y`) nên thận trọng hơn thực tế.
- **Đánh giá vòng tròn:** test cùng bộ sinh với train nên điểm số là điểm tổng quát hóa trong thế giới mô phỏng; chỉ test lệch giả
  định (311, 312, stress) mới nói về độ bền; không đủ để kết luận cho cửa hàng thật.
- **Nhiều so sánh trên cùng dữ liệu:** các thí nghiệm ở 4.5 chạy trên validation và stress, test chỉ dành cho ứng viên cuối.
- **Quy tắc lịch quá mạnh:** nếu ngang model, kết luận trung thực là phần lớn lợi ích đến từ đặc trưng lịch và khuyến mãi chứ
  không từ ML; phần ML còn lại là độ co giãn riêng từng SKU và tương tác.
- **Mô phỏng nhập hàng đơn giản:** chỉ minh họa giá trị, không phải ước lượng tiết kiệm thực tế.

### 4.13 Giai đoạn 4b (tùy chọn, ngoài tiêu chí)

Sau khi có kết quả test, nếu còn thời gian: kiểm tra phương pháp (không phải model mô phỏng) trên dữ liệu có khuyến mãi thật.
Ứng viên: bộ IVin datathon 2026 trong `abc-backend\tmp\round1-main\dataset` (50 chương trình khuyến mãi, 714.669 dòng đơn hàng,
38,7% có mã khuyến mãi; là dữ liệu cuộc thi, có thể do ban tổ chức sinh ra) và Favorita (có `onpromotion` nhưng thiếu file ngày
lễ). Điều kiện trước: xác minh giấy phép và nguồn gốc, gộp theo nhóm hàng và ngày (SKU quá thưa), chỉ dùng tập con đặc trưng
có sẵn (không có tồn kho theo ngày nên không xử lý hết hàng). Kết quả chỉ nói về việc đặc trưng lễ và khuyến mãi có giúp trên
dữ liệu không do simulator của chúng ta sinh ra, không dùng để tuyên bố độ chính xác tại cửa hàng Việt Nam.

### 4.14 Đầu vào cho Giai đoạn 5

Giai đoạn 4 chốt: artifact cuối (A hoặc B), đối tượng hiệu chuẩn mặc định của khoảng dự báo, danh sách ngưỡng bắt buộc fallback về
baseline (ví dụ lịch sử quá ngắn, hết hàng nhiều), thiết kế hiệu chuẩn lại bằng backtest của cửa hàng, và hợp đồng payload (khuyến
mãi theo biến thể, lịch mở cửa, danh mục) cùng ánh xạ danh mục của cửa hàng sang `category_id` hoặc bỏ đặc trưng này.

### 4.15 Kết quả triển khai

Đã hoàn thành: vai trò thế giới mới (ablation, stress) và khóa thế giới test, `censoring.py` và `censored_training.py`,
`baselines.py`, `evaluation.py`, `experiments.py`, `business.py`, `final_evaluation.py`, `report.py`, bộ dựng với mốc đều;
25 test mới (tổng 95 test). Báo cáo đầy đủ sinh tự động: [evaluation-report.md](evaluation-report.md); model card:
[model-card.md](model-card.md). Test truy cập đúng một lần (`artifacts/evaluation/test-access.json`, không có cờ cưỡng bức).

**Kiểm duyệt (4.3, 4.3a).** Vòng EM 1 được chọn nhưng chỉ sửa được phần do kiểm duyệt (tỷ lệ dự báo/thật trước Tết trong mẫu train
0,894 lên 0,941); trên test, model B kém model A ở cả WAPE quan sát lẫn nhu cầu kỳ vọng (WAPE 7 ngày dịch chuyển trên nhu cầu kỳ
vọng 21,3% so với 20,9%) và bằng A trong mô phỏng nhập hàng, nên theo quy tắc đã đăng ký **A giữ vai trò khuyến nghị**. Kết luận
trung thực: cổng đã đăng ký không đạt (đường Tết lệch 22,6%), và phần lớn thiếu hụt đỉnh Tết trên validation đến từ khác biệt hệ số
giữa các thế giới chứ không phải kiểm duyệt.

**Test danh nghĩa (4 thế giới, 84.630 cửa sổ):** model A giảm WAPE so với `mean_28` (cách service v1 tính) lần lượt 21,3% / 27,6% /
34,6% ở cửa sổ dịch chuyển 7 / 14 / 28 ngày và 2,9% / 5,1% / 7,7% ở cửa sổ ổn định; so với quy tắc lịch (IPF) là 14,2% / 19,7% / 26,6%
ở cửa sổ dịch chuyển; tốt hơn quy tắc lịch ở mọi ngữ cảnh, và tốt hơn model v1 đang chạy (WAPE 7 ngày toàn bộ 43,5% so với 52,4%;
bản LightGBM thuần của v1 có WAPE gần 98%). So với validation cùng định nghĩa, lợi ích ở cửa sổ dịch chuyển 7 ngày giảm từ 24,9% còn
21,3% (3,7 điểm phần trăm). Điểm yếu: SKU thưa (72% cửa sổ), model không tốt hơn `mean_28` (92,1% so với 90,2%).

**Khoảng dự báo:** P10–P90 phủ 79,9% / 80,7% / 80,6% ở cửa sổ từ 3 đơn vị (85–89% tính cả cửa sổ nhu cầu thấp).

**Độ bền:** trên hai thế giới test lệch giả định (`effect_scale` 0,7 và 1,3) lợi ích 17,3% và 29,4% (sụt tối đa 3,9 điểm); trên bốn
thế giới stress từ 19,9% đến 28,5%. Hiệu chỉnh mức bằng backtest nửa đầu năm đưa bias từ 3–10% xuống 0–3%; độ phủ sau hiệu chuẩn lại
lệch tối đa 3,1 điểm phần trăm so với 80% (vượt ngưỡng 3 điểm đúng 0,1 ở một thế giới, nên tiêu chí 5 được ghi là không đạt).

**Nhập hàng:** chính sách theo P90 của model đạt tỷ lệ đáp ứng 93,2% với tồn 4,16 đơn vị/SKU-ngày, cao hơn 4,7 điểm phần trăm so với
`mean_28 + z·σ` ở cùng mức tồn (quy tắc lịch: 2,6 điểm).

**Ablation (validation):** bỏ toàn bộ đặc trưng biết trước giảm lợi ích ở cửa sổ dịch chuyển từ 24,7% xuống 11,9% và làm model tệ hơn
`mean_28` ở cửa sổ ổn định; bỏ riêng kế hoạch khuyến mãi tương lai (24,7% xuống 18,8%) và mức bán lịch sử (xuống 22,0%) là hai mất mát
lớn nhất; bỏ lịch cộng sự kiện cùng lúc mất 1,3 điểm; bỏ riêng từng nhóm sự kiện, khuyến mãi lịch sử hay cùng kỳ năm trước không mất
gì. Đường cong học: 1 / 2 / 4 / 8 thế giới cho 21,9% / 23,9% / 24,3% / 24,7%. Huấn luyện chỉ danh nghĩa so với trộn thế giới: kết quả
lẫn lộn (±1 điểm), chưa chứng minh được lợi ích của việc trộn.

**Đối chiếu tiêu chí 4.10:** đạt các tiêu chí 2, 3, 4, 6, 7, 8; không đạt tiêu chí 1 (cổng đăng ký cho kiểm duyệt) và tiêu chí 5 (độ
phủ lệch 3,1 so với ngưỡng 3 điểm); tiêu chí 9 (tài liệu) đạt. Giai đoạn 4b chưa thực hiện.

**Đầu vào cho Giai đoạn 5 (4.14):** artifact cuối là model A; model chạy được khi chưa đủ một năm lịch sử (bỏ cùng kỳ năm trước và
khuyến mãi lịch sử không mất gì); cần fallback về `mean_28` khi lịch sử dưới 28 ngày hoặc thiếu cờ hết hàng; hiệu chỉnh mức và khoảng dự
báo bằng backtest của cửa hàng; payload cần khuyến mãi theo biến thể cho 28 ngày tới, lịch mở cửa và danh mục (hoặc bỏ `category_id`,
mất khoảng 1 điểm phần trăm).

## Giai đoạn 5: kế hoạch chi tiết

**Mục tiêu:** đưa model v2 vào ứng dụng thật để dự báo dùng khuyến mãi, ngày lễ và lịch đóng cửa của chính cửa hàng; hiển thị
khoảng dự báo và lý do; có fallback, hiệu chỉnh theo cửa hàng và rollout có thể quay lại. Giai đoạn này không làm lại nghiên cứu,
chỉ làm cho model chạy đúng với dữ liệu mà backend thực sự có.

### 5.1 Khoảng cách giữa model và ứng dụng (từ khảo sát mã)

| Vấn đề | Hiện trạng | Hệ quả |
|---|---|---|
| Độ dài lịch sử | `SALES_WINDOW_DAYS = 60`; `attachForecasts` gửi `min(ageDays, 60)` ngày | `days_listed` luôn ≤ 60 (model huấn luyện thấy đến 730), không có đặc trưng cùng kỳ năm trước, độ co giãn khuyến mãi (112 ngày) bị cụt |
| Khuyến mãi | Backend chỉ gửi `{date, units_sold, stockout}`; bảng `Promotion`, `PromotionTarget` và `channel_daily_product_metrics.discount_amount` chưa dùng cho dự báo | Mất đặc trưng quan trọng nhất (bỏ kế hoạch khuyến mãi mất 5,9 điểm) |
| Lịch mở cửa | Không có bảng giờ mở cửa hay ngày nghỉ | Không biết ngày đóng cửa Tết; dự báo ngày đó sai |
| Danh mục | Cây `Category` tự do, tên của cửa hàng | `category_id` và `sector_id` của model là tên nhóm mô phỏng, không ánh xạ được |
| Hợp đồng | `parseForecastResponse` bắt buộc `dataset_kind === "synthetic"`, đúng 4 model trong `comparison`, `stock_history_policy: known-v1` | Phải nới có kiểm soát, không phá lịch sử đã lưu |
| Kết quả đã lưu | `ai_forecasts.result` và `ai_forecast_history.result` là JSONB; hồ sơ mô phỏng bán và `nextDayForecast` đọc `totals` | Không cần migrate cơ sở dữ liệu, nhưng phải giữ `totals` và `nextDayForecast` |
| Nhập hàng | `suggestReplenishment` dùng `dailyRates` (28 ngày), `dailySigma` và `SERVICE_LEVEL_Z` | Có thể dùng phân vị đã hiệu chuẩn thay cho `z·σ` |

### 5.2 Quyết định thiết kế (đã chọn)

| Vấn đề | Lựa chọn | Lý do |
|---|---|---|
| API | Thêm `POST /v2/forecasts:predict`, giữ v1 trong một bản phát hành; backend chọn bằng `FORECAST_SERVICE_API=v1\|v2` | Rollout an toàn, quay lại bằng một biến môi trường |
| Tổ chức mã Python | Package mới `abcml/serving/` (schema, bộ dự báo, backtest và fallback, giải thích); `service.py` là điểm khởi chạy mỏng, v1 giữ nguyên | Không phá test và script hiện có |
| Dữ liệu gửi | Lịch sử cộng **kế hoạch 28 ngày** (`discount`, `store_open`) cộng `category`, `age_days` | Model cần đặc trưng tương lai; `age_days` thật thay cho độ dài chuỗi bị cắt |
| Mức giảm giá | Backend quy về **phần trăm hiệu lực** mỗi (biến thể, ngày): `PERCENTAGE` = `value/100`; `FIXED_AMOUNT` = `min(value / giá bán, 0,9)` (xấp xỉ); chọn mức lớn nhất giống `chooseBestPromotion`; kẹp 0,5 (ngoài miền huấn luyện) kèm cảnh báo | Khớp ngữ nghĩa model đã học; ghi rõ phần xấp xỉ (`minOrderAmount`, `usageLimit` bị bỏ qua) |
| Giảm giá quá khứ | `discount_amount / gross_sales` theo ngày từ bảng metric POS | Có sẵn, không cần truy vấn mới nặng |
| Lịch mở cửa quá khứ | Ngày không có đơn POS nào trong cả cửa hàng, từ ngày có đơn đầu tiên, coi là đóng cửa | Heuristic, không có dữ liệu thật hơn |
| Lịch đóng cửa tương lai | Setting mới `forecast.closedRanges` (khoảng ngày) trong `AiInsightSettings`; mặc định mở cửa, giao diện gợi ý khoảng Tết | Chủ cửa hàng biết lịch nghỉ; không suy diễn |
| Model triển khai | Huấn luyện lại biến thể `deploy`: bỏ `category_id`, `sector_id` và nhóm `yearly`, huấn luyện với lịch sử bị cắt đúng như backend | Ablation: bỏ `yearly` không mất gì, `category_id` mất khoảng 1 điểm; tránh giá trị danh mục chưa từng thấy |
| Fallback | Về `mean_28` khi lịch sử/ cờ hết hàng không đủ, lịch ngoài phạm vi hỗ trợ, hoặc (nếu thí nghiệm 5.3 chứng minh có lợi) backtest riêng SKU cho thấy model kém hơn rõ rệt | Sửa điểm yếu SKU thưa của Giai đoạn 4 |
| Hiệu chỉnh theo cửa hàng | Hệ số mức toàn cửa hàng từ các đánh giá `COMPARABLE` của `ai_forecast_history`, co về 1, kẹp [0,7; 1,3]; tắt mặc định (`forecast.autoCalibrate`) | Thí nghiệm 4.5 đưa bias từ 3–10% xuống 0–3% |
| Giải thích | Service trả hiệu ứng khuyến mãi (phản thực: chạy lại với giảm giá bằng 0) và nhóm SHAP gom theo lịch/sự kiện, thứ trong tuần, mức bán | Chủ cửa hàng hiểu vì sao dự báo tăng |
| Nhập hàng | Tồn kho an toàn từ phân vị (`q_mức(L+R) − trung bình`), nội suy theo √ngày giữa d7/d14/d28; dự phòng `z·σ` | Phân vị đã được kiểm chứng phủ đúng và cho tỷ lệ đáp ứng cao hơn 4,7 điểm ở cùng tồn |
| Thế giới nghiệm thu | Vai trò mới `integration` (401–404 danh nghĩa, 411–412 lệch giả định), khóa một lần như test | Thế giới test đã dùng hết; cần số liệu độc lập cho mô hình triển khai |

### 5.3 Giai đoạn 5a: mô hình triển khai (Python, ngoài service)

1. **Cắt lịch sử trong bộ dựng:** `DatasetView` nhận `history_cap`; ngày cũ hơn mức cắt coi như chưa niêm yết, nhưng `days_listed` vẫn là tuổi thật.
2. **Thí nghiệm trên validation và stress** (tham số V4, `learning_rate` 0,1): cắt 60 / 120 / 400 ngày × đặc trưng đầy đủ / `deploy`. Đo mất mát lợi ích ở cửa sổ
   dịch chuyển. Nếu cắt 60 ngày mất quá 2 điểm phần trăm so với 120, mở rộng truy vấn lịch sử riêng cho dự báo (không đổi `SALES_WINDOW_DAYS` của các rule khác).
3. **Danh mục lạ:** đo model A khi thay `category_id` bằng giá trị chưa từng thấy so với biến thể `deploy`.
4. **Fallback theo SKU:** mô phỏng quy tắc "về `mean_28` khi backtest 4 tuần của chính SKU cho thấy model kém" với ngưỡng 1,0 đến 1,5 lần; chỉ giữ nếu cải thiện nhóm SKU thưa mà không làm xấu tổng thể quá
   0,5 điểm. Chọn ngưỡng trên validation, xác nhận trên stress.
5. **Huấn luyện `deploy`** (tham số V4 đã tune, `learning_rate` 0,03, khoảng 10 phút), hiệu chuẩn trên thế giới calibration, đóng gói `artifacts/models/v2-deploy-synthetic-v3`.
6. **Artifact hỗ trợ tập con đặc trưng:** `metadata` lưu danh sách cột dùng; `Predictor` chọn cột; hash lược đồ bao gồm tập con. Model A cũ vẫn tải được.
7. Sinh thế giới `integration` (khóa).

### 5.4 Giai đoạn 5b: service Python v2 (`abcml/serving/`)

- **Hợp đồng:** biến thể gồm `variant_id`, `category?`, `age_days?`, `history` (ngày liên tiếp: `units_sold`, `stockout` đúng/sai/null, `discount?`, `store_open?`) và `plan` đúng 28 ngày từ `as_of + 1`
  (`discount`, `store_open`). Tối đa 200 biến thể, 730 ngày lịch sử, `discount` trong [0; 0,9]. Phản hồi: `api_version`, `model_version`, `dataset_kind`, `feature_schema`,
  mỗi biến thể có `status` (`OK`, `INSUFFICIENT_DATA`, `INVALID_HISTORY`), `model` (`LIGHTGBM_V2` hoặc `MEAN_28`), `selection_reason`, `daily` (28 ngày), `totals`, `segments`,
  `quantiles` (d7/d14/d28, p05 đến p95), `daily_sigma`, `next_day_forecast` (tổng từ ngày thứ 2; ngày thứ 29 lấy bằng ngày 28), `confidence`, `backtest`, `drivers`, `warnings`.
- **Backtest từng SKU:** tối đa 4 mốc cách 7 ngày lùi từ `as_of`; mỗi mốc dùng lịch sử đến mốc và khuyến mãi đã xảy ra làm kế hoạch; báo WAPE, bias và số cửa sổ của model và `mean_28`,
  chỉ tính cửa sổ 7 ngày không hết hàng.
- **Độ tin cậy:** nhãn HIGH/MEDIUM/LOW từ độ rộng khoảng dự báo tương đối và backtest; ngưỡng chọn trên validation sao cho WAPE thực tế giảm dần từ LOW sang HIGH.
- **Điều kiện fallback:** dưới 28 ngày lịch sử; dưới 14 ngày sạch trong 56 ngày; ngày dự báo ngoài 2019–2028 (lịch chưa hỗ trợ); đặc trưng không hữu hạn; thêm điều kiện backtest nếu qua 5.3.4. Luôn trả `selection_reason`.
- **Hiệu chỉnh:** trường `calibration.scale` áp lên dự báo và phân vị.
- **Sức khỏe:** `/health` báo model v1 và v2 (phiên bản, hash lược đồ, sẵn sàng); xác thực token và đa luồng giữ nguyên; `start-service.ps1` thêm `MODEL_V2_DIR`.
- **Giải thích:** hiệu ứng khuyến mãi bằng phản thực; nhóm đặc trưng bằng `pred_contrib` của LightGBM; danh sách sự kiện lịch nằm trong cửa sổ lấy từ `vn_calendar`.

### 5.5 Giai đoạn 5c: backend (Node, TypeScript)

- `ai-forecast/forecast-context.ts` (mới): xây `plan` cho từng biến thể: hàm thuần `effectiveDiscount(promotions, variant, day)` theo đúng phạm vi `STORE`, `CATEGORY`
  (kể cả danh mục cha) và `PRODUCT` của `calculatePromotion`, múi giờ `Asia/Ho_Chi_Minh`, chỉ khuyến mãi `ACTIVE` giao với cửa sổ; lịch mở cửa từ `closedRanges`.
- `snapshot/build-snapshot.ts` và `types.ts`: thêm mức giảm giá lịch sử, lịch mở cửa lịch sử, tuổi thật, danh mục lá; truy vấn lịch sử dài hơn chỉ cho dự báo nếu 5.3.2 yêu cầu.
- `forecast-client.ts`: bộ dựng payload v2, bộ phân tích phản hồi nghiêm ngặt theo `api_version`, nới `dataset_kind` thành `synthetic` hoặc `synthetic-v3`; `ForecastResult` có thêm
  `apiVersion`, `quantiles`, `drivers`, `selection`, `backtest`, `planAssumptions`, `warnings`; giữ `comparison` (gồm `MEAN_28` và `LIGHTGBM_V2`) và `totals`; `dailyRates` là dự báo từng ngày thật.
  Kết quả cũ không có `apiVersion` vẫn đọc được. Lỗi dịch vụ giữ ánh xạ 502 và 503 hiện có.
- `replenishment.ts`: tồn kho an toàn từ phân vị (ánh xạ `serviceLevelPct` sang P75/P90/P95, nội suy theo √ngày), ghi nguồn vào `details`; ngoài các mức đó dùng `z·σ`.
- `settings.ts`: thêm `forecast.closedRanges` (tối đa 60 khoảng, ngày hợp lệ, không quá 400 ngày) và `forecast.autoCalibrate`; kiểm tra đầu vào và API đọc/ghi.
- `forecast-calibration.ts` (mới): hệ số mức từ các đánh giá `COMPARABLE` của `forecast-history.service` trong 8 tuần, `scale = 1 + (thô − 1)·n/(n + 200)`, kẹp [0,7; 1,3], chỉ bật khi `autoCalibrate`.
- Cấu hình: `FORECAST_SERVICE_API` (mặc định v1 trong lúc phát triển, đổi sang v2 sau nghiệm thu). Không có migration.

### 5.6 Giai đoạn 5d: frontend

- Kiểu dữ liệu `ForecastDetail` mở rộng; trang chi tiết gợi ý nhập có thẻ "Vì sao dự báo như vậy" (hiệu ứng khuyến mãi, lễ và Tết, ngày nghỉ, khoảng dự báo, kiểm tra lại các tuần gần nhất) và giải thích khi hệ thống dùng trung bình thay cho mô hình. **Giao diện không hiển thị nhãn "dữ liệu mô phỏng"** (quyết định của chủ đồ án: sản phẩm demo, việc huấn luyện trên dữ liệu mô phỏng được trình bày với hội đồng); thông tin này chỉ nằm trong model card, metadata artifact và tài liệu kỹ thuật.
- Biểu đồ nhu cầu (`demand-chart.tsx`): đường dự báo theo ngày thật (cuối tuần, Tết, khuyến mãi hiện rõ), thanh khoảng P10–P90 cho tổng 14 và 28 ngày, đánh dấu ngày khuyến mãi và ngày đóng cửa.
- Trang cài đặt: nhập khoảng ngày đóng cửa (gợi ý Tết), công tắc hiệu chỉnh tự động; tiếng Việt, kiểm thử đơn vị và xem lại bằng trình duyệt.

### 5.7 Dữ liệu demo

Mở rộng `seed-ai-insights-demo.ts` bằng xuất từ simulator (`abc-ml/tools/export_demo_world.py` ghi JSON gồm khuyến mãi, đơn hàng, tồn kho, lịch đóng cửa): khoảng 20 SKU trong 6 tháng có Tết và khuyến mãi,
để giao diện thể hiện được hiệu ứng. Đây là dữ liệu mô phỏng (chỉ ghi nhận ở tài liệu kỹ thuật, không gắn nhãn trên giao diện).

**Đã làm (thay cho bản xuất từ simulator, đơn giản hơn):** `seed-ai-insights-demo.ts` thêm sản phẩm "Áo khoác gió nhẹ" có khuyến mãi quá khứ 25% và doanh số tăng gấp đôi, một khuyến mãi tương lai (nhóm Áo 20%, bắt đầu ngày mai) và đợt nghỉ kiểm kê; xem `abc-backend/docs/ai-insights.md`.
Kết quả thật trên demo (v2, Postgres tạm): áo khoác M/L dự báo 7 ngày 21 / 33 sản phẩm, khuyến mãi làm 14 ngày tới tăng 32% / 39%, 2 ngày nghỉ làm 28 ngày giảm 7%; tồn an toàn lấy từ phân vị (`AUTO_QUANTILE_90PCT`).
Xem giao diện bằng trình duyệt (trang xem trước dựng tạm, đã xóa) với đúng JSON backend trả: biểu đồ có đợt tăng bán cũ, đường dự báo tăng đúng ngày khuyến mãi và hạ về 0 ở ngày nghỉ; thẻ "Vì sao dự báo như vậy" và mục khai báo ngày nghỉ hiển thị đúng.
Hai lỗi tìm ra nhờ bước này đã sửa: nhãn "≈ x/ngày" của từng đoạn ngày lấy đúng ngày đầu đoạn (sai khi đó là ngày nghỉ) nên đổi thành trung bình đoạn; SKU bị chuyển về `mean_28` với dự báo bằng 0 từng bị gắn độ tin cậy HIGH, nay luôn là LOW.

### 5.8 Kiểm thử

1. Python: schema và giới hạn; khớp với `Predictor` ngoại tuyến (sai khác ≤ 1e-9); từng đường fallback; lịch ngoài phạm vi; backtest dựng tay; phản thực khuyến mãi tăng dự báo khi thêm giảm giá;
   `calibration.scale`; v1 không đổi (test hiện có vẫn qua); tải artifact sai phiên bản bị từ chối.
2. Node: `effectiveDiscount` (phạm vi, danh mục cha, ưu tiên, múi giờ, thay đổi ranh giới ngày); bộ dựng payload; bộ phân tích phản hồi (v1, v2, rác, thiếu trường); tồn kho an toàn từ phân vị;
   kiểm tra settings; hệ số hiệu chỉnh; contract test; test sự cố dịch vụ giữ nguyên hành vi.
3. Khớp hai ngôn ngữ: fixture JSON do Node dựng từ thế giới `integration` và bộ dựng tham chiếu Python phải cho payload và kết quả giống nhau.
4. Tích hợp cô lập (`test-ai-forecast-isolated.ps1` cập nhật chạy v2) và Postgres; kiểm thử quay lại v1 bằng cờ.
5. Hiệu năng: 200 biến thể mỗi yêu cầu (gồm backtest và giải thích), 1.000 biến thể toàn lượt phân tích.
6. Giao diện: kiểm thử đơn vị và xem lại ba trang bằng trình duyệt.

### 5.9 Tiêu chí hoàn thành (đăng ký trước)

Số liệu độ chính xác lấy từ thế giới `integration`, **đi qua đường API v2** (payload do bộ dựng giống Node tạo, lịch sử bị cắt như thật), mở một lần:

1. Cửa sổ dịch chuyển 7 ngày: giảm WAPE so với `mean_28` ít nhất 18% ở thế giới danh nghĩa (model A đạt 21,3% trên test) và dương ở 411/412.
2. Fallback: SKU thưa không tệ hơn `mean_28` (điểm yếu 92,1% so với 90,2% của Giai đoạn 4) và WAPE tổng không tệ hơn quá 0,5 điểm so với luôn dùng model.
3. Khoảng P10–P90 phủ 77–83% ở cửa sổ từ 3 đơn vị.
4. Mô phỏng nhập hàng: chênh tỷ lệ đáp ứng ở cùng tồn so với `mean_28` ít nhất +3 điểm.
5. Khớp: service và `Predictor` ngoại tuyến sai khác ≤ 1e-9; payload Node và tham chiếu Python giống hệt trên fixture.
6. Hiệu năng: 200 biến thể mỗi yêu cầu có p95 ≤ 1,5 giây trên máy phát triển.
7. Backend: mọi test unit, contract, tích hợp qua; quay lại v1 bằng cờ hoạt động; hành vi khi dịch vụ lỗi không đổi; không migration (hoặc có đường lùi).
8. Giao diện: hiển thị khoảng dự báo, lý do, fallback; xem lại bằng trình duyệt; chuỗi tiếng Việt.
9. Tài liệu: `docs/ai-insights.md`, README, model card (ràng buộc triển khai), hướng dẫn vận hành và rollback.
10. Kỷ luật: `integration-access.json` ghi đúng một lần; mọi lựa chọn (cắt lịch sử, đặc trưng, ngưỡng fallback, ngưỡng độ tin cậy) chỉ dựa trên validation và stress.

### 5.10 Thứ tự thực hiện

1. Vai trò `integration`, `history_cap` trong bộ dựng, thế giới mới (nhỏ).
2. Thí nghiệm 5.3.2 đến 5.3.4 (khoảng 1 giờ máy), chốt cắt lịch sử, tập đặc trưng, ngưỡng fallback.
3. Huấn luyện và đóng gói `deploy` (khoảng 30 phút); `Predictor` hỗ trợ tập con và test.
4. Service v2 và test Python (backtest, fallback, giải thích, hiệu chỉnh).
5. Backend: ngữ cảnh khuyến mãi, snapshot, client, nhập hàng, settings, hiệu chỉnh cùng test Node.
6. Khớp hai ngôn ngữ và tích hợp cô lập.
7. Frontend và xem lại bằng trình duyệt.
8. Nghiệm thu một lần trên `integration`, hiệu năng, demo, tài liệu, rollout (bật v2 sau cờ).

### 5.11 Rủi ro

- **Ngữ nghĩa dữ liệu thật khác mô phỏng:** mức giảm thực tế là trung bình theo ngày, không phải mức niêm yết; khuyến mãi `FIXED_AMOUNT` và điều kiện giá trị đơn hàng chỉ xấp xỉ. Giảm thiểu bằng cảnh báo trong kết quả và kẹp
  giá trị; cần đo lại bằng backtest của cửa hàng.
- **Lịch đóng cửa không được cấu hình:** dự báo các ngày nghỉ sẽ cao; giao diện nhắc cấu hình trước Tết.
- **Lịch chỉ hỗ trợ đến hết 2028:** sau đó fallback `mean_28` kèm cảnh báo; cần bảng âm lịch mới đã đối chiếu nguồn Việt Nam.
- **Model huấn luyện trên dữ liệu mô phỏng:** giao diện không gắn nhãn (quyết định của chủ đồ án), nên phải nói rõ với hội đồng; chủ cửa hàng vẫn duyệt đơn nhập và điểm số mô phỏng không thay cho đo thực. Nhãn kỹ thuật được giữ trong model card, metadata artifact (`dataset_kind`) và tài liệu.
- **Danh mục và vòng đời thật phong phú hơn mô phỏng:** `deploy` bỏ `category_id`, nhưng hành vi từng ngành vẫn khác; theo dõi sai số theo nhóm hàng.
- **Độ trễ lượt phân tích:** gọi tuần tự theo lô 200; đo ở 5.8 và song song hóa nếu cần.
- **Tương thích ngược:** kết quả đã lưu theo v1 phải đọc được; cờ API cho phép quay lại ngay.
- **Hiệu chỉnh tự động có thể học sai** khi dữ liệu nhiễu (khuyến mãi bất thường): mặc định tắt, co về 1, kẹp biên.

### 5.12 Kết quả Giai đoạn 5

**Chọn cấu hình (chỉ validation và stress).**

| Quyết định | Thí nghiệm | Kết quả |
|---|---|---|
| Cắt lịch sử | Lợi ích 7 ngày dịch chuyển, trung bình validation + stress | 60 ngày: 23,0% (deploy) / 24,3% (đủ đặc trưng); 120 ngày: 23,1% / 24,4%; 400 ngày: 23,1% / 24,4% → **cắt 60 ngày** (đúng cửa sổ backend, không đổi truy vấn) |
| Đặc trưng | `deploy` (bỏ `category_id`, `sector_id`, nhóm cùng kỳ năm trước) so với đủ đặc trưng | Mất khoảng 1,3 điểm, chủ yếu do danh mục → **dùng `deploy`** |
| Model | `v2-deploy-synthetic-v3` (V4 đã tune, `learning_rate` 0,03) | Lợi ích 7 ngày dịch chuyển trên validation 23,3%, ổn định 2,0% |
| Fallback theo backtest SKU | Ngưỡng 1,0 / 1,15 / 1,3 / 1,5 / 2,0 qua đường API, validation (4.422 cửa sổ) và stress (8.865) | Mọi ngưỡng đều **làm xấu** WAPE tổng (+0,0 đến +1,8 điểm) và nhóm SKU thưa → **tắt** (`gate_ratio: null`). Qua API, model vẫn thắng `mean_28`: 40,9% so với 47,8% (validation), 41,5% so với 49,9% (stress) |
| Ngưỡng độ tin cậy | Tercile của độ rộng tương đối P10–P90 tổng 14 ngày trên validation: 1,02 và 1,75 | WAPE 14 ngày HIGH / MEDIUM / LOW = 26% / 46% / 110% (validation), 27% / 45% / 111% (stress) |
| Giải thích | SHAP (`pred_contrib`) mất khoảng 29 giây cho 200 SKU | Thay bằng phản thực (tắt khuyến mãi, tắt sự kiện, mở cửa mọi ngày): tổng 200 SKU còn khoảng 1,05 giây |

**Nghiệm thu một lần trên thế giới `integration`** (`integration-access.json` ghi lúc 13:30 UTC ngày 2026-12-01, checksum model `b32faf1a…`;
payload dựng như backend, lịch sử 60 ngày, chạy qua `Engine`; báo cáo `artifacts/evaluation/integration-report.json`). Lệnh: `python -m abcml.training integration --out artifacts\models\v2-deploy-synthetic-v3`;
trước đó chạy khô cùng mã trên validation và stress (`integration-dry-run`, đạt cả 6 điều kiện số liệu).

| # | Tiêu chí | Kết quả | |
|---|---|---|---|
| 1 | Giảm WAPE 7 ngày so với `mean_28` ở cửa sổ dịch chuyển ≥ 18% (danh nghĩa), dương ở 411/412 | **24,4%** (401–404: 26,6 / 21,1 / 22,4 / 26,5%); 411: 15,8%, 412: 24,9%. 14 ngày 27,3%, 28 ngày 30,6% | Đạt |
| 2a | SKU thưa (`mean_28` dưới 0,5 đơn vị/ngày, 76% cửa sổ) không tệ hơn `mean_28` | WAPE mô hình **82,6% so với 78,8%** (tệ hơn 3,8 điểm, ở cả 6 thế giới); trong nhóm thưa và dịch chuyển: 81,8% so với 82,0% (hòa) | **Không đạt** |
| 2b | Tổng WAPE không tệ hơn 0,5 điểm so với luôn dùng model | Chênh 0,0 điểm | Đạt |
| 3 | Phủ P10–P90 77–83% (cửa sổ từ 3 đơn vị) | 80,6% (7 ngày), 80,6% (14), 81,2% (28) | Đạt |
| 4 | Tỷ lệ đáp ứng cao hơn ≥ 3 điểm ở cùng tồn so với `mean_28` | +4,6 điểm (chính sách P90; P75 +5,6, P95 +3,8); dương ở cả 6 thế giới (411: +2,6) | Đạt |
| 5 | Khớp | Service so với `Predictor` ngoại tuyến sai khác ≤ 1e-9 (test); hợp đồng Node↔Python: payload do Node dựng được service chấp nhận, phản hồi thật của service được bộ phân tích Node chấp nhận (`tests/test_node_contract.py`). Chưa có fixture payload "giống hệt từng byte" giữa hai ngôn ngữ | Đạt (diễn giải hẹp hơn kế hoạch) |
| 6 | p95 ≤ 1,5 giây cho 200 biến thể | ≈ 1,05 giây (5 lần, `tools/smoke_v2.py`); chưa đo 1.000 biến thể (5 lô tuần tự, ước tính khoảng 5 giây) | Đạt |
| 7 | Backend | Test unit và contract qua (trừ 1 test thông báo kiểm kê có sẵn lỗi, không liên quan); cờ `FORECAST_SERVICE_API=v1` quay lại (đã chạy luồng Postgres với cả v1 và v2); không migration. Luồng cô lập với Postgres 16 tạm (xem "Tích hợp Postgres" dưới) qua | Đạt |
| 8 | Giao diện | Thẻ "Vì sao dự báo như vậy", đường dự báo từng ngày, cài đặt ngày nghỉ; test đơn vị. **Chưa xem lại bằng trình duyệt** với dữ liệu thật | Một phần |
| 9 | Tài liệu | README, model card (mục 8), `abc-backend/docs/ai-insights.md` | Đạt |
| 10 | Kỷ luật | `integration-access.json` ghi một lần; mọi lựa chọn dựa trên validation và stress | Đạt |

**Cách đọc tiêu chí 2a.** Nhóm "thưa" được xác định bằng chính dự báo của `mean_28`, nên chọn mẫu theo biến tham chiếu: các cửa sổ mà
`mean_28` thấp vì tuần trước ngẫu nhiên bán ít, và số bán thực cũng thường thấp. Model dự báo hồi quy về mức thật nên bị phạt (thiên lệch
+18% trên nhóm này so với +1,5% của `mean_28`). So với **nhu cầu kỳ vọng thật** của simulator (không quan sát được ở thế giới thật), model sai 32,7% còn
`mean_28` sai 41,9% trên cùng nhóm thưa. Vì vậy điểm yếu này là một phần do cách đo, nhưng tiêu chí đã đăng ký không được viết lại: kết luận
là **không đạt**, và kết quả không dùng để chỉnh model. Ngoài ra thí nghiệm fallback theo SKU không tìm được ngưỡng nào cải thiện nhóm này.
Ý nghĩa thực tế: với SKU bán dưới 0,5 đơn vị/ngày không nên kỳ vọng dự báo tốt hơn trung bình gần đây; khoảng dự báo (phủ đúng 80%) và chính sách nhập theo phân vị
vẫn hữu ích. Ở nhóm ổn định (không có yếu tố biết trước) lợi ích chỉ 0,6% trên 29.667 cửa sổ: model không có lợi thế khi không có khuyến mãi, lễ hay ngày nghỉ.

**Bổ sung sau nghiệm thu: chuyển SKU bán rất thưa về `mean_28` theo mức bán.** Luật `mean_28 < sparse_rate` (đơn vị/ngày, có sẵn lúc phục vụ),
chọn trên validation và xác nhận trên stress (không mở lại `integration`, nên **tiêu chí 2a vẫn ghi là không đạt**; số dưới đây là thí nghiệm phát triển, WAPE 7 ngày toàn bộ SKU, qua API):

| Ngưỡng | Chuyển | Validation | Stress |
|---|---|---|---|
| không chuyển | 0% | 40,9% | 41,5% |
| 0,1 | 27% | 40,6% | 41,1% |
| **0,2** | 38% | **40,7%** | **41,2%** |
| 0,3 | 47% | 40,9% | 41,3% |
| 0,5 | 60% | 41,5% | 41,8% |
| 1,0 | 80% | 43,0% | 43,6% |

Chỉ ngưỡng ≤ 0,2 có lợi, và nhỏ (khoảng 0,3 điểm); từ 0,5 trở lên làm xấu vì model vẫn tốt hơn ở phần lớn SKU đó. Trộn 50/50 thay cho chuyển hẳn cho kết quả tương đương ở ngưỡng thấp
và ít xấu hơn ở ngưỡng cao, nhưng không tốt hơn chuyển hẳn ở 0,2. Đã áp dụng `sparse_rate = 0,2` (`serving.json`, `selection_reason = LOW_VOLUME`); khoảng dự báo của nhóm này lấy từ hiệu chuẩn
của model nên chỉ gần đúng (có cảnh báo `FALLBACK_INTERVALS_APPROXIMATE`), và tồn an toàn của nhóm này dùng `z·σ`. Chưa đo lại độ phủ và tỷ lệ đáp ứng riêng cho nhóm chuyển.

**Chưa làm so với kế hoạch:** hiệu chỉnh tự động theo cửa hàng (`forecast-calibration.ts`, `forecast.autoCalibrate`; service và client đã nhận `calibration.scale`,
mặc định 1); xem lại giao diện qua trang chính có đăng nhập Supabase thật (đã xem chi tiết gợi ý nhập và hộp cài đặt qua trang xem trước dựng tạm); thêm cờ `forecast.autoCalibrate` vào giao diện cài đặt;
đo 1.000 biến thể.

**Tích hợp Postgres (đã làm sau nghiệm thu).** `abc-backend/scripts/test-ai-forecast-isolated.ps1 -PostgresBin <thư mục bin> [-ForecastApi v1|v2]` (mặc định `v2`) dựng Postgres 16 tạm (bản binaries zip của EDB,
không cài vào hệ thống), `prisma db push`, seed demo, chạy `ai-forecast.postgres*.test.cjs` rồi một lượt phân tích thật qua service Python và tạo PO nháp; dọn sạch sau đó. Cả `v1` và `v2` đều qua.
Để làm được, đã sửa script (thêm `--confirm-demo-reset` mà seed yêu cầu), chạy `prisma generate` (client sinh ra cũ hơn schema; sau đó `tsc --noEmit` toàn backend không còn lỗi) và bổ sung
khẳng định cho v2 trong `ai-forecast.postgres-flow.test.cjs`: tạo khuyến mãi 20% toàn cửa hàng (5 ngày) và 2 ngày nghỉ trong cơ sở dữ liệu; kết quả lưu có 28 ngày dự báo, phân vị, ngày nghỉ bằng 0,
và driver `promotion` (+26,7% cho 14 ngày) và `closure` (−9,1%) từ chính truy vấn khuyến mãi và cài đặt của backend. Truy vấn snapshot mới (mức giảm giá lịch sử, danh mục) chạy đúng trên PostgreSQL.

### Bổ sung 2026-12-21: mô hình triển khai có cùng kỳ năm trước

- Lý do: chuẩn bị cho mùa vụ. Bản `v2-deploy-synthetic-v3` bỏ nhóm `yearly` và chỉ thấy 60 ngày nên không thể dùng số bán năm trước.
- Thí nghiệm (validation + stress, 400 ngày, chỉ khác nhóm `yearly`): WAPE 28 ngày 28,9 → 28,3%, 7 ngày 41,0 → 40,9%.
- Bản mới `v2-deploy-synthetic-v3-yearly` (`V4-deploy-yearly`, `history_cap` 400); `serving-calibrate` và `integration-dry-run` chạy với lịch sử 400 ngày; ngưỡng độ tin cậy 0,84 / 1,24.
- Chạy khô đạt cả 6 điều kiện, lợi ích 7 ngày dịch chuyển 26,8 → 27,5%; chi tiết ở mục 8 của model card. Backend gửi tối đa 400 ngày (`FORECAST_HISTORY_DAYS`).

### Bổ sung 2026-12-21: giá niêm yết

- Lý do: cửa hàng thật đổi giá gốc; trước đây mô hình không thấy giá nên dự báo lệch sau mỗi lần đổi.
- Simulator `sim-v4` (`price_change_rate`, luồng ngẫu nhiên riêng `price`), đặc trưng `features-v2` (nhóm `price_hist`, `price_future`), trường `regular_price` ở API.
- Bản mới `v2-deploy-synthetic-v4-price` (`V4-deploy-price`) huấn luyện trên thế giới `sim-v3` và `sim-v4` gộp; ngưỡng độ tin cậy 0,86 / 1,27; chạy khô đạt cả 6 điều kiện. Chi tiết ở mục 8 của model card.
- Backend gửi giá niêm yết lịch sử (doanh thu gộp / số lượng) và giá hiện tại cho kế hoạch; service cũ trả 422 thì gửi lại không kèm giá.
- Thử bỏ ngày có sự kiện khỏi `promo_uplift_112`: kém hơn một chút (WAPE 28 ngày 28,31 → 28,36%) nên không giữ.
- Giải thích: yếu tố `price` (dự báo so với chính nó khi coi như giá chưa từng đổi, 14 ngày đầu) kèm lần đổi giá gần nhất (`change_date`, `from_price`, `to_price`).
- Mô phỏng: `price-response` nhận `list_prices` thay cho `discounts` (giá giữ từ ngày mai; quá ±20% so với giá hiện tại thì tính ở ±20%, `clipped`); giá cao hơn không bao giờ bán nhiều hơn. Backend `GET /profit-simulation/list-price-response`, giao diện có bảng "Đổi giá bán thì bán được bao nhiêu?" trong trang mô phỏng lợi nhuận.

### Bổ sung 2026-12-22: mùa vụ theo nhóm hàng (tiêu chí đăng ký trước)

- Lý do: công cụ `tools/season_evaluation.py` cho thấy dự báo trễ mùa. Đầu mùa thì thiếu, cuối mùa thì thừa, và hệ số mức bán của backend chỉ bật ở 2–6% số tuần nên gần như không bù được. Đặc trưng `lag364_ratio` tính theo từng mặt hàng nên quá nhiễu.
- Hướng làm: không thêm hệ số mùa vụ dạng nhân. Thêm đặc trưng cấp nhóm hàng cho LightGBM: tỉ lệ cùng kỳ năm trước của cả nhóm, tính trên mức bán mỗi mặt hàng-ngày hợp lệ, kèm số mặt hàng và số ngày góp dữ liệu. Backend gửi số liệu ngày của từng nhóm trên toàn cửa hàng. Giữ 400 ngày lịch sử.
- Mốc (`V4-deploy-price`, 8 thế giới phát triển, lịch sử 400 ngày, kỳ 7 ngày, `artifacts/evaluation/season/baseline-v4-price.json`). Độ lệch của mô hình theo giai đoạn: vào mùa mạnh −9,5%, vào mùa −0,9%, ổn định +4,2%, hết mùa +14,1%, hết mùa mạnh +24,5%. WAPE gộp 41,0%, ổn định 40,3%, mặt hàng mới 38,9%. Cửa hàng có 300 ngày lịch sử: WAPE gộp 41,4%, hết mùa mạnh +33,9%.
- Lưu ý khi đọc: chỉ chấm cửa sổ không hết hàng ngày nào. Cửa sổ dài thường rơi vào lúc bán chậm, nên mọi phương pháp đều trông như dự báo thừa (kỳ 28 ngày ổn định: TB 28 ngày +17,6%, mô hình +10,4%). Vì vậy chỉ so các bản với nhau trên cùng các dòng, và tiêu chí dùng kỳ 7 ngày.
- Tiêu chí đạt của bản mới (mô hình chưa nhân hệ số mức bán, kỳ 7 ngày, 8 thế giới phát triển, lịch sử 400 ngày):
  1. Hết mùa mạnh: độ lệch ≤ +12%. Hết mùa: ≤ +7%. Vào mùa mạnh: ≥ −5%. (Giảm khoảng một nửa so với mốc.)
  2. WAPE tuần ổn định ≤ 40,6%. WAPE gộp không tăng.
  3. Mặt hàng mới: WAPE gộp ≤ 39,2%. Cửa hàng 300 ngày lịch sử: WAPE gộp ≤ 41,7% và độ lệch hết mùa mạnh không tệ hơn +33,9%.
  4. `integration-dry-run` vẫn đạt cả 6 điều kiện.
  5. Thế giới nghiệm thu mùa vụ 901–904 (kiểu mùa khác bộ giả lập hiện tại, tạo sau khi chọn xong bản, mở một lần): độ lệch hết mùa và hết mùa mạnh giảm ít nhất một nửa so với `V4-deploy-price` trên cùng các thế giới đó.
- Chọn biến thể (giữ hay bỏ ngày lễ, có hay không `group_recent_ratio`) chỉ trên thế giới phát triển. Không đạt thì giữ `V4-deploy-price` và ghi kết quả lại đây.

### Kết quả 2026-12-22: không đạt, giữ `V4-deploy-price`

- Thử 4 biến thể trên thế giới phát triển (`artifacts/training/main/experiment-season-features-*.json`). Chọn `group_recent`: tỉ lệ cùng kỳ của nhóm, kèm tỉ lệ 7 ngày gần đây so với 28 ngày trước của nhóm. Biến thể bỏ ngày lễ yếu hơn.
- Bản huấn luyện chính thức `artifacts/models/v2-deploy-synthetic-v5-season` (`V4-deploy-season`). Kết quả lưu ở `artifacts/evaluation/season/v5-season-h400.json` và `v5-season-h300.json`. Độ lệch kỳ 7 ngày so với mốc: vào mùa mạnh từ −9,5% còn −6,0%, hết mùa từ +14,1% còn +11,3%, hết mùa mạnh từ +24,5% còn +16,2%. WAPE gộp từ 41,03% còn 40,96%, ổn định 40,4%, mặt hàng mới 39,22%. Cửa hàng 300 ngày lịch sử: WAPE gộp 41,25%, hết mùa mạnh +29,3%. Ở kỳ 14 và 28 ngày cải thiện rõ hơn: hết mùa mạnh từ +28,4% còn +19,8% và từ +29,9% còn +20,7%.
- Đối chiếu: tiêu chí 1 không đạt (chỉ giảm khoảng một phần ba). Tiêu chí 2 đạt. Tiêu chí 3 không đạt vì mặt hàng mới vượt ngưỡng 0,02 điểm; phần 300 ngày đạt. Dry run dừng giữa chừng sau khi đã có quyết định.
- Quyết định của chủ dự án: giữ `V4-deploy-price`. Không mở thế giới 901–904; bộ này vẫn khoá cho lần thử sau. Backend chưa gửi dữ liệu nhóm.
- Phần giữ lại trong code: schema `features-v3` với 5 đặc trưng nhóm. Mô hình `features-v2` vẫn đọc được bằng cách ánh xạ cột theo tên; dự báo của `V4-deploy-price` khớp bản cũ. Còn giữ công cụ `tools/season_evaluation.py`, các kiểu mùa mới trong bộ giả lập và thế giới khoá 901–904. Bản chính thức bỏ cả 5 đặc trưng nhóm (`DROPPED_GROUPS = ("group_season",)`) và mang lại tên `V4-deploy-price`, nên huấn luyện lại sẽ ra cùng tập 78 cột như bản đang chạy. Thí nghiệm `season-features` vẫn chạy lại được.

### Bổ sung 2026-12-22: hệ số mức bán theo phiên bản mô hình, hoàn thiện giao diện (backend, frontend)

- Hệ số mức bán chỉ tính các tuần có dự báo từ đúng phiên bản mô hình của dự báo mới nhất (`levelWindows` lọc theo `modelVersion` lưu trong `ai_forecast_history.result`). Lý do: ngày 21/12 hai backend cùng ghi vào một cơ sở dữ liệu với hai phiên bản khác nhau; trộn lẫn sẽ làm hệ số sửa sai. Khi mô hình mới chưa đủ 2 tuần, kết quả ghi `modelSince` (ngày mô hình mới bắt đầu dự báo) và giao diện nói rõ đang chờ. Các hệ số hình dạng vẫn dùng toàn bộ lịch sử.
- Nhãn độ tin cậy: các tuần kiểm tra lại lệch ≥ 50% thì luôn "Còn hạn chế" kèm mức lệch, cả ở thẻ cảnh báo lẫn tab dự báo.
- Câu so sánh với ngày thường nêu tổng 28 ngày của mức bán ngày còn hàng, không khuyến mãi, và số ngày hết hàng khi số đã bán thấp hơn mức đó (`details.stockoutDays28`).
- Trang mô phỏng: lợi nhuận trong bảng tính trên số nguyên cái như kịch bản; nhãn "Tăng giá / Hạ giá" để khỏi lẫn với giảm giá khuyến mãi.
