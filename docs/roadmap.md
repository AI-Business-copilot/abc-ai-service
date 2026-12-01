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
| 3 | Huấn luyện LightGBM: (A) toàn cục theo ngày, (B) hệ số nhân trên `mean_28`; quantile P10/P50/P90; tune bằng CV theo thời gian; SHAP | Artifact v2 có checksum, lược đồ đặc trưng, báo cáo |
| 4 | Đánh giá: cửa sổ thường / khuyến mãi / lễ / quanh Tết; test lệch giả định (đổi hệ số ±30%); ablation đặc trưng; so với baseline lịch thống kê | Báo cáo + biểu đồ, kết luận trung thực |
| 5 | Tích hợp service và backend: payload thêm khuyến mãi và lịch; bỏ ràng buộc `dataset_kind`; fallback về baseline khi model thua backtest | Test tích hợp, tài liệu |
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
