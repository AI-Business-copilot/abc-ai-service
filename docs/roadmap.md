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
| 0 | Dọn dẹp, chuyển nghiên cứu hướng cũ vào `legacy/` | Test core vẫn qua, service/backend không đổi |
| 1 | Lịch Việt Nam + simulator v3 (khuyến mãi, lễ, Tết, vòng đời, hết hàng) | Test qua; kiểm tra headroom: biết yếu tố tương lai giảm rõ sai số trong cửa sổ sự kiện |
| 2 | Đặc trưng (quá khứ + tương lai đã biết) và bộ dựng cửa sổ huấn luyện | Test chống rò rỉ: đặc trưng chỉ dùng thông tin có tại thời điểm dự báo |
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
