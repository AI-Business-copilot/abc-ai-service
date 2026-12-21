# abc-ml: dự báo bán hàng

Python là nơi duy nhất tính dự báo và backtest. Node.js lấy dữ liệu POS, lưu kết quả và áp dụng rule
cảnh báo, gợi ý nhập hàng; chủ cửa hàng vẫn phải duyệt PO nháp.

**Trạng thái:** service v2 (`POST /v2/forecasts:predict`) đã nối vào backend: model LightGBM huấn luyện trên thế giới
mô phỏng có cấu trúc (khuyến mãi, ngày lễ và Tết âm lịch, ngày nghỉ, hết hàng; tham chiếu thị trường Việt Nam),
có khoảng dự báo hiệu chuẩn, giải thích và fallback về `mean_28`. API v1 và model v1 vẫn chạy để quay lại.
Lộ trình và kế hoạch chi tiết từng giai đoạn: [docs/roadmap.md](docs/roadmap.md). Dữ liệu mô phỏng không
chứng minh độ chính xác tại cửa hàng thật; giao diện không gắn nhãn này (quyết định cho đồ án demo), nên phải
trình bày rõ khi bảo vệ.

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `service.py`, `forecast_core.py`, `features.py` | Service FastAPI: API v1 (model v1 cũ) và router v2 |
| `abcml/serving/` | API v2: schema, bộ dự báo (backtest từng SKU, fallback, độ tin cậy, giải thích) và router |
| `synthetic.py`, `research.py` | Generator và huấn luyện v1; backend dùng `synthetic.py` cho test tích hợp |
| `abcml/vn_calendar.py` | Lịch Việt Nam (Tết, lễ, ngày đôi, Black Friday, ngày lương), chỉ dùng thư viện chuẩn |
| `abcml/lunar_table.py` | Bảng ngày âm lịch 2018–2029, sinh bởi `tools/build_lunar_table.py` |
| `abcml/simulator/` | Simulator v3: nhu cầu có cấu trúc, khuyến mãi, hết hàng; xem bên dưới |
| `abcml/features/` | Đặc trưng v1 (74 cột: lịch sử + tương lai đã biết), bộ dựng bảng, chia tập; xem bên dưới |
| `abcml/training/` | Huấn luyện model v2: vai trò thế giới, so sánh biến thể, tune Optuna, hiệu chuẩn, giải thích, CLI |
| `abcml/model/` | Runtime model v2: artifact có checksum, `Predictor`, khoảng dự báo hiệu chuẩn (chỉ cần numpy và lightgbm) |
| `tools/` | `build_lunar_table.py` (bảng âm lịch), `signal_check.py` (kiểm tra tín hiệu đặc trưng) |
| `tests/` | Test cho các thành phần trên |
| `legacy/` | Nghiên cứu hướng cũ (H&M, REES46, Favorita, sparse, audit...), chỉ lưu trữ, không bảo trì |
| `data/`, `artifacts/` | Đầu ra cục bộ, không đưa lên Git |

## Thiết lập trên Windows

Yêu cầu Python 3.12. Từ thư mục này:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt   # chỉ để tạo lại bảng âm lịch
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Simulator v3

Nhu cầu ngày = `base × thứ × mùa vụ × sự kiện × khuyến mãi × vòng đời × nghỉ lễ × ngày lương × cửa hàng mở`,
sinh số bán bằng Negative Binomial, tồn kho theo chính sách nhập tuần có lead time nên dữ liệu bị
kiểm duyệt khi hết hàng. Mọi hệ số trong `abcml/simulator/config.py` là giả định chưa hiệu chuẩn.

```powershell
.\.venv\Scripts\python.exe -m abcml.simulator --out data\sim-v3-seed42 --seed 42
```

Thư mục đích phải chưa tồn tại. Kết quả gồm `dataset.npz`, `manifest.json` (cấu hình, seed, checksum)
và `diagnostics.json`. Các tham số chính: `--world-jitter` (ngẫu nhiên hóa giả định theo seed),
`--effect-scale` (phóng/thu hiệu ứng lễ và khuyến mãi để test lệch giả định),
`--promo-intensity`, `--tet-closure-days`. Mảng `oracle_*` (nhu cầu ẩn, hệ số) chỉ dùng để chẩn đoán,
**không** được dùng làm đặc trưng.

`diagnostics.json` có phần `headroom`: so `mean_28` với dự báo biết trước lịch, khuyến mãi và ngày
đóng cửa. Với seed 42, trên cửa sổ 7 ngày mà yếu tố biết trước thay đổi ít nhất 25%, WAPE giảm từ
49,8% xuống 37,6% (so với nhu cầu kỳ vọng không nhiễu: 40,3% xuống 18,7%); ở cửa sổ ổn định gần như
không có lợi thế (0,6%). Đây là giới hạn trên mà model dùng đặc trưng tương lai có thể đạt được.

## Đặc trưng v1

Mỗi dòng là (SKU, mốc dự báo, bước h = 1..28); nhãn là số bán của ngày đích trên các ngày đã niêm yết, mở cửa và
không hết hàng. Đặc trưng gồm lịch sử trước mốc (mức bán ngày sạch, hồ sơ thứ, độ co giãn khuyến mãi của SKU,
cùng kỳ năm trước) và thông tin biết trước của 28 ngày dự báo (lịch Việt Nam, 25 độ lệch sự kiện, ngày đóng cửa,
kế hoạch khuyến mãi). `abcml.features.compute_features` là điểm vào duy nhất cho cả huấn luyện lẫn service;
`batch_from_payload` dựng đầu vào từ dữ liệu kiểu service. Chi tiết và quyết định thiết kế: [docs/roadmap.md](docs/roadmap.md).

```powershell
.\.venv\Scripts\python.exe -m abcml.features --dataset data\sim-v3-seed42 --out data\features-v1-seed42 --stride 14
.\.venv\Scripts\python.exe -m tools.signal_check --dataset data\sim-v3-seed42
```

Thư mục đích phải chưa tồn tại. Thêm `--from-date` và `--to-date` để dựng bảng đánh giá (ví dụ `--stride 7`
cho năm 2025), truyền nhiều `--dataset` để gộp nhiều thế giới (mỗi dòng có `world_id`). Khối `eval_*` (nhu cầu
ẩn) chỉ dùng để đánh giá, không phải đặc trưng. Chia tập mặc định (`abcml.features.split`): train đến hết 2024,
validation 2025, test 2026, 20% sản phẩm theo hash giữ riêng làm "SKU chưa thấy".

Kiểm tra tín hiệu với seed 42 (LightGBM mặc định, chưa tối ưu): ở cửa sổ 7 ngày của 2025 mà yếu tố biết trước thay
đổi ít nhất 25%, WAPE giảm từ 51,3% (`mean_28`) xuống 41,0%; ở cửa sổ ổn định là 42,5% xuống 40,9%. Bản bỏ đặc trưng
tương lai không thắng được `mean_28`. Đây chỉ là kiểm tra đặc trưng, không phải đánh giá chất lượng.

## Model v2 (đã nối vào service qua bản `deploy`)

LightGBM toàn cục theo ngày (Poisson, offset baseline, ràng buộc đơn điệu theo mức giảm giá), huấn luyện trên 8 thế giới
mô phỏng với `effect_scale` và cường độ khuyến mãi khác nhau, chọn và tune trên 2 thế giới validation, hiệu chuẩn khoảng
dự báo trên 2 thế giới riêng. Mỗi seed có vai trò cố định trong `abcml/training/worlds.py` (thế giới test bị khóa, chỉ mở bằng
lệnh `test`; nạp sai vai trò sẽ báo lỗi). Quy trình và số liệu đầy đủ: mục 3.12 của [docs/roadmap.md](docs/roadmap.md).

```powershell
foreach ($stage in 'worlds','compare','tune','train','calibrate','explain') {
    .\.venv\Scripts\python.exe -m abcml.training $stage --run artifacts\training\main
}
.\.venv\Scripts\python.exe -m abcml.training package --run artifacts\training\main --out artifacts\models\v2-v4-synthetic-v3
```

Mỗi giai đoạn ghi file mới vào `--run` và không ghi đè (tune mất khoảng 45 phút, huấn luyện cuối khoảng 25 phút).
Dự báo từ artifact:

```python
from pathlib import Path
from abcml import model, features

predictor = model.load(Path("artifacts/models/v2-v4-synthetic-v3"))
batch = features.batch_from_payload(as_of, category, sector, history_rows, plan_rows)  # plan: 28 ngày kế hoạch
result = predictor.forecast(batch)[0]  # daily, totals d7/d14/d28, segments, quantiles p05..p95, daily_sigma
```

Kết quả trên thế giới validation (2025, số bán quan sát, cửa sổ không hết hàng): ở cửa sổ yếu tố biết trước dịch chuyển
ít nhất 25%, WAPE giảm 28% (7 ngày), 33% (14 ngày), 41% (28 ngày) so với `mean_28`; ở cửa sổ ổn định giảm 4%. Khoảng dự báo
P10–P90 phủ 80% trên cửa sổ có dự báo từ 3 đơn vị. Tất cả số liệu là trên dữ liệu mô phỏng, không chứng minh độ chính xác
tại cửa hàng thật.

## Đánh giá model v2 (Giai đoạn 4)

Ứng viên A là artifact `v2-v4-synthetic-v3` ở trên; ứng viên B là bản huấn luyện có xét kiểm duyệt (EM cho Poisson bị cắt phải,
`v2-v4-censored-synthetic-v3`). Các thế giới test (301–312) chỉ được mở một lần bởi lệnh `test` (ghi
`artifacts/evaluation/test-access.json`; lần hai bị từ chối). Thứ tự chạy lại:

```powershell
$run = 'artifacts\training\main'
.\.venv\Scripts\python.exe -m abcml.training worlds
.\.venv\Scripts\python.exe -m abcml.training censoring --run $run          # 3 vòng EM, khoảng 45 phút
.\.venv\Scripts\python.exe -m abcml.training censoring-gate --run $run
.\.venv\Scripts\python.exe -m abcml.training package-censored --run $run --out artifacts\models\v2-v4-censored-synthetic-v3
foreach ($stage in 'ablation','ablation-extra','curve','mixture') { .\.venv\Scripts\python.exe -m abcml.training $stage --run $run }
.\.venv\Scripts\python.exe -m abcml.training robustness --run $run --candidate A=artifacts\models\v2-v4-synthetic-v3 --candidate B=artifacts\models\v2-v4-censored-synthetic-v3
.\.venv\Scripts\python.exe -m abcml.training dry-run --candidate A=artifacts\models\v2-v4-synthetic-v3   # trên validation, không mở test
.\.venv\Scripts\python.exe -m abcml.training test --candidate A=artifacts\models\v2-v4-synthetic-v3 --candidate B=artifacts\models\v2-v4-censored-synthetic-v3
.\.venv\Scripts\python.exe -m abcml.training report                               # docs\evaluation-report.md
```

Kết quả chính trên 4 thế giới test danh nghĩa (WAPE trên số bán quan sát, so với `mean_28` theo cách service v1 tính): model A
giảm 21,3% / 27,6% / 34,6% ở cửa sổ 7 / 14 / 28 ngày có yếu tố biết trước dịch chuyển, tốt hơn quy tắc lịch thống kê (IPF) 14–27%
và tốt hơn model v1 đang chạy (43,5% so với 52,4%); khoảng P10–P90 phủ 80% ở cửa sổ từ 3 đơn vị; chính sách nhập hàng theo P90 của
model có tỷ lệ đáp ứng cao hơn 4,7 điểm phần trăm ở cùng mức tồn. Điểm yếu: đỉnh trước Tết bị đánh giá thấp khi hệ số Tết của cửa
hàng mạnh hơn trung bình huấn luyện, và SKU thưa không tốt hơn `mean_28`. Báo cáo đầy đủ: [docs/evaluation-report.md](docs/evaluation-report.md);
model card: [docs/model-card.md](docs/model-card.md).

## Chạy service (v2 và v1)

Cấu hình `FORECAST_RESEARCH_TOKEN` trong `abc-backend\.env` (chữ, số, gạch dưới hoặc gạch ngang), rồi:

```powershell
.\start-service.ps1
```

Script nạp model v2 `artifacts\models\v2-deploy-synthetic-v3-yearly` qua `MODEL_V2_DIR` (bắt buộc) và, nếu có, model v1
`artifacts\run-next-day-42` (hoặc `artifacts\run-42`) qua `MODEL_DIR`. Backend cần `FORECAST_RESEARCH_URL=http://127.0.0.1:8001`,
cùng token, và `FORECAST_SERVICE_API=v2` (mặc định) hoặc `v1` để quay lại ngay. Chỉ chấp nhận loopback.

Model triển khai huấn luyện lại bằng (khoảng 10 phút; chỉ dùng thế giới train, validation và calibration):

```powershell
.\.venv\Scripts\python.exe -m abcml.training deploy-train --out artifacts\models\v2-deploy-synthetic-v3-yearly
.\.venv\Scripts\python.exe -m abcml.training serving-calibrate --out artifacts\models\v2-deploy-synthetic-v3-yearly   # ngưỡng độ tin cậy, kiểm tra fallback
.\.venv\Scripts\python.exe tools\smoke_v2.py                                                                   # kiểm tra nhanh và đo độ trễ 200 SKU
```

Model triển khai thấy đúng như backend: tối đa 400 ngày lịch sử cộng tuổi thật của sản phẩm, có nhóm đặc trưng cùng kỳ năm trước
(trống khi chưa đủ một năm), không dùng `category_id`/`sector_id`. Bản cũ `v2-deploy-synthetic-v3` (60 ngày, không có cùng kỳ năm trước)
vẫn giữ trong `artifacts\models` để quay lại. Kết quả thí nghiệm chọn cấu hình: mục 5 của [docs/roadmap.md](docs/roadmap.md).
`serving.json` cạnh artifact (không có checksum) giữ ngưỡng độ tin cậy `confidence_cuts` và `gate_ratio` (tắt: backtest từng SKU không giúp ích).

### API v2

`GET /health` trả trạng thái v1 và v2. `POST /v2/forecasts:predict` cần header `X-Forecast-Token`; truyền `request_id`, `as_of`, tối đa 200
`variants`, mỗi SKU gồm `variant_id`, `category?`, `age_days?`, `history` (liên tiếp tới `as_of`: `date`, `units_sold`, `stockout`,
`discount?`, `store_open?`) và `plan` đúng 28 ngày từ `as_of + 1` (`date`, `discount`, `store_open`). `calibration.scale` (0,5–1,5)
là hệ số mức theo cửa hàng. Kết quả mỗi SKU: `status` (`OK`, `INSUFFICIENT_DATA`, `INVALID_HISTORY`), `model` (`LIGHTGBM_V2` hoặc `MEAN_28`),
`selection_reason`, `daily` 28 ngày, `totals`, `quantiles` (d7/d14/d28, P05–P95), `confidence`, `backtest`, `drivers` (khuyến mãi, sự kiện, nghỉ),
`events`, `next_day_forecast`. Ngày dự báo ngoài 2019–2028 dùng `MEAN_28`.

`POST /v2/forecasts:price-response` (cùng token) nhận một biến thể như trên cộng `days` (7, 14 hoặc 28) và `discounts` (tối đa 12 mức trong [0; 0,9]); trả số bán kỳ vọng và khoảng P10–P90 nếu cả kỳ (bắt đầu ở `as_of + 2`) giảm giá đồng đều ở từng mức, cùng mức tăng so với không giảm. Mức trên 0,5 bị tính như 0,5; model chỉ thấy khuyến mãi từ 10% khi huấn luyện nên không dùng cho mức nhỏ hơn. Đây là mức tăng điển hình, chưa riêng cho từng SKU (xem `abc-backend/docs/ai-insights.md`).

### API v1 (model cũ)

- `POST /v1/forecasts:predict` cần header `X-Forecast-Token`; truyền `request_id`, `as_of` và tối đa
  200 `variants`, mỗi SKU gồm `variant_id` và `history` liên tiếp tới `as_of` với `date`, `units_sold`,
  `stockout` (true, false hoặc null).
- Chuỗi ngắn hoặc có ngày tồn kho không rõ trả `INSUFFICIENT_DATA`; ngày thiếu/trùng hoặc không kết thúc
  tại `as_of` trả `INVALID_HISTORY`.
- Python so sánh `mean_28`, SES, Croston-SBA và LightGBM bằng tối đa bốn kỳ rolling-origin 7 ngày,
  chỉ chuyển khỏi `mean_28` khi WAPE tốt hơn hơn 10%. Mức tin cậy là phân loại theo backtest, không
  phải khoảng xác suất đã hiệu chuẩn.

Huấn luyện lại model v1 (chỉ để tái tạo, đã được thay bằng v2):

```powershell
.\.venv\Scripts\python.exe synthetic.py --out data\seed-42.json --seed 42 --skus 300 --days 365
.\.venv\Scripts\python.exe research.py --dataset data\seed-42.json --out artifacts\run-next-day-42 --seed 42 --next-day-evaluation
```

Tài liệu và kết quả của hướng nghiên cứu cũ nằm ở [legacy/README.md](legacy/README.md).

## Deploy service tách khỏi backend (Render)

Backend gọi service qua `FORECAST_RESEARCH_URL`: `http://127.0.0.1:8001` khi chạy chung máy, hoặc một địa chỉ
`https://` khi service đặt ở nơi khác. Token chỉ được gửi qua HTTPS. Bản đang chạy: `https://abc-ml-deploy.onrender.com`,
build từ repo private `tuanmau511/abc-ml-deploy`. (Hugging Face Spaces từ 07/2026 bắt trả phí cho Space Docker.)

1. Tạo thư mục deploy (code, hai model đang dùng, `Dockerfile`):
   `.\.venv\Scripts\python.exe tools\build_deploy.py` → `dist\deploy` (~14 MB). Script giữ lại thư mục `.git` ở đó và
   ghi `.gitattributes` `* -text`: service kiểm checksum từng file model, nên git không được đổi CRLF/LF.
   Lần đầu: `git clone https://github.com/tuanmau511/abc-ml-deploy dist\deploy` trước khi chạy script.
2. Đẩy lên: trong `dist\deploy`, `git add -A`, `git commit`, `git push`. Render tự build lại (3–8 phút).
3. Lần đầu tạo service trên Render: **New → Web Service**, chọn repo `abc-ml-deploy`, Language **Docker**, Instance
   **Free**, Health Check Path `/health`, biến môi trường `FORECAST_API_TOKEN` (một chuỗi ngẫu nhiên dài, chỉ gồm chữ,
   số, `_`, `-`). Không cần đặt `PORT`, Render tự đặt.
4. Mở `https://<service>.onrender.com/health`: phải có `"ready": true` ở cả hai model.
5. Ở backend, đặt `FORECAST_RESEARCH_URL=https://<service>.onrender.com` và `FORECAST_RESEARCH_TOKEN` trùng với
   `FORECAST_API_TOKEN` ở bước 3.

Gói Free ngủ sau 15 phút không có request; lần gọi đầu mất khoảng 1 phút. Trước khi demo, mở `/health` để đánh thức nó.
