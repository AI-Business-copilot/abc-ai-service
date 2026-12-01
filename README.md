# abc-ml: dự báo bán hàng

Python là nơi duy nhất tính dự báo và backtest. Node.js lấy dữ liệu POS, lưu kết quả và áp dụng rule
cảnh báo, gợi ý nhập hàng; chủ cửa hàng vẫn phải duyệt PO nháp.

**Trạng thái:** service đang chạy model LightGBM v1 huấn luyện trên dữ liệu giả lập đơn giản, chưa có
khuyến mãi hay ngày lễ, và không thắng baseline `mean_28`. Đang xây dựng model v2 huấn luyện trên
thế giới mô phỏng có cấu trúc, tham chiếu thị trường Việt Nam. Lộ trình và kế hoạch chi tiết từng
giai đoạn: [docs/roadmap.md](docs/roadmap.md). Dữ liệu mô phỏng không chứng minh độ chính xác
tại cửa hàng thật.

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `service.py`, `forecast_core.py`, `features.py` | Service dự báo FastAPI (model v1) |
| `synthetic.py`, `research.py` | Generator và huấn luyện v1; backend dùng `synthetic.py` cho test tích hợp |
| `abcml/vn_calendar.py` | Lịch Việt Nam (Tết, lễ, ngày đôi, Black Friday, ngày lương), chỉ dùng thư viện chuẩn |
| `abcml/lunar_table.py` | Bảng ngày âm lịch 2018–2029, sinh bởi `tools/build_lunar_table.py` |
| `abcml/simulator/` | Simulator v3: nhu cầu có cấu trúc, khuyến mãi, hết hàng; xem bên dưới |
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

## Chạy service (model v1)

Cấu hình `FORECAST_RESEARCH_TOKEN` trong `abc-backend\.env` (chữ, số, gạch dưới hoặc gạch ngang), rồi:

```powershell
.\start-service.ps1
```

Script dùng `artifacts\run-next-day-42` (hoặc `artifacts\run-42` nếu chưa có) và token trong `.env`.
Backend cần `FORECAST_RESEARCH_URL=http://127.0.0.1:8001` và cùng token, chỉ chấp nhận loopback.

- `GET /health` trả trạng thái sẵn sàng.
- `POST /v1/forecasts:predict` cần header `X-Forecast-Token`; truyền `request_id`, `as_of` và tối đa
  200 `variants`, mỗi SKU gồm `variant_id` và `history` liên tiếp tới `as_of` với `date`, `units_sold`,
  `stockout` (true, false hoặc null).
- Chuỗi ngắn hoặc có ngày tồn kho không rõ trả `INSUFFICIENT_DATA`; ngày thiếu/trùng hoặc không kết thúc
  tại `as_of` trả `INVALID_HISTORY`.
- Python so sánh `mean_28`, SES, Croston-SBA và LightGBM bằng tối đa bốn kỳ rolling-origin 7 ngày,
  chỉ chuyển khỏi `mean_28` khi WAPE tốt hơn hơn 10%. Mức tin cậy là phân loại theo backtest, không
  phải khoảng xác suất đã hiệu chuẩn.

Huấn luyện lại model v1 (chỉ để tái tạo; sẽ được thay ở Giai đoạn 3):

```powershell
.\.venv\Scripts\python.exe synthetic.py --out data\seed-42.json --seed 42 --skus 300 --days 365
.\.venv\Scripts\python.exe research.py --dataset data\seed-42.json --out artifacts\run-next-day-42 --seed 42 --next-day-evaluation
```

Tài liệu và kết quả của hướng nghiên cứu cũ nằm ở [legacy/README.md](legacy/README.md).
