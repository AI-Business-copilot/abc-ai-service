# Model card: dự báo bán hàng theo ngày (artifact `v2-v4-synthetic-v3`, "model A")

## 1. Tổng quan

- **Loại model:** LightGBM toàn cục theo ngày (Poisson, offset log baseline, ràng buộc đơn điệu theo mức giảm giá),
  dự báo số đơn vị bán mỗi ngày của từng SKU cho 28 ngày kế tiếp; tổng 7, 14 và 28 ngày cùng khoảng dự báo
  P05–P95 được hiệu chuẩn theo cửa sổ.
- **Đầu vào:** lịch sử bán theo ngày kèm cờ hết hàng (đúng, sai hoặc chưa biết), lịch mở cửa và mức giảm giá đã áp dụng; kế hoạch
  28 ngày tới gồm mức giảm giá dự kiến và lịch mở cửa; nhóm hàng và ngành. Lịch lễ và Tết được tính nội bộ từ `abcml/vn_calendar.py`
  (hỗ trợ ngày từ 2019-01-01 đến 2028-12-31).
- **Đầu ra:** dự báo theo ngày, tổng d7/d14/d28, các đoạn 1–7, 8–14, 15–28, phân vị p05 đến p95 cho từng tổng, `daily_sigma`.
- **Phiên bản:** lược đồ đặc trưng `features-v1` (74 cột), artifact `forecast-model-v2`, `dataset_kind: synthetic-v3`,
  LightGBM 4.5.0. Artifact có checksum và hash lược đồ; tải sai phiên bản sẽ bị từ chối.

## 2. Mục đích và phạm vi sử dụng

Dự báo nhu cầu ngắn hạn cho cửa hàng bán lẻ thời trang và mỹ phẩm (có khuyến mãi, ngày lễ, Tết) để hỗ trợ gợi ý nhập hàng.
Chủ cửa hàng vẫn duyệt đơn nhập. **Không dùng** để định giá, để dự báo quá 28 ngày, cho SKU có dưới 28 ngày lịch sử, hoặc để
tuyên bố độ chính xác với cửa hàng thật khi chưa đo bằng dữ liệu của chính cửa hàng đó.

## 3. Dữ liệu huấn luyện

Không có dữ liệu POS thật phù hợp, nên model được huấn luyện hoàn toàn trên dữ liệu mô phỏng (`sim-v3`): 8 thế giới × 450 SKU ×
2 năm, với hệ số Tết, lễ, khuyến mãi, mùa vụ, vòng đời và quy trình nhập hàng (gây hết hàng) do chúng tôi **đặt ra, chưa hiệu chuẩn
với thị trường thật**. Model học lại các giả định này. Quy trình chọn model, tune và hiệu chuẩn chỉ dùng các thế giới validation và
calibration; 6 thế giới test bị khóa và chỉ truy cập một lần.

## 4. Hiệu năng trên thế giới test chưa từng dùng (4 thế giới danh nghĩa, cửa sổ không hết hàng)

| Cửa sổ | Nhóm | `mean_28` | Quy tắc lịch | Model A | Giảm so với `mean_28` |
|---|---|---|---|---|---|
| 7 ngày | ổn định | 44,4% | 48,4% | 43,2% | 2,9% |
| 7 ngày | dịch chuyển (yếu tố biết trước đổi ≥ 25%) | 54,6% | 50,2% | 43,0% | 21,3% |
| 14 ngày | dịch chuyển | 48,6% | 43,9% | 35,2% | 27,6% |
| 28 ngày | dịch chuyển | 46,6% | 41,5% | 30,5% | 34,6% |

(WAPE.) Trên cùng mẫu, model v1 đang chạy có WAPE 7 ngày 52,4% so với 43,5% của model A. Trên thế giới lệch giả định (hệ số sự kiện
và khuyến mãi nhân 0,7 hoặc 1,3), lợi ích ở cửa sổ dịch chuyển vẫn là 17,3% và 29,4%. Trong mô phỏng nhập hàng (review 7 ngày, lead
time 7 ngày), dùng phân vị P90 của tổng 14 ngày cho tỷ lệ đáp ứng cao hơn khoảng 4,7 điểm phần trăm so với `mean_28 + z·σ` ở cùng mức
tồn trung bình. Chi tiết, kể cả theo ngữ cảnh và nhóm SKU: [evaluation-report.md](evaluation-report.md).

## 5. Khoảng dự báo

Phân vị được hiệu chuẩn trên các thế giới riêng bằng phân vị của tỷ lệ số bán thực trên dự báo theo khoảng dự báo, tách cửa sổ
thường và cửa sổ có khuyến mãi hoặc đóng cửa. Trên test, khoảng P10–P90 phủ 79,9% / 80,7% / 80,6% (7 / 14 / 28 ngày) với cửa sổ có
dự báo từ 3 đơn vị. Tính cả cửa sổ nhu cầu thấp (nhiều số 0) thì độ phủ là 85–89% vì khoảng đóng luôn phủ khối lượng tại 0. Khoảng
dự báo mô tả **số bán quan sát của cửa sổ không hết hàng**, không phải nhu cầu đã mất do hết hàng.

## 6. Giới hạn đã biết

1. **Khoảng cách mô phỏng và thực tế.** Mọi điểm số là trong thế giới do chúng tôi sinh ra. Model chưa từng thấy dữ liệu bán lẻ
   thật, và hiệu ứng thật của Tết và khuyến mãi tại Việt Nam có thể khác.
2. **Hệ số riêng của từng cửa hàng.** Model hồi quy về hệ số trung bình của các thế giới huấn luyện. Nếu Tết của một cửa hàng mạnh hơn
   trung bình, đỉnh trước Tết bị đánh giá thấp (trên validation chỉ đạt 74–77% mức thật, trong đó phần do kiểm duyệt khoảng 5–7
   điểm). Cách xử lý đã đo: hiệu chỉnh mức bằng tỷ lệ `Σ thực / Σ dự báo` của các backtest gần nhất đưa bias từ 3–10% xuống 0–3%.
3. **Kiểm duyệt do hết hàng.** Ngày hết hàng chỉ cho biết nhu cầu ≥ số bán. Bản huấn luyện có xét kiểm duyệt (model B) sửa bias
   trung bình (−4,9% xuống −1,4%) nhưng không cải thiện độ chính xác trên test nên không được chọn.
4. **SKU thưa.** Với SKU có dưới 30% ngày có bán (đa số SKU trong dữ liệu mô phỏng), model không tốt hơn `mean_28` trên WAPE cửa
   sổ 7 ngày (92,1% so với 90,2%); chỉ số này rất nhạy với tổng nhỏ.
5. **Đặc trưng không cần thiết.** Ablation cho thấy nhóm khuyến mãi lịch sử, cùng kỳ năm trước và nhóm sự kiện không bắt buộc (bỏ
   từng nhóm không làm giảm chất lượng, vì lịch và `day_of_year` chứa thông tin tương đương). Điều này cho phép chạy model khi cửa hàng
   chưa đủ một năm lịch sử.
6. **Danh mục.** `category_id` đóng góp khoảng 1 điểm phần trăm; danh mục thật khác 8 nhóm mô phỏng, cần ánh xạ hoặc bỏ đặc trưng này.
7. **Lịch.** Bảng âm lịch chỉ có 2018–2029 (thư viện nguồn tính theo giờ Trung Quốc và lệch Tết 2030), nên model chỉ nhận ngày
   đến hết 2028.
8. **Trộn thế giới huấn luyện không chứng minh được lợi ích rõ ràng** so với chỉ huấn luyện ở mức danh nghĩa (tốt hơn ở một thế giới
   stress, kém hơn ở một thế giới khác); giữ lại vì không gây hại.

## 7. Khuyến nghị khi đưa vào ứng dụng

- Trả về baseline `mean_28` (ghi rõ) khi lịch sử dưới 28 ngày, ít hơn 7 ngày có cờ hết hàng xác nhận hoặc cờ hết hàng chưa biết.
- Hiệu chuẩn lại khoảng dự báo và mức dự báo bằng backtest của chính cửa hàng ngay khi có đủ dữ liệu (bảng hiệu chuẩn được lưu
  tách riêng trong artifact để thay thế).
- Luôn ghi nhận "huấn luyện trên dữ liệu mô phỏng" trong tài liệu kỹ thuật, model card và `metadata.dataset_kind` của kết quả (giao diện sản phẩm demo không hiển thị nhãn này theo quyết định của chủ đồ án; phải nêu khi bảo vệ) và để chủ cửa hàng duyệt đơn nhập.
- Theo dõi sai số thực so với dự báo và so sánh với `mean_28` theo từng nhóm hàng; nếu model không tốt hơn thì tự động quay về baseline.

## 8. Bản triển khai (`v2-deploy-synthetic-v4-price`, từ 2026-12-21)

Ứng dụng chạy bản `deploy` của cùng cấu hình V4 (không phải "model A" ở trên): huấn luyện với đúng những gì backend thấy.

- **Giá niêm yết** (`V4-deploy-price`, `features-v2`, 80 đặc trưng): thêm 6 đặc trưng giá (`price_ratio_28`, `price_ratio_56`, `future_price_ratio`, `future_price_vs_28`, `days_since_price_change`, `last_price_change_pct`). Simulator `sim-v4` đổi giá niêm yết khoảng 1 lần/sản phẩm/năm (bước ±5–20%, 70% là tăng, cách nhau ít nhất 45 ngày), cầu theo độ co giãn riêng từng sản phẩm (trung bình 1,5) cùng hiệu ứng giá tham chiếu ngắn; khi tỷ lệ đổi giá bằng 0, thế giới `sim-v3` được tái tạo y hệt từng bit. Huấn luyện trên 8 thế giới `sim-v3` (101–108) cộng 8 thế giới `sim-v4` (501–508); validation, calibration, stress cũng gộp hai loại (`worlds.deploy_seeds`). Seed khoá mới cho test/integration `sim-v4` là 701–712 và 801–812, chưa mở.
  - Thí nghiệm (cùng cấu hình, chỉ khác dữ liệu và đặc trưng giá), WAPE 28 ngày: thế giới `sim-v3` 28,28 → 28,19%; `sim-v4` có đổi giá gần đây 30,80 → 28,58%; có đổi giá trong cửa sổ dự báo và biết trước kế hoạch giá 31,96 → 28,63%, không biết trước 31,96 → 31,51%. Tốt hơn ở 12/12 thế giới với tầm 28 ngày.
  - Backend gửi `regular_price` mỗi ngày lịch sử = doanh thu gộp / số lượng (bỏ trống khi không bán) và giá hiện tại cho các ngày kế hoạch. Service cũ trả 422 thì backend gửi lại không kèm giá.
  - Huấn luyện triển khai: lợi ích 7 ngày dịch chuyển 23,9% (bản trước 23,7%), WAPE validation 7 / 14 / 28 ngày 40,9 / 32,2 / 28,2% trên 4 thế giới. Ngưỡng độ tin cậy 0,86 và 1,27 (WAPE 14 ngày HIGH / MEDIUM / LOW 26 / 37 / 66% trên validation, 26 / 36 / 66% trên stress); gate theo backtest riêng SKU vẫn tắt.
  - Chạy khô qua API (danh nghĩa 201, 202, 601, 602; lệch giả định 221, 222, 621, 622) đạt cả 6 điều kiện: lợi ích 7 ngày dịch chuyển 27,4% danh nghĩa (201–202: 27,7% so với 27,5% ở bản trước), lệch giả định 25,7 / 31,7 / 24,9 / 37,4%; SKU thưa WAPE 70,6% (`mean_28` 73,4%); phủ P10–P90 80,2 / 80,1 / 78,7%; tỷ lệ đáp ứng +4,3 điểm. Báo cáo bản trước lưu ở `integration-dry-run-report-v3-yearly.json`.
- Bản trước (`v2-deploy-synthetic-v3-yearly`, cùng ngày): như dưới đây nhưng không có giá niêm yết.

- **Lịch sử tối đa 400 ngày** (backend gửi `FORECAST_HISTORY_DAYS` = 400, mặt hàng mới gửi đúng số ngày đã bán), tuổi sản phẩm (`days_listed`) vẫn là tuổi thật.
- **Có nhóm cùng kỳ năm trước** (`lag364_*`) để chuẩn bị cho mùa vụ: mặt hàng chưa đủ một năm để trống nhóm này, như các chuỗi non trong lúc huấn luyện. Thí nghiệm trên validation và stress (cùng 400 ngày, chỉ khác nhóm này): WAPE 7 / 14 / 28 ngày 41,0 → 40,9%, 32,4 → 32,2%, 28,9 → 28,3%; tốt hơn ở 6/6 thế giới với tầm 28 ngày. Thế giới mô phỏng có mùa vụ đều đặn và hầu hết đủ hơn một năm lịch sử, nên đây là mức trần; cửa hàng thật dưới một năm chưa được lợi.
- **Bỏ `category_id`, `sector_id`:** cây danh mục thật khác tên nhóm mô phỏng; mất khoảng 1 điểm lợi ích so với đặc trưng đầy đủ.
- **Chạy khô qua đường API** (validation 201–202 danh nghĩa, stress 221–222 lệch giả định; `artifacts/evaluation/integration-dry-run-report.json`), so với bản cũ `v2-deploy-synthetic-v3` (60 ngày, không cùng kỳ năm trước): lợi ích 7 ngày dịch chuyển 26,8 → 27,5% (221: 24,4 → 25,6%, 222: 30,8 → 31,1%), 28 ngày 33,9 → 35,7%; SKU thưa WAPE 72,5 → 70,4% (`mean_28` 72,8%); phủ P10–P90 80,3 / 79,5 / 78,9%; tỷ lệ đáp ứng +4,4 điểm. Ngưỡng độ tin cậy mới 0,84 và 1,24 (WAPE 14 ngày HIGH / MEDIUM / LOW 26% / 36% / 64% trên validation). Thế giới `integration` đã dùng một lần cho bản cũ nên không mở lại.
- Bản trước (`v2-deploy-synthetic-v3`, 2026-12-01): lịch sử cắt 60 ngày, bỏ cả nhóm cùng kỳ năm trước; các số nghiệm thu một lần bên dưới là của bản này.
- Lợi ích ở cửa sổ dịch chuyển 7 ngày trên validation: 23,3% so với `mean_28`; nghiệm thu một lần qua API trên thế giới integration: 24,4% (danh nghĩa), phủ P10–P90 80,6%, tỷ lệ đáp ứng +4,6 điểm; **SKU bán dưới 0,5 đơn vị/ngày không tốt hơn `mean_28`** (WAPE 82,6% so với 78,8%; một phần do cách chọn nhóm theo chính `mean_28`) — chi tiết mục 5.12 của roadmap.
- **Fallback về `mean_28`:** dưới 28 ngày lịch sử, dưới 7 ngày sạch trong 28 ngày gần nhất, dưới 14 ngày sạch trong 56 ngày, `mean_28` dưới 0,2 đơn vị/ngày (`sparse_rate`, `LOW_VOLUME`; cải thiện nhỏ, xem roadmap 5.12), hoặc lịch ngoài 2019–2028. Ngưỡng "model kém hơn `mean_28` ở backtest riêng SKU" đã được thử (1,0 đến 2,0 lần) và **không giúp ích**, nên bị tắt.
- **Độ tin cậy** HIGH/MEDIUM/LOW theo độ rộng tương đối P10–P90 của tổng 14 ngày (tercile trên validation); WAPE 14 ngày thực tế 26% / 45% / 110% trên cả validation và stress.
- **Giải thích:** hiệu ứng khuyến mãi, sự kiện/lễ và ngày nghỉ tính bằng phản thực (chạy lại mô hình khi tắt từng yếu tố); không dùng SHAP vì chậm (~30 giây cho 200 SKU).
- **Ràng buộc:** mức giảm giá trên 0,5 nằm ngoài miền huấn luyện nên bị kẹp kèm cảnh báo; khuyến mãi theo giá trị đơn hàng tối thiểu hoặc số tiền cố định áp dụng cho cả giỏ chỉ được xấp xỉ; lịch ngày lễ chỉ đến hết 2028; ngày nghỉ của cửa hàng phải do chủ cửa hàng khai báo.

## 9. Tái lập

Mã, seed và vai trò của từng thế giới nằm trong `abcml/training/worlds.py`; lệnh chạy lại từng giai đoạn ở [../README.md](../README.md).
LightGBM chỉ tất định khi cùng phiên bản và cùng số luồng. Không có dữ liệu cá nhân trong bất kỳ bước nào.
