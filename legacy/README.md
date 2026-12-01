> **Lưu trữ:** tài liệu và mã nghiên cứu hướng cũ (dữ liệu quan sát H&M/REES46/Favorita, chuỗi thưa, audit). Không còn bảo trì; các lệnh mẫu chạy từ thư mục `legacy` với `PYTHONPATH` gồm cả `abc-ml` và `abc-ml\legacy`. Hướng hiện tại: [../README.md](../README.md).

# Nghiên cứu dự báo nhu cầu POS

Python là nơi duy nhất tính dự báo và backtest. Node.js lấy dữ liệu POS, lưu
kết quả và áp dụng rule cảnh báo, gợi ý nhập hàng; chủ cửa hàng vẫn phải duyệt
PO nháp. LightGBM hiện được huấn luyện trên dữ liệu giả lập, không phải bằng
chứng về độ chính xác tại cửa hàng thật.

## Phạm vi service và nghiên cứu

- Service vận hành gồm `service.py`, logic dự báo và backtest dùng chung trong
  `forecast_core.py`, và đặc trưng trong `features.py`. Service tải artifact
  đã huấn luyện; không import hoặc chạy pipeline huấn luyện `research.py`.
- `synthetic.py` tạo dữ liệu mô phỏng; `research.py` huấn luyện, đánh giá và
  xuất artifact. Các script benchmark, audit và thí nghiệm khác là nghiên cứu,
  không tự thay model service. `research.py` tiếp tục cung cấp các hàm dự báo
  dùng chung cho những script nghiên cứu hiện có.
- Sửa code nghiên cứu hoặc tạo artifact mới không tự cập nhật service. Model
  đang dùng chỉ thay đổi khi người vận hành cấu hình artifact và khởi động lại
  service; cần đánh giá trước khi thay.

## Thiết lập trên Windows

Yêu cầu Python 3.12 và terminal PowerShell trong VS Code. Cài Python chính thức,
sau đó mở terminal mới và tạo môi trường ảo một lần từ thư mục này:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tạo bộ dữ liệu nghiên cứu và chạy mô hình:

```powershell
.\.venv\Scripts\python.exe synthetic.py --out data\seed-42.json --seed 42 --skus 300 --days 365
.\.venv\Scripts\python.exe research.py --dataset data\seed-42.json --out artifacts\run-42 --seed 42
.\.venv\Scripts\python.exe research.py --dataset data\seed-42.json --out artifacts\run-next-day-42 --seed 42 --next-day-evaluation
```

Đường dẫn dữ liệu và thư mục kết quả phải chưa tồn tại; lệnh sẽ không ghi đè.
Thay seed và tên đường dẫn để lặp lại thí nghiệm. Thêm `--no-impute` vào lệnh
nghiên cứu để thử không bù ngày hết hàng, dùng một thư mục kết quả khác.

Generator tạo nhật ký theo ngày từ tồn đầu, nhập, trả bán được, xuất hủy và bán.
`latent_demand` là đáp án giả lập chỉ dùng đánh giá; không dùng làm đặc trưng
huấn luyện hoặc đưa vào API. Bộ này không tạo dữ liệu giao dịch cho PostgreSQL.

## Quy trình hiện tại

- Mục tiêu dự báo là số đơn vị POS bán trong kỳ, trước khi trừ hàng trả. Đây là
  thay đổi so với dự báo Node.js cũ dùng số bán ròng; các rule tồn kho khác vẫn
  dùng chỉ số bán ròng như trước.
- LightGBM huấn luyện ba tổng không âm cho ngày 1–7, 8–14 và 15–28. Các mô hình
  so sánh là trung bình 28 ngày, SES và Croston-SBA.
- Chia thời gian 60% train, 20% validation, 20% test; giữ riêng mỗi SKU thứ năm
  khỏi train. Mỗi mốc test dùng lịch sử trước mốc; nhãn train phải kết thúc trong
  train. Các cửa sổ train bị hết hàng trong kỳ nhãn bị loại.
- `report.json` báo MAE, WAPE, bias trên SKU đã thấy và chưa thấy, theo kịch bản
  và theo kỳ; báo riêng nhu cầu ẩn giả lập và các cửa sổ bán quan sát không hết
  hàng. WAPE/bias là `null` nếu tổng thực tế bằng 0.
- Tham số mô hình cố định, chưa tối ưu trên validation. Cần chạy nhiều seed và
  phân tích kết quả. Báo cáo cũng có mô phỏng chính sách nhập đơn giản trên nhu
  cầu ẩn, với lead time 5 ngày, chu kỳ 7 ngày, tồn an toàn 4 đơn vị; không có PO
  đầu kỳ hoặc hàng trả. Nó không thay thế mô phỏng đầy đủ luồng nhập thực tế.
- Dữ liệu giả lập có thể quá đơn giản; điểm số không thể khẳng định mô hình tốt
  trên dữ liệu thật. Mức độ tin cậy và khoảng dự báo chưa được hiệu chuẩn.

  ## Benchmark H&M: dòng giao dịch quan sát

  Đây là nhánh nghiên cứu độc lập, **không tạo model artifact cho service** và
  không thay đổi pipeline giả lập. Cần xác minh quyền sử dụng dữ liệu H&M theo
  điều khoản nguồn trước khi sử dụng hoặc phân phối; không đưa CSV gốc lên Git.
  Từ thư mục `abc-ml`, ví dụ chạy với dữ liệu trong `abc-backend\tmp`:

  ```powershell
  .\.venv\Scripts\python.exe hm_data.py --transactions '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\transactions_train.csv' --articles '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\articles.csv' --out data\hm-observed-v1 --train-end 2019-12-31 --validation-end 2020-04-30 --test-end 2020-09-22 --series-per-channel 100
  .\.venv\Scripts\python.exe observed_research.py --dataset data\hm-observed-v1 --out artifacts\hm-observed-v1 --seed 42
  ```

  Các thư mục đích phải chưa tồn tại. Bước chuẩn hóa đọc file giao dịch hai lần,
  lọc nhóm trang phục theo `product_group_name`, chọn tối đa 100 article/kênh theo
  số dòng giao dịch **chỉ trong train**, rồi lưu chuỗi ngày và manifest có checksum.
  Không lưu customer ID. Chỉ giữ chuỗi từ giao dịch đầu tiên trong train. Sau đó,
  ngày không có dòng của SKU được tính là 0 dòng ghi nhận nếu cả kênh có giao dịch;
  ngày không có giao dịch toàn kênh được ghi là không rõ và loại khỏi cửa sổ liên
  quan. Đây là giả định về dữ liệu ghi nhận, không chứng minh SKU có hàng hay
  nguồn đã ghi nhận đầy đủ.

  Nhánh benchmark huấn luyện model riêng cho từng mã kênh, so sánh mean 28 ngày,
  seasonal naive 7 ngày và LightGBM cho tổng 7/14/28 ngày. Validation và test dùng
  cửa sổ rolling theo thời gian; mọi đặc trưng chỉ dùng 28 ngày trước mốc dự báo
  và nhãn nằm trong phần được đánh giá. Cửa sổ thiếu dữ liệu bị loại; báo cáo có
  count, MAE, WAPE và bias theo kênh/kỳ, với WAPE và bias là null khi tổng thực tế
  bằng 0. Cửa sổ 14/28 ngày có thể chồng lấn và không độc lập.

  Mục tiêu là **số dòng giao dịch ghi nhận**, không khẳng định mỗi dòng là một
  đơn vị bán, không suy ra tồn kho hay nhu cầu không bị cắt ngọn. Không có store
  ID; chưa xác minh địa lý, định nghĩa kênh, trả hàng và độ đầy đủ nguồn. Kết quả
  trên các SKU có lượng giao dịch cao trong train không đại diện cho tất cả SKU,
  không đánh giá SKU hoàn toàn mới và không chứng minh hiệu quả offline Việt Nam.

## Benchmark REES46: sự kiện mua quan sát

Bộ này là log của một cửa hàng online chuyên mỹ phẩm, nhưng hầu hết sự kiện
mua thiếu `category_code`; không xác nhận được từng sản phẩm là mỹ phẩm. Để
tránh trộn các danh mục đã biết, chỉ chọn sản phẩm không có mã danh mục ở mọi
sự kiện trong train. Điều này **không** chứng minh sản phẩm thuộc ngành mỹ phẩm.
Không dùng REES46 làm dữ liệu online Việt Nam hoặc offline.

Từ `abc-ml`, chạy với cả năm CSV tháng trong thư mục nguồn; mỗi thư mục đích
phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe rees46_data.py --events '..\abc-backend\tmp\eCommerce Events History in Cosmetics Shop' --out data\rees46-observed-v1 --train-end 2019-12-31 --validation-end 2020-01-31 --test-end 2020-02-29 --series-limit 100
.\.venv\Scripts\python.exe observed_research.py --dataset data\rees46-observed-v1 --out artifacts\rees46-observed-v2 --seed 42
```

Chuẩn hóa dùng ngày UTC, đếm dòng `purchase` theo sản phẩm/ngày và chọn tối đa
100 sản phẩm theo số sự kiện trong train; không lưu user ID hoặc session.
Không có mã sự kiện để phân biệt dòng trùng với sự kiện hợp lệ nên không tự
khử trùng. Ngày chỉ được xem là quan sát nếu có sự kiện ở đủ 24 giờ UTC; ngày
khác ghi không rõ. Với ngày được xem là quan sát, không có purchase của sản
phẩm được ghi là 0 sự kiện. Đây là giả định về log, không chứng minh dữ liệu
đầy đủ hoặc sản phẩm có hàng. Manifest ghi độ phủ theo ngày, phân phối danh mục,
nguồn và checksum.

Benchmark tái sử dụng cùng phương pháp và quy tắc chia thời gian của H&M, nhưng
chạy hoàn toàn riêng. Do chuỗi ngắn, mốc validation/test dịch theo từng ngày
(train vẫn cách 7 ngày); các cửa sổ chồng lấn, không độc lập. Báo cáo ghi cả số
cửa sổ, số ngày mốc dự báo và số sản phẩm. Một purchase event **không được coi là một đơn hàng hay
đơn vị đã bán**; không có tồn kho, store ID hoặc nhãn nhu cầu tiềm ẩn. Validation
và test ngắn nên có ít cửa sổ nhất là kỳ 28 ngày; cần xem count trong báo cáo.
Không tạo model artifact cho service. Cần xác minh quyền dùng, quốc gia và ngữ
nghĩa sự kiện với nguồn trước khi sử dụng hoặc phân phối dữ liệu.

## Đánh giá theo nhóm và độ thưa

Thêm `--selection stratified` khi chuẩn hóa để thay mẫu bán nhiều bằng một mẫu
chia đều theo ba nhóm thứ hạng tốc độ ghi nhận trong train (ví dụ dưới chọn tối
đa 90 chuỗi/kênh):
`low`, `medium`, `high`. Tốc độ là tổng số dòng/sự kiện chia cho số ngày lịch
từ lần ghi nhận đầu đến cuối train, không phải tỷ lệ có hàng. Nhóm được chia
theo thứ hạng từng kênh và chọn đều theo thứ hạng một cách xác định; các giá trị
bằng nhau có thể rơi vào nhóm khác nhau theo ID. Mẫu này không phải mẫu ngẫu
nhiên đại diện. `strata.csv` và thông tin dân số đủ điều kiện được lưu cùng
manifest, có checksum và chỉ dùng dữ liệu đến cuối train.

Ví dụ chạy từ `abc-ml` (các đường dẫn kết quả phải chưa tồn tại):

```powershell
.\.venv\Scripts\python.exe hm_data.py --transactions '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\transactions_train.csv' --articles '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\articles.csv' --out data\hm-stratified-v1 --train-end 2019-12-31 --validation-end 2020-04-30 --test-end 2020-09-22 --series-per-channel 90 --selection stratified
.\.venv\Scripts\python.exe observed_research.py --dataset data\hm-stratified-v1 --out artifacts\hm-stratified-v1 --seed 42
.\.venv\Scripts\python.exe rees46_data.py --events '..\abc-backend\tmp\eCommerce Events History in Cosmetics Shop' --out data\rees46-stratified-v1 --train-end 2019-12-31 --validation-end 2020-01-31 --test-end 2020-02-29 --series-limit 90 --selection stratified
.\.venv\Scripts\python.exe observed_research.py --dataset data\rees46-stratified-v1 --out artifacts\rees46-stratified-v1 --seed 42
.\.venv\Scripts\python.exe rees46_data.py --events '..\abc-backend\tmp\eCommerce Events History in Cosmetics Shop' --out data\rees46-stratified-early-v1 --train-end 2019-11-30 --validation-end 2019-12-31 --test-end 2020-01-31 --series-limit 90 --selection stratified
.\.venv\Scripts\python.exe observed_research.py --dataset data\rees46-stratified-early-v1 --out artifacts\rees46-stratified-early-v1 --seed 42
```

Report có metrics theo nhóm và kỳ; SES và Croston-SBA tái sử dụng baseline của
service nhưng chỉ dùng 28 ngày lịch sử, không mô phỏng chính sách stockout hoặc
lựa chọn model của service. Phần diagnostics báo ngày 0/ngày không rõ, số chuỗi
không có sự kiện và khoảng từ sự kiện đầu đến cuối *trong từng tập*; khoảng này
bị cắt bởi ranh giới tập, không phải vòng đời sản phẩm. Độ tập trung trong
diagnostics chỉ tính trên mẫu chọn; manifest báo thêm tỷ lệ của 10% chuỗi có
lượng cao nhất trong toàn bộ tập đủ điều kiện ở train.

`positive_history_sensitivity` chỉ chấm các mốc có đủ 28 ngày lịch sử đều lớn
hơn 0; dự báo và mô hình không thay đổi. Đây là phân tích trên tập con, không
đo được tác động nhân quả của giả định ngày 0 hoặc chứng minh có hàng. Các tập
test đã được xem và hai fold REES46 chồng lấn, nên không coi kết quả là kiểm
định cuối cùng độc lập.

## Thử nghiệm đặc trưng theo fold

Thí nghiệm này dùng cùng tập mẫu phân tầng và cùng các cửa sổ như benchmark
quan sát. Nó so sánh riêng LightGBM gốc với ba biến thể, mỗi biến thể chỉ thêm
một nhóm đặc trưng từ 28 ngày trước mốc: số ngày từ lần ghi nhận gần nhất,
tỷ lệ ngày có sự kiện trong hai tuần gần nhất, hoặc trung bình theo thứ trong
tuần. Các baseline mean, seasonal naive, SES và Croston cũng được đánh giá trên
cùng cửa sổ. Không dùng tồn kho giả, sự kiện tương lai hoặc dữ liệu ẩn.

Tạo thêm fold H&M sớm (mẫu được chọn lại chỉ từ train của fold), sau đó chạy
thử nghiệm cho từng tập; các thư mục đích phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe hm_data.py --transactions '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\transactions_train.csv' --articles '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\articles.csv' --out data\hm-stratified-early-v1 --train-end 2019-08-31 --validation-end 2019-11-30 --test-end 2020-02-29 --series-per-channel 90 --selection stratified
.\.venv\Scripts\python.exe feature_experiments.py --dataset data\hm-stratified-early-v1 --out artifacts\hm-features-early-v1 --seed 42
.\.venv\Scripts\python.exe feature_experiments.py --dataset data\hm-stratified-v1 --out artifacts\hm-features-v1 --seed 42
.\.venv\Scripts\python.exe feature_experiments.py --dataset data\rees46-stratified-early-v1 --out artifacts\rees46-features-early-v1 --seed 42
.\.venv\Scripts\python.exe feature_experiments.py --dataset data\rees46-stratified-v1 --out artifacts\rees46-features-v1 --seed 42
```

Report có metrics từng phương pháp, nhóm, kênh và kỳ; chọn phương pháp theo WAPE
validation tổng hợp riêng cho mỗi kênh/kỳ, bao gồm cả baseline, không chọn theo
test. Hòa điểm ưu tiên thứ tự cố định trong report; WAPE không xác định thì không
chọn. Việc chọn theo từng kỳ chỉ là phân tích: không kết hợp các dự báo được
chọn thành đầu ra service vì chưa kiểm tra tính nhất quán giữa các kỳ. Mẫu của
các fold khác nhau, các cửa sổ/fold có thể chồng lấn, và test đã được xem; kết
quả chỉ mang tính thăm dò, không phải kiểm định cuối cùng độc lập. Không tạo
artifact model hoặc thay đổi service.

## Thử nghiệm POS mô phỏng tham chiếu dữ liệu công khai

Không có POS thật để đánh giá trước khi bảo vệ; demo và kiểm tra chức năng AI
chuyển sang **synthetic-only**. Dữ liệu mô phỏng chỉ chứng minh luồng chạy và
phản ứng với kịch bản đã đặt, không chứng minh độ chính xác dự báo ngoài thực
tế. Không trộn dữ liệu demo/không rõ nguồn vào tập real; size tiếp tục ngoài
phạm vi.

Đây là bước nghiên cứu đầu tiên để so sánh model giả lập cũ, model huấn luyện
trên POS mô phỏng có tham chiếu dữ liệu nguồn công khai, model trộn hai loại và baseline.
Không huấn luyện trực tiếp từ nhãn giao dịch thật và không tạo model cho service.
Thời trang và cửa hàng chuyên mỹ phẩm được chạy riêng.

`source_profiles.py` trích hình dạng thứ trong tuần không phụ thuộc đơn vị từ
các cửa sổ 28 ngày đã ghi nhận trong **train nguồn**. Cửa sổ thiếu ngày hoặc
không có sự kiện bị loại. ID sản phẩm nguồn được băm và chia train/validation/
test trước khi sinh dữ liệu; cùng sản phẩm ở hai kênh luôn cùng nhóm. Mẫu nguồn
không ngẫu nhiên đại diện và các cửa sổ bán được chọn có thể bị ảnh hưởng bởi
tồn kho thiếu hoặc log không đầy đủ.

Schema profile v3 bổ sung tỷ lệ ngày có sự kiện, hệ số biến thiên, biến động
chỉ trên ngày dương, xác suất chuyển giữa ngày có/không có sự kiện, chuỗi ngày
zero dài nhất và tỷ lệ tổng 14 ngày cuối/14 ngày đầu. Đây là hình dạng số
dòng/sự kiện quan sát trong cửa sổ train, không phải tỷ lệ nhu cầu POS. Trên
mẫu phân tầng 270 hiện có, median tỷ lệ ngày có ghi nhận dương là 0,179 cho
H&M (1.789 cửa sổ train) và 0,143 cho REES46 (377 cửa sổ); median chuỗi zero
dài nhất tương ứng là 10 và 12 ngày. REES46 chỉ coi ngày không có event là
zero khi độ phủ log đủ 24 giờ; H&M dùng giả định zero theo ngày có giao dịch
toàn kênh. Vì vậy không diễn giải các số này thành tần suất bán offline thật.

Tạo profile v3 train-only từ các bản chuẩn hóa hiện có (đường dẫn output phải
chưa tồn tại):

```powershell
.\.venv\Scripts\python.exe source_profiles.py --dataset data\hm-stratified-270-v1 --out data\hm-demand-shapes-v3-270.json
.\.venv\Scripts\python.exe source_profiles.py --dataset data\rees46-stratified-270-v1 --out data\rees46-demand-shapes-v3-270.json
```

`proxy_synthetic.py` tạo sổ tồn và nhu cầu giả lập; hình dạng ngày trong tuần
tham chiếu nguồn, còn tốc độ theo đơn vị POS, độ thưa, biến động, thay đổi mức
và lịch nhập là giả định mô phỏng. Không biến purchase event thành số đơn vị
bán thực, không suy ra hiệu ứng Tết hay hành vi offline Việt Nam.

`proxy_synthetic_v2.py` dùng profile v3 để lấy hình dạng tuần, độ thưa, chuyển
tiếp on/off và biến động ngày dương; mọi POS-unit rate vẫn là giả định độc lập.
Nó tạo các biến thể con cùng một product-level latent demand rồi phân bổ theo
tỷ trọng biến thể, mô phỏng cửa hàng đóng cửa và tách lượng cầu mất do đóng cửa
khỏi lượng cầu mất do stockout.

`vietnam_calendar_scenarios.example.json` giữ schema v1 để tái tạo thử nghiệm
Tết 2026; ngày đó đã qua và file không nên được dùng làm lịch hiện tại.
`vietnam_retail_scenarios.example.json` dùng schema v2 với nhiều sự kiện (Tết
2027 và một khuyến mãi minh họa), các pha trước/trong/sau, ngày đóng cửa tùy
chọn và vòng đời launch/growth/mature/decline với tuổi ban đầu khác nhau theo
sản phẩm. Mỗi sự kiện ghi `date_basis`; mỗi ngày xuất riêng `event_ids`,
`event_phases`, `event_date_basis`, `event_multiplier`, `lifecycle_phase`,
`lifecycle_multiplier` và `demand_multiplier` để giải thích yếu tố nào là lịch
đã xác định và yếu tố nào là hệ số giả định. Khi nhiều yếu tố trùng nhau,
generator nhân các hệ số và từ chối tổng hệ số lớn hơn 10; cách kết hợp này
cũng là giả định chưa hiệu chuẩn. Hệ số khuyến mãi không ước lượng độ co giãn
theo mức giảm giá hay tác động nhân quả. Ngày đóng cửa của từng cửa hàng không
được suy ra từ ngày nghỉ lễ toàn quốc.

Ngày Tết trong ví dụ v2 là 2027-02-06. Toàn bộ hệ số chỉ là giả định minh họa;
cửa sổ trước/sau, tác động theo ngành, thời gian vòng đời, tuổi sản phẩm và
khuyến mãi cần được thay bằng thông tin phù hợp của cửa hàng. Chạy ba kịch bản
cùng seed để so sánh; mỗi đường dẫn output phải chưa tồn tại:

```powershell
foreach ($scenario in @("low", "base", "high")) {
    .\.venv\Scripts\python.exe proxy_synthetic_v2.py --profiles data\hm-demand-shapes-v3-270.json --calendar-policy vietnam_retail_scenarios.example.json --out "data\hm-retail-$scenario-v3.json" --split test --scenario $scenario --seed 42 --products 40 --variants-per-product 6 --days 120 --start 2026-11-15
}
```

`--scenario` đặt mức mặc định cho tất cả driver. Dùng `--driver-scenario DRIVER=LEVEL`
để ghi đè riêng một sự kiện hoặc `lifecycle`; mức hợp lệ là `low`, `base`, `high`,
`off`. Dùng cùng seed, ngày và profile để so sánh baseline với từng yếu tố riêng:

```powershell
.\.venv\Scripts\python.exe proxy_synthetic_v2.py --profiles data\hm-demand-shapes-v3-270.json --calendar-policy vietnam_retail_scenarios.example.json --out data\hm-baseline-v3.json --split test --scenario base --driver-scenario tet-2027=off --driver-scenario illustrative-promotion-2026-12=off --driver-scenario lifecycle=off --seed 42 --products 40 --variants-per-product 6 --days 120 --start 2026-11-15
.\.venv\Scripts\python.exe proxy_synthetic_v2.py --profiles data\hm-demand-shapes-v3-270.json --calendar-policy vietnam_retail_scenarios.example.json --out data\hm-tet-only-high-v3.json --split test --scenario high --driver-scenario tet-2027=high --driver-scenario illustrative-promotion-2026-12=off --driver-scenario lifecycle=off --seed 42 --products 40 --variants-per-product 6 --days 120 --start 2026-11-15
```

Để chạy riêng khuyến mãi hoặc vòng đời, đặt driver đang thử ở `high` và hai
driver còn lại ở `off`. `off` tắt cả multiplier và ngày đóng cửa thuộc sự kiện,
nhưng vẫn giữ context để truy vết. Report ghi mức hiệu ứng đã chọn cho từng
driver. So sánh từng yếu tố như vậy chỉ đo tác động trong simulator theo các
giả định đã cấu hình; không phải ước lượng nhân quả hay bằng chứng về cửa hàng
thực.

Để tổng hợp độ nhạy và tương tác qua nhiều seed, chạy analyzer cho từng profile.
Nó tạo baseline (mọi driver `off`), 3 lần chạy từng driver riêng, và các cặp
driver cùng ở mức `high` để tính interaction contrast so với giả định cộng tính:
`combined - single_A - single_B + baseline`. Cặp driver luôn dùng cùng seed và
mọi driver khác ở `off`. Report lưu metrics từng seed, mean/median delta; mức
tương tác mặc định là `high` và có thể đổi bằng `--interaction-level`. Đường
dẫn report phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe scenario_factor_analysis.py --profiles data\hm-demand-shapes-v3-270.json --policy vietnam_retail_scenarios.example.json --out artifacts\hm-retail-factor-analysis-v2.json --seeds 42 101 2027 31415 65537 --split test --products 40 --variants-per-product 6 --days 120 --start 2026-11-15
.\.venv\Scripts\python.exe scenario_factor_analysis.py --profiles data\rees46-demand-shapes-v3-270.json --policy vietnam_retail_scenarios.example.json --out artifacts\rees46-retail-factor-analysis-v2.json --seeds 42 101 2027 31415 65537 --split test --products 40 --variants-per-product 6 --days 120 --start 2026-11-15
```

Metrics gồm latent demand giả lập, units sold, mất bán do stockout/đóng cửa,
số ngày SKU-variant hết hàng, số ngày cửa hàng đóng và tồn cuối kỳ. Các seed
paired giúp đo độ nhạy của generator trước giả định; chúng không phải nguồn dữ
liệu bán lẻ độc lập, và report không đo độ chính xác dự báo của model.

Kết quả chạy đầu tiên dùng 5 seed trên, 40 sản phẩm × 6 biến thể × 120 ngày;
chênh lệch dưới đây là mean latent-demand units so với baseline mọi driver off
(phần trăm là mean của tỷ lệ thay đổi theo từng seed):

| Driver | H&M clothing: low / base / high | REES46 proxy: low / base / high |
|---|---:|---:|
| Tết | -35,2 (-1,34%) / +69,2 (+2,74%) / +192,8 (+7,63%) | -27 (-1,50%) / +25 (+1,47%) / +62,8 (+3,58%) |
| Khuyến mãi | +9,4 (+0,39%) / +18 (+0,73%) / +24,4 (+0,98%) | +5,2 (+0,31%) / +8,4 (+0,49%) / +12,4 (+0,73%) |
| Vòng đời | -206 (-8,02%) / -355,8 (-13,93%) / -501,8 (-19,65%) | -146 (-8,25%) / -187,2 (-10,69%) / -226,4 (-13,04%) |

Đây là độ nhạy của bộ giả định hiện tại, không phải dự báo về thị trường. Tác
động vòng đời giảm mạnh ở high vì policy gán hệ số decline thấp hơn và nhiều
sản phẩm đi vào pha decline trong kỳ; không thể diễn giải thành “sản phẩm mới
làm giảm nhu cầu”. Với khuyến mãi REES46, mức high có delta latent từ -5 đến
+28 đơn vị giữa các seed, nên hướng kết quả còn nhạy với ngẫu nhiên mô phỏng.
Các report v1 giữ kết quả one-factor ban đầu; report v2 ở trên bổ sung cặp
tương tác. Interaction contrast có thể đến từ tồn kho mang qua các ngày hoặc
ngẫu nhiên trong simulator, không phải bằng chứng về tương tác nhân quả. REES46
vẫn chưa được xác nhận là sản phẩm mỹ phẩm.

Kết quả interaction level `high` trong report v2 (mean latent-demand contrast
so với cộng tính, đơn vị trên toàn bộ 40 sản phẩm × 120 ngày):

| Cặp driver | H&M clothing: mean (min–max theo seed) | REES46 proxy: mean (min–max theo seed) |
|---|---:|---:|
| Tết × khuyến mãi | 0 (0–0) | 0 (0–0) |
| Tết × vòng đời | -24,2 (-48–+5) | -8,6 (-25–+20) |
| Khuyến mãi × vòng đời | -4,6 (-14–+6) | -3,2 (-12–+8) |

Tết và khuyến mãi trong policy mẫu không trùng cửa sổ ngày, nên contrast latent
demand của cặp này bằng 0; chênh lệch units sold vẫn có thể xuất hiện do tồn
kho chuyển tiếp giữa các ngày. Hai cặp có vòng đời đổi dấu giữa các seed, nên
chưa cho thấy tương tác ổn định. Các kết quả này chỉ mô tả đúng cấu hình mẫu,
không khẳng định hành vi mua sắm thực tế.

Có thể thay profile H&M bằng `data\rees46-demand-shapes-v3-270.json` để so
sánh hình dạng event nguồn trong miền mỹ phẩm, nhưng sản phẩm REES46 chưa được
xác minh là mỹ phẩm. Đầu ra của generator này chỉ là dữ liệu nghiên cứu:
`latent_demand` không phải feature; service chưa nhận các đặc trưng lịch/event
và chưa huấn luyện hay promote model. Hệ số local là giả thuyết cho stress test,
không phải dự báo đã có bằng chứng về nhu cầu Việt Nam.

Khi chạy REES46, cũng đổi mẫu output sang `data\rees46-retail-$scenario-v3.json`
để không ghi đè bộ H&M. Thời tiết/vùng miền **nằm ngoài phạm vi hiện tại**:
giả định là shop đã chọn mặt hàng phù hợp với địa bàn và khách của mình; chỉ
xem xét lại nếu dự án mở rộng ra nhiều vùng/toàn quốc. Chưa mô phỏng ngày
lương, xu hướng viral, chu kỳ mua bù mỹ phẩm, trả hàng/hủy hoặc lead time nhà
cung cấp. Những yếu tố này cần được ưu tiên theo nhu cầu nghiệp vụ và vẫn gắn
nhãn giả định cho tới khi có dữ liệu hiệu chuẩn phù hợp.

Chạy từ `abc-ml` sau khi tạo hai tập phân tầng ở phần trên; đường dẫn output
phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe source_profiles.py --dataset data\hm-stratified-v1 --out data\hm-weekday-profiles-v1.json
.\.venv\Scripts\python.exe source_profiles.py --dataset data\rees46-stratified-v1 --out data\rees46-weekday-profiles-v1.json
.\.venv\Scripts\python.exe hybrid_experiment.py --profiles data\hm-weekday-profiles-v1.json --out artifacts\hm-hybrid-42 --seed 42
.\.venv\Scripts\python.exe hybrid_experiment.py --profiles data\rees46-weekday-profiles-v1.json --out artifacts\rees46-hybrid-42 --seed 42
```

Ba model có cùng số cửa sổ train; model trộn lấy một nửa từ mỗi nguồn giả lập.
Chọn một phương pháp theo WAPE 7 ngày trên validation mô phỏng, rồi báo riêng
test mô phỏng tham chiếu nguồn và test từ generator cũ. Report cũng ghi metrics
theo kịch bản, kỳ và cả nhãn bán không hết hàng/nhu cầu ẩn mô phỏng. Lựa chọn
theo validation này không mô phỏng quy tắc chọn model theo SKU trong service.
Các tập dùng seed khác và sản phẩm nguồn khác, nhưng test tham chiếu vẫn dùng
cùng cơ chế sinh với train; không xem là bằng chứng hiệu quả trên POS thực.
Chạy thêm seed 142 và 242 với tên output tương ứng để khảo sát độ nhạy, không
coi các lần chạy là dữ liệu thực độc lập.

### Phạm vi phân tích và quy tắc loại dữ liệu

Theo quyết định hiện tại, **không tiếp tục đánh giá size**, không tính share hay
hệ số size và không thêm size feature vào model. Các script audit size cũ được
giữ lại nhưng nằm ngoài quy trình hiện tại.

Đơn có tiền tố `DEMO-*`, `ORD-F05-DEMO-*` và nhóm `UNCLASSIFIED` đều bị loại
khỏi phân tích nhu cầu thực. `UNCLASSIFIED` không được coi là giao dịch thật
chỉ vì chưa khớp tiền tố demo. Với export hiện có, không còn đơn nào được xác
nhận là real; số liệu đủ điều kiện phân tích nhu cầu thực hiện là **0**.

Backend có lệnh export chỉ đọc cho một cửa hàng và khoảng ngày xác định. Chạy
từ `abc-backend`; thư mục đầu ra phải chưa tồn tại:

```powershell
npm.cmd run export:variant-mix -- --business-id <BUSINESS_UUID> --from 2026-01-01 --to 2026-06-30 --out ..\abc-ml\data\abc-variant-mix-export
```

Lệnh xuất thuộc tính SKU, metric POS đã lưu, aggregate từ order hoàn tất đã
phân loại nguồn và ledger. `daily_metrics.csv` vẫn có thể chứa dữ liệu demo vì
metric được tổng hợp từ mọi order hoàn tất; không dùng trực tiếp file này như
tập nhu cầu thật. `completed_pos_sales_unclassified.csv` chỉ là hồ sơ kiểm tra
của nhóm bị loại, không phải tập train. Export không xuất thông tin khách hàng,
không thay đổi database, không rebuild metric và không tạo ngày 0.

Đối chiếu metric, order hoàn tất và ledger trước khi dùng lịch sử:

```powershell
.\.venv\Scripts\python.exe pos_sales_reconciliation.py --daily-metrics data\abc-variant-mix-export\daily_metrics.csv --completed-pos-sales data\abc-variant-mix-export\completed_pos_sales.csv --completed-pos-sales-by-source data\abc-variant-mix-export\completed_pos_sales_by_source.csv --inventory-ledger data\abc-variant-mix-export\inventory_ledger.csv --out artifacts\abc-pos-sales-reconciliation.json
```

Audit số dư ledger theo lot:

```powershell
.\.venv\Scripts\python.exe inventory_ledger_audit.py --variants data\abc-variant-mix-export\variants.csv --inventory-ledger data\abc-variant-mix-export\inventory_ledger.csv --from 2026-01-01 --to 2026-06-30 --out artifacts\abc-inventory-ledger-audit.json
```

Các audit giữ `availability_reconstructed=false`: số dư 0 tại một giao dịch
không chứng minh SKU hết hàng cả ngày; cần nguồn availability đáng tin trước
khi đánh giá stockout.

## Thử chuyển giao trực tiếp từ số ghi nhận

### Thí nghiệm ưu tiên model ML

`ml_priority_research.py` thử 12 ứng viên LightGBM: ba nguồn huấn luyện
(nguồn thật, POS mô phỏng, hoặc trộn đều) và bốn biến thể: sai số bình phương,
log1p, Poisson và hurdle. Model hurdle ước lượng xác suất tổng đoạn dương và
lượng bán có điều kiện, nhân hai giá trị để dự báo; xác suất chưa được hiệu
chuẩn. Hurdle dùng tối đa 84 ngày lịch sử liên tiếp, các model khác dùng 28
ngày. Lịch sử bằng 0 cũng được train và dự báo trực tiếp bởi model, không tự
chuyển sang baseline. Mọi model được train cùng số cửa sổ. Với log1p, phép
nghịch đảo có thể tạo sai lệch.

Chỉ chọn trong các ứng viên ML theo trung bình WAPE của hai miền validation và
ba kỳ 7/14/28 ngày, trọng số bằng nhau; một model được chọn cho cả ba kỳ.
Trung bình 28 ngày, seasonal naive, SES, Croston và hai baseline trung bình/
Croston dùng cùng tối đa 84 ngày chỉ để đối chiếu trên cùng cửa sổ. Các kết
quả test tách theo miền, lịch sử bằng 0/dương, nhóm và kênh; stress thưa dùng
generator khác nhưng vẫn là giả lập. Ví dụ:

```powershell
foreach ($s in 42,142,242) {
    .\.venv\Scripts\python.exe ml_priority_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --out "artifacts\hm-sparse-hurdle-v3-$s" --seed $s
    .\.venv\Scripts\python.exe ml_priority_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --out "artifacts\rees46-sparse-hurdle-v3-$s" --seed $s
}
```

Tập nguồn thật đã được xem trước; đây là **thăm dò**, không phải kiểm định
độc lập. Tồn kho nguồn thật không rõ, purchase event và dòng giao dịch không
được coi là đơn vị POS. Các seed dùng cùng nguồn sản phẩm và cơ chế sinh; kỳ
28 ngày REES46 có rất ít mốc. Việc trộn nhãn nguồn với POS mô phỏng là giả
định chưa được chứng minh. Thí nghiệm chấm các kỳ vận hành ngày 1–28, chưa
đánh giá model ngày đầy đủ ngày 2–29 hoặc guard service trên nguồn thật.
Không xuất artifact service hoặc thay đổi dự báo nhập hàng từ thí nghiệm này.

### Hiệu chuẩn xác suất hurdle

`sparse_calibration.py` thử hiệu chỉnh intercept trên log-odds của xác suất
bán dương từng đoạn; lượng bán có điều kiện không đổi. Sản phẩm validation
được chia bằng SHA-256 thành hai nhóm: một nhóm fit hiệu chỉnh, nhóm còn lại
chọn giữa ba model hurdle gốc và các phiên bản hiệu chỉnh đủ dữ liệu. Trọng số
hai miền nguồn và mô phỏng khi fit bằng nhau. Chỉ dùng nhãn trong cutoff; với
mô phỏng, loại đoạn có ngày hết hàng hoặc chưa xác minh. Mỗi miền cần ít nhất
5 cửa sổ dương, 5 cửa sổ zero, 5 sản phẩm và 3 ngày mốc; tổng hai miền cần
ít nhất 20 cửa sổ mỗi loại. Nếu một đoạn không đủ điều kiện, report ghi rõ
`insufficient_support` và không đưa phiên bản hiệu chỉnh ba đoạn vào lựa chọn,
không tự thay bằng dự báo gốc.

Lựa chọn chỉ trong các ứng viên hurdle theo trung bình WAPE của hai miền và ba
kỳ trên nhóm selection, không dùng baseline để chọn. Report ghi MAE, WAPE,
bias, số chuỗi, mốc và nhãn dương trên cùng cửa sổ; thêm Brier score và tần
suất nhãn dương so với xác suất trung bình theo từng đoạn và nhóm lịch sử.
Bias là tổng sai lệch chia tổng thực và không xác định khi tổng thực bằng 0.
Các cửa sổ có thể chồng lấn, và sản phẩm mô phỏng có thể dùng lại weekday
profile nguồn giữa các nhóm; các ngưỡng hỗ trợ không chứng minh tính hiệu chuẩn.

```powershell
.\.venv\Scripts\python.exe sparse_calibration.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --out artifacts\hm-sparse-calibration-v2-42 --seed 42
.\.venv\Scripts\python.exe sparse_calibration.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --out artifacts\rees46-sparse-calibration-v2-42 --seed 42
```

Hiệu chỉnh trộn nhãn nguồn và mô phỏng chỉ là giả định nghiên cứu, không phải
hiệu chuẩn xác suất cho POS Việt Nam. Các tập test đã xem, stress vẫn là mô
phỏng; model dùng tối đa 84 ngày và dự báo ngày 1–28, chưa tương thích trực
tiếp với giới hạn 60 ngày và kỳ ngày 2–29 của service. Không đưa kết quả này
vào service hoặc PO.

Seed 42: H&M không đủ hỗ trợ hiệu chỉnh đoạn 15–28 vì nhóm calibration mô
phỏng chỉ có một cửa sổ nhãn zero; vì vậy không có ứng viên hiệu chỉnh ba đoạn.
REES46 đủ ngưỡng và selection chọn `real_hurdle84` chưa hiệu chỉnh. Trên test
REES46 đã xem, nhóm lịch sử zero kỳ 7 ngày có 339 cửa sổ, 22 chuỗi, 23 mốc,
48 nhãn dương: MAE model gốc là 0,286 và model hiệu chỉnh là 0,317 sự kiện;
Brier xác suất đoạn 1–7 lần lượt là 0,122 và 0,120. Cải thiện Brier nhỏ không
đồng nghĩa cải thiện dự báo lượng bán; chưa có cơ sở đưa hiệu chỉnh vào vận hành.

### Benchmark hai chính sách với tối đa 60 ngày lịch sử

`aligned_benchmark.py` so sánh riêng cho từng nguồn quan sát và POS mô phỏng:
LightGBM linear, log1p và hurdle. Model hurdle chỉ được train nếu mỗi đoạn của
cả hai chính sách có ít nhất 20 nhãn dương và 20 nhãn zero; nếu không, báo
`insufficient_segment_support`, không giả làm model đã train. Hurdle chưa hiệu
chuẩn xác suất và phép nghịch đảo log1p có thể gây bias. Lịch sử tối đa 60
ngày; nhóm đặc trưng mở rộng tái sử dụng code thí nghiệm cũ, trong đó hai
đặc trưng vẫn chia cho 84 dù giới hạn đầu vào là 60.

Hai bộ model riêng dự báo đoạn ngày 1–7/8–14/15–28 và 2–8/9–15/16–29;
cả hai train trên cùng các cửa sổ có đủ 29 ngày nhãn. Với POS mô phỏng, guard
lịch sử và bù ngày hết hàng theo chính sách service; nhãn đánh giá phải có
trạng thái kho không hết hàng. Nguồn quan sát không biết tồn kho, nên không
áp guard đó và không gán tồn giả; lịch sử hoặc nhãn thiếu số bán bị loại.
Đánh giá từng chính sách/kỳ trên cùng cửa sổ cho mọi phương pháp, nhưng các kỳ
có thể có số cửa sổ khác nhau.

Mỗi miền tự train và chọn riêng một ứng viên ML trên trung bình WAPE validation
của hai chính sách × ba kỳ; không trộn đơn vị của các miền. `mean_28`, SES và
Croston-SBA chỉ để đối chiếu. Nếu thiếu WAPE validation cho một kỳ, không chọn
model. Report ghi MAE, WAPE, bias, số chuỗi, mốc và nhãn dương theo nhóm; không
đánh giá selector của service. Hai miền dùng sản phẩm nguồn tách theo hash;
test nguồn thật và kỳ thời gian đã xem. POS mô phỏng test dùng cùng cơ chế sinh,
còn stress là kịch bản giả lập, không phải cửa hàng thật.

Chạy từ `abc-ml` sau khi tạo các dataset và profile được nêu phía trên; output
phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --out artifacts\aligned-hm-v2-42.json --seed 42
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --out artifacts\aligned-rees46-v2-42.json --seed 42
```

Seed 42: validation chọn `log` cho cả hai miền quan sát, `linear` cho mô
phỏng H&M và `hurdle` cho mô phỏng REES46. Trên test **đã xem**, kỳ ngày 2–8,
WAPE của `log` so với `mean_28` là 77,32% so với 82,18% trên H&M và 54,07%
so với 48,13% trên REES46. Với lịch sử zero, MAE lần lượt là 0,040 so với
0,013 dòng giao dịch H&M (15 nhãn dương/1.558 cửa sổ) và 0,253 so với 0,142
sự kiện REES46 (42/324 cửa sổ). Kỳ ngày 2–29 của test REES46 chỉ có **một**
ngày mốc, không đủ để kết luận ổn định. Các cửa sổ chồng lấn và nhiều SKU
cùng ngày không độc lập.

Đây là thăm dò trên nguồn và kịch bản đã dùng, không chứng minh độ chính xác
SKU POS Việt Nam hoặc nhu cầu không bị cắt ngọn. Không xuất model hay thay
service; kết quả không phải so sánh với selector đang vận hành.

#### So sánh selector trên các lát cắt hiện có

Thêm `--model-dir artifacts\run-next-day-42` để so sánh selector của service
trên cùng cửa sổ test và stress **mô phỏng**. Thí nghiệm tải artifact được chỉ
định, kiểm tra checksum và gọi lại backtest, quy tắc chọn và dự báo của service;
không kiểm tra cấu hình service đang chạy. Nó yêu cầu artifact có model
`next-day-v1` và bật bù lịch sử hết hàng. Không áp selector lên nguồn quan sát
vì không biết trạng thái kho. Nếu không truyền `--model-dir`, report ghi
`service_comparison.status=not_requested`. Model nghiên cứu vẫn chỉ được chọn
bằng validation, không dùng selector hoặc kết quả test để chọn.

Tạo profile riêng từ phần train của hai mẫu sớm rồi chạy bốn trường hợp;
các output phải chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe source_profiles.py --dataset data\hm-stratified-early-v1 --out data\hm-weekday-profiles-early-v1.json
.\.venv\Scripts\python.exe source_profiles.py --dataset data\rees46-stratified-early-v1 --out data\rees46-weekday-profiles-early-v1.json
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\hm-stratified-early-v1 --profiles data\hm-weekday-profiles-early-v1.json --model-dir artifacts\run-next-day-42 --out artifacts\aligned-hm-early-selector-v2.json --seed 42
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out artifacts\aligned-hm-main-selector-v2.json --seed 42
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\rees46-stratified-early-v1 --profiles data\rees46-weekday-profiles-early-v1.json --model-dir artifacts\run-next-day-42 --out artifacts\aligned-rees46-early-selector-v2.json --seed 42
.\.venv\Scripts\python.exe aligned_benchmark.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out artifacts\aligned-rees46-main-selector-v2.json --seed 42
```

Seed 42, kỳ ngày 2–8, WAPE test mô phỏng của model nghiên cứu so với selector:

| Profile nguồn | Model được validation chọn | Model | Selector | Cửa sổ / mốc |
| --- | --- | ---: | ---: | ---: |
| H&M sớm | hurdle | 43,61% | 43,02% | 356 / 6 |
| H&M sau | linear | 41,41% | 42,77% | 371 / 6 |
| REES46 sớm | linear | 43,45% | 39,58% | 354 / 6 |
| REES46 sau | hurdle | 38,50% | 39,10% | 364 / 6 |

Ở stress thưa kỳ ngày 2–8, WAPE model nghiên cứu là 84,14%–127,01% so với
51,22% của selector. Các trường hợp dùng cùng seed tạo **cùng đường dữ liệu
stress**, không phải bốn mẫu độc lập. Nhóm lịch sử zero có 287 cửa sổ, 88
chuỗi, 6 mốc, chỉ 22 nhãn dương; MAE model là 1,54–4,21 so với 0,46 của
selector. Selector dự báo zero ở nhóm này nên bỏ lỡ các trường hợp bán trở lại;
MAE tốt hơn không có nghĩa đã giải quyết bài toán. Tỷ trọng các kịch bản stress
và tồn kho là giả định, không đại diện cửa hàng thực.

Với nguồn quan sát, validation ở các fold đều chọn log; REES46 sớm
không đủ hỗ trợ để train hurdle cả hai chính sách. Kỳ 28 ngày REES46 sớm và
sau lần lượt chỉ có 3 và 1 mốc test. Các fold chồng lấn, cỡ mẫu và sản phẩm
được chọn khác nhau; không gộp thành bằng chứng độc lập hoặc tune lại trên
test đã xem. Model nghiên cứu chưa đủ căn cứ thay selector hay artifact service.

#### Huấn luyện bổ sung chuỗi thưa mô phỏng

`sparse_mix_research.py` so sánh hai tập train POS mô phỏng: tập thông thường
và tập thay một nửa cửa sổ bằng kịch bản thưa. Hai tập có cùng số cửa sổ,
lấy mẫu không hoàn lại theo seed; nửa thông thường của tập trộn là tập con
của mẫu thông thường. Cả hai dùng cùng các ứng viên linear, log và hurdle khi
đủ hỗ trợ, lịch sử tối đa 60 ngày và hai chính sách kỳ như benchmark phía trên.
Scenario và nhu cầu ẩn không được dùng làm đặc trưng hoặc nhãn train.
Profile nguồn chỉ cung cấp hình dạng thứ trong tuần, không chuyển sự kiện hoặc
dòng giao dịch thành đơn vị POS.

Validation thông thường và validation thưa dùng các seed riêng. Chọn duy nhất
trong các ứng viên ML theo trung bình bằng nhau của ba thành phần trên mỗi
chính sách × kỳ: WAPE toàn bộ validation thông thường; WAPE nhóm lịch sử zero
có nhãn dương trên validation thưa; và MAE nhóm lịch sử zero có nhãn zero,
chia cho số bán trung bình của nhóm nhãn dương tương ứng. Chia theo nhãn tương
lai chỉ để chọn và đánh giá, **không** dùng làm đặc trưng hay quyết định lúc
dự báo. Mỗi nhóm nhãn dương/zero cần ít nhất 20 cửa sổ, 5 chuỗi và 3 mốc cho
mỗi chính sách/kỳ; thiếu thì không chọn. Các trọng số và ngưỡng chỉ là giả
định nghiên cứu, không phải chi phí kinh doanh đã hiệu chuẩn.

Sau khi chọn bằng validation, report chấm model được chọn, baseline và selector
trên cùng test mô phỏng thông thường và thưa. Artifact service được chỉ định,
không kiểm tra cấu hình service đang chạy. Test thưa dùng seed khác train và
validation nhưng vẫn cùng generator và tỷ lệ kịch bản, không phải nguồn độc lập.
Các cửa sổ có thể chồng lấn; điều kiện hỗ trợ không chứng minh tính độc lập.

Chạy từ `abc-ml`; mọi output phải chưa tồn tại:

```powershell
foreach ($s in 42,142,242) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-mix-hm-v1-$s.json" --seed $s
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-mix-rees46-v1-$s.json" --seed $s
}
```

WAPE test kỳ ngày 2–8 của model được chọn so với selector, theo seed:

| Profile | Seed | Model | Test thông thường | Test thưa |
| --- | ---: | --- | ---: | ---: |
| H&M | 42 | trộn hurdle | 42,99% / 40,70% | 46,86% / 47,57% |
| H&M | 142 | trộn log | 45,98% / 42,34% | 46,66% / 46,81% |
| H&M | 242 | trộn log | 47,66% / 42,37% | 40,84% / 44,27% |
| REES46 | 42 | trộn hurdle | 42,76% / 39,81% | 48,71% / 47,57% |
| REES46 | 142 | trộn hurdle | 43,11% / 43,07% | 44,13% / 46,81% |
| REES46 | 242 | trộn log | 45,24% / 43,47% | 41,83% / 44,27% |

Mỗi ô là **model / selector**, trên cùng cửa sổ. Ví dụ seed 42, test thưa có
475 cửa sổ lịch sử zero, trong đó 42 nhãn dương, 33 chuỗi dương và 6 mốc.
MAE nhóm nhãn dương của model H&M/REES46 là 3,64/3,44 so với 4,17 của
selector; nhóm nhãn zero là 0,46/0,54 so với 0. Đây là đánh đổi trong mô
phỏng, không chứng minh khả năng nhận biết bán trở lại trên dữ liệu thật.
Test thưa giữa hai profile cùng seed dùng cùng đường mô phỏng; ba seed chỉ
kiểm tra độ nhạy cùng cơ chế. Model giảm WAPE test thưa ở một số lần nhưng
kém selector trên test thông thường, nên chưa có cơ sở thay service.

#### So sánh trực tiếp tập train thường và tập train trộn

Thí nghiệm tiếp theo dùng cùng script nhưng lưu thêm `paired_comparison`.
Trước khi chấm test, validation chọn riêng một model ML cho mỗi tập train;
đồng thời chọn một **họ model chung** có trung bình objective validation của
hai tập train thấp nhất. So sánh cùng họ giúp tách ảnh hưởng của dữ liệu train
khỏi việc đổi họ model, dù hai tập vẫn khác nội dung và chỉ dùng một tỷ lệ
trộn. Report chấm cả hai cách chọn trên cùng cửa sổ test, kèm baseline và
selector; không chọn lại theo test. Nếu validation không đủ hỗ trợ thì không
có lựa chọn so sánh. Script hiện tại thêm kết quả so sánh; các report cũ có
checksum code của phiên bản trước, không phải checksum phiên bản hiện tại.

Mỗi dòng test có thêm `mean_overprediction` và `mean_underprediction`: trung
bình lần lượt của `max(dự báo - thực tế, 0)` và
`max(thực tế - dự báo, 0)` trên từng cửa sổ. Tổng hai giá trị bằng MAE; không
bù trừ dự báo dư với dự báo thiếu. Đây là sai số theo đơn vị mô phỏng, không
phải chi phí tồn kho hay doanh số mất thực tế. Với nhóm nhãn zero, WAPE không
xác định; dùng MAE hoặc sai số dư thay thế.

Chạy từ `abc-ml` với output chưa tồn tại:

```powershell
foreach ($s in 342,442,542) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-paired-hm-v1-$s.json" --seed $s
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-paired-rees46-v1-$s.json" --seed $s
}
```

WAPE test ngày 2–8, **train thường / train trộn**, cùng họ `log` được
validation chọn ở cả sáu lần:

| Profile | Seed | Test thông thường | Test thưa |
| --- | ---: | ---: | ---: |
| H&M | 342 | 39,95% / 41,18% | 79,65% / 44,29% |
| H&M | 442 | 43,07% / 49,57% | 84,62% / 45,06% |
| H&M | 542 | 46,63% / 49,87% | 78,43% / 42,83% |
| REES46 | 342 | 40,73% / 41,91% | 80,63% / 42,33% |
| REES46 | 442 | 42,04% / 45,71% | 109,16% / 45,65% |
| REES46 | 542 | 38,78% / 43,39% | 93,55% / 41,98% |

Ở cả 36 tổ hợp profile × seed × chính sách × kỳ, train trộn giảm WAPE test
thưa nhưng tăng WAPE test thông thường so với train thường, trong phạm vi
generator này. Khi chọn model riêng từng tập, train thường chọn `log` cả sáu
lần; train trộn chọn `hurdle` năm lần và `log` một lần. Kỳ ngày 2–8 vẫn có
đánh đổi WAPE theo cùng hướng ở sáu lần.

Ví dụ H&M seed 342, test thưa có 44 cửa sổ lịch sử zero và nhãn dương
(38 chuỗi, 6 mốc): sai số thiếu trung bình `log` train thường/trộn là
3,92/4,62 đơn vị. Ở 434 cửa sổ lịch sử zero và nhãn zero, sai số dư là
1,09/0,15 đơn vị; selector lần lượt thiếu 4,82 và dư 0. Nhóm theo nhãn
tương lai chỉ dùng để đánh giá, không dùng khi dự báo. Các cửa sổ chồng lấn,
hai profile cùng seed dùng cùng đường test thưa; đây không phải 36 bằng chứng
độc lập hay dữ liệu POS thật. Không suy diễn ý nghĩa thống kê hoặc hiệu quả
nhập hàng, và chưa thay service.

#### Khảo sát tỷ lệ bổ sung chuỗi thưa

Bước tiếp theo thử thêm tập train khoảng 25% cửa sổ thưa bằng tùy chọn
`--include-quarter-mix`. Với ngân sách `N` cửa sổ như cũ, tập mới lấy
`floor(N / 4)` cửa sổ thưa và phần còn lại từ mẫu thông thường. Các mẫu được
lồng nhau: phần thưa 25% là tập con phần thưa 50%, phần thường 50% là tập con
phần thường 25%, và cả hai là tập con mẫu thường. Report ghi chính xác số
cửa sổ và số chuỗi của từng phần; nếu `N` không chia hết cho 4 thì tỷ lệ
không đúng 25% tuyệt đối.

Validation chọn giữa các model của cả ba tập train, chọn riêng model tốt nhất
cho từng tập và chọn họ model chung theo trung bình objective validation của
**ba** tập. Chỉ sau đó mới chấm các lựa chọn trên cùng test. Các objective,
ngưỡng hỗ trợ và giới hạn như hai mục trước; họ chung giúp đối chiếu tỷ lệ
train mà không đồng thời đổi họ model. Không dùng kết quả test để chọn tỷ lệ
hoặc khẳng định tỷ lệ tối ưu.

Chạy từ `abc-ml` với output chưa tồn tại:

```powershell
foreach ($s in 642,742,842) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-quarter-hm-v1-$s.json" --seed $s --include-quarter-mix
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-quarter-rees46-v1-$s.json" --seed $s --include-quarter-mix
}
```

WAPE test ngày 2–8, theo thứ tự **0% / khoảng 25% / 50%** cửa sổ thưa,
trên cùng họ `log` được validation chọn ở cả sáu lần:

| Profile | Seed | Test thông thường | Test thưa |
| --- | ---: | ---: | ---: |
| H&M | 642 | 43,21% / 44,43% / 45,65% | 85,45% / 48,25% / 46,11% |
| H&M | 742 | 44,19% / 46,32% / 46,53% | 71,73% / 49,23% / 45,22% |
| H&M | 842 | 44,09% / 44,30% / 47,05% | 75,33% / 47,11% / 42,76% |
| REES46 | 642 | 42,14% / 43,05% / 45,91% | 90,50% / 48,42% / 46,82% |
| REES46 | 742 | 44,35% / 44,79% / 45,78% | 97,11% / 50,36% / 46,89% |
| REES46 | 842 | 44,00% / 44,16% / 47,01% | 91,07% / 47,84% / 44,87% |

Validation chọn model 25% ở ba lần và 50% ở ba lần. Trên sáu test ngày
2–8 ở bảng, 25% nằm giữa 0% và 50% về WAPE của cả hai loại test. Nếu xét
cả hai chính sách và ba kỳ, 25% có WAPE test thông thường thấp hơn 50% ở
35/36 tổ hợp và cao hơn 0% ở 34/36; test thưa thấp hơn 0% và cao hơn 50%
ở 36/36. Các tổ hợp này không độc lập.

Ví dụ H&M seed 642, với lịch sử zero và nhãn dương trên test thưa (42 cửa
sổ, 37 chuỗi, 6 mốc), sai số thiếu trung bình của `log` 0%/25%/50% là
3,74/5,04/5,06 đơn vị; trên 430 cửa sổ lịch sử zero và nhãn zero, sai số
dư là 1,87/0,22/0,20. Tỷ lệ trộn thấp hơn làm dịu một phần đánh đổi trên
mô phỏng, không giải quyết việc dự báo thiếu khi bán lại. Hai profile cùng
seed dùng cùng đường test thưa; dữ liệu, tỷ lệ kịch bản và các seed vẫn thuộc
cùng generator giả định. Không suy diễn độ chính xác POS Việt Nam hoặc chi
phí kinh doanh, và không thay model service.

#### Hai nhánh ML thích ứng theo lịch sử

`--adaptive-history` thử cổng chọn giữa hai model cùng họ: model train thường
và model train trộn khoảng 25% hoặc 50% cửa sổ thưa. Cổng đếm số ngày có
bán **ghi nhận** trong 28 ngày trước mốc; nếu số ngày không vượt ngưỡng thì
dùng nhánh train trộn, nếu vượt thì dùng nhánh train thường. Các ngưỡng
0, 1, 3 được xác định trước; cửa sổ thiếu dữ liệu/tồn không đạt guard vẫn bị
loại như benchmark. Cổng không dùng nhãn tương lai, scenario hoặc nhu cầu ẩn.
Lịch sử hết hàng có thể làm số ngày ghi nhận bán thấp hơn nhu cầu thực;
cổng này không chứng minh đã phân biệt được hai tình huống đó.

Validation chọn cổng, chọn model đơn, và chọn chung giữa hai loại bằng
objective và ngưỡng hỗ trợ của thí nghiệm trước. Chỉ cổng được chọn, model
đơn được chọn và các model đối chiếu được chấm trên test. Mỗi dòng cổng có
`expert_routes` đếm số cửa sổ được đưa vào mỗi nhánh. Các nhánh được train
riêng, mỗi nhánh có ngân sách cửa sổ bằng model đơn; phương án hai nhánh
có chi phí train và lưu trữ cao hơn. Baseline và selector chỉ để đối chiếu.

Chạy từ `abc-ml` với output chưa tồn tại:

```powershell
foreach ($s in 1942,2042,2142) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-adaptive-hm-v2-$s.json" --seed $s --adaptive-history
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-adaptive-rees46-v2-$s.json" --seed $s --adaptive-history
}
```

WAPE test ngày 2–8, **cổng được chọn / model đơn được chọn** bằng validation:

| Profile | Seed | Cổng | Model đơn | Test thông thường | Test thưa |
| --- | ---: | --- | --- | ---: | ---: |
| H&M | 1942 | 3 ngày, 50%, hurdle | 25%, hurdle | 41,67% / 42,80% | 61,82% / 46,43% |
| H&M | 2042 | 1 ngày, 50%, hurdle | 25%, hurdle | 43,79% / 42,38% | 64,25% / 47,89% |
| H&M | 2142 | 1 ngày, 25%, hurdle | 25%, hurdle | 39,67% / 39,15% | 62,83% / 51,36% |
| REES46 | 1942 | 0 ngày, 50%, hurdle | 50%, hurdle | 42,83% / 41,64% | 65,90% / 42,48% |
| REES46 | 2042 | 0 ngày, 50%, log | 25%, log | 46,66% / 45,03% | 66,97% / 45,81% |
| REES46 | 2142 | 3 ngày, 50%, hurdle | 50%, hurdle | 43,59% / 44,24% | 69,03% / 46,54% |

Validation chọn cổng khi so với tất cả model đơn ở 4/6 lần, nhưng cổng có
WAPE test thưa cao hơn model đơn ở cả 36 tổ hợp profile × seed × chính
sách × kỳ; test thông thường thấp hơn ở 24/36. Các tổ hợp không độc lập.
Ví dụ H&M seed 1942 trên 421 cửa sổ thưa có lịch sử dương, cổng chuyển 291
cửa sổ sang nhánh thường và đạt WAPE 53,08%, so với 35,93% của model đơn.
Trên 49 cửa sổ lịch sử zero nhưng nhãn dương, sai số thiếu trung bình là
3,32 so với 3,30 đơn vị; trên 430 cửa sổ nhãn zero, sai số dư là 0,56 so
với 0,62.

Một giới hạn của objective đã cố định là có WAPE tổng validation thông thường,
nhưng không có WAPE tổng validation thưa hoặc nhóm thưa
có lịch sử dương. Trong ví dụ trên, WAPE validation thưa ngày 2–8 của cổng
đã là 66,94% so với 53,79% của model đơn; việc chọn cổng không đảm bảo
hiệu quả trên toàn bộ chuỗi thưa. Đây là quan sát để thiết kế validation
tiếp theo, không được thay trọng số theo test đã xem rồi gọi test đó độc lập.
Hai profile cùng seed dùng cùng đường test thưa; dữ liệu vẫn là mô phỏng
cùng generator, không phải POS Việt Nam. Chưa đủ căn cứ đưa cổng vào service.

#### Validation bao phủ chuỗi thưa có lịch sử bán

`--balanced-validation` dùng cùng train, validation và ứng viên của thí nghiệm
hai nhánh, nhưng bổ sung một objective để chọn lại model **trước khi chấm
test**. Với mỗi chính sách × kỳ, objective mới lấy trung bình bằng nhau của:

1. WAPE toàn bộ validation thông thường.
2. WAPE toàn bộ validation thưa.
3. WAPE validation thưa có lịch sử bán dương.
4. WAPE validation thưa có lịch sử zero và nhãn dương.
5. MAE validation thưa có lịch sử zero và nhãn zero, chia cho nhãn dương
   trung bình của nhóm thứ 4.

Các nhóm thưa chồng lấn, nên được tính nhiều lần có chủ ý: đây là trọng số
nghiên cứu, không phải phân bố cửa hàng hay chi phí kinh doanh đã hiệu chuẩn.
Nhóm thưa toàn bộ và nhóm lịch sử dương mỗi nhóm cần ít nhất 20 cửa sổ,
5 chuỗi, 3 mốc và tổng nhãn dương; các ngưỡng cho nhóm zero giữ như trước.
Nếu thiếu hỗ trợ hoặc WAPE không xác định thì không chọn. Tùy chọn này yêu cầu
`--adaptive-history`; objective cũ vẫn được tính để so sánh.

Report ghi lựa chọn model đơn, cổng và lựa chọn chung của objective mới trong
`adaptive_history.balanced_validation`. Các lựa chọn cũ và mới được chấm
trên cùng test; không chọn lại bằng test. Scenario và nhãn tương lai không
được dùng cho cổng hay đặc trưng dự báo. Các report trước giữ checksum code
phiên bản đã chạy, không nhất thiết khớp code hiện tại.

Chạy từ `abc-ml` với output chưa tồn tại:

```powershell
foreach ($s in 10042,10142,10242) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-balanced-hm-v2-$s.json" --seed $s --adaptive-history --balanced-validation
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-balanced-rees46-v2-$s.json" --seed $s --adaptive-history --balanced-validation
}
```

WAPE test ngày 2–8, **lựa chọn theo objective cũ / lựa chọn theo objective
mới**, mỗi lựa chọn cạnh tranh giữa model đơn và cổng ML:

| Profile | Seed | Lựa chọn cũ | Lựa chọn mới | Test thông thường | Test thưa |
| --- | ---: | --- | --- | ---: | ---: |
| H&M | 10042 | gate 1, 50%, hurdle | 50%, hurdle | 43,91% / 45,27% | 66,69% / 47,90% |
| H&M | 10142 | gate 0, 25%, log | 25%, log | 44,29% / 45,43% | 63,83% / 46,62% |
| H&M | 10242 | gate 1, 50%, hurdle | 50%, log | 41,45% / 44,46% | 57,05% / 40,21% |
| REES46 | 10042 | gate 1, 50%, hurdle | 50%, hurdle | 41,69% / 42,99% | 64,12% / 46,29% |
| REES46 | 10142 | gate 1, 25%, hurdle | 50%, log | 39,18% / 45,86% | 60,20% / 45,22% |
| REES46 | 10242 | gate 0, 50%, hurdle | 50%, log | 42,97% / 46,23% | 64,66% / 39,19% |

Objective mới chọn model đơn ở cả sáu lần, trong khi objective cũ chọn cổng.
Trên 36 tổ hợp profile × seed × chính sách × kỳ, lựa chọn mới giảm WAPE test
thưa nhưng tăng WAPE test thông thường ở cả 36. Ví dụ H&M seed 10242,
trong 42 cửa sổ thưa lịch sử zero có nhãn dương, sai số thiếu cũ/mới là
5,23/5,62 đơn vị; ở 442 cửa sổ nhãn zero, sai số dư là 0,30/0,12. Selector
để đối chiếu có WAPE test thông thường/thưa ngày 2–8 là 42,77%/43,64%,
so với 44,46%/40,21% của model mới.

Các cửa sổ, kỳ và profile không độc lập; test dùng seed khác nhưng cùng
generator và tỷ lệ kịch bản đã xem. Việc objective mới cân bằng hơn trong
mô phỏng không chứng minh độ chính xác POS Việt Nam hay xác định chi phí
thiếu/dư. Cần đánh giá độ nhạy với trọng số và phân bố kịch bản trước khi
cân nhắc áp dụng; không đổi service hoặc rule nhập hàng.

#### Độ nhạy trọng số và cơ cấu kịch bản thưa

`--sensitivity` yêu cầu `--adaptive-history --balanced-validation`. Trên cùng
validation và cùng tập ứng viên ML, chọn model riêng cho ba bộ trọng số cố
định; không chọn theo test. Thứ tự cột là năm thành phần của objective trong
mục trước: thông thường tổng, thưa tổng, thưa lịch sử dương, thưa lịch sử
zero/nhãn dương, thưa lịch sử zero/nhãn zero.

| Bộ trọng số | Thường tổng | Thưa tổng | Lịch sử dương | Zero/nhãn dương | Zero/nhãn zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| `regular_focused` | 0,40 | 0,15 | 0,15 | 0,15 | 0,15 |
| `balanced` | 0,20 | 0,20 | 0,20 | 0,20 | 0,20 |
| `sparse_focused` | 0,10 | 0,225 | 0,225 | 0,225 | 0,225 |

Tên chỉ thể hiện trọng số **tương đối**; nhóm thưa chồng lấn, nên không hiểu
là tỷ lệ hay chi phí kinh doanh. Objective vẫn lấy trung bình bằng nhau giữa
hai chính sách và ba kỳ, và giữ nguyên các ngưỡng hỗ trợ validation.

Sau khi đã chọn model bằng validation, báo cáo đánh giá độ nhạy trên cùng
cửa sổ test thưa bằng ba cơ cấu kịch bản giả định sau:

| Cơ cấu | Retired | Paused then resumes | Renewal | Late start | Never active |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 20% | 20% | 20% | 20% | 20% |
| `dormant_heavy` | 30% | 15% | 10% | 15% | 30% |
| `resuming_heavy` | 10% | 35% | 20% | 25% | 10% |

Đây là tỷ trọng giả định **giữa các cửa sổ test đủ điều kiện**, không phải
tỷ lệ SKU của cửa hàng. Không tạo lại dữ liệu: với mỗi scenario, tính sai số
dư/thiếu trung bình và nhãn trung bình mỗi cửa sổ; lấy trung bình có trọng số,
rồi chia tổng sai số dư và thiếu cho nhãn trung bình có trọng số để được
WAPE. Không lấy trung bình các WAPE theo scenario, vì có scenario tổng nhãn
bằng zero. Nếu tổng nhãn có trọng số bằng zero, WAPE không xác định; nếu mỗi
scenario thiếu 20 cửa sổ, 5 chuỗi hoặc 3 mốc thì báo thiếu hỗ trợ.

Tên scenario là nhãn oracle mô phỏng cho **cả vòng đời**, không phải trạng
thái đã biết tại mốc; ví dụ `retired` cũng gồm cửa sổ trước khi ngừng bán.
Chúng chỉ dùng để phân tích sau dự báo, không là đặc trưng, cổng hay đầu
vào lựa chọn model. Việc tái trọng số không thay đổi phân phối bên trong từng
scenario hoặc kiểm chứng giả định thực tế.

Chạy từ `abc-ml` với output chưa tồn tại:

```powershell
foreach ($s in 30042,30142,30242) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-sensitivity-mix-hm-v1-$s.json" --seed $s --adaptive-history --balanced-validation --sensitivity
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-sensitivity-mix-rees46-v1-$s.json" --seed $s --adaptive-history --balanced-validation --sensitivity
}
```

Ba bộ trọng số chọn model trộn 50% trong cả sáu lần, nhưng lựa chọn giữa
`log` và `hurdle` thay đổi ở 4/6 lần. Ví dụ H&M seed 30142, `regular_focused`
và `balanced` chọn `hurdle`, còn `sparse_focused` chọn `log`. WAPE test
thưa ngày 2–8, **hurdle / log**, là 45,18%/43,93% ở `uniform`,
48,18%/44,04% ở `dormant_heavy`, và 40,61%/42,08% ở `resuming_heavy`.
Ở `resuming_heavy`, sai số dư trung bình là 0,77/0,42 đơn vị và sai số
thiếu là 1,31/1,73; WAPE thay đổi cũng chịu ảnh hưởng của mẫu số nhãn.
Trên test thông thường cùng kỳ, WAPE là 44,73%/47,50%; selector là 42,08%.

Không có cơ sở kết luận một bộ trọng số hay cơ cấu trên là đúng. Hai profile
cùng seed dùng cùng đường test thưa, các cửa sổ chồng lấn và mọi tỷ lệ vẫn là
giả định của cùng generator. Đây là phân tích độ nhạy trên mô phỏng, không
phải chứng minh hiệu quả POS Việt Nam hoặc chi phí thực tế; không đổi service.

#### Chọn ML theo độ bền validation

`--robust-selection` yêu cầu `--adaptive-history --balanced-validation
--sensitivity`. Trước khi xem test, chọn một ứng viên trong toàn bộ model
đơn và cổng ML theo chín điều kiện: ba bộ trọng số và ba cơ cấu kịch bản ở
trên. Với mỗi điều kiện, tính objective năm thành phần như mục trước, nhưng
thay **riêng WAPE thưa tổng** bằng WAPE tái trọng số scenario trên validation,
theo từng chính sách và kỳ. Bốn thành phần còn lại giữ phân phối validation
ban đầu; vì vậy objective này không đại diện cho toàn bộ phân phối được thay
đổi. Các nhóm vẫn chồng lấn và trọng số không phải chi phí kinh doanh.

Với mỗi điều kiện, regret là hiệu tuyệt đối giữa objective của ứng viên và
objective nhỏ nhất trong các ứng viên ML trên cùng validation. Chọn ứng viên
có regret lớn nhất nhỏ nhất; nếu bằng nhau, chọn regret trung bình nhỏ hơn,
rồi theo thứ tự ứng viên cố định. Selector và baseline không tham gia chọn.
Scenario là nhãn oracle mô phỏng toàn vòng đời: được phép dùng cùng nhãn
validation để tính objective nghiên cứu này, nhưng không dùng làm đặc trưng
hay quyết định cổng tại thời điểm dự báo. Không dùng nhãn test để chọn.

Mỗi scenario ở từng chính sách/kỳ phải có ít nhất 20 cửa sổ, 5 chuỗi và
3 mốc cho tất cả ứng viên, ngoài các ngưỡng objective năm thành phần. Nếu
thiếu hoặc WAPE tái trọng số không xác định thì không chọn. Các ngưỡng này
không chứng minh các cửa sổ độc lập. Sau chọn, report chấm ứng viên cùng
selector/baseline trên cùng cửa sổ test, gồm sai số dư/thiếu, nhóm lịch sử
zero/nhãn dương hoặc zero, và ba cơ cấu scenario test. Không có ngưỡng chấp
nhận vận hành đã xác nhận; kết quả không tự động xuất hay thay model service.

Protocol lần chạy này cố định hai profile và ba seed mới dưới đây trước khi
xem kết quả. Test theo seed khác vẫn chỉ là mô phỏng cùng generator và nguồn
profile đã xem, không phải holdout nguồn độc lập. Chạy từ `abc-ml`; output phải
chưa tồn tại:

```powershell
foreach ($s in 31042,31142,31242) {
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-robust-hm-v1-$s.json" --seed $s --adaptive-history --balanced-validation --sensitivity --robust-selection
    .\.venv\Scripts\python.exe sparse_mix_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --model-dir artifacts\run-next-day-42 --out "artifacts\sparse-robust-rees46-v1-$s.json" --seed $s --adaptive-history --balanced-validation --sensitivity --robust-selection
}
```

Kết quả mô phỏng kỳ ngày 2–8, WAPE model robust / selector (%):

| Profile | Seed | ML được chọn | Test thường | Test thưa |
| --- | ---: | --- | ---: | ---: |
| H&M | 31042 | `augmented:hurdle` | 43,10 / 40,88 | 45,72 / 47,50 |
| REES46 | 31042 | `augmented:hurdle` | 43,07 / 41,73 | 44,45 / 47,50 |
| H&M | 31142 | `augmented:log` | 50,23 / 45,10 | 48,15 / 48,88 |
| REES46 | 31142 | `augmented:log` | 42,72 / 39,30 | 46,97 / 48,88 |
| H&M | 31242 | `augmented:log` | 45,07 / 43,15 | 40,94 / 46,17 |
| REES46 | 31242 | `augmented:log` | 44,86 / 41,07 | 43,55 / 46,17 |

Robust chọn cùng model với objective `balanced` cũ ở cả sáu lần, nên chưa có
bằng chứng quy tắc mới cải thiện kết quả so với lựa chọn đó. Trong 36 tổ hợp
profile × seed × chính sách × kỳ, WAPE robust thấp hơn selector ở 35 tổ hợp
test thưa nhưng cao hơn ở 27 tổ hợp test thường. Các tổ hợp và cửa sổ chồng
lấn, hai profile cùng seed dùng cùng đường test thưa; đây không phải 36 mẫu
độc lập. Ví dụ H&M seed 31042, nhóm thưa lịch sử zero/nhãn dương có 40 cửa sổ:
MAE model/selector là 5,859/6,625 đơn vị; nhóm nhãn zero có 437 cửa sổ:
MAE là 0,512/0. Sai số thiếu ở nhóm nhãn dương vẫn là 5,780/6,625 đơn vị;
model giảm nhưng không giải quyết việc bỏ lỡ bán trở lại.

Các báo cáo là giả lập thăm dò, không xác nhận cơ cấu scenario, chi phí nhập
hàng hay độ chính xác POS Việt Nam. Selector dùng artifact chỉ định, không
chứng minh cấu hình service đang chạy.

### Audit dữ liệu category offline ARHyMST

[ARHyMST](https://zenodo.org/records/20788609) (CC BY 4.0; xem thêm
[bài báo](https://doi.org/10.1371/journal.pone.0356990)) là dữ liệu từ nhà bán
lẻ tại Montenegro trong 11 tháng năm 2024. Audit bản lưu trữ tải về xác nhận
SHA-256 `bf25f3047a953b589216c3980b4e10e7f85942bc3337ee692ea223968df45631`.
22 tệp CSV có 14.910.630 dòng category hợp lệ theo các trường ngày/kênh/category;
14.869.519 dòng (99,724%) mang nhãn `OFFLINE`, 41.111 dòng `ONLINE`. Schema chỉ
có `PERSON_PUBLIC_KEY`, `DATE`, `CHANNEL`, `PRODUCT_CATEGORY`: không có mã SKU,
số lượng bán, doanh thu hoặc mã cửa hàng.

Độ phủ offline khác nhau đáng kể: `BEAUTY AND PERSONAL CARE` có 195.278 dòng
trên 278 mã ngày; `CLOTHING / APPAREL TEXTILES` có 1.294 dòng trên 245 mã;
`DECOR AND PERFUMES` có 14 dòng trên 10 mã. Vì vậy, chỉ nhóm đầu có độ phủ
tương đối tốt để thăm dò xu hướng category offline; nhãn category không chứng
minh đó là riêng mỹ phẩm, thời trang Việt Nam hay nhu cầu của một cửa hàng.
Đây là số dòng ghi nhận category, không phải số đơn vị bán, thị phần, hay số
giỏ hàng. Bài báo công bố số giỏ hàng toàn tập riêng; auditor không tính lại
giỏ hàng từ dữ liệu dòng.

README của [bộ dữ liệu](https://zenodo.org/records/20788609/files/README.md?download=1)
xác định giỏ bằng `PERSON_PUBLIC_KEY`, `DATE`, `CHANNEL` và gộp lặp lại cùng
category trong một giỏ. `DATE` vẫn là mã đã ẩn danh: archive có đủ 278 mã từ
`D001` đến `D278`, không có mã lùi trong từng tệp, nhưng không có ánh xạ lịch
hoặc xác nhận khoảng cách thời gian giữa các mã. Không suy diễn thứ/ngày trong
tuần, mùa vụ hay ngày không có dòng thành doanh số zero. Audit ghi nhận 6 dòng
CSV rỗng và 2.538 dòng thiếu trường bắt buộc, chủ yếu thiếu category; các dòng
thiếu không được coi là doanh số zero.

Báo cáo chi tiết: `artifacts\arhymst\audit-v2.json`. Tạo lại từ thư mục
`abc-ml` sau khi đặt archive vào `artifacts\arhymst`; đường dẫn output phải
chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe .\arhymst_audit.py --archive .\artifacts\arhymst\ARHyMST_dataset_v1.0.zip --out .\artifacts\arhymst\audit-v3.json
```

Phân tích giỏ hàng offline, sau khi xác nhận khóa từ README nguồn:

```powershell
.\.venv\Scripts\python.exe .\arhymst_basket_analysis.py --archive .\artifacts\arhymst\ARHyMST_dataset_v1.0.zip --out .\artifacts\arhymst\basket-analysis-v2.json
```

Đầu ra chỉ chứa thống kê tổng hợp, không lưu mã khách hàng. Phân tích đếm mỗi
category tối đa một lần trong một giỏ; tỷ lệ thâm nhập dùng mẫu số là các giỏ
có ít nhất một category quan sát được. Trên archive này có 2.631.878 khóa giỏ
offline đầy đủ, trong đó 2.631.713 có category quan sát được và 165 không có;
số giỏ có category khớp đúng tổng offline do bài báo công bố, nhưng đây không
chứng minh độc lập định nghĩa của tổng đó. Có 2.527 dòng offline thiếu category
và 6 thiếu khóa khách hàng.

`BEAUTY AND PERSONAL CARE` xuất hiện trong 193.879 giỏ (7,367% giỏ có category
quan sát được, đủ 278 mã ngày). `CLOTHING / APPAREL TEXTILES` chỉ xuất hiện
trong 1.292 giỏ (0,0491%; 245 mã), còn `DECOR AND PERFUMES` trong 14 giỏ
(0,0005%; 10 mã). Phần lớn đồng xuất hiện hàng đầu liên quan đến nhóm thực
phẩm/nhu yếu phẩm, nên dữ liệu không đại diện cho xu hướng thời trang hoặc mỹ
phẩm nói chung. Đây chỉ là cơ cấu category và đồng xuất hiện trong giỏ tại
Montenegro; không có SKU, lượng bán, doanh thu hoặc mã cửa hàng. Không đủ cơ
sở kết luận mùa vụ, nhu cầu Việt Nam, dự báo cho cửa hàng, hay đưa vào service.

### Nguồn bán lẻ mới cần xác minh

Smith, Jimmy (2026), [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1),
Mendeley Data V1, DOI 10.17632/27x8mjm8k4.1, CC BY 4.0. Trang nguồn mô tả
mẫu giao dịch và tồn của 40 cửa hàng và 2.326 SKU. File inventory tự ghi loại
`Retail Storefront`; quốc gia và cách thu thập chưa được xác minh. Có ba
division `Femme Footwear`, `Junior Apparel`, `Scholar Footwear`, không thấy
mỹ phẩm; không mặc định đây là dữ liệu Việt Nam.

Kiểm tra bản tải chính thức: `retail_sales_ml_apl.csv` có 125.751 dòng từ
2025-06-01 đến 2026-04-24, gồm 7.491 dòng trả hàng với số lượng âm; có 1.823
dòng trùng khóa cửa hàng × sản phẩm × ngày, không được tự khử trùng vì có thể
là giao dịch khác nhau. `retail_inventory_ml_apl.csv` có 284.755 dòng khoảng
thời gian, 13.869 lượng tồn bằng 0 và 1.380 lượng tồn âm; có 8.607 khoảng
trống giữa các đoạn tồn và không phát hiện đoạn chồng lấn cùng cửa hàng/SKU.
Trong 118.258 dòng bán dương không phải trả hàng, 32.797 dòng không có đoạn
tồn bao phủ cùng ngày và 11.364 dòng có tồn không dương. Chưa rõ thời điểm tồn
trong ngày, ý nghĩa các khoảng, hay tính đầy đủ của giao dịch: các số này
không đủ để kết luận lỗi hoặc hết hàng cả ngày. Audit không tự điền ngày không
có giao dịch thành 0; pipeline huấn luyện bên dưới chỉ tạo nhãn zero theo một
giả định được ghi rõ và giữ lại provenance để đánh giá rủi ro.

SHA-256 file gốc:

- sales: `da4763939baed1f46bfca7e893f9512a0294544494b1e794e5b8f2c59efbd2a1`
- inventory: `c765678a26c2d024e8300b8f5b4a67cb2e2bde6e24213f202914557d000ce37d`

#### Kiểm tra độ phủ và khả năng đánh giá

`retail_store_audit.py` kiểm tra checksum hai file gốc, tổng hợp thống kê mà
không xuất chuỗi huấn luyện và không sửa dữ liệu đầu vào. Chạy từ `abc-ml`:

```powershell
.\.venv\Scripts\python.exe retail_store_audit.py --sales '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_sales_ml_apl.csv' --inventory '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_inventory_ml_apl.csv' --out artifacts\mendeley-store-audit-v3.json
```

Output phải chưa tồn tại. Theo file mẫu, trong 328 ngày lịch có 326 ngày có
ít nhất một dòng sales; có 414 trường hợp cửa hàng × ngày không có dòng sales
trong khoảng toàn cục. Không có lịch mở cửa hoặc bằng chứng xuất đủ giao dịch,
nên các ngày này không được coi là bán bằng 0 hay mất dữ liệu. Có 3.832 dòng
`Number of Transactions` lớn hơn 1; không giả định mỗi dòng là một hóa đơn.

Với khóa cửa hàng × SKU × kênh, 35.864 chuỗi chỉ có một hoặc hai ngày ghi
nhận bán dương không phải trả hàng; chuỗi dài nhất có 8 ngày như vậy liên tiếp.
Do đó không có cửa sổ nào gồm 28 ngày lịch sử **đều có ghi nhận bán dương**
và đủ ngày nhãn dương cho kỳ ngày đầy đủ 2–8, 2–15 hoặc 2–29. Đây là kiểm
tra tập con rất chọn lọc, không phải kết luận rằng mọi cửa sổ dự báo đều không
dùng được. Những ngày không có ghi nhận vẫn chưa biết, không tự điền zero.

Trong 118.258 dòng bán dương không phải trả hàng, nếu thử giả định khoảng tồn
đóng cả hai đầu thì 32.797 dòng không có khoảng bao phủ cùng ngày; nếu thử
đóng đầu, mở cuối thì là 39.433. Hai cách chỉ là phân tích độ nhạy, chưa được
xác minh là cách nguồn định nghĩa khoảng tồn; tồn dương cũng không chứng minh
còn hàng cả ngày. Chưa đủ cơ sở dùng nguồn này làm holdout dự báo độc lập.
Trước khi chuẩn hóa cần tài liệu hoặc xác nhận của tác giả về nguồn gốc,
phạm vi lấy mẫu, tính đầy đủ giao dịch/ngày không ghi nhận, lịch cửa hàng,
ranh giới khoảng và thời điểm ghi tồn; nếu không có thì tìm nguồn khác có
ngữ nghĩa rõ hơn. Không dùng thống kê trên để chọn model hay xác nhận hiệu quả.

#### Tạo cửa sổ huấn luyện có provenance

`mendeley_training_data.py` tạo cửa sổ lịch sử 28 ngày và nhãn 28 ngày (các
đoạn 1–7, 8–14, 15–28), stride 7 ngày; feature tương thích `features.py`.
Các dòng trả bị loại khỏi nhãn, không trừ vào doanh số bán dương; các dòng cùng
cửa hàng/SKU/kênh/ngày được cộng. Cửa sổ bị loại nếu có ngày không xác định
trong lịch sử hoặc nhãn. Chỉ giả định zero khi ngày đó có ít nhất một dòng sales
ở cùng cửa hàng/kênh và có đúng một khoảng tồn với lượng dương; giả định này
không chứng minh dữ liệu giao dịch đầy đủ hay SKU luôn có hàng cả ngày.

Chạy từ `abc-ml`, mỗi lần chọn riêng một cách hiểu endpoint tồn kho:

```powershell
.\.venv\Scripts\python.exe mendeley_training_data.py --sales '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_sales_ml_apl.csv' --inventory '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_inventory_ml_apl.csv' --out artifacts\mendeley-windows-inclusive --inventory-boundary inclusive
.\.venv\Scripts\python.exe mendeley_training_data.py --sales '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_sales_ml_apl.csv' --inventory '..\abc-backend\tmp\Retail Transactions and Stocks Data\extracted\Retail Transactions and Stocks Data\retail_inventory_ml_apl.csv' --out artifacts\mendeley-windows-exclusive --inventory-boundary exclusive
```

Hai file trong `artifacts` được git-ignore; `report.json` lưu checksum, giả
định, split theo thời gian và tỷ lệ zero, `windows.csv` là dữ liệu dẫn xuất.
Builder không ghi đè output tồn tại. Với bản CSV đang audit, train/validation/
test lần lượt chia theo thời gian 60/20/20 (ranh giới 2025-12-14 và
2026-02-18). Kết quả:

| Endpoint tồn | Train | Validation | Test | Tỷ lệ ngày nhãn giả định zero (train/test) | Cửa sổ có doanh số dương trong 28 ngày (train/test) |
| --- | ---: | ---: | ---: | ---: | ---: |
| inclusive | 128.426 | 0 | 10.807 | 99,13% / 98,77% | 18,55% / 25,19% |
| exclusive | 67.358 | 0 | 4.439 | 99,99% / 99,98% | 0,23% / 0,50% |

Validation có 252.235 ứng viên nhưng không có cửa sổ nào đủ ngày xác định theo
quy tắc trên. Vì vậy, dù số cửa sổ train vượt ngưỡng tối thiểu kỹ thuật, không
được huấn luyện/chọn model để triển khai từ kết quả này: chưa thể xác nhận
generalization, hơn nữa phần lớn nhãn phụ thuộc giả định zero và kết quả đổi
mạnh theo endpoint chưa được xác minh. Cửa sổ trượt cùng chuỗi không độc lập.
Không thay endpoint hoặc nới quy tắc zero chỉ để tạo validation; bước kế tiếp
là tìm/thu thập xác nhận ngữ nghĩa dữ liệu hoặc nguồn khác rõ hơn, rồi mới tạo
validation có thể đánh giá. Dữ liệu này hiện không được phép thay model trong
service.

#### Sàng lọc nguồn thay thế

Tra cứu ngày 2026-11-25 chưa tìm được xác nhận công khai của tác giả Mendeley
về cách lấy mẫu, độ đầy đủ giao dịch hoặc thời điểm tồn kho. Chưa liên hệ tác
giả và không coi mô tả của bên thứ ba là xác nhận của tác giả.

| Nguồn | Mức phù hợp và giới hạn | Quyền sử dụng và trạng thái |
| --- | --- | --- |
| [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) | Favorita tại Ecuador, dữ liệu ngày × cửa hàng × **nhóm** sản phẩm, không phải SKU; có nhóm BEAUTY, PERSONAL CARE và LADIESWEAR. Chưa xác minh kênh cho từng giao dịch hoặc tồn kho. Có thể nghiên cứu dự báo ở cấp nhóm, không kiểm định dự báo nhập SKU. | [Quy định chính thức](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules) giới hạn dùng cho cuộc thi, nghiên cứu/giáo dục phi thương mại và hạn chế chia sẻ dữ liệu. Trang rules ghi không cần chấp nhận rules để tham gia, nhưng vẫn phải tuân thủ các điều khoản sử dụng và bảo mật. Đã audit và thử model nghiên cứu cấp nhóm trên file người dùng cung cấp. |
| [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | Doanh số đơn vị ngày × cửa hàng × mặt hàng Walmart ở Mỹ; các nhóm là HOBBIES, FOODS, HOUSEHOLD, không xác minh được SKU thời trang/mỹ phẩm. Không có nhãn tồn kho trong các file mô tả. Không chứng minh hiệu quả POS Việt Nam. | [Quy định gốc](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules) giới hạn phi thương mại và hạn chế chia sẻ. Trang data yêu cầu đăng nhập và chấp nhận rules. Một [bản sao Zenodo](https://zenodo.org/records/12636070) ghi CC BY 4.0, nhưng chưa xác minh người đăng có quyền thay đổi điều khoản gốc; không dùng bản sao để vượt hạn chế. Chưa tải hoặc train. |
| [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data) | Ecuador, ngày × cửa hàng × mặt hàng. Nguồn nói các dòng có `unit_sales` bằng 0 bị bỏ, giá trị âm là trả hàng và không có trạng thái tồn; không tự xác định SKU đang kinh doanh hoặc còn hàng vào ngày thiếu dòng. Ngành thời trang/mỹ phẩm chưa được xác minh. | Quyền sử dụng và quyền truy cập của cuộc thi này chưa được xác minh. Chưa tải hoặc train. |
| [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | Theo [bài báo gốc](https://arxiv.org/html/2505.16319v1), dữ liệu đơn hàng **online** của hàng tươi sống tại Trung Quốc, có nhãn hết hàng theo giờ. `sale_amount` đã chuẩn hóa toàn cục, không phải đơn vị POS; không phải thời trang/mỹ phẩm, offline hay Việt Nam. Chỉ có thể xem xét cho nghiên cứu phương pháp censoring riêng. | Dataset card ghi CC BY 4.0. Chưa tải, chuẩn hóa hoặc chấm model. |
| [The Complete Journey](https://www.dunnhumby.com/source-files/) | Nhà cung cấp mô tả giao dịch trong cửa hàng của mẫu 2.500 hộ mua thường xuyên, không phải toàn bộ khách của cửa hàng. Không suy ra ngày không có giao dịch mẫu là toàn cửa hàng bán 0. Trang mô tả dữ liệu được xây dựng như các biểu diễn/lấy cảm hứng từ thực tế, chưa xác minh được nguồn gốc từng bản ghi. | Chưa xác minh điều kiện sử dụng áp dụng; không tải dữ liệu hộ gia đình. |

Hai bộ Favorita là các cuộc thi khác nhau: một bộ tổng theo nhóm hàng, bộ còn
lại theo mặt hàng và bỏ dòng zero. Không gộp hai schema hoặc chính sách thiếu
dữ liệu. Nguồn hạn chế phi thương mại chỉ được cân nhắc trong thí nghiệm học
thuật tách biệt, sau khi người dùng xác nhận mục đích và có môi trường lưu
trữ phù hợp với điều khoản; không đưa dữ liệu hay model vào sản phẩm thương
mại. Các nguồn trên đều không phải holdout offline Việt Nam cho SKU thời trang
hoặc mỹ phẩm.

Đồ án được xác nhận là học thuật, phi thương mại; người dùng xác nhận có quyền
truy cập Kaggle và có nơi lưu cục bộ phù hợp. Tệp `train.csv` do người dùng
cung cấp đã được audit, không cần chia sẻ thông tin đăng nhập. Chạy từ `abc-ml`:

```powershell
.\.venv\Scripts\python.exe favorita_audit.py --sales '..\abc-backend\tmp\train.csv\train.csv' --out artifacts\favorita-store-family-audit-v1.json
```

Output phải chưa tồn tại. SHA-256 tệp đầu vào là
`99a1b7f4241821df10fa71f23abdd71c634f71f901e3cab1400c0f0c583f862c`;
checksum định danh bản nhận được, không tự xác thực nguồn gốc chính thức.
Trong 3.000.888 dòng từ 2013-01-01 đến 2017-08-15 có 54 cửa hàng, 33 nhóm,
1.782 chuỗi cửa hàng × nhóm, không có khóa ngày × cửa hàng × nhóm trùng.
Có 1.684 ngày có dòng trong 1.688 ngày lịch: bốn ngày thiếu trên toàn tệp;
7.128 ngày thiếu trong khoảng quan sát của các chuỗi đều ứng với tổng số bốn
ngày đó nhân 1.782 chuỗi. Không suy diễn ngày thiếu là zero hoặc cửa hàng đóng.

Tệp ghi 939.130 dòng `sales=0` và 462.113 dòng có số bán phân số. Mỗi nhóm
BEAUTY, PERSONAL CARE, LADIESWEAR có 90.936 dòng, lần lượt 23.900, 7.334 và
54.422 dòng zero. Zero là số bán ghi nhận, không chứng minh cửa hàng mở hoặc
còn hàng; tệp không xác minh được tồn kho hay kênh. `sales` là tổng cấp nhóm,
không phải số đơn vị POS theo SKU. Thống kê đã xét toàn tệp, không gọi bất kỳ
giai đoạn nào là holdout chưa từng xem. Audit không chuẩn hóa, train hay kiểm
định nhập SKU; thí nghiệm cấp nhóm tiếp theo được mô tả riêng bên dưới.

#### Thí nghiệm dự báo cấp nhóm Favorita

`favorita_research.py` là thí nghiệm học thuật riêng, không xuất model service.
Nó kiểm tra checksum tệp với báo cáo audit rồi chỉ dùng ba nhóm BEAUTY,
LADIESWEAR và PERSONAL CARE. Mốc hàng tuần dùng 28 ngày lịch sử; dự báo tổng
ngày 2–8, 2–15 và 2–29 sau mốc. Cửa sổ thiếu bất kỳ ngày lịch sử hoặc ngày
nhãn cần thiết bị loại, không điền zero; ngày 1 sau mốc không phải nhãn. Zero
được ghi nhận vẫn là doanh số quan sát, không chứng minh còn hàng hoặc cửa hàng
đang mở. Không dùng tồn kho, kênh, khuyến mãi tương lai hay đặc trưng lịch.

Chia theo thời gian: nhãn train kết thúc không muộn hơn 2016-08-15; mốc
validation sau ngày đó, nhãn kết thúc không muộn hơn 2017-02-15; mốc test
sau validation, nhãn kết thúc không muộn hơn 2017-08-15. Lịch sử có thể nằm
trước đầu giai đoạn đánh giá. Mỗi cửa sổ phải đủ cả kỳ 28 ngày để các kỳ và
phương pháp có cùng hỗ trợ. Hai ứng viên LightGBM linear và log được huấn
luyện cùng cửa sổ; validation chọn model ML theo trung bình WAPE của ba nhóm
nhân ba kỳ. `mean_28` và `seasonal_naive_7` chỉ để so sánh, không tham gia
chọn model. Không tune lại trên test. Chạy từ `abc-ml`:

```powershell
.\.venv\Scripts\python.exe favorita_research.py --sales '..\abc-backend\tmp\train.csv\train.csv' --audit artifacts\favorita-store-family-audit-v1.json --out artifacts\favorita-store-family-research-v1.json --seed 42
```

Output phải chưa tồn tại. Với seed 42, train/validation/test có lần lượt
25.434/2.268/3.564 cửa sổ đầy đủ; test gồm 162 chuỗi và 22 ngày mốc.
Validation chọn `log`, WAPE macro 19,08% so với 22,52% của `linear`. Trên
test đã xem, WAPE toàn bộ kỳ 7/14/28 ngày của `log` là 14,39%/12,50%/10,89%;
`mean_28` lần lượt là 13,75%/10,68%/8,27%, còn `seasonal_naive_7` là
17,82%/16,54%/13,68%. Tổng WAPE bị chi phối bởi nhóm có doanh số lớn;
ví dụ kỳ 28 ngày, WAPE `log` ở BEAUTY/LADIESWEAR/PERSONAL CARE lần lượt là
22,85%/20,45%/10,34%, và bias toàn bộ là -6,76%. Nhóm lịch sử 28 ngày bằng
zero có 304 cửa sổ, trong đó 28 cửa sổ có nhãn dương kỳ 28 ngày; MAE `log`
là 116,01 và bias -99,40%, không có bằng chứng dự báo tốt nhóm này.

Các cửa sổ chồng lấn và nhiều chuỗi cùng ngày không độc lập; không suy ra độ
tin cậy thống kê từ số cửa sổ. Toàn bộ nguồn đã được audit và các kết quả test
đã xem, nên đây không phải holdout chưa từng xem. Kết quả không chứng minh hiệu
quả dự báo SKU, nhu cầu không bị hết hàng, hay POS offline Việt Nam; không dùng
để đưa model vào service hoặc thay rule nhập hàng.

### Tập sản phẩm chưa dùng

Các script chuẩn hóa nhận `--exclude-data` gồm các thư mục dataset đã dùng;
kiểm tra checksum và loại toàn bộ product ID từ mọi kênh trước khi lấy mẫu.
Điều này tạo tập sản phẩm chưa tham gia các mẫu trước, nhưng **không tạo nguồn
hay cửa hàng độc lập**: dữ liệu vẫn cùng H&M hoặc REES46, cùng thời gian và
giả định thu thập. Mỗi tập dưới đây chọn 180 series mỗi kênh H&M hoặc 180 sản
phẩm REES46, phân tầng theo thông tin đến train-end:

```powershell
.\.venv\Scripts\python.exe hm_data.py --transactions '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\transactions_train.csv' --articles '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\articles.csv' --out data\hm-unseen-products-v1 --train-end 2019-12-31 --validation-end 2020-04-30 --test-end 2020-09-22 --series-per-channel 180 --selection stratified --exclude-data data\hm-observed-v1 data\hm-stratified-early-v1 data\hm-stratified-v1 data\hm-stratified-270-v1
.\.venv\Scripts\python.exe rees46_data.py --events '..\abc-backend\tmp\eCommerce Events History in Cosmetics Shop' --out data\rees46-unseen-products-v1 --train-end 2019-12-31 --validation-end 2020-01-31 --test-end 2020-02-29 --series-limit 180 --selection stratified --exclude-data data\rees46-observed-v1 data\rees46-stratified-early-v1 data\rees46-stratified-v1 data\rees46-stratified-270-v1
```

Sau khi chọn model bằng validation cũ, truyền `--holdout` và
`--holdout-exclude-data` với đúng thứ tự dataset đã loại. Chỉ model được chọn
và baseline được chấm trên phần test của tập mới; kiểm tra sản phẩm không
trùng, checksum và nguồn gốc trước khi chấm. Không chọn/tune lại sau khi xem
holdout rồi gọi cùng tập đó là kiểm định độc lập. Với hai report `v2` dưới
đây, kết quả đã được xem ở lượt `v1` trước khi bổ sung baseline dùng lịch sử
dài; model và cách chọn không thay đổi, nhưng tập này không còn là holdout
chưa từng xem. Ví dụ seed 42:

```powershell
.\.venv\Scripts\python.exe ml_priority_research.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --out artifacts\hm-sparse-holdout-v2-42 --seed 42 --holdout data\hm-unseen-products-v1 --holdout-exclude-data data\hm-observed-v1 data\hm-stratified-early-v1 data\hm-stratified-v1 data\hm-stratified-270-v1
.\.venv\Scripts\python.exe ml_priority_research.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --out artifacts\rees46-sparse-holdout-v2-42 --seed 42 --holdout data\rees46-unseen-products-v1 --holdout-exclude-data data\rees46-observed-v1 data\rees46-stratified-early-v1 data\rees46-stratified-v1 data\rees46-stratified-270-v1
```

Seed 42: model được validation chọn là `mixed_log` cho H&M và `real_hurdle84`
cho REES46. Trên tập sản phẩm mới, WAPE 7 ngày lần lượt là 82,4% và 71,9%,
so với trung bình 28 ngày là 83,2% và 65,4%. Riêng lịch sử 28 ngày bằng 0,
MAE của model là 0,092 dòng H&M và 0,325 sự kiện REES46 mỗi cửa sổ; mẫu này
có rất ít nhãn dương so với tổng cửa sổ nên WAPE đặc biệt nhạy với mẫu số.
REES46 kỳ 28 ngày chỉ có hai ngày mốc. Kết quả không chứng minh độ chính xác
tại cửa hàng Việt Nam và chưa đủ để đưa model vào service.

`direct_transfer.py` là thí nghiệm riêng, không tạo artifact cho service. Với
từng ngành, thí nghiệm so sánh baseline, model LightGBM giả lập hiện tại và ba
model có đặc trưng/nhãn chuẩn hóa theo trung bình 28 ngày lịch sử: chỉ train
nhãn nguồn thật, chỉ train POS mô phỏng, hoặc trộn hai nguồn. Ba model dùng cùng
số cửa sổ train, model trộn lấy một nửa từ mỗi miền. Dự báo từng đoạn được
nhân lại theo trung bình lịch sử của chuỗi đang dự báo; chuẩn hóa này không
chứng minh purchase event tương đương đơn vị bán POS.

Sản phẩm nguồn được chia bằng hash theo train/validation/test, giống profile;
nhãn train chỉ nằm trong giai đoạn train của sản phẩm train. Các cửa sổ POS
mô phỏng chỉ được đưa vào train hoặc đánh giá nếu lịch sử và kỳ nhãn tương ứng
được xác nhận không hết hàng. Nguồn thật không có tồn kho: trạng thái vẫn là
không rõ, nhãn chỉ là số dòng giao dịch/sự kiện quan sát được. Cửa sổ lịch sử
có trung bình bằng 0 hoặc thiếu dữ liệu bị loại cho **mọi** phương pháp; report
ghi số mốc bị loại và số nhãn không đủ điều kiện theo từng kỳ, nên kết quả chỉ
áp dụng cho tập con còn lại. Nhãn chuẩn hóa không bị cắt ngưỡng, do đó chuỗi
thưa có thể tạo tỷ lệ rất lớn.

Sau khi đã tạo hai tập phân tầng, profile và `artifacts\run-42`, chạy từ
`abc-ml` với thư mục output chưa tồn tại:

```powershell
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\hm-stratified-v1 --profiles data\hm-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\hm-direct-transfer-v3-42 --seed 42
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\rees46-stratified-v1 --profiles data\rees46-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\rees46-direct-transfer-v3-42 --seed 42
```

Chọn phương pháp theo WAPE 7 ngày trên validation mô phỏng, rồi báo riêng test
mô phỏng và validation/test nguồn thật theo kênh và nhóm tốc độ; tất cả phương
pháp được chấm cùng cửa sổ cho mỗi kỳ. Baseline và model cố định chỉ dùng 28
ngày lịch sử, không mô phỏng chính sách chọn model theo SKU trong service.
Việc chấm model cố định trên nguồn thật không đồng nghĩa service chấp nhận lịch
sử không rõ tồn kho: service vẫn từ chối. Có thể chạy seed 142 và 242 với output
khác để khảo sát độ nhạy, nhưng các seed dùng cùng nguồn sản phẩm và không phải
các tập thật độc lập.

Test nguồn đã từng được xem; cửa sổ có thể chồng lấn, một số kỳ có rất ít ngày
mốc. Test mô phỏng cùng generator với train, và việc chọn theo validation mô
phỏng không chứng minh chất lượng tại cửa hàng Việt Nam. Kết quả không đo nhu
cầu không bị hết hàng, không hiệu chỉnh kênh/quốc gia và không đủ căn cứ thay
model service.

## Chuỗi thưa và độ nhạy nhãn chuẩn hóa

Thêm `--sparse-sensitivity` vào thí nghiệm chuyển giao để đánh giá cả mốc có
28 ngày lịch sử không phát sinh. Train model chuẩn hóa vẫn chỉ dùng lịch sử có
trung bình dương; khi chấm mốc bằng 0, so sánh hai fallback cho cùng model:
**trung bình lịch sử mở rộng** và dự báo bằng 0 (hậu tố `_zero`), thay vì tự
đặt mẫu số. Đây là các giả định thử nghiệm, không khẳng định sản phẩm sẽ hoặc
sẽ không bán lại. Thí nghiệm cũng thêm hai baseline: trung bình và Croston-SBA
trên lịch sử mở rộng.

Lịch sử mở rộng gồm tối đa 84 ngày ngay trước mốc; dừng tại ngày thiếu số bán,
hoặc ngày tồn kho không được xác nhận còn hàng trong POS mô phỏng. Nếu chỉ có
28 ngày hợp lệ thì các phương pháp mở rộng cũng chỉ dùng 28 ngày; report ghi
số mốc có 28, 29–83 và 84 ngày. Với nguồn thật vẫn không biết tồn kho, nên
không xem lịch sử đó là nhu cầu không bị cắt ngọn. Tất cả phương pháp chấm trên
cùng mốc hợp lệ; report tách `history:zero` và `history:positive`, ghi số kỳ
thực sự có số bán dương, ngoài nhóm/kênh/kỳ thông thường. Không có doanh số ở
nhãn thì WAPE/bias không xác định; xem thêm MAE và số mốc.
Các report `sparse-sensitivity-v2` được tạo trước lần rà soát mã có một dòng
limitations ghi nhầm rằng mọi baseline chỉ dùng 28 ngày; số liệu không đổi và
hai baseline mở rộng thực tế dùng tối đa 84 ngày như mô tả ở trên.

Để thử độ nhạy, mỗi model nguồn thật, mô phỏng và trộn có thêm phiên bản train
trên `log1p(nhãn chuẩn hóa)` cùng đúng mẫu train với phiên bản gốc. Dự báo được
đảo bằng `expm1`, chặn giá trị âm từng đoạn về 0, rồi nhân theo trung bình
lịch sử. Đây không phải cắt ngưỡng nhãn: log thay đổi hàm mất mát và phép đảo
có thể tạo thiên lệch, nên kết quả cần được so sánh thực nghiệm.

Chạy từ `abc-ml` với thư mục output mới:

```powershell
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\hm-stratified-v1 --profiles data\hm-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\hm-sparse-sensitivity-v2-42 --seed 42 --sparse-sensitivity
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\rees46-stratified-v1 --profiles data\rees46-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\rees46-sparse-sensitivity-v2-42 --seed 42 --sparse-sensitivity
```

Chọn theo WAPE 7 ngày validation mô phỏng, không chọn theo test; số cửa sổ
lịch sử bằng 0 trong mô phỏng có thể rất ít, không đủ để chọn fallback tin cậy.
Có thể chạy seed 142 và 242 với output khác. Validation/test nguồn thật và test mô phỏng
vẫn chỉ mang tính thăm dò, như các hạn chế ở phần trên. Việc dùng tối đa 84 ngày
và fallback là giả định nghiên cứu, không phải hiệu chỉnh cho Việt Nam. Thử
nghiệm không thay logic hay model của service.

### Nhóm lịch sử thưa và stress test độc lập

Thêm `--sparse-stress` cùng `--sparse-sensitivity` để báo nhóm dựa **chỉ trên
lịch sử trước mốc**: 28 ngày gần nhất không bán và trước đó có bán; không bán
và lịch sử trước đó không ghi nhận bán; không có lịch sử trước 28 ngày; có bán
trong 1–7 ngày; hoặc có bán trên 7 ngày. Ngưỡng bảy ngày là giả định phân tích,
không phải định nghĩa đã xác minh về sản phẩm bán gián đoạn hay ngừng bán. Lịch
sử mở rộng vẫn tối đa 84 ngày và có thể ngắn hơn; nguồn thật không rõ tồn kho.

Thí nghiệm chấm thêm tập mô phỏng `sparse-stress-v1` riêng, không dùng để train
hay chọn phương pháp. Năm cơ chế được tạo có chủ đích: dừng bán, tạm dừng rồi
trở lại, sự kiện thưa theo khoảng cách thay đổi, bắt đầu bán muộn và không phát
sinh. Nhãn cơ chế chỉ dùng để phân tích kết quả mô phỏng, không phải đầu vào
dự báo hoặc nhãn trạng thái của dữ liệu thật. Mỗi ngày tồn được bổ sung lên
20 đơn vị trước khi bán để kiểm tra lịch sử không bị hết hàng; đây là giả định
kiểm thử, không phải chính sách tồn kho thực tế. Tập này không được hiệu chỉnh
theo Việt Nam và không chứng minh độ chính xác trên POS thật.

```powershell
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\hm-stratified-v1 --profiles data\hm-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\hm-sparse-stress-v2-42 --seed 42 --sparse-sensitivity --sparse-stress
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\rees46-stratified-v1 --profiles data\rees46-weekday-profiles-v1.json --current-model artifacts\run-42 --out artifacts\rees46-sparse-stress-v2-42 --seed 42 --sparse-sensitivity --sparse-stress
```

Tùy chọn này cần ít nhất 168 ngày và năm SKU đánh giá. Report tách các nhóm
`pattern:`, kịch bản `group:` và giao của hai nhóm `scenario-pattern:`, ghi count, số chuỗi, số ngày mốc, số kỳ có
nhãn dương, MAE/WAPE/bias cho 7/14/28 ngày. WAPE/bias là null nếu tổng nhãn
bằng 0. Các cửa sổ cùng SKU có thể chồng lấn và không độc lập. Có thể chạy
seed 142 và 242 bằng tên output khác; model và phương pháp vẫn được chọn trước
theo validation mô phỏng cũ, không dựa vào kết quả stress.
Nhãn kịch bản bao gồm toàn bộ vòng đời, kể cả trước khi dừng hoặc tạm dừng.
Hai ngành dùng cùng phân phối và cùng seed tạo chuỗi stress giống nhau; đây
không phải so sánh hành vi riêng của hai ngành.

### Mẫu nguồn lớn hơn và validation chuỗi thưa

Ví dụ sau tăng giới hạn từ 90 lên 270 chuỗi mỗi kênh H&M và 270 sản phẩm
REES46. Cách chọn phân tầng vẫn chỉ dùng dữ liệu train; vì chọn theo các điểm
đều trong từng nhóm, mẫu 270 **không nhất thiết chứa** mẫu 90. Việc tăng mẫu
không biến nó thành mẫu ngẫu nhiên đại diện và không bổ sung ngày cho REES46.
Cần dữ liệu nguồn và các đường dẫn output mới:

```powershell
.\.venv\Scripts\python.exe hm_data.py --transactions '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\transactions_train.csv' --articles '..\abc-backend\tmp\H&M Personalized Fashion Recommendations\articles.csv' --out data\hm-stratified-270-v1 --train-end 2019-12-31 --validation-end 2020-04-30 --test-end 2020-09-22 --series-per-channel 270 --selection stratified
.\.venv\Scripts\python.exe rees46_data.py --events '..\abc-backend\tmp\eCommerce Events History in Cosmetics Shop' --out data\rees46-stratified-270-v1 --train-end 2019-12-31 --validation-end 2020-01-31 --test-end 2020-02-29 --series-limit 270 --selection stratified
.\.venv\Scripts\python.exe source_profiles.py --dataset data\hm-stratified-270-v1 --out data\hm-weekday-profiles-270-v1.json
.\.venv\Scripts\python.exe source_profiles.py --dataset data\rees46-stratified-270-v1 --out data\rees46-weekday-profiles-270-v1.json
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\hm-stratified-270-v1 --profiles data\hm-weekday-profiles-270-v1.json --current-model artifacts\run-42 --out artifacts\hm-expanded-sparse-validation-v2-42 --seed 42 --sparse-sensitivity --sparse-stress --sparse-validation
.\.venv\Scripts\python.exe direct_transfer.py --dataset data\rees46-stratified-270-v1 --profiles data\rees46-weekday-profiles-270-v1.json --current-model artifacts\run-42 --out artifacts\rees46-expanded-sparse-validation-v2-42 --seed 42 --sparse-sensitivity --sparse-stress --sparse-validation
```

`--sparse-validation` tạo tập validation mô phỏng riêng gồm 150 SKU mặc định,
có thể đổi bằng `--sparse-validation-skus`. Tùy chọn này yêu cầu
`--sparse-sensitivity --sparse-stress`; validation dùng seed +6, stress dùng
seed +5. Cả hai là lần sinh ngẫu nhiên khác nhau nhưng **cùng generator và
cùng tỷ lệ kịch bản giả định**, không phải các nguồn bán lẻ độc lập.

Report giữ nguyên lựa chọn validation mô phỏng cũ và ghi thêm hai lựa chọn
thăm dò trên validation thưa: toàn bộ SKU và nhóm lịch sử 28 ngày bằng 0.
Lựa chọn nhóm 0 chỉ được báo khi có ít nhất 20 cửa sổ và 5 chuỗi với nhãn
dương, đồng thời ít nhất 20 cửa sổ và 5 chuỗi với nhãn bằng 0; nếu không,
trạng thái là `insufficient_support`, không tự chọn phương pháp thay thế.
Các phương pháp hòa WAPE chính xác được ghi trong `tied_methods`; phương pháp
hiển thị chỉ là phương pháp đầu tiên theo thứ tự cố định, không phải chiến thắng
riêng biệt.
Các ngưỡng này chỉ là yêu cầu tối thiểu cho nghiên cứu, không chứng minh độ
tin cậy thống kê. Cùng một SKU có thể thuộc cả hai nhóm nhãn ở các mốc khác
nhau và cửa sổ có thể chồng lấn. Report ghi cả số chuỗi và ngày mốc theo từng
kết cục. Không dùng kết quả stress hoặc test nguồn để lựa chọn; không tạo
model cho service.

## API nội bộ

Mô hình chỉ được tải từ thư mục artifact cục bộ do người vận hành chỉ định;
service kiểm tra checksum và schema đặc trưng. Trước khi chạy, cấu hình
`FORECAST_RESEARCH_TOKEN` trong `abc-backend\.env`. Token dùng chữ, số, dấu
gạch dưới hoặc gạch ngang; không đưa token lên Git.

Mỗi lần khởi động máy, mở terminal PowerShell trong VS Code, chuyển vào
`abc-ml` và chạy:

```powershell
.\start-service.ps1
```

Giữ terminal mở khi sử dụng AI; `Ctrl+C` để dừng. Script dùng model
`artifacts\run-next-day-42` và token trong backend `.env`, không in token ra màn hình.
Nếu chưa tạo artifact mới, script cảnh báo và dùng `artifacts\run-42`; chức năng
đối chiếu kỳ bắt đầu ngày kế tiếp sẽ không khả dụng cho các dự báo được tạo lúc đó.
Nếu cổng 8001 đang được sử dụng, dừng service cũ trước khi chạy.

`GET /health` trả trạng thái sẵn sàng. `POST /v1/forecasts:predict` yêu cầu header
`X-Forecast-Token`; truyền `request_id`, `as_of` và `variants`, mỗi SKU gồm
`variant_id` và `history` liên tiếp tới `as_of`. Mỗi ngày có `date`,
`units_sold`, `stockout` (true, false hoặc null). `min_series_days` mặc định 28,
cho phép tăng theo cấu hình. Chuỗi ngắn, có ngày tồn kho không rõ hoặc dưới 7 ngày
đóng cửa còn hàng trong 28 ngày gần nhất trả `INSUFFICIENT_DATA`; ngày thiếu/trùng hoặc không kết thúc
tại `as_of` trả `INVALID_HISTORY`. Không gửi trường đáp án ẩn. Tối đa 200 SKU
mỗi request; backend chia batch.

Khi đủ dữ liệu, Python so sánh tất cả phương pháp bằng tối đa bốn kỳ rolling-origin
7 ngày gần nhất, chỉ dùng kỳ mà mọi ngày được xác nhận không hết hàng. Dự báo của
mỗi mốc chỉ dùng lịch sử trước mốc; LightGBM dùng artifact cố định huấn luyện
trên dữ liệu giả lập. Lịch sử trước ngày tồn kho không rõ gần nhất không được
đưa vào các phương pháp; tồn cuối ngày không chứng minh có hàng cả ngày. Chọn trung bình 28 ngày nếu có dưới hai kỳ hợp lệ hoặc
không tính được WAPE; chỉ chuyển phương pháp khi WAPE thấp hơn baseline hơn 10%.
Độ lệch chuẩn lấy từ các ngày không hết hàng trong 28 ngày gần nhất; mức tin cậy
là phân loại theo backtest, không phải khoảng xác suất được hiệu chuẩn.

### Đánh giá chính sách chọn phương pháp

Thí nghiệm này giữ nguyên model và logic service, dùng tối đa 60 ngày trước mỗi
mốc, áp dụng cùng guard tồn kho và chọn phương pháp bằng backtest của service.
Sau đó so sánh lựa chọn với từng phương pháp cố định trên cùng cửa sổ 7/14/28
ngày, cho cả dự báo vận hành và dự báo ngày đầy đủ. Thí nghiệm cũng đối chiếu
chính sách bảo thủ: chỉ chuyển khỏi trung bình 28 ngày khi có ít nhất ba kỳ
backtest và WAPE cải thiện hơn 20%. Ngưỡng này là giả thuyết nghiên cứu, không
thay đổi service. Ba seed sau chưa dùng để chọn giả thuyết này; đường dẫn
output phải chưa tồn tại:

```powershell
foreach ($s in 1313,1729,2341) {
    .\.venv\Scripts\python.exe synthetic.py --out "data\selector-holdout-$s.json" --seed $s --skus 120 --days 200
    .\.venv\Scripts\python.exe selector_research.py --dataset "data\selector-holdout-$s.json" --model-dir artifacts\run-next-day-42 --out "artifacts\selector-holdout-$s.json"
}
```

Report ghi checksum, seed, số cửa sổ, số SKU, số mốc, số lần được chọn và số
cửa sổ sai số tuyệt đối tốt hơn/kém hơn/hòa với trung bình 28 ngày; các chỉ số
được tính riêng theo kịch bản và loại nhãn. Nhãn `latent` chỉ có trong mô phỏng;
`observed_uncensored` chỉ xét kỳ không đóng cửa hết hàng. Nhiều cửa sổ cùng SKU
không độc lập; seed mới vẫn dùng cùng generator giả lập, không phải dữ liệu POS
thực hay nguồn độc lập với các giả định generator. Không dùng kết quả test này
để tự động đổi model hoặc chọn ngưỡng rồi báo như kiểm định độc lập.

Trên ba seed trên, nhãn quan sát không hết hàng cho kỳ vận hành 7 ngày có WAPE
trung bình 28 ngày lần lượt 37,16% / 33,47% / 49,88%; selector hiện tại là
38,36% / 35,74% / 51,43% và chính sách bảo thủ là 37,78% / 36,02% / 51,63%.
Mỗi seed chỉ có ba ngày mốc. Giả thuyết bảo thủ chưa vượt được baseline trong
thí nghiệm này; không có bằng chứng đủ mạnh để thay đổi selector vận hành.

Với `--next-day-evaluation`, artifact có thêm ba model cho các đoạn ngày 2–8,
9–15 và 16–29 sau ngày cuối lịch sử, có checksum riêng. Nhãn chỉ lấy trong train
và bỏ cửa sổ có ngày hết hàng trong kỳ nhãn. Tổng 7/14/28 ngày bắt đầu ngày 2
được lưu riêng để đối chiếu; forecast ngày 1–28 và gợi ý nhập không đổi.
Phương pháp được chọn vẫn dựa trên backtest 7 ngày cũ, không phải chọn theo
backtest riêng cho kỳ lệch ngày. Các baseline dùng cùng tốc độ không đổi như cũ;
LightGBM dùng ba model mới. Báo cáo `next_day_evaluation` đánh giá riêng trên dữ
liệu giả lập, không chứng minh độ chính xác tại cửa hàng Việt Nam. Nếu lần phân
tích hoàn tất sau khi kỳ bắt đầu, đối chiếu được đánh dấu không trọn ngày. Mốc
hoàn tất được ứng dụng ghi nhận không chứng minh chính xác thời điểm commit.

Để chạy dự báo trong ứng dụng, cấu hình backend với
`FORECAST_RESEARCH_URL=http://127.0.0.1:8001` và `FORECAST_RESEARCH_TOKEN`
bằng cùng token của service, sau đó khởi động lại backend. Service cần chạy trên
cùng máy; backend chỉ cho phép địa chỉ loopback này và không ghi token vào log.
Chạy phân tích POS để cập nhật dự báo. Nếu service lỗi, các rule cảnh báo độc
lập vẫn chạy; kết quả dự báo cũ được đánh dấu và không thể tạo PO nháp từ gợi ý
cũ. Python không chạy thì hệ thống không tự thay bằng dự báo Node.js. Sau khi cập
nhật mã, khởi động lại cả Python và backend; backend yêu cầu phản hồi có
`stock_history_policy: known-v1` để không dùng nhầm service Python phiên bản cũ.
