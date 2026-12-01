# Báo cáo đánh giá mô hình dự báo bán hàng (Giai đoạn 4)

Báo cáo này được sinh tự động bởi `python -m abcml.training report`. Mọi số liệu là trên dữ liệu mô phỏng và **không chứng minh độ chính xác tại cửa hàng thật**. Thế giới test được truy cập đúng một lần (`artifacts/evaluation/test-access.json`); mọi lựa chọn dựa trên validation và stress.

## 1. Huấn luyện có xét kiểm duyệt

| Vòng EM | NLL bị cắt | Bias so với nhu cầu kỳ vọng | Dự báo/thật 10 ngày trước Tết | Lệch tối đa đường Tết | WAPE 7 ngày (quan sát) | WAPE 7 ngày (nhu cầu kỳ vọng) |
|---|---|---|---|---|---|---|
| vòng 0 | 0.79557 | -4,9% | 0.755 | 24,9% | 40,1% | 18,4% |
| vòng 1 | 0.79501 | -1,4% | 0.782 | 22,6% | 40,9% | 18,4% |
| vòng 2 | 0.79508 | -1,0% | 0.777 | 23,2% | 41,0% | 18,5% |
| vòng 3 | 0.79505 | -0,8% | 0.784 | 22,9% | 41,0% | 18,5% |

Vòng được chọn: **vòng 1**. Cổng đã đăng ký: không đạt (điều kiện đường Tết ≤ 10% không đạt). Cổng sửa đổi: đạt. Tỷ lệ dự báo/nhu cầu thật trước Tết trên các thế giới train: 0.894 (vòng 0) và 0.941 (vòng được chọn).
## 2. Kết quả trên thế giới test danh nghĩa (301, 302, 303, 304)

84,630 cửa sổ mỗi độ dài. WAPE trên số bán quan sát, chỉ cửa sổ không hết hàng; "dịch chuyển" là cửa sổ mà yếu tố biết trước thay đổi ít nhất 25% so với lịch sử, "ổn định" là dưới 10%.

### 2.1 WAPE theo phương pháp

| Cửa sổ | Nhóm | Số cửa sổ | mean_28 | baseline | SES | Croston | lặp 7 ngày | quy tắc lịch | model A | model B |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 ngày | stable | 29431 | 44,4% | 47,5% | 56,9% | 47,5% | 54,0% | 48,4% | 43,2% | 44,3% |
| 7 ngày | shifted | 22007 | 54,6% | 52,7% | 61,9% | 55,8% | 60,3% | 50,2% | 43,0% | 44,5% |
| 7 ngày | all | 74858 | 48,5% | 50,2% | 59,0% | 50,9% | 56,4% | 50,1% | 43,6% | 44,9% |
| 14 ngày | stable | 28373 | 35,1% | 38,6% | 50,6% | 38,2% | 47,7% | 40,2% | 33,3% | 34,8% |
| 14 ngày | shifted | 18162 | 48,6% | 43,7% | 57,0% | 49,4% | 56,5% | 43,9% | 35,2% | 37,2% |
| 14 ngày | all | 69465 | 39,8% | 40,9% | 53,2% | 42,1% | 51,0% | 42,3% | 34,4% | 36,1% |
| 28 ngày | stable | 24788 | 32,6% | 36,7% | 49,3% | 36,3% | 46,8% | 39,9% | 30,1% | 32,2% |
| 28 ngày | shifted | 13576 | 46,6% | 39,6% | 55,0% | 47,6% | 54,8% | 41,5% | 30,5% | 32,8% |
| 28 ngày | all | 60812 | 36,8% | 37,7% | 51,0% | 39,7% | 49,2% | 40,9% | 30,2% | 32,4% |

### 2.2 Mức giảm sai số

| Cửa sổ | Nhóm | Số cửa sổ | model A so với mean_28 | model A so với quy tắc lịch | model B so với mean_28 | model B so với quy tắc lịch |
|---|---|---|---|---|---|---|
| 7 ngày | stable | 29431 | 2,9% | 10,9% | 0,3% | 8,5% |
| 7 ngày | shifted | 22007 | 21,3% | 14,2% | 18,5% | 11,3% |
| 7 ngày | all | 74858 | 10,1% | 13,0% | 7,6% | 10,5% |
| 14 ngày | stable | 28373 | 5,1% | 17,1% | 0,8% | 13,3% |
| 14 ngày | shifted | 18162 | 27,6% | 19,7% | 23,4% | 15,1% |
| 14 ngày | all | 69465 | 13,7% | 18,7% | 9,4% | 14,7% |
| 28 ngày | stable | 24788 | 7,7% | 24,7% | 1,2% | 19,4% |
| 28 ngày | shifted | 13576 | 34,6% | 26,6% | 29,7% | 21,1% |
| 28 ngày | all | 60812 | 18,0% | 26,1% | 12,0% | 20,7% |

### 2.3 So với nhu cầu kỳ vọng của simulator (chỉ có trong mô phỏng)

| Cửa sổ | Nhóm | Số cửa sổ | mean_28 | baseline | SES | Croston | lặp 7 ngày | quy tắc lịch | model A | model B |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 ngày | stable | 29431 | 22,3% | 24,6% | 41,3% | 23,7% | 38,4% | 24,7% | 18,6% | 19,2% |
| 7 ngày | shifted | 22007 | 42,7% | 38,2% | 50,0% | 41,1% | 49,4% | 29,0% | 20,9% | 21,3% |
| 7 ngày | all | 74858 | 30,0% | 30,2% | 44,7% | 30,3% | 42,6% | 27,1% | 19,7% | 20,2% |
| 14 ngày | stable | 28373 | 22,6% | 25,8% | 42,3% | 24,3% | 39,4% | 26,2% | 18,9% | 19,8% |
| 14 ngày | shifted | 18162 | 41,7% | 34,7% | 50,4% | 40,1% | 50,0% | 29,7% | 20,7% | 21,6% |
| 14 ngày | all | 69465 | 29,0% | 29,2% | 45,3% | 29,6% | 43,2% | 28,1% | 19,6% | 20,5% |
| 28 ngày | stable | 24788 | 24,3% | 28,5% | 44,3% | 26,7% | 41,4% | 30,1% | 20,4% | 21,8% |
| 28 ngày | shifted | 13576 | 41,6% | 33,5% | 50,7% | 40,6% | 50,3% | 33,0% | 22,1% | 23,6% |
| 28 ngày | all | 60812 | 29,5% | 30,2% | 46,1% | 30,8% | 44,0% | 31,2% | 20,7% | 22,2% |

### 2.4 Theo ngữ cảnh lịch và khuyến mãi (cửa sổ 7 ngày)

| Cửa sổ | Ngữ cảnh | Số cửa sổ | mean_28 | baseline | SES | Croston | lặp 7 ngày | quy tắc lịch | model A | model B |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 ngày | plain | 30570 | 49,8% | 49,2% | 58,6% | 51,7% | 56,5% | 49,2% | 44,2% | 45,2% |
| 7 ngày | promo_light | 14026 | 45,4% | 49,5% | 58,4% | 48,3% | 54,9% | 50,3% | 43,2% | 44,6% |
| 7 ngày | promo_deep | 14045 | 43,3% | 50,3% | 56,0% | 46,4% | 53,2% | 50,6% | 41,3% | 43,1% |
| 7 ngày | tet_pre | 5309 | 50,2% | 51,1% | 62,5% | 51,8% | 59,8% | 49,5% | 43,5% | 44,9% |
| 7 ngày | tet_post | 4385 | 68,4% | 59,2% | 74,3% | 69,6% | 73,5% | 54,8% | 47,5% | 48,1% |
| 7 ngày | gift | 18313 | 50,3% | 52,3% | 62,4% | 52,4% | 58,9% | 52,6% | 44,2% | 45,4% |
| 7 ngày | shopping | 11114 | 47,5% | 52,2% | 61,3% | 51,3% | 57,7% | 54,0% | 44,0% | 45,7% |
| 7 ngày | school | 5761 | 44,9% | 48,1% | 57,7% | 48,3% | 54,8% | 49,5% | 43,6% | 45,3% |
| 7 ngày | closure | 1832 | 77,7% | 64,7% | 92,9% | 82,7% | 97,2% | 60,3% | 48,9% | 49,3% |

### 2.5 Theo nhóm SKU (cửa sổ 7 ngày)

| Cửa sổ | Nhóm SKU | Số cửa sổ | mean_28 | baseline | SES | Croston | lặp 7 ngày | quy tắc lịch | model A | model B |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 ngày | new_sku | 892 | 38,9% | 38,7% | 51,4% | 39,0% | 48,9% | 36,3% | 34,7% | 35,2% |
| 7 ngày | sparse | 53581 | 90,2% | 115,9% | 107,6% | 113,2% | 102,5% | 123,4% | 92,1% | 97,2% |
| 7 ngày | high_volume | 3444 | 34,0% | 31,9% | 40,2% | 33,1% | 38,8% | 29,8% | 27,6% | 27,8% |
| 7 ngày | stockout_prone | 13225 | 50,7% | 45,9% | 58,5% | 48,3% | 56,0% | 45,2% | 41,5% | 43,0% |
| 7 ngày | fashion | 46713 | 48,4% | 50,5% | 59,5% | 51,1% | 56,3% | 50,9% | 44,2% | 45,5% |
| 7 ngày | cosmetics | 28145 | 48,7% | 49,7% | 58,2% | 50,8% | 56,5% | 48,9% | 42,7% | 43,9% |

### 2.6 So với model v1 đang chạy (6,000 cửa sổ mẫu có lịch sử đủ cho v1)

| Cửa sổ | Nhóm | Số cửa sổ | mean_28 | SES | Croston | quy tắc lịch | model A | model B | v1 service | v1 LightGBM |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 ngày | all | 5296 | 49,9% | 59,0% | 51,9% | 50,3% | 43,5% | 44,9% | 52,4% | 97,6% |
| 7 ngày | shifted | 1612 | 55,1% | 61,0% | 55,6% | 48,7% | 41,9% | 43,6% | 57,0% | 96,0% |
| 7 ngày | promo_deep | 1020 | 42,4% | 53,1% | 44,0% | 47,3% | 38,5% | 40,2% | 45,0% | 86,5% |
| 7 ngày | tet_pre | 397 | 49,5% | 61,3% | 50,6% | 49,5% | 43,4% | 44,6% | 52,0% | 81,3% |
| 14 ngày | all | 4898 | 42,0% | 53,1% | 43,9% | 43,2% | 35,4% | 37,4% | 44,5% | 94,9% |
| 14 ngày | shifted | 1358 | 49,7% | 54,4% | 49,4% | 44,7% | 36,7% | 39,1% | 51,0% | 95,2% |
| 14 ngày | promo_deep | 1340 | 35,1% | 53,0% | 38,1% | 44,4% | 33,5% | 36,2% | 39,6% | 91,6% |
| 14 ngày | tet_pre | 447 | 48,3% | 54,7% | 44,8% | 46,4% | 40,9% | 43,4% | 46,7% | 82,8% |
| 28 ngày | all | 4271 | 37,3% | 51,2% | 40,3% | 41,6% | 30,7% | 33,0% | 40,6% | 103,7% |
| 28 ngày | shifted | 991 | 46,0% | 52,2% | 46,6% | 43,4% | 31,8% | 34,2% | 49,2% | 107,4% |
| 28 ngày | promo_deep | 1762 | 32,5% | 52,2% | 36,8% | 44,0% | 30,6% | 33,4% | 37,2% | 106,8% |
| 28 ngày | tet_pre | 514 | 41,8% | 53,6% | 39,9% | 42,8% | 34,9% | 37,2% | 45,1% | 89,8% |

## 3. Khoảng dự báo trên test

| Model | Cửa sổ | Nhóm | Số cửa sổ | Phủ P10–P90 (mục tiêu 80%) | Phủ P05–P95 (mục tiêu 90%) | Độ rộng/tổng thật | Pinball |
|---|---|---|---|---|---|---|---|
| model A | 7 ngày | all | 74858 | 88,8% | 95,0% | 1.38 | 0.130 |
| model A | 7 ngày | high_volume | 19114 | 79,9% | 90,6% | 1.10 | 0.106 |
| model A | 7 ngày | promo_deep | 14045 | 89,3% | 95,6% | 1.32 | 0.122 |
| model A | 7 ngày | tet_pre | 5309 | 86,3% | 93,4% | 1.33 | 0.131 |
| model A | 7 ngày | plain | 30570 | 88,8% | 94,9% | 1.40 | 0.133 |
| model A | 14 ngày | all | 69465 | 87,5% | 93,6% | 1.06 | 0.101 |
| model A | 14 ngày | high_volume | 24377 | 80,7% | 90,4% | 0.91 | 0.087 |
| model A | 14 ngày | promo_deep | 18976 | 88,8% | 94,1% | 1.05 | 0.099 |
| model A | 14 ngày | tet_pre | 6082 | 84,8% | 91,9% | 1.04 | 0.103 |
| model A | 14 ngày | plain | 19505 | 86,6% | 93,6% | 1.07 | 0.099 |
| model A | 28 ngày | all | 60812 | 86,7% | 93,9% | 0.89 | 0.085 |
| model A | 28 ngày | high_volume | 24819 | 80,6% | 89,7% | 0.80 | 0.077 |
| model A | 28 ngày | promo_deep | 25089 | 87,8% | 94,6% | 0.90 | 0.085 |
| model A | 28 ngày | tet_pre | 7187 | 84,6% | 92,8% | 0.88 | 0.087 |
| model A | 28 ngày | plain | 7926 | 85,0% | 92,8% | 0.85 | 0.082 |
| model B | 7 ngày | all | 74858 | 88,9% | 94,8% | 1.39 | 0.131 |
| model B | 7 ngày | high_volume | 19816 | 80,1% | 90,4% | 1.11 | 0.107 |
| model B | 7 ngày | promo_deep | 14045 | 89,3% | 95,5% | 1.34 | 0.123 |
| model B | 7 ngày | tet_pre | 5309 | 86,3% | 93,3% | 1.34 | 0.132 |
| model B | 7 ngày | plain | 30570 | 89,0% | 94,8% | 1.40 | 0.133 |
| model B | 14 ngày | all | 69465 | 87,3% | 94,0% | 1.07 | 0.101 |
| model B | 14 ngày | high_volume | 25201 | 80,5% | 90,3% | 0.92 | 0.088 |
| model B | 14 ngày | promo_deep | 18976 | 88,8% | 94,2% | 1.08 | 0.100 |
| model B | 14 ngày | tet_pre | 6082 | 84,4% | 92,0% | 1.05 | 0.105 |
| model B | 14 ngày | plain | 19505 | 86,1% | 94,3% | 1.06 | 0.100 |
| model B | 28 ngày | all | 60812 | 86,7% | 94,1% | 0.90 | 0.086 |
| model B | 28 ngày | high_volume | 25880 | 80,5% | 90,3% | 0.81 | 0.078 |
| model B | 28 ngày | promo_deep | 25089 | 87,8% | 94,8% | 0.92 | 0.086 |
| model B | 28 ngày | tet_pre | 7187 | 84,2% | 92,8% | 0.88 | 0.088 |
| model B | 28 ngày | plain | 7926 | 85,2% | 93,4% | 0.86 | 0.083 |

## 4. Mô phỏng nhập hàng (nhu cầu thật của simulator, review 7 ngày, lead time 7 ngày)

| Chính sách | Tỷ lệ đáp ứng | Tồn trung bình (đơn vị/SKU-ngày) | Ngày hết hàng | Chênh tỷ lệ đáp ứng so với mean_28 ở cùng tồn |
|---|---|---|---|---|
| A@P50 | 74,2% | 1.64 | 19,3% | n/a |
| A@P75 | 86,0% | 2.77 | 10,3% | 5,7% |
| A@P90 | 93,2% | 4.16 | 4,3% | 4,7% |
| A@P95 | 95,8% | 5.13 | 2,4% | 3,8% |
| B@P50 | 74,6% | 1.67 | 19,0% | n/a |
| B@P75 | 86,4% | 2.83 | 10,0% | 5,7% |
| B@P90 | 93,5% | 4.25 | 4,1% | 4,7% |
| B@P95 | 96,1% | 5.25 | 2,3% | 3,8% |
| calendar_rule@z0.0 | 79,3% | 2.40 | 11,9% | 1,6% |
| calendar_rule@z0.67 | 87,8% | 3.44 | 6,3% | 2,7% |
| calendar_rule@z1.28 | 92,6% | 4.54 | 3,6% | 2,6% |
| calendar_rule@z1.64 | 94,6% | 5.23 | 2,6% | 2,3% |

## 5. Độ bền khi giả định sai

### 5.1 Thế giới test lệch giả định (cửa sổ dịch chuyển)

| Thế giới | Cửa sổ | Số cửa sổ | mean_28 | quy tắc lịch | model A | model B |
|---|---|---|---|---|---|---|
| 311 (effect 0.7) | 7 ngày | 3157 | 56,0% | 56,5% | 46,3% | 48,9% |
| 311 (effect 0.7) | 14 ngày | 2587 | 48,8% | 50,8% | 38,6% | 41,8% |
| 312 (effect 1.3) | 7 ngày | 7755 | 62,6% | 50,0% | 44,2% | 45,3% |
| 312 (effect 1.3) | 14 ngày | 6925 | 55,4% | 44,1% | 36,5% | 38,5% |

### 5.2 Thế giới stress (giảm sai số 7 ngày)

| Thế giới | Model | Dịch chuyển so với mean_28 | Ổn định so với mean_28 | Dịch chuyển so với quy tắc lịch |
|---|---|---|---|---|
| 221 (effect 0.7, khuyến mãi 1.0, jitter 0.25) | model A | 23,1% | 4,2% | 15,8% |
| 221 (effect 0.7, khuyến mãi 1.0, jitter 0.25) | model B | 19,7% | 2,6% | 12,0% |
| 222 (effect 1.3, khuyến mãi 1.0, jitter 0.25) | model A | 28,5% | 2,9% | 4,8% |
| 222 (effect 1.3, khuyến mãi 1.0, jitter 0.25) | model B | 27,6% | 1,0% | 3,6% |
| 223 (effect 1.0, khuyến mãi 0.5, jitter 0.25) | model A | 19,9% | 3,6% | 11,1% |
| 223 (effect 1.0, khuyến mãi 0.5, jitter 0.25) | model B | 17,4% | 1,8% | 8,3% |
| 224 (effect 1.0, khuyến mãi 1.0, jitter 0.5) | model A | 25,4% | 1,6% | 5,6% |
| 224 (effect 1.0, khuyến mãi 1.0, jitter 0.5) | model B | 23,4% | -0,3% | 3,0% |

### 5.3 Thích ứng bằng backtest nửa đầu 2025 (đo trên nửa sau)

| Thế giới | Model | Cửa sổ | Bias trước | Bias sau hiệu chỉnh mức | Phủ P10–P90 gốc | Phủ sau hiệu chuẩn lại | Phủ sau hiệu chỉnh mức và hiệu chuẩn lại |
|---|---|---|---|---|---|---|---|
| 221 | model A | 7 ngày | 5,8% | 2,0% | 80,5% | 80,1% | 79,9% |
| 221 | model A | 28 ngày | 10,2% | 2,6% | 79,6% | 78,9% | 79,0% |
| 221 | model B | 7 ngày | 9,4% | 2,3% | 80,3% | 80,1% | 79,7% |
| 221 | model B | 28 ngày | 13,8% | 3,1% | 79,8% | 78,7% | 78,7% |
| 222 | model A | 7 ngày | 3,4% | 1,2% | 80,4% | 80,8% | 80,8% |
| 222 | model A | 28 ngày | 10,2% | 2,8% | 80,4% | 81,3% | 81,4% |
| 222 | model B | 7 ngày | 6,6% | 1,5% | 80,2% | 80,6% | 80,4% |
| 222 | model B | 28 ngày | 13,7% | 3,4% | 79,9% | 80,8% | 81,1% |
| 223 | model A | 7 ngày | 4,0% | 1,4% | 80,6% | 79,3% | 79,2% |
| 223 | model A | 28 ngày | 8,3% | 0,0% | 79,4% | 76,9% | 76,9% |
| 223 | model B | 7 ngày | 7,4% | 1,3% | 80,3% | 79,6% | 79,5% |
| 223 | model B | 28 ngày | 11,8% | 0,3% | 79,3% | 77,0% | 77,2% |
| 224 | model A | 7 ngày | 5,2% | 0,6% | 80,8% | 81,6% | 81,4% |
| 224 | model A | 28 ngày | 11,8% | 0,2% | 81,8% | 81,3% | 81,4% |
| 224 | model B | 7 ngày | 9,0% | 0,9% | 80,6% | 81,5% | 81,4% |
| 224 | model B | 28 ngày | 16,0% | 0,9% | 81,5% | 81,0% | 80,9% |

## 6. Ablation đặc trưng (validation, giảm WAPE 7 ngày so với mean_28)

| Cấu hình | Số đặc trưng | Dịch chuyển (quan sát) | Ổn định (quan sát) | Dịch chuyển (nhu cầu kỳ vọng) | Deviance |
|---|---|---|---|---|---|
| all_features | 74 | 24,7% | 3,1% | 50,8% | 0.86866 |
| no_future_covariates | 30 | 11,9% | -6,4% | 20,9% | 0.92985 |
| no_level | 58 | 22,0% | 0,6% | 45,9% | 0.87899 |
| no_weekday | 71 | 24,8% | 3,0% | 50,8% | 0.86861 |
| no_promo_hist | 69 | 24,9% | 3,2% | 51,3% | 0.86835 |
| no_static | 71 | 23,0% | 2,0% | 47,4% | 0.87615 |
| no_yearly | 71 | 24,8% | 3,0% | 51,0% | 0.86998 |
| no_calendar | 65 | 24,7% | 3,2% | 50,8% | 0.87910 |
| no_event | 49 | 25,2% | 3,3% | 51,7% | 0.86838 |
| no_closure | 72 | 24,1% | 2,9% | 49,8% | 0.86961 |
| no_promo_future | 66 | 18,8% | 1,5% | 34,8% | 0.89343 |
| no_category_id | 73 | 23,6% | 2,5% | 48,3% | 0.87481 |

## 7. Đường cong học (số thế giới train)

| Số thế giới | Số dòng | Dịch chuyển (quan sát) | Dịch chuyển (nhu cầu kỳ vọng) | Deviance |
|---|---|---|---|---|
| 1 | 412984 | 21,9% | 44,3% | 0.88234 |
| 2 | 840303 | 23,9% | 48,1% | 0.87446 |
| 4 | 1658578 | 24,3% | 49,2% | 0.87119 |
| 8 | n/a | 24,7% | 50,8% | 0.86866 |

## 8. Huấn luyện chỉ danh nghĩa so với trộn thế giới (giảm WAPE 7 ngày, nhóm dịch chuyển)

| Thế giới | Cấu hình | Chỉ danh nghĩa (quan sát) | Trộn (quan sát) | Chỉ danh nghĩa (nhu cầu kỳ vọng) | Trộn (nhu cầu kỳ vọng) |
|---|---|---|---|---|---|
| validation-201 | effect 1.0, khuyến mãi 1.0, jitter 0.25 | 25,0% | 24,6% | 51,1% | 49,6% |
| validation-202 | effect 1.0, khuyến mãi 1.0, jitter 0.25 | 25,3% | 24,8% | 52,9% | 52,1% |
| stress-221 | effect 0.7, khuyến mãi 1.0, jitter 0.25 | 21,6% | 22,9% | 55,2% | 55,1% |
| stress-222 | effect 1.3, khuyến mãi 1.0, jitter 0.25 | 28,5% | 28,5% | 50,2% | 50,2% |
| stress-223 | effect 1.0, khuyến mãi 0.5, jitter 0.25 | 21,0% | 20,0% | 50,6% | 49,8% |
| stress-224 | effect 1.0, khuyến mãi 1.0, jitter 0.5 | 26,0% | 25,6% | 51,2% | 51,1% |

## 9. Quyết định theo quy tắc đã đăng ký

- (a) WAPE 7 ngày trên nhu cầu kỳ vọng ở cửa sổ dịch chuyển: A 20,9%, B 21,3%: không đạt.
- (b) Chênh tỷ lệ đáp ứng ở cùng mức tồn so với mean_28: A 4,7%, B 4,7%: không đạt.
- Kết luận: **A giữ vai trò khuyến nghị**.

## 10. Chênh lệch từ validation sang test (model A)

| Cửa sổ | Nhóm | Validation: mean_28 | Validation: A | Validation: giảm | Test: mean_28 | Test: A | Test: giảm |
|---|---|---|---|---|---|---|---|
| 7 ngày | stable | 41,2% | 39,9% | 3,2% | 44,4% | 43,2% | 2,9% |
| 7 ngày | shifted | 54,7% | 41,0% | 24,9% | 54,6% | 43,0% | 21,3% |
| 14 ngày | stable | 32,7% | 30,6% | 6,4% | 35,1% | 33,3% | 5,1% |
| 14 ngày | shifted | 47,8% | 34,3% | 28,3% | 48,6% | 35,2% | 27,6% |
| 28 ngày | stable | 29,7% | 26,1% | 12,1% | 32,6% | 30,1% | 7,7% |
| 28 ngày | shifted | 49,2% | 31,2% | 36,6% | 46,6% | 30,5% | 34,6% |

`mean_28` trong báo cáo này là cách service v1 tính (bù ngày hết hàng, không biết lịch đóng cửa), nên con số validation ở đây khác bảng của Giai đoạn 3 (dùng `mean_28` theo ngày sạch).

## 11. Đối chiếu tiêu chí đã đăng ký (model A)

| Tiêu chí | Kết quả | Chi tiết |
|---|---|---|
| 1. Kiểm duyệt: cổng đã đăng ký | không đạt | cổng cũ không đạt do điều kiện đường Tết; cổng sửa đổi đạt |
| 2. Test danh nghĩa: giảm ≥ 20% ở cửa sổ dịch chuyển 7 ngày, không kém validation quá 5 điểm | đạt | A giảm 21,3%; chênh với validation 3,7 điểm phần trăm |
| 3. So với quy tắc lịch: không kém ở cửa sổ dịch chuyển, tốt hơn ở cửa sổ khuyến mãi | đạt | dịch chuyển 14,2%, khuyến mãi nhẹ 14,3%, khuyến mãi sâu 18,4% |
| 4. So với model v1: WAPE thấp hơn ở nhóm sự kiện và khuyến mãi, cả ba độ dài cửa sổ | đạt | 7 ngày toàn bộ: A 43,5% so với v1 52,4% |
| 5. Độ bền: lợi ích dương, sụt giảm ≤ 10 điểm, phủ sau hiệu chuẩn lại lệch ≤ 3 điểm | không đạt | test lệch giả định: sụt giảm tối đa 3,9%; stress: giảm tối thiểu 19,9%; độ phủ lệch tối đa 3,1% |
| 6. Độ phủ P10–P90 trong 77–83% ở cửa sổ từ 3 đơn vị | đạt | 79,9% / 80,7% / 80,6% |
| 7. Nhập hàng: tỷ lệ đáp ứng ở cùng tồn không thấp hơn mean_28 | đạt | chênh trung bình 4,7%, nhỏ nhất 3,4% |
| 8. Kỷ luật: test truy cập đúng một lần | đạt | không có cờ cưỡng bức |

