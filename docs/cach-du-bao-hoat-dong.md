# Dự báo bán hàng hoạt động thế nào

Tài liệu này giải thích ngắn gọn cách AI Business Copilot đưa ra dự báo số lượng bán cho từng mặt hàng.

## 1. Tổng quan

Dự báo được tạo qua hai tầng:

1. **Mô hình AI (LightGBM)** đưa ra dự báo gốc cho từng ngày trong 28 ngày tới.
2. **Tầng tự điều chỉnh** (ở backend) sửa phần dự báo gốc còn lệch so với cách bán thật của cửa hàng.

```
dự báo ngày d = mô hình AI(d)
              × [hệ số thứ × hệ số khuyến mãi × hệ số dịp lễ × hệ số khuyến mãi trùng dịp lễ]   (giới hạn ×0,5–×2)
              × hệ số mức bán                                                              (giới hạn ×0,7–×1,5)
```

Dự báo 7, 14, 28 ngày là **tổng của dự báo từng ngày**. Ngày dự kiến hết hàng, số hàng còn lại khi hàng về và số cần nhập cũng được tính từ dự báo từng ngày.

## 2. Mô hình AI dự báo một ngày như thế nào

Mô hình không dùng công thức cố định kiểu "mức nền + phần tăng do khuyến mãi". Với mỗi ngày cần dự báo, nó nhận cùng lúc mọi thông tin dưới đây rồi cho ra một con số.

| Nhóm thông tin | Ví dụ |
|---|---|
| Mức bán gần đây | Trung bình 56 ngày gần nhất, cả có và không tính ngày khuyến mãi |
| Thứ trong tuần | Ngày đó là thứ mấy, trung bình cùng thứ trong 8 tuần gần nhất |
| Khuyến mãi của ngày đó | Giảm bao nhiêu %, ngày thứ mấy của đợt, còn mấy ngày |
| Lịch sử khuyến mãi của mặt hàng | Trong 112 ngày gần nhất, ngày khuyến mãi bán gấp bao nhiêu lần ngày thường |
| Dịp lễ | Cách Tết, 8/3, 20/10, 11/11, Black Friday, Giáng sinh… bao nhiêu ngày |
| Lịch | Tháng, ngày trong tháng, ngày nghỉ lễ, kỳ nhận lương |
| Thông tin mặt hàng | Đã bán bao lâu |
| Năm ngoái | Bán quanh cùng ngày này năm trước, nếu có đủ lịch sử |

Bên trong, mô hình gồm hàng trăm cây quyết định. Mỗi cây chia theo điều kiện, ví dụ "giảm ≥15% **và** còn 2 ngày tới 11/11". Mô hình được huấn luyện trên dữ liệu mô phỏng nhiều cửa hàng thời trang và mỹ phẩm.

### Mô hình có cần lịch sử bán không

- Mặt hàng cần **ít nhất 28 ngày** đã bán thì mới được mô hình AI dự báo. Lịch sử dài hơn thì mô hình biết nhiều hơn, đọc tối đa 400 ngày.
- **Mùa vụ:** khi mặt hàng có hơn một năm lịch sử, mô hình nhìn thêm số bán cùng kỳ năm trước. Mặt hàng chưa đủ một năm thì phần này để trống và mô hình dựa vào tháng, ngày trong năm và các dịp lễ.
- Mặt hàng chưa đủ lịch sử, hoặc bán quá thưa, dùng **dự báo dự phòng**: trung bình bán mỗi ngày trong 28 ngày gần nhất, chia đều cho mọi ngày.

## 3. Khuyến mãi và dịp lễ

**Mức tăng do khuyến mãi không phải con số cố định.** Nó được tính riêng cho từng mặt hàng, từng ngày, dựa trên:

- **Mức giảm giá:** giảm sâu thì thường bán tăng nhiều hơn. Mức giảm trên 50% được tính như 50%.
- **Lịch sử của chính mặt hàng:** áo thun trước đây khuyến mãi bán gấp đôi sẽ được dự báo tăng mạnh hơn kem dưỡng gần như không tăng.
- **Kiến thức chung học từ nhiều cửa hàng mô phỏng:** dùng khi mặt hàng chưa từng khuyến mãi.

**Dịp lễ cũng vậy.** Mô hình biết mỗi ngày cách từng dịp bao nhiêu ngày, và học được mỗi dịp thường làm bán tăng bao nhiêu, trước và sau dịp.

**Khuyến mãi trùng dịp lễ:** mô hình xem hai tác động **nhân** với nhau. Ví dụ khuyến mãi một mình ×1,4, dịp lễ một mình ×1,5, thì trùng nhau mô hình đoán khoảng ×2,1. Ở cửa hàng thật, hai tác động có thể bão hoà hoặc cộng hưởng. Phần khác biệt đó do hệ số khuyến mãi trùng dịp lễ ở tầng sau sửa.

## 4. Tầng tự điều chỉnh

Các hệ số **không thay mô hình đoán khuyến mãi hay dịp lễ**. Chúng chỉ sửa phần mô hình còn đoán lệch ở cửa hàng này, đo bằng cách so số bán thật với dự báo trước đây.

| Hệ số | Sửa phần lệch nào | Cần tối thiểu | Giới hạn |
|---|---|---|---|
| Thứ trong tuần | Mô hình phân bổ sai giữa các thứ | 8 tuần | ×0,7–×1,3 mỗi thứ, trung bình 7 thứ đúng bằng 1 |
| Khuyến mãi | Ngày khuyến mãi thường bán lệch dự báo | 3 đợt | ×0,5–×2 |
| Dịp lễ (theo nhóm dịp, trước và sau dịp) | Ngày quanh dịp lễ thường bán lệch dự báo | 2 lần | ×0,5–×2 |
| Khuyến mãi trùng dịp lễ | Phần lệch còn lại sau khi đã nhân hai hệ số trên | 2 lần | ×0,5–×2 |
| Mức bán | Dự báo cao hoặc thấp đều đặn, ở ngày thường | 2 tuần, các tuần gần nhất lệch cùng chiều | ×0,7–×1,5 |

Cả năm hệ số đều theo cùng ba nguyên tắc thận trọng:

1. **Kéo về 1 khi ít bằng chứng.** Hệ số chỉ giữ một phần độ lệch đo được. Bằng chứng được đếm theo số tuần hoặc số đợt độc lập, không theo số lượt mặt hàng-ngày, nên cửa hàng nhiều mặt hàng không được tin hơn khi số đợt như nhau.
2. **Phải qua kiểm tra.** Hệ số được học từ dữ liệu cũ, rồi thử trên các tuần hoặc đợt mới nhất. Chỉ bật khi giúp sai số giảm ít nhất 5%.
3. **Có giới hạn** để tránh chỉnh quá tay.

Hệ số thứ trong tuần cũng có thể nhận ra cửa hàng bán đầu tuần nhiều hơn cuối tuần. Cách tính không giả định cuối tuần phải cao hơn.

## 5. Dự báo được kiểm chứng thế nào

- Mỗi mặt hàng được **dự báo lại cho 6 tuần đã qua**, mỗi tuần chỉ dùng dữ liệu có trước tuần đó, rồi so với số bán thật.
- Ngày hết hàng hoặc chưa rõ tồn kho bị loại khỏi cả dự báo lẫn số bán. Tuần còn dưới 4 ngày dùng được thì bỏ qua.
- Dự báo đang dùng được so với các cách đơn giản (trung bình 28 ngày, trung bình theo thứ, SES, Croston) trên cùng những ngày đó.

## 6. Giới hạn cần biết

- **Dự báo không thể chính xác tuyệt đối.** Với mặt hàng bán vài cái mỗi ngày, phần lớn sai số đến từ dao động ngẫu nhiên mà không mô hình nào đoán được. Vì vậy hệ thống đưa ra **khoảng dự kiến** và **tồn kho an toàn**, không chỉ một con số.
- Mô hình được huấn luyện trên dữ liệu mô phỏng. Tầng tự điều chỉnh giúp nó thích nghi dần với cửa hàng thật, nhưng cần thời gian tích luỹ dữ liệu: 8 tuần cho hệ số thứ, vài đợt cho khuyến mãi.
- Lịch sử khuyến mãi của mặt hàng hiện được tính trên mọi ngày giảm giá, kể cả ngày trùng dịp lễ. Nếu mặt hàng chủ yếu khuyến mãi vào dịp lễ, mô hình có thể đánh giá khuyến mãi mạnh hơn thực tế.
- Mặt hàng dùng dự báo dự phòng không có phần tăng giảm theo thứ, khuyến mãi hay dịp lễ.
