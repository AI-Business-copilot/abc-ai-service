# Dự báo bán hàng hoạt động thế nào

Tài liệu này giải thích ngắn gọn cách AI Business Copilot đưa ra dự báo số lượng bán cho từng mặt hàng.

## 1. Tổng quan

Dự báo được tạo qua hai tầng:

1. **Mô hình AI (LightGBM)** đưa ra dự báo gốc cho từng ngày trong 28 ngày tới.
2. **Tầng tự điều chỉnh** (ở backend) sửa phần dự báo gốc còn lệch so với cách bán thật của cửa hàng.

```
dự báo ngày d = mô hình AI(d)
              × [hệ số thứ × hệ số chu kỳ tháng × hệ số khuyến mãi × hệ số dịp lễ × hệ số khuyến mãi trùng dịp lễ]   (giới hạn ×0,5–×2)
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
| Giá niêm yết | Giá bán gốc hiện tại so với giá 28 và 56 ngày trước, lần đổi giá gần nhất cách bao lâu và đổi bao nhiêu |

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

**Đổi giá niêm yết** (giá gốc, khác với giảm giá khuyến mãi): tăng giá thì thường bán chậm lại, giảm giá thì bán nhanh hơn, và ngay sau lần đổi có thể có một đợt dao động ngắn vì khách so với giá cũ. Backend gửi giá niêm yết của từng ngày đã bán, tính bằng doanh thu gộp chia số lượng. Cho các ngày tới, backend chỉ biết giá hiện tại, nên mô hình coi giá giữ nguyên. Nếu chưa có giá thì mô hình coi như giá không đổi. Khi giá vừa đổi (hoặc sắp đổi), phần giải thích dự báo có thêm mục "Đổi giá bán": dự báo 14 ngày chênh bao nhiêu so với khi coi như giá chưa đổi. Trang mô phỏng lợi nhuận có thêm bảng ước lượng số bán nếu đổi hẳn giá bán (tối đa ±20%).

## 4. Tầng tự điều chỉnh

Các hệ số **không thay mô hình đoán khuyến mãi hay dịp lễ**. Chúng chỉ sửa phần mô hình còn đoán lệch ở cửa hàng này, đo bằng cách so số bán thật với dự báo trước đây.

| Hệ số | Sửa phần lệch nào | Cần tối thiểu | Giới hạn |
|---|---|---|---|
| Thứ trong tuần | Mô hình phân bổ sai giữa các thứ | 8 tuần | ×0,7–×1,3 mỗi thứ, trung bình 7 thứ đúng bằng 1 |
| Chu kỳ trong tháng (ngày 1–10, 11–20, 21–cuối tháng) | Cửa hàng bán mạnh đầu hoặc cuối tháng hơn mô hình nghĩ | 8 tháng (6 để học, 2 để kiểm tra) | ×0,8–×1,2, trung bình theo số ngày đúng bằng 1 |
| Khuyến mãi | Ngày khuyến mãi thường bán lệch dự báo | 3 đợt | ×0,5–×2 |
| Dịp lễ (theo nhóm dịp, trước và sau dịp) | Ngày quanh dịp lễ thường bán lệch dự báo | 2 lần | ×0,5–×2 |
| Khuyến mãi trùng dịp lễ | Phần lệch còn lại sau khi đã nhân hai hệ số trên | 2 lần | ×0,5–×2 |
| Mức bán | Dự báo cao hoặc thấp đều đặn, ở ngày thường | 2 tuần của phiên bản mô hình đang dùng, các tuần gần nhất lệch cùng chiều | ×0,7–×1,5 |

Mọi hệ số đều theo cùng ba nguyên tắc thận trọng:

1. **Kéo về 1 khi ít bằng chứng.** Hệ số chỉ giữ một phần độ lệch đo được. Bằng chứng được đếm theo số tuần hoặc số đợt độc lập, không theo số lượt mặt hàng-ngày, nên cửa hàng nhiều mặt hàng không được tin hơn khi số đợt như nhau.
2. **Phải qua hai lần kiểm tra.** Hệ số được học từ dữ liệu cũ, rồi thử trên các tuần, tháng hoặc đợt mới nhất:
   - Kiểm tra riêng: trên đúng những ngày hệ số áp vào, sai số phải giảm ít nhất 5%.
   - Kiểm tra cả hệ thống: trên cùng những tuần đó, dự báo như đã phục vụ thật (mô hình × hệ số mức bán lúc đó × các hệ số đã được nhận trước nó) phải có sai số giảm ít nhất 5% khi thêm hệ số mới. Các hệ số được xét lần lượt theo thứ tự cố định: thứ, chu kỳ tháng, khuyến mãi, dịp lễ, khuyến mãi trùng dịp lễ. Nhờ vậy, hệ số chỉ lặp lại điều hệ số trước hoặc hệ số mức bán đã sửa sẽ không được dùng.
3. **Có giới hạn** để tránh chỉnh quá tay.

Hệ số thứ trong tuần cũng có thể nhận ra cửa hàng bán đầu tuần nhiều hơn cuối tuần. Cách tính không giả định cuối tuần phải cao hơn.

**Hệ số chu kỳ trong tháng** được tính sau hệ số thứ, chỉ trên ngày thường (không khuyến mãi, không dịp lễ, không ngày đôi như 11/11, không ngày nghỉ lễ):

- Mỗi tháng là một bằng chứng. Trong tháng, ba giai đoạn chỉ được so trên **những thứ có mặt ở cả ba giai đoạn** (ít nhất 5 thứ), mỗi thứ góp như nhau. Nhờ vậy, giai đoạn có nhiều ngày cuối tuần hơn không bị xem là giai đoạn bán chạy.
- Mức bán của từng mặt hàng được đo theo cả tháng, không theo tuần, vì một tuần thường nằm gọn trong một giai đoạn.
- Hệ số lấy trung vị của các tháng, kéo về 1 theo số tháng, rồi kiểm tra trên 2 tháng gần nhất.
- Các tháng có lịch sự kiện dày (tựu trường, 11/11, 20/11, Black Friday…) thường không còn đủ ngày thường nên không được tính; cửa hàng cần hơn một năm để có đủ 8 tháng.

**Hệ số mức bán chỉ học trên phiên bản mô hình đang dùng.** Mỗi dự báo lưu kèm tên phiên bản mô hình đã tạo ra nó. Khi tính hệ số mức bán, chỉ các tuần mà dự báo đến từ đúng phiên bản của dự báo mới nhất của mặt hàng mới được tính. Lý do: độ lệch của mô hình cũ không nói gì về mô hình mới, và nếu hai phiên bản chạy xen kẽ thì hệ số sẽ sửa sai chỗ. Vì vậy, ngay sau khi cập nhật mô hình, hệ số mức bán tạm về 1 cho đến khi mô hình mới có đủ 2 tuần so sánh; giao diện ghi "Mô hình dự báo vừa được cập nhật, đang chờ đủ 2 tuần so sánh của mô hình mới". Các hệ số thứ, chu kỳ tháng, khuyến mãi và dịp lễ vẫn học trên toàn bộ lịch sử, vì chúng đo hình dạng (thứ nào, dịp nào cao hơn) chứ không đo mức chung.

## 5. Dự báo được kiểm chứng thế nào

- Ngoài phần kiểm tra để bật/tắt hệ số, có một phép **chấm lùi theo thời gian** (walk-forward) riêng: mỗi tuần đã qua được dự báo lại chỉ với những hệ số học được trước tuần đó. Phép chấm này chỉ để đánh giá, không dùng để quyết định bật/tắt, nên không bị "học thuộc" tập kiểm tra.
- Mỗi mặt hàng được **dự báo lại cho 6 tuần đã qua**, mỗi tuần chỉ dùng dữ liệu có trước tuần đó, rồi so với số bán thật.
- Ngày hết hàng hoặc chưa rõ tồn kho bị loại khỏi cả dự báo lẫn số bán. Tuần còn dưới 4 ngày dùng được thì bỏ qua.
- Dự báo đang dùng được so với các cách đơn giản (trung bình 28 ngày, trung bình theo thứ, SES, Croston) trên cùng những ngày đó.
- Nhãn độ tin cậy trên giao diện lấy từ độ rộng khoảng dự kiến, nhưng nếu các tuần kiểm tra lại lệch từ 50% trở lên so với số bán thật thì nhãn luôn là "Còn hạn chế", kèm mức lệch đo được.

## 6. Giới hạn cần biết

- **Dự báo không thể chính xác tuyệt đối.** Với mặt hàng bán vài cái mỗi ngày, phần lớn sai số đến từ dao động ngẫu nhiên mà không mô hình nào đoán được. Vì vậy hệ thống đưa ra **khoảng dự kiến** và **tồn kho an toàn**, không chỉ một con số.
- Mô hình được huấn luyện trên dữ liệu mô phỏng. Tầng tự điều chỉnh giúp nó thích nghi dần với cửa hàng thật, nhưng cần thời gian tích luỹ dữ liệu: 8 tuần cho hệ số thứ, vài đợt cho khuyến mãi, 8 tháng hợp lệ cho chu kỳ tháng.
- Hệ số mức bán học trên vài tuần gần nhất nên có thể hấp thụ một phần chu kỳ tháng; cách so trên tập thứ chung giảm chồng chéo với hệ số thứ nhưng không loại bỏ hoàn toàn.
- Lịch sử khuyến mãi của mặt hàng hiện được tính trên mọi ngày giảm giá, kể cả ngày trùng dịp lễ. Nếu mặt hàng chủ yếu khuyến mãi vào dịp lễ, mô hình có thể đánh giá khuyến mãi mạnh hơn thực tế.
- Mặt hàng dùng dự báo dự phòng không có phần tăng giảm theo thứ, khuyến mãi hay dịp lễ.
