# Insight sơ bộ của loạt thí nghiệm mở rộng

Snapshot phân tích lúc 11:42 UTC ngày 11/12/2026: **85 cảnh development thuộc 32 log**, trong đó 9 cảnh đã chạy đủ 3.125 tổ hợp. Đây chưa phải kết quả kiểm định cuối. Tập official navtest chưa mở outcome; không thay đổi phương pháp chính theo các kết quả sơ bộ này.

## 1. Các vùng ảnh được chọn có ảnh hưởng rõ lên quyết định

Trong 355 profile chung/cảnh, thay đổi năm vùng critical gây đáp ứng scoring trung bình 0,675, so với 0,0348 ở năm vùng ngẫu nhiên: khoảng **19,4 lần**. Đáp ứng là thay đổi score đã trừ dịch chuyển chung, chuẩn hóa bằng độ lệch chuẩn score của nhóm trajectory đa dạng cố định; không phải mức tăng accuracy.

Trung bình trong từng cảnh, **54,2% profile critical đổi trajectory được xếp hạng cao nhất**, so với **8,6% profile vùng ngẫu nhiên**. Đây là tỉ lệ profile làm đổi lựa chọn, không phải tỉ lệ scenario được cải thiện. Việc chọn critical vốn dựa trên độ nhạy, nên so sánh này mô tả tác động tiếp tục xuất hiện trên bộ profile rộng hơn, không phải một kiểm định độc lập về định nghĩa critical.

Khoảng **4,6% vị trí quét chứa 80% năng lượng đáp ứng** (bình phương độ nhạy). Cả bốn camera đều được quét; trong 425 vùng top5, 378 thuộc camera trước, 32 camera trái, 15 camera phải, chưa có vùng camera sau. Đây là độ nhạy đo được của checkpoint trên snapshot này, không phải kết luận camera sau không hữu ích cho lái xe.

## 2. Cùng một feature có thể đổi hướng tác động khi các feature khác thay đổi

Trên 9 cảnh full-factorial, xét năm feature/cảnh được 45 cặp feature–cảnh. Với mỗi feature, so sánh blur với sharpen trong 625 cấu hình của bốn feature còn lại.

**29/45 cặp** có tác động lên chênh lệch score đổi dấu giữa các ngữ cảnh. Khi yêu cầu hai hướng đều vượt 1% độ lệch chuẩn score gốc, còn **25/45**; tăng ngưỡng lên 5%, vẫn còn **20/45**. Các ngưỡng này là phân tích độ nhạy exploratory, cho thấy hiệu ứng không chỉ nằm ở thay đổi gần sai số số học.

Nói dễ hiểu: làm rõ feature A có thể đẩy scorer theo một hướng khi B rõ, nhưng theo hướng ngược lại khi B mờ. Vì vậy một quy tắc cố định “càng rõ càng tốt” có thể không phù hợp.

Chênh lệch score ở đây đo giữa trajectory được scorer gốc chọn và trajectory tiếp theo trong danh sách ưu tiên có hình học đủ khác biệt; không nhất thiết là hạng nhì tuyệt đối trong toàn bank.

Các head risk cũng có đổi dấu: NOC 24/45, DAC 20/45, DDC 26/45 ở ngưỡng số học ban đầu. Những số này mô tả phản ứng logit; chưa kết luận confidence đúng hơn hay sai hơn theo ground truth.

## 3. Phần lớn tác động vẫn là cộng gộp; tương tác là phần nhỏ hơn nhưng có thật

Phân rã ANOVA chính xác trên 3.125 cấu hình/cảnh cho chênh lệch score:

| Thành phần | Phần phương sai trung bình |
|---|---:|
| Tác động riêng của từng feature | 86,0% |
| Tương tác cặp | 11,8% |
| Tương tác bậc 3–5 | 2,2% |

Điều này gợi ý ưu tiên mô hình hóa từng feature và tương tác cặp trước khi xây mô hình tổ hợp phức tạp bậc cao. Đây là suy luận thiết kế từ dữ liệu development, chưa phải kết quả so sánh hai phương pháp trên test.

Các vector thay đổi scoring của năm feature có độ tương quan tuyệt đối trung bình 0,682: 35,8% cặp tương quan dương ≥0,7, 22,7% âm ≤−0,7, 15,1% có |r|≤0,3. Các feature không hoạt động như năm đòn bẩy độc lập. Con số này không nói rằng toàn bộ mô hình chỉ có ít chiều biểu diễn.

## 4. Có khả năng cải thiện, nhưng chọn profile không đúng thường không có lợi

85 cảnh đã có oracle ở thời điểm tổng hợp; **78 cảnh đủ cặp trajectory OOC hợp lệ có chất lượng khác nhau** để đo khả năng phân biệt tốt với tốt hơn. Bảy cảnh không đủ cặp được ghi thiếu chỉ tiêu này, không tự gán accuracy.

Trên 78 cảnh đó:

| Phép tính | Kết quả |
|---|---:|
| Accuracy của ảnh gốc | 59,68% |
| Chọn profile tốt nhất cho từng cảnh sau khi biết GT | 64,39% |
| Trần gain trung bình tương ứng | +4,71 điểm phần trăm |
| Trần gain trung vị theo cảnh | +2,21 điểm phần trăm |
| Thay đổi accuracy nếu lấy trung bình tất cả profile | −0,54 điểm phần trăm |
| Tỉ lệ profile không phải identity có accuracy cao hơn gốc, trung bình theo cảnh | 39,5% |

**64,39% là trần chọn bằng oracle, không phải kết quả bộ chọn có thể triển khai.** Nó tìm profile riêng cho từng cảnh bằng GT và chưa áp các điều kiện bảo vệ regret/native. Tuyệt đối không dùng +4,71pp như gain đạt được của phương pháp.

Insight thực tế: thay đổi độ rõ tương đối của các vùng có thể tạo cấu hình xếp hạng tốt hơn, nhưng cũng có nhiều cấu hình làm xấu đi. Bài toán còn lại là nhận biết cấu hình có lợi từ thông tin hiện tại, rồi xác nhận trên log test mới.

## 5. Thu nhỏ vùng làm hiệu ứng giảm

Cùng tâm của feature được chọn ở kích thước 56, đáp ứng trung bình khi blur toàn phần:

| Vùng | Đáp ứng chuẩn hóa |
|---|---:|
| 14×14 | 0,0334 |
| 28×28 | 0,1099 |
| 56×56 | 0,2691 |

Vùng 14×14 ở giữa chỉ giữ khoảng 12,4% tác động của vùng 56×56. Điều này cho thấy phụ thuộc diện tích/vị trí bên trong ROI và cần đối chiếu với quét toàn ảnh 14/28, thay vì mặc định điểm giữa chính là feature ngữ nghĩa quan trọng nhất. Chưa thể từ đây kết luận vật thể có kích thước tối ưu 56 pixel.

## Phần chưa hoàn tất

- Đủ 300 cảnh, 48 cảnh full-factorial và sáu cảnh lưới 14 toàn ảnh.
- Chọn phương pháp trên toàn bộ 90 train / 60 validation.
- Đóng băng 150 dự đoán test, sau đó mới mở GT và tính CI theo log.
- Đối chứng Sobel cân bằng pixel/RMS, mean-preserving, bilateral trên 48 cảnh.
- CEM ba seed và transfer sang GTRS trên 24 cảnh test.

Allocation 69879 đang chạy GPU; job 69963 chờ nối tiếp với giới hạn 12 giờ. Hai bước CPU oracle/policy từng dừng trong khi GPU vẫn chạy; đã khởi động lại trong Slurm lúc khoảng 11:39 UTC, và đã bắt kịp nhãn của các cảnh trong snapshot này. Không có cảnh bị thay thế vì kết quả xấu.

Dữ liệu định lượng: `runs/cv_deep_20261209/paper_visual_interactions_20261211/interim_development_20261211/INTERIM_DIGEST.json`, `VISUAL_MECHANISMS.json`, `ROBUST_INTERACTIONS.json`. Manifest, raw score, logits và profile đầy đủ được giữ để đối chiếu. Các kết luận cần kiểm chứng lại trên tập test; 9 cảnh dense và 32 log development hiện tại chưa đại diện cho toàn bộ thiết kế.

![Ví dụ quét toàn camera và năm vùng critical](../../runs/cv_deep_20261209/paper_visual_interactions_20261211/interim_development_20261211/figures/localization_train.png)
