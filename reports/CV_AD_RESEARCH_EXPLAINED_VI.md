# Hướng nghiên cứu: học cách điều chỉnh tín hiệu thị giác để mô hình lái xe ra quyết định tốt hơn

**Dành cho người mới:** Không cần biết trước về computer vision hay machine learning. Tài liệu đi từ bài toán thực tế đến kết quả đã đo, rồi mới nói phương pháp cần phát triển. Số liệu được kiểm tra ngày 14/12/2026.

**Ý tưởng trong một câu:** Một mô hình lái xe có thể nhìn thấy thông tin trong ảnh nhưng vẫn sử dụng thông tin đó chưa tối ưu; chúng ta nghiên cứu xem điều chỉnh có chọn lọc độ rõ của các vùng ảnh có giúp mô hình đánh giá đường đi tốt hơn hay không, và liệu có học được cách điều chỉnh đó trên cảnh mới.

**Novelty mà nghiên cứu theo đuổi:** phát hiện và giải thích rằng **các kỹ thuật CV cơ bản có thể điều chỉnh cách một mô hình sử dụng tín hiệu thị giác, từ đó cải thiện độ chính xác của quyết định dù giữ nguyên trọng số mô hình**. Blur/sharpen được chọn để kiểm chứng insight này vì chúng trực tiếp điều tiết tín hiệu cục bộ và dễ kiểm soát. Đề tài không đặt novelty ở việc phát minh phép blur/sharpen. Thuật toán A là bước khai thác phát hiện đó, không phải điều kiện duy nhất để phát hiện có giá trị khoa học.

## 01 — Motivation

### Một mô hình lái xe đưa ra quyết định như thế nào?

Hãy tưởng tượng xe đứng trước một giao lộ. Có nhiều phương án: giữ tốc độ, giảm tốc, đi lệch trái một chút, hoặc chờ. Mỗi phương án tương ứng với một **trajectory**, tức chuỗi vị trí và hướng di chuyển dự kiến của xe trong vài giây tới.

Trong thiết lập đang nghiên cứu, một **scorer** nhận thông tin thị giác và chấm điểm các trajectory. Xe sẽ ưu tiên phương án có điểm cao. Có thể hình dung scorer giống giám khảo: phương án tốt có thể đã nằm trong danh sách, nhưng giám khảo vẫn xếp hạng sai.

Các trajectory do bộ sinh gốc đề xuất được gọi là **native candidates**. Những trajectory bổ sung từ tìm kiếm hay nhiễu có kiểm soát nằm ngoài tập gốc được gọi là **out-of-candidate**, viết tắt là OOC. Vấn đề chúng ta quan tâm là scorer có đánh giá đúng những phương án này không.

### Vì sao can thiệp vào ảnh lại đáng nghiên cứu?

Ảnh chứa nhiều tín hiệu đồng thời: vạch đường, mặt đường, xe khác, người đi bộ, bóng đổ, biển báo, nền nhà cửa… Một tín hiệu rất rõ không nhất thiết là tín hiệu hữu ích nhất cho quyết định.

Ví dụ minh họa: mô hình có thể bị ảnh hưởng quá nhiều bởi texture mặt đường, trong khi tín hiệu về ranh giới đường cần được sử dụng mạnh hơn. Nếu giảm tín hiệu ở vùng thứ nhất và giữ hoặc tăng tín hiệu ở vùng thứ hai, thứ tự chấm điểm có thể thay đổi. Đây là **giả thuyết**, không phải kết luận rằng các thí nghiệm đã xác định được đúng những đối tượng cụ thể này.

Nghiên cứu này hỏi liệu có thể cải thiện cách scorer sử dụng ảnh, trong khi **giữ nguyên trọng số scorer**, thay vì luôn phải huấn luyện lại toàn bộ mô hình lái xe.

### Can thiệp cụ thể là gì?

Chia ảnh thành các vùng nhỏ gọi là **patch**. Với mỗi patch, chọn một trong các hành động:

- **Origin:** giữ nguyên.
- **Blur:** làm mờ để giảm chi tiết cục bộ.
- **Sharpen:** làm sắc bằng unsharp mask để tăng một số chi tiết cục bộ.

Ở đây, sharpen không tạo thêm thông tin thật mà camera chưa ghi được. Blur/sharpen thay đổi cách tín hiệu sẵn có được thể hiện cho mô hình.

Luồng xử lý mong muốn:

```text
4 ảnh camera hiện tại
        ↓
Thuật toán A chọn patch và mức can thiệp
        ↓
Ảnh đã điều chỉnh
        ↓
Scorer giữ nguyên trọng số chấm cùng các trajectory
        ↓
Xếp hạng và chọn trajectory
```

Scorer không nhận ảnh thật từ tương lai cho từng trajectory giả định. Nếu xe thực sự thực hiện một trajectory, nó mới nhận quan sát tiếp theo từ môi trường. Phần lớn kết quả trong tài liệu này là đánh giá trên ảnh hiện tại và một tập trajectory cố định, chưa mô phỏng đầy đủ vòng tương tác đó.

### Một vài từ về việc “học”

**Computer vision (CV)** là xử lý và khai thác thông tin từ ảnh/video bằng thuật toán. **Machine learning (ML)** là học quy tắc từ các ví dụ thay vì viết sẵn mọi quy tắc. **Classifier** học chọn một trong các nhãn; **regressor** học dự đoán một giá trị số.

**Train/fit** là giai đoạn học từ ví dụ. **Validation** là dữ liệu tách ra để đánh giá/phát triển phương pháp. **Holdout/test cuối** nên được giữ lại cho lúc đã chốt phương pháp. Nếu một mô hình nhớ rất tốt train nhưng kém ở dữ liệu mới, ta gọi đó là **overfit**.

## 02 — Research Gap

### Khoảng cách giữa nhìn thấy và quyết định tốt

Cần phân biệt ba khả năng:

1. Ảnh có chứa một tín hiệu.
2. Mô hình phản ứng khi tín hiệu đó thay đổi.
3. Mô hình sử dụng tín hiệu đó để chọn phương án tốt nhất.

Chứng minh điều 2 chưa đủ chứng minh điều 3. Một vùng ảnh làm score thay đổi mạnh có thể giúp hoặc làm hại quyết định.

### Những gì dự án hiện chưa giải quyết được

**Thứ nhất, biết có một cách chỉnh ảnh tốt chưa đồng nghĩa biết tự chọn cách chỉnh đó.** Khi có ground truth, ta có thể thử nhiều cấu hình rồi chọn cấu hình tốt nhất. Khi chạy thật, A phải tự quyết định từ đầu vào được phép sử dụng.

**Thứ hai, patch có thể tương tác.** Làm mờ patch A có thể có lợi nếu patch B được giữ rõ, nhưng không có lợi khi B cũng bị làm mờ. Chọn riêng từng patch tốt nhất chưa chắc tạo ra cả tập tốt nhất.

**Thứ ba, nhãn không nhất thiết chỉ có một đáp án đúng.** Một cảnh có thể có nhiều tổ hợp gần tốt như nhau. Ép mô hình khớp đúng một tổ hợp tùy ý có thể phạt cả dự đoán vẫn hữu ích.

**Thứ tư, tăng điểm trên một metric trung gian chưa chắc cải thiện lái xe.** Xếp hạng tốt hơn trên một tập trajectory là một bước; chọn được trajectory tốt hơn và thực thi tốt hơn là những bước tiếp theo.

Đây là các khoảng trống được xác định trong dự án. Để gọi chúng là **research gap của cộng đồng**, cần đối chiếu với các công trình liên quan. Phần rà soát và đánh giá novelty được viết riêng sau bản giải thích này.

Rà soát sau đó xác nhận đã có hướng học action lọc ảnh cục bộ như [PixelRL](https://arxiv.org/abs/1912.07190) và xử lý ảnh trước policy giữ nguyên trọng số như [RawVLA](https://arxiv.org/abs/2609.37530). Những bài này cần được đối chiếu với **phát hiện về quan hệ giữa tín hiệu thị giác và chất lượng quyết định** của dự án. Việc chúng cũng dùng xử lý ảnh không tự động làm mất novelty; việc dự án dùng blur/sharpen cũng không tự động tạo novelty. Cần xác định chính xác hiện tượng, cơ chế và phạm vi nào đã được biết. Xem [bản đánh giá novelty và hướng củng cố](CV_AD_METHODOLOGICAL_NOVELTY_AUDIT_VI.md).

## 03 — Research Question

### Câu hỏi chính

> Có thể học một thuật toán A tự điều chỉnh có chọn lọc độ rõ của các vùng ảnh, dựa trên nội dung quan sát hiện tại và tương tác giữa các vùng, để một scorer giữ nguyên trọng số đánh giá trajectory tốt hơn trên những cảnh chưa dùng để phát triển phương pháp hay không?

Các câu hỏi nhỏ giúp trả lời câu hỏi chính:

1. **Tác động ở đâu?** Những vùng nào làm thay đổi thứ tự các trajectory?
2. **Tác động thế nào?** Với mỗi vùng, nên giữ nguyên, blur hay sharpen, ở mức nào?
3. **Phối hợp ra sao?** Kết quả của cả tổ hợp khác gì so với xem từng patch độc lập?
4. **Có cần thích ứng theo ảnh không?** A có tốt hơn một mask cố định dùng cho mọi cảnh không?
5. **Học từ nhãn nào?** Học một cấu hình tốt nhất, nhiều cấu hình gần tối ưu, hay trực tiếp chất lượng của các cấu hình?
6. **Lợi ích chuyển được bao xa?** Từ khớp nhãn, đến ranking, đến chất lượng trajectory được chọn, rồi đến closed-loop?

## 04 — Hypothesis

### H1 — Cách sử dụng tín hiệu thị giác hiện tại còn chưa tối ưu

Nếu giữ nguyên scorer và trajectory nhưng chỉ chỉnh một phần ảnh mà ranking tốt hơn, ta có bằng chứng rằng **cách ảnh được đưa vào và sử dụng có ảnh hưởng đến chất lượng quyết định của scorer**.

Kết quả này chưa chứng minh mô hình đã hiểu đầy đủ ý nghĩa của mọi đối tượng, hay lỗi chỉ đến từ một nguyên nhân duy nhất tên là “misunderstanding”.

### H2 — Tổ hợp các vùng quan trọng hơn quyết định riêng lẻ

Lợi ích có thể đến từ quan hệ tương đối giữa các vùng: vùng nào được giảm chi tiết, vùng nào được giữ rõ hoặc làm sắc. Vì vậy, A cần xét ngữ cảnh và có thể cần mô hình hóa tương tác giữa các hành động.

### H3 — Học trực tiếp lớp can thiệp là một cách đặt bài toán hợp lý

Với 5 mức, mỗi patch có nhãn:

| Nhãn | Hành động |
|---|---|
| −1 | Blur mạnh |
| −0,5 | Blur nhẹ |
| 0 | Origin, giữ nguyên |
| +0,5 | Sharpen nhẹ |
| +1 | Sharpen mạnh |

Đầu ra là một bản đồ nhãn cho toàn bộ patch của 4 ảnh. Đây là bài toán phân loại mức can thiệp, có nét tương tự việc gán nhãn từng vùng ảnh.

**Origin là “không chỉnh trong cấu hình này”, không nhất thiết là “vùng này không quan trọng”.** Một vùng quan trọng có thể cần được giữ nguyên.

### H4 — A có thể học cách chọn cấu hình hữu ích trên cảnh mới

Đây là giả thuyết quan trọng nhất nhưng chưa được xác nhận đầy đủ. Oracle tìm được cấu hình tốt chỉ chứng minh cấu hình đó tồn tại trong không gian đã thử. Nó không bảo đảm một classifier sẽ suy ra được cấu hình tương đương từ ảnh mới.

## 05 — Investigation

### 5.1. Phân biệt ground truth và oracle

**Ground truth đánh giá trajectory:** thông tin dùng để đánh giá chất lượng của từng phương án di chuyển theo evaluator.

**Oracle can thiệp:** thử nhiều cấu hình blur/sharpen rồi dùng ground truth nói trên để chọn cấu hình tốt nhất đã đo, có các ràng buộc chất lượng kèm theo.

Do đó, “nhãn blur/sharpen” là nhãn được tạo qua tìm kiếm theo một scorer, trạng thái và trajectory bank cụ thể. Nó không phải một nhãn tự nhiên duy nhất như “ảnh này chắc chắn cần blur đúng 0,5”.

Oracle hiện tại là **best measured**, không phải tối ưu toàn cục đã được chứng minh. A về sau có thể tìm cấu hình chưa nằm trong tập đã đo.

### 5.2. Metric đang dùng là gì?

**Ranking accuracy** đo tỷ lệ scorer sắp đúng thứ tự các cặp trajectory đủ điều kiện và có chất lượng khác nhau. Phân tích chính được nhắc ở đây tập trung vào OOC fully-valid. Tỷ lệ này không phải “phần trăm cảnh xe lái thành công”.

**PDMS của trajectory được chọn** đo chất lượng phương án scorer chọn trong bank. Nó khác ranking accuracy.

**Closed-loop** nghĩa là xe thực hiện quyết định, môi trường và ảnh tiếp theo thay đổi, rồi mô hình quyết định tiếp. Đây là kiểm tra sát quá trình lái hơn; các số ranking dưới đây chưa thay thế được nó.

Đơn vị **điểm phần trăm** cũng cần được hiểu đúng: từ 50% lên 58% là tăng 8 điểm phần trăm, tương đương tăng tương đối 16%.

### 5.3. Mở rộng không gian can thiệp cho thấy gì?

Đã hoàn tất vòng đầu trên 50 cảnh và vòng sâu trên 12 cảnh. Trong vòng sâu, 11 cảnh tính được metric ranking. Các cấu hình mở rộng được lấy mẫu; không vét cạn toàn bộ không gian rất lớn.

Trên **cùng 11 cảnh vòng sâu**:

| Không gian tìm kiếm | Oracle gain ranking so với ảnh gốc |
|---|---:|
| 5 patch gốc, 5 mức; đủ 3.125 tổ hợp | +5,98 điểm % |
| Mở rộng pool vị trí và cho phép tối đa 9 patch | +8,35 điểm % |
| Giữ 5 patch gốc, tăng lên 17 mức | +6,55 điểm % |

Điều này gợi ý rằng **chọn vị trí và số patch đáng quan tâm hơn việc chỉ chia mức blur/sharpen thật mịn**, trong phạm vi và ngân sách đã thử.

Cần kiểm tra hai giải thích cạnh tranh:

- Có phải tốt hơn chỉ vì được thử nhiều cấu hình hơn? Khi khớp ngân sách 3.125 lần đo trong corpus, nhánh 9 patch vẫn thêm khoảng **1,74 điểm %** so baseline.
- Có phải tốt hơn chỉ vì chỉnh ảnh nhiều hơn? Khi giới hạn mức thay đổi pixel bằng mức của baseline winner, lợi thế còn khoảng **0,88 điểm %**.

Như vậy, độ mạnh can thiệp giải thích được một phần, nhưng chưa giải thích hết kết quả. Phân tích khớp ngân sách này là lấy mẫu lại trong tập cấu hình đã đo, không phải hàng trăm thí nghiệm độc lập mới.

### 5.4. Có dấu hiệu tương tác giữa patch không?

Có trường hợp một cấu hình nhiều patch tốt hơn mọi tập con tối đa 5 patch của chính nó, khi giữ nguyên mức chỉnh các patch còn lại. Cũng có trường hợp bỏ bớt patch lại tốt hơn.

Đây là bằng chứng hữu ích cho việc nghiên cứu tổ hợp. Nhưng nó chưa chứng minh một cấu hình nhiều patch tốt hơn **mọi** cấu hình ít patch có thể có, vì chưa tối ưu lại tất cả vị trí và mức của các tập con.

Một cách đo tương tác đơn giản là:

```text
tương tác(A,B)
  = gain khi chỉnh cả A và B
    − gain khi chỉ chỉnh A
    − gain khi chỉ chỉnh B
```

Giá trị dương cho thấy hai can thiệp bổ trợ nhau theo metric đang xét; giá trị âm cho thấy chúng cản trở nhau. Đây là mô tả tác động trong mô hình và evaluator hiện tại, không phải chứng minh quan hệ nhân quả trong giao thông ngoài đời.

### 5.5. Dataset hiện có gì?

- **900 cảnh, 3.600 ảnh:** 4 ảnh camera hiện tại cho mỗi cảnh.
- **1.480.457 cấu hình can thiệp duy nhất đã đo.** Chúng có tương quan mạnh trong cùng cảnh, không phải 1,48 triệu ảnh độc lập.
- Split gồm 681 cảnh train và 219 validation, tách theo recording session.
- **817 cảnh đủ điều kiện giám sát:** 623 train và 194 validation.
- Các baseline ML dùng 524 cảnh để fit, 99 cảnh bên trong train để calibration, và 194 cảnh validation để báo kết quả.

Calibration ở đây là chọn tham số quyết định như mức ưu tiên origin; không được hiểu mặc nhiên là đã hiệu chuẩn xác suất rủi ro của scorer.

Nhãn gồm cấu hình được khuyến nghị, cấu hình tốt nhất đã đo và tối đa 16 cấu hình gần tối ưu. Ảnh gốc và nhãn đã được đóng gói để train local: [W&B dataset v2](https://wandb.ai/hust_edu_vn/cv-ad-visual-interactions/artifacts/dataset/cv-ad-a-image-patch-actions/v2).

### 5.6. Các thử nghiệm học máy đã chỉ ra điều gì?

Lượt đầu dùng đặc trưng CV truyền thống: màu sắc, gradient/cạnh, Laplacian, texture và ngữ cảnh. Classifier chọn origin/blur/sharpen; regressor riêng dự đoán mức chỉnh. Khớp nhãn patch tốt hơn chưa chuyển thành ranking tốt hơn.

Lượt tiếp theo đã thử trực tiếp **classifier 5 mức cho mọi patch**, không dùng regressor mức chỉnh, và thêm **Extra Trees nhiều đầu ra**, nhận đặc trưng toàn bộ 4 ảnh để dự đoán vector nhãn cho mọi patch. Có cả bản argmax trực tiếp và bản điều chỉnh ưu tiên origin bằng calibration; không còn giới hạn top-k của lượt đầu.

Kết quả bản có calibration trên **194 cảnh validation**, chấm action trực tiếp bằng scorer gốc:

| Phương pháp | Gain ranking so với ảnh gốc | Khoảng tin cậy 95% |
|---|---:|---|
| Đối chứng cùng dữ liệu/weights: classifier 3 lớp + Ridge mức chỉnh | −0,60 điểm % | [−1,83; +0,39] |
| XGBoost classifier 5 mức | +0,39 điểm % | [−0,19; +1,02] |
| Extra Trees classifier 5 mức | +0,72 điểm % | [+0,12; +1,35] |
| Extra Trees nhiều đầu ra cho toàn bộ patch | +0,49 điểm % | [−0,22; +1,27] |
| Đối chứng chỉ dùng camera/tọa độ, tạo mask cố định | +0,79 điểm % | [+0,34; +1,26] |

So sánh ghép cặp XGBoost 5 mức với đối chứng classifier 3 lớp + Ridge cho chênh lệch khoảng **+0,99 điểm %**, CI95% **[+0,17; +1,95]**. Điều này ủng hộ việc thử cách đặt bài toán theo lớp mức can thiệp. Nó chưa chứng minh cách này luôn hơn mọi phương án tách đầu ra.

Điểm còn thiếu quan trọng: Extra Trees thích ứng theo ảnh chưa vượt mask cố định; chênh lệch so mask cố định khoảng **−0,07 điểm %**, CI95% **[−0,50; +0,34]**.

Các CI bootstrap theo recording session. Đây là nghiên cứu exploratory trên development, một seed, nhiều mô hình và chưa hiệu chỉnh việc so sánh nhiều phương án. Gain ranking không được diễn giải thành gain closed-loop. Chẳng hạn, gain PDMS của Extra Trees 5 mức vẫn có CI chứa 0.

### 5.7. Vì sao chưa thể kết luận “chỉ cần fit đúng nhãn là xong”?

- **Mất cân bằng:** chỉ khoảng 0,36% ô trên lưới có nhãn chỉnh. Luôn đoán origin đã đạt hơn 99% accuracy toàn lưới. Bản nhiều đầu ra với argmax mặc định thực tế đã dự đoán toàn origin trên validation.
- **Đa trị:** trên validation, 164/797 patch được chọn xuất hiện với cả blur và sharpen trong các cấu hình gần tối ưu đã lưu; 314/797 có thể vắng mặt trong một cấu hình khác. Các phương án này là cả tổ hợp, không thể trộn từng patch tùy ý.
- **Định vị khác tối ưu hành động:** nhận ra vùng thường được chỉnh không đồng nghĩa biết chỉnh thế nào để tăng chất lượng.
- **Thiếu điều kiện:** nhãn teacher còn phụ thuộc trạng thái ego và trajectory bank. Chưa biết chỉ 4 ảnh hiện tại có đủ để xác định một nhãn ổn định hay không.

## 06 — Methodology

### Những gì đã có thể triển khai ngay

Một đầu vào gồm 4 ảnh hiện tại; một đầu ra gồm nhãn origin/blur/sharpen ở từng patch. Một classifier chung có thể được dùng cho mọi patch; một mô hình nhiều đầu ra cũng có thể dự đoán cả vector patch. Đây đều là baseline hợp lệ và đã được thử.

Điều cần học không chỉ là “patch có quan trọng không”, mà là **hành động nào có lợi trong ngữ cảnh hiện tại**.

### Phương pháp đề xuất tiếp theo: học chất lượng của cả cấu hình

Thay vì chỉ bắt chước một bản đồ nhãn, có thể tận dụng các cấu hình đã đo để học:

```text
Ảnh + một cấu hình can thiệp dự kiến
                 ↓
Mô hình dự đoán cấu hình đó cải thiện scoring bao nhiêu
                 ↓
Chọn cấu hình có lợi, hoặc giữ nguyên ảnh
```

Cách này cho phép hai cấu hình khác nhãn nhưng cùng tốt đều được công nhận. Tại inference, thuật toán chỉ dùng đầu vào được cho phép; không được truy cập ground truth để chọn cấu hình.

Một thiết kế dễ giải thích là tách dự đoán chất lượng thành:

```text
lợi ích dự đoán của cả cấu hình
  = tổng lợi ích riêng của các patch
    + tác động bổ trợ/cản trở giữa các cặp patch
    − chi phí can thiệp
```

“Chi phí” giúp tránh chỉnh quá nhiều khi không cần. Origin tương ứng với cấu hình không can thiệp. Nếu lợi ích dự đoán chưa đủ chắc chắn, thuật toán có thể chọn origin.

Đây là **thiết kế đang đề xuất**, chưa phải thuật toán mới đã hoàn thiện hay đã vượt baseline. Chỉ thêm pairwise term, một graph hay một MLP chưa tự tạo ra methodological novelty.

### Cần giữ tính chất computer vision ở đâu?

Đầu vào nên mô tả nội dung thị giác thực sự: cạnh, texture, vùng đối tượng, ranh giới đường, thông tin ngữ cảnh và quan hệ giữa các camera. Nếu dùng video, cần kiểm tra ổn định theo thời gian và xử lý chuyển động.

Hiện đã dùng các đặc trưng CV truyền thống và can thiệp Gaussian/unsharp mask. Chưa được gọi những vùng này là nhãn đối tượng semantic. Không nên khẳng định đã dùng visual tracking, optical flow hay feature matching trong các baseline ảnh tĩnh vừa nêu.

Đóng góp trung tâm được theo đuổi nằm ở **phát hiện và giải thích khả năng cải thiện quyết định bằng các can thiệp CV cơ bản**. Cách học và chọn can thiệp theo lợi ích quyết định có thể tạo thêm đóng góp phương pháp, đặc biệt khi có tương tác và nhãn đa trị. Không cần một phép lọc mới để kiểm chứng hay khai thác phát hiện này.

## 07 — Validation

### Ba tầng kiểm chứng phải được tách riêng

| Tầng | Câu hỏi | Ví dụ metric |
|---|---|---|
| Khớp nhãn | Dự đoán patch/mức chỉnh giống teacher đến đâu? | AP chọn patch, F1 đúng mức, độ đúng hướng chỉnh |
| Quyết định trên bank | Chỉnh ảnh có giúp scorer chọn phương án tốt hơn không? | Ranking accuracy, PDMS được chọn, regret, invalid rate |
| Closed-loop | Khi xe thực hiện quyết định rồi nhận ảnh mới, toàn quá trình có tốt hơn không? | Chất lượng lái trong simulator, an toàn, tiến độ, thoải mái |

Không dùng kết quả tầng trước để tự khẳng định tầng sau.

### Các đối chứng bắt buộc để kiểm tra claim

1. Ảnh gốc, không can thiệp.
2. Blur/sharpen toàn ảnh hoặc mask cố định học từ train.
3. Mask chỉ dựa vào vị trí, không nhận nội dung ảnh.
4. Can thiệp ngẫu nhiên và can thiệp vùng ít nhạy, khớp số patch, diện tích và mức thay đổi pixel.
5. Chọn từng patch độc lập so với mô hình có tương tác, trong cùng ngân sách tìm kiếm.
6. Bắt chước một nhãn so với dùng nhiều phương án tốt hay trực tiếp chất lượng cấu hình.

Nếu A không hơn mask cố định, chưa có cơ sở vững để nói việc thích ứng theo ảnh là thành phần cần thiết tạo gain.

### Những kiểm tra còn cần làm để đưa claim vào paper

- Chốt phương pháp bằng train/development rồi dùng **holdout mới**. Validation hiện tại đã được xem nhiều lần.
- Tách theo recording session; không xem hàng triệu cấu hình hoặc patch của cùng cảnh là mẫu độc lập.
- Chạy nhiều seed và báo CI theo session; xử lý rõ việc thử nhiều mô hình.
- Giữ hoặc khớp trajectory bank, ngân sách, số patch, diện tích, RMS thay đổi pixel và các ràng buộc khác theo từng câu hỏi.
- Kiểm tra trên scorer/checkpoint và trajectory bank khác để biết hiệu ứng có phụ thuộc một mô hình cụ thể không.
- Báo cả gain lẫn trường hợp tệ đi, native/OOC, invalid rate và regret. Không chỉ trình diễn ví dụ oracle đẹp nhất.
- Kiểm tra ảnh hưởng của chất lượng nhãn, ngân sách teacher không đồng đều và việc thêm ego/ý định lái vào input, nếu bài toán cho phép.
- Nếu claim là cải thiện lái xe, cần có đánh giá closed-loop. Nếu chưa có, giới hạn claim ở scorer/bank rõ ràng.
- Báo chi phí inference: A cần bao nhiêu lần gọi scorer, bao nhiêu thời gian và bộ nhớ? Một phương pháp có thể giải thích và chạy nhanh là mục tiêu đáng theo đuổi.

## 08 — Scientific Contribution

### Claim trung tâm và vai trò của blur/sharpen

> Các kỹ thuật CV cơ bản có thể thay đổi cách mô hình sử dụng tín hiệu thị giác, qua đó giúp mô hình đưa ra quyết định chính xác hơn ngay cả khi trọng số mô hình được giữ nguyên.

Đây là một **claim về hiện tượng và cơ chế**, cần bằng chứng thực nghiệm cùng đối chiếu prior art. Blur/sharpen là lựa chọn được thúc đẩy bởi giả thuyết về mức ảnh hưởng tương đối của các vùng ảnh. Chúng là công cụ nghiên cứu, không phải đối tượng được tuyên bố là mới.

Một investigation đủ chặt có thể tạo scientific contribution trước khi có A triển khai được. Nếu xây được A hiệu quả, đó là bước biến insight thành năng lực sử dụng trên cảnh mới và có thể tạo thêm methodological contribution.

### Tri thức hiện đã có từ các thí nghiệm

1. Trong thiết lập đã thử, điều chỉnh một phần tín hiệu thị giác có thể tạo ra các cấu hình cải thiện ranking của scorer giữ nguyên trọng số.
2. Mở rộng vị trí và số patch đáng quan tâm hơn chỉ tăng số mức blur/sharpen, trong ngân sách đã khảo sát; một phần lợi ích còn tồn tại sau các kiểm soát về ngân sách và mức thay đổi pixel.
3. Có hiện tượng bổ trợ, cản trở và nhiều cấu hình gần tối ưu. Do đó, nhãn một patch riêng lẻ không mô tả đầy đủ chất lượng của cả cấu hình.
4. Đặt bài toán theo lớp mức can thiệp đã cải thiện so với một đối chứng tách classifier/regressor trong thí nghiệm ghép cặp. Nhưng khớp nhãn và cải thiện scorer vẫn là hai mục tiêu khác nhau.
5. Mask cố định là một baseline mạnh. Đây là phát hiện buộc mọi thuật toán A thích ứng theo ảnh phải được kiểm tra nghiêm túc hơn.

Dataset và quy trình đánh giá hiện có là tài sản nghiên cứu hữu ích. Quy mô lớn tự nó chưa bảo đảm đóng góp khoa học mới.

### Đóng góp phương pháp mong muốn, nếu kiểm chứng thành công

> Một phương pháp học can thiệp thị giác thưa, có xét tương tác và nhiều phương án tốt, giúp scorer giữ nguyên trọng số đánh giá trajectory tốt hơn trên cảnh mới, với chi phí thấp và có thể giải thích.

Để claim này đứng vững, cần chứng minh thành phần tương tác/cách học mục tiêu tạo lợi ích vượt các baseline đơn giản; lợi ích không chỉ do tăng ngân sách hay độ mạnh chỉnh ảnh; và kết quả chuyển sang holdout phù hợp.

Hiện chưa nên nói đã tìm được A tối ưu, đã đạt oracle trên cảnh mới, đã xác nhận lỗi “misunderstanding” duy nhất, hay đã chứng minh blur/sharpen cải thiện closed-loop nói chung.

### Nguồn kết quả của dự án

- [Dataset W&B v2: ảnh, nhãn và loader](https://wandb.ai/hust_edu_vn/cv-ad-visual-interactions/artifacts/dataset/cv-ad-a-image-patch-actions/v2).
- Oracle sensitivity: `/home/thanhpv/cv_ad_sensitivity_20261213/analysis/RESULTS_1024.json` và `RESULTS_8192.json`.
- Baseline ML lượt đầu: `/home/thanhpv/CV-AD-A-ml-baselines/SUMMARY_VI.md`.
- Classifier mức can thiệp và multi-output: `/home/thanhpv/CV-AD-A-patch-classifiers/results/` và `DIRECT_SCORER_RESULTS.json`.
- Các CI chênh lệch giữa phương pháp trong mục 5.6 được tính ghép cặp trên cùng 194 cảnh/39 recording sessions, 5.000 bootstrap session, seed 314.

Các đường dẫn máy chủ giúp truy vết số liệu; người đọc không cần mở chúng để hiểu luồng giải thích trong tài liệu.
