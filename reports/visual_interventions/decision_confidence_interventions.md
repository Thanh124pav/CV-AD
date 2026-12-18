# Khi làm mờ/làm sắc vùng ảnh, scorer thay đổi confidence và quyết định thế nào?

Đã chạy **26 cảnh từ 26 log khác nhau**, tổng **2452 lần đánh giá ảnh** qua scorer trên toàn bộ trajectory bank của từng cảnh. Đây là các log đã có trong nghiên cứu trước, không phải tập holdout mới. Mỗi cảnh chỉ dùng ảnh hiện tại ở 4 camera; ego và trajectory giữ nguyên.

## Kết luận dễ hiểu

**Model phụ thuộc mạnh vào một số vùng ảnh, trong khi nhiều vùng khác gần như không ảnh hưởng. Vai trò của một vùng có thể thay đổi khi vùng khác được làm mờ/làm sắc. Tuy nhiên, làm sắc vùng quan trọng chưa giúp scorer phân biệt trajectory tốt với trajectory tốt hơn một cách đáng tin cậy.**

Thí nghiệm ủng hộ phần “tín hiệu thị giác ảnh hưởng confidence và quyết định” trong giả thuyết. Nó chưa chứng minh hiểu sai thị giác là nguyên nhân duy nhất của confidence sai: lỗi vẫn có thể nằm ở cách backbone biểu diễn ảnh, attention kết hợp ảnh–trajectory, hoặc output head.

## Cách đo decision-making potential

Mỗi camera chia 2×3 vùng. Từng vùng được làm mờ/làm sắc nhẹ bằng Gaussian blur sigma=3 và unsharp mask; mask có biên mềm. Potential là mức thay đổi khoảng cách score giữa top8 trajectory và trajectory đứng đầu lúc chưa can thiệp. Chọn vùng high/low từ mức ±0.5; kiểm tra lại ở ±0.25, ±1 và sigma=7. Vùng random có cùng kích thước, chọn bằng seed cố định. Không dùng ground truth để chọn vùng.

Đây là kiểm tra độ ổn định qua mức can thiệp, chưa phải kiểm định độc lập của thuật toán localization. Mọi giá trị p/CI qua nhiều mức chỉ mang tính khám phá. Top8 cố định có thể gồm trajectory gần nhau; vì vậy báo riêng độ lệch ADE để tránh đếm đổi index là đổi hành vi lớn.

## 1. Vùng quan trọng thực sự làm thay đổi lựa chọn

Can thiệp | đổi index top1 | đường mới lệch ADE ≥0.5m | ADE trung bình (m) | thay đổi tuyệt đối DAC (điểm %)
---|---:|---:|---:|---:
Mờ mạnh vùng quan trọng | 19/26 | 11/26 | 0.610 | 0.5049
Sắc mạnh vùng quan trọng | 14/26 | 6/26 | 0.352 | 0.1325
Mờ mạnh vùng ít quan trọng | 0/26 | 0/26 | 0.000 | 0.0004
Sắc mạnh vùng ít quan trọng | 0/26 | 0/26 | 0.000 | 0.0003
Mờ mạnh vùng ngẫu nhiên | 7/26 | 2/26 | 0.081 | 0.0088
Sắc mạnh vùng ngẫu nhiên | 1/26 | 0/26 | 0.015 | 0.0041

DAC ở bảng là trung bình |Δ xác suất| trên 8 trajectory đứng đầu ban đầu. Xác suất các trajectory này thường đã gần 1, nên thay đổi xác suất nhỏ vẫn có thể đổi thứ hạng khi score sát nhau.

Vùng quan trọng nhạy hơn vùng low và random ở cả 4 mức liều chưa dùng để chọn; CI bootstrap theo log cho chênh lệch response đều trên 0. Pixel RMS khi mờ mạnh: high 0.00531, low 0.00593, random 0.00545; vì vậy kết quả không được giải thích đơn giản bằng high nhận thay đổi pixel lớn hơn.

![Liều và đáp ứng](../../runs/cv_deep_20261209/decision_confidence_interventions_20261211/figures/dose_response.png)

## 2. Confidence thay đổi không có nghĩa là thay đổi đúng

Ở 22 cảnh có cặp OOC đều hợp lệ và khác chất lượng, accuracy ranking giảm từ **61.75% → 59.39%** khi làm mờ mạnh vùng quan trọng. Làm sắc mạnh cho **61.74%**, gần như baseline; CI thay đổi bao gồm 0. Chưa có bằng chứng sharpen cải thiện ranking.

Một dấu hiệu cần chú ý: mờ mạnh vùng quan trọng có thể làm giảm confidence của đường thực sự hợp lệ, đồng thời tăng confidence của đường vi phạm. Tuy nhiên, phải xét cùng cảnh có cả hai nhóm; kết quả matched theo log:

- NOC: thay đổi độ tách confidence hợp lệ − vi phạm = -2.850 điểm %, CI95% [-8.051, +2.142], 7 log. CI này cho biết mức bằng chứng, không chỉ nhìn dấu trung bình.
- DAC: thay đổi độ tách confidence hợp lệ − vi phạm = -5.189 điểm %, CI95% [-10.294, -0.499], 16 log. CI này cho biết mức bằng chứng, không chỉ nhìn dấu trung bình.

Squared error NOC/DAC và chất lượng ranking được báo riêng; không gọi chung mọi thay đổi là cải thiện calibration. Kết quả không chứng minh ảnh gốc đã được model hiểu sai; nó cho thấy mất một số tín hiệu thị giác có thể làm khả năng phân biệt rủi ro kém đi.

## 3. Các vùng có tương tác

Đã chạy factorial: A mờ/sắc × B mờ/sắc, so với từng vùng một mình. Nonadditivity = f(A,B)−f(A,0)−f(0,B)+f(0,0). Có đo ở score margin, head logits và xác suất.

- Cặp ở hai camera khác nhau: response không cộng tính trung bình 0.1609 đơn vị clean-top8 score std. 2/104 tổ hợp có tác động A lên margin top1/top2 đảo dấu khi B thay đổi. 104 là 26 cảnh ×4 tổ hợp, không phải 104 mẫu độc lập.
- Kiểm tra bổ sung: vùng quan trọng chia thành 4 patch nhỏ hơn, feather nằm hoàn toàn bên trong từng patch; hai patch không chồng lấn pixel. Nonadditivity ảnh đầu vào tối đa 0.00e+00, nhưng response score không cộng tính trung bình 0.9716. Như vậy tương tác này phát sinh trong phép tính của model, không chỉ do hai mask cùng sửa một pixel.
- Ở cặp patch nhỏ, nonadditivity logits trung bình NOC/DAC/DDC = 0.1000/0.1118/0.0883; vì xuất hiện trước sigmoid nên không chỉ là phi tuyến chuyển logits sang xác suất.

Điều này phù hợp với ý tưởng vai trò của tín hiệu thị giác phụ thuộc nhau. Nonadditivity vẫn có thể xuất phát từ attention, normalization và các phép phi tuyến; chưa thể gọi mọi cặp tương tác là quan hệ ngữ nghĩa giữa object.

## 4. Vùng đó là gì theo khía cạnh CV?

Vùng high nằm ở camera trước 23/26, camera phải 3/26. Có 9/26 vùng high chồng lấn detection đã lưu. Đã can thiệp thêm 17 vùng object detection và 4 patch nhỏ/cảnh. Không có detection không có nghĩa không có tín hiệu quan trọng: mép đường, mặt đường và hình học scene cũng có thể ảnh hưởng scorer.

Trong 15/26 cảnh, vùng high là phần dưới giữa ảnh camera trước. Corridor-proxy trung bình ở high/low/random là 0.341/0.011/0.097, phù hợp với việc model dựa vào vùng liên quan đường đi; một số cảnh high ở phần trên ảnh nên cần phân tích semantic nhỏ hơn để kiểm tra ngữ cảnh hay tín hiệu phụ.

Kỹ thuật dùng trong vòng này: Gaussian blur đa mức, unsharp masking, mask biên mềm, object bounding-box ROI từ cache detection, chiếu corridor trajectory vào camera và thí nghiệm factorial. Không dùng tracking hoặc feature matching để sinh importance trong vòng kiểm thử ảnh tĩnh này. Object ROI và corridor chỉ mô tả vùng; không thay thế ground truth ngữ nghĩa.

## Tái lập và giới hạn

Code: experiments/cv_deep/decision_confidence_interventions.py, decision_confidence_fine.py, decision_confidence_analysis.py, decision_confidence_finalize.py. Protocol, full logits/scores, trajectory SHA256, ảnh minh họa, bootstrap CI và từng cặp nằm trong runs/cv_deep_20261209/decision_confidence_interventions_20261211/. Không sửa trọng số, không đổi candidate bank, không chạy lại generator khi can thiệp.

Các kết quả này đo policy chọn từ bank cố định. Chưa kiểm chứng CEM hoặc closed-loop rollout dưới ảnh can thiệp. Sharpen tăng tương phản chi tiết có sẵn, không phục hồi thông tin đã mất. Giới hạn 26 cảnh và nhiều phép so sánh nên các cải thiện lẻ tẻ chưa đủ để chọn một intervention làm phương pháp mới.

## Kiểm tra kỹ thuật

Số cảnh hoàn tất: 26 main + 26 fine. Sai số baseline lớn nhất 0; sai số no-op lớn nhất 0.000183 (float32 và vòng RGB normalize/denormalize), dưới ngưỡng định trước 2e-4. Các thay đổi sát mức này không được diễn giải là bằng chứng riêng. Tương tác pixel của cặp fine đo được bằng 0.
