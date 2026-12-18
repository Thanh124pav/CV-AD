# Top5 feature: mức ảnh hưởng và mối quan hệ giữa chúng

**Đã chạy 26 cảnh từ 26 log khác nhau**, tìm top5 vùng56×56 pixel bằng can thiệp ảnh trực tiếp và kiểm tra lại ở28×28. So với vùng cũ2×3/camera, diện tích mỗi vùng giảm khoảng41 lần. Các feature là vùng cục bộ, chưa phải5 loại object được định nghĩa sẵn.

## 1. Top5 tác động lên scoring bao nhiêu?

Bảng dưới đo khi làm mờ mạnh từng feature riêng, ở mức chưa dùng để chọn top5. Độ dịch score đo trên8 trajectory khác nhau về hình học: RMS thay đổi tương đối / độ lệch chuẩn score gốc. Ví dụ0.59 nghĩa là thay đổi tương đương0.59 lần độ phân tán score ban đầu.

Feature | độ dịch score chuẩn hóa | đổi index top1 | đường được chọn lệch ADE≥0.5m
---|---:|---:|---:
F1 | 0.593 | 11/26 | 5/26
F2 | 0.417 | 11/26 | 6/26
F3 | 0.374 | 11/26 | 5/26
F4 | 0.334 | 10/26 | 3/26
F5 | 0.390 | 9/26 | 2/26

Trung bình5 feature: **0.421**, so với5 vùng random **0.129** và5 vùng low **0.000636**. Top5 có tác động khoảng3.28 lần random. Đơn vị độc lập để bootstrap là log, không phải số trajectory hay số pixel.

F1..F5 xếp bằng phép thử±0.5; bảng kiểm tra ở−1.0. Vì đáp ứng phi tuyến nên F5 có thể vượt F4 ở liều mới. Bảng confidence NOC/DAC/DDC và raw score units trong [báo cáo đầy đủ](top5_visual_features_study.md).

## 2. Hai feature có thể đẩy scoring cùng chiều hoặc ngược chiều

Correlation là Pearson giữa hai vector Δscore trên cùng tập trajectory cố định, sau khi làm mờ từng feature riêng. r dương: thường tăng/giảm điểm cùng các trajectory. r âm: thường ưu tiên trajectory theo hai hướng đối lập. Đây không phải tương quan intensity ảnh.

Tính riêng10 cặp trong mỗi cảnh rồi gộp theo log: **34.2%** cặp có r≥0.7, **29.6%** có r≤−0.7, **10.8%** có |r|≤0.3. Trung bình |r|=0.719.

Không lấy r trung bình giữa các scene để kết luận hai feature không liên quan: F1/F2 là hạng cục bộ, có thể là những chi tiết khác nhau ở scene khác, và dấu tác động có thể đổi.

Ví dụ một cảnh cụ thể, chọn theo thứ tự token:

Feature | vùng ảnh nhìn thấy
---|---
F1 | đèn phanh xe bán tải phía trước
F2 | nhóm người ở bên phải
F3 | đầu xe trắng bên trái
F4 | vùng ranh giới giữa các xe
F5 | đèn hậu xe bán tải phía trước

Feature | F1 | F2 | F3 | F4 | F5
---|---:|---:|---:|---:|---:
F1 | +1.000 | -0.973 | +0.971 | -0.148 | -0.982
F2 | -0.973 | +1.000 | -0.998 | +0.143 | +0.996
F3 | +0.971 | -0.998 | +1.000 | -0.079 | -0.994
F4 | -0.148 | +0.143 | -0.079 | +1.000 | +0.162
F5 | -0.982 | +0.996 | -0.994 | +0.162 | +1.000

Tên vùng là diễn giải từ ảnh minh họa; không dùng nhãn object để chọn patch. Hai patch cùng một object vẫn có thể là hai pattern cục bộ khác nhau; không coi chúng là hai object độc lập.

![Top5 tại một cảnh và đáp ứng score](../../runs/cv_deep_20261209/top5_visual_features_20261211/figures/013e20b576b25d55.png)

## 3. Tương tác có thay đổi tác động của feature không?

Có. Đã chạy đủ32 tổ hợp blur của5 vùng, tại hai mức0.5 và1.0. Vùng không chồng lấn pixel. Tác động A trong contextB được đo trực tiếp bằng chênh lệch score giữa context có và không có A.

- Blur mức0.5: **16/26 cảnh** có ít nhất một feature đổi dấu tác động lên margin top1/top2 khi thay đổi tổ hợp các feature còn lại.
- Blur mức1.0: **23/26 cảnh**.

Margin dùng trajectory đứng đầu ảnh gốc và trajectory đứng kế tiếp có hình học khác biệt; có kiểm tra ảnh hưởng trên toàn bank trong CSV. Đổi dấu margin không tự đồng nghĩa lựa chọn tốt hơn theo ground truth.

Tương tác trung bình của các cặp top5 cao hơn random5 **0.075** đơn vị score std, CI95%[0.047,0.111]. Interaction được đo cả ở logits trước sigmoid; không chỉ là hiệu ứng chuyển sang xác suất.

## 4. Đây không phải5 núm chỉnh độc lập

SVD của5 vector Δscore đã chuẩn hóa độ lớn cho thấy một hướng chung giải thích trung bình **77.8%** biến thiên; số chiều hiệu dụng khoảng **1.57/5**. Nghĩa là5 vùng khác nhau thường cùng tác động lên một số ít hướng ưu tiên trajectory, với dấu hoặc cường độ khác nhau.

Đây là cấu trúc tác động của5 perturbation đang đo, không phải chứng minh toàn bộ model có latent rank thấp hoặc thiếu hiểu biết thị giác. Kết quả gợi ý nên mô hình hóa cả hướng tác động và interaction, thay vì chỉ gán một importance score độc lập cho mỗi vùng.

## 5. Mờ/sắc không phải một trục đơn điệu

Ở khoảng **40.8%** feature/cảnh, blur mạnh và sharpen mạnh cùng đẩy margin về một phía so với ảnh gốc. Vì vậy “tăng độ rõ thì tăng confidence/ưu tiên trajectory” không phải quan hệ tuyến tính chung. Đường đáp ứng từng feature có trong hình và dose_response.csv.

## 6. Kiểm tra CV để tránh hiểu nhầm tác động do độ sáng

Gaussian thông thường cho response trung bình0.42144; Gaussian đã loại dịch RGB trung bình trước clipping cho **0.42143**, gần như giữ nguyên tác động. Điều này không phù hợp với cách giải thích đơn giản rằng mọi tác động chỉ đến từ dịch mức sáng trung bình.

Bilateral response **0.16905**; blur25% pixel có Sobel cao **0.21168**, Sobel thấp **0.11794**. Các can thiệp này chưa khớp năng lượng pixel nên không dùng để kết luận cạnh hay texture là nguyên nhân duy nhất. [Chi tiết CV controls](../../runs/cv_deep_20261209/top5_visual_features_20261211/CV_CONTROLS_REPORT.md).

## Dữ liệu để làm bước tiếp

[features.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/features.csv): top5 từng cảnh, ảnh hưởng, confidence, tọa độ và28/56px. [pairs.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/pairs.csv):10 cặp/cảnh, correlation và interaction hai mức blur. [dose_response.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/dose_response.csv):7 mức từ blur tới sharpen, score margin và NOC/DAC/DDC. Thư mụcfigures có ảnh của cả26 cảnh.

Giới hạn: shortlist từ gradient/Canny/coverage/random có thể bỏ sót vị trí quan trọng khác; không gọi top5 là optimum toàn ảnh.26 log được tái sử dụng từ nghiên cứu trước; đây là phân tích chẩn đoán, không phải tập holdout mới. Không dùng ground truth để chọn vùng. Toàn bộ trajectory và trọng số giữ nguyên.
