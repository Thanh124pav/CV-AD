# Top5 feature thị giác ảnh hưởng scoring như thế nào?

Đã kiểm tra 26 cảnh từ 26 log khác nhau. Feature ở đây là vùng ảnh56×56 pixel; không tự gọi là object ngữ nghĩa. Mỗi vùng nhỏ hơn khoảng41 lần về diện tích so với vùng cũ2×3/camera. Có kiểm tra thêm cửa sổ28×28 quanh cùng tâm.

## Cách xác định top5

Gradient của score margin, risk và quality đề xuất vị trí; thêm Canny, vùng phủ đều ảnh và vùng ngẫu nhiên. Từng ứng viên được đo trực tiếp bằng blur/sharpen±0.5; xếp hạng theo mức thay đổi chênh lệch score trên tối đa8 trajectory khác nhau về hình học. Chọn5 cửa sổ không chồng lấn. Đây là top5 trong tập vị trí được tìm kiếm, chưa phải brute-force toàn bộ pixel.

F1..F5 là hạng trong từng cảnh; F1 ở cảnh này có thể là mép đường, ở cảnh khác là chi tiết xe hoặc ngữ cảnh khác. Không coi chúng là5 object chung giữa các scene.

## Tác động riêng của từng feature

Bảng dùng mức blur mạnh1.0 chưa dùng khi chọn top5. Response là RMS thay đổi score tương đối giữa các trajectory / clean score std; có báo raw score units trong features.csv. Δconfidence là trung bình tuyệt đối trên các trajectory đa dạng đã cố định.

Feature | response | ΔNOC tuyệt đối (điểm %) | ΔDAC tuyệt đối (điểm %) | ΔDDC tuyệt đối (điểm %) | đổi top1 | đường lệch ADE≥0.5m
---|---:|---:|---:|---:|---:|---:
F1 | 0.5931 | 0.0856 | 0.1189 | 0.2966 | 11/26 | 5/26
F2 | 0.4170 | 0.0548 | 0.0574 | 0.1463 | 11/26 | 6/26
F3 | 0.3739 | 0.0583 | 0.0824 | 0.1649 | 11/26 | 5/26
F4 | 0.3336 | 0.0474 | 0.0831 | 0.2412 | 10/26 | 3/26
F5 | 0.3896 | 0.0536 | 0.0472 | 0.1156 | 9/26 | 2/26

## Đối chứng

Mỗi mức dưới đây là trung bình response của5 patch/cảnh rồi bootstrap theo log; không coi5 patch là5 mẫu độc lập.
{
  "high": {
    "mean": 0.4214420460434932,
    "ci95": [
      0.2818277940106649,
      0.5922180988591126
    ],
    "n": 26
  },
  "low": {
    "mean": 0.000635615497957078,
    "ci95": [
      0.0004180332608507285,
      0.0008889494131603189
    ],
    "n": 26
  },
  "random": {
    "mean": 0.1286412925606258,
    "ci95": [
      0.0890914094756634,
      0.17567940238238813
    ],
    "n": 26
  }
}

Chênh lệch tương tác trung bình10 cặp top5 so với10 cặp random5 (blur0.5):
{
  "mean": 0.07544232141147156,
  "ci95": [
    0.046738646096730806,
    0.11141898125267267
  ],
  "n": 26
}

## Tương quan và tương tác là hai câu hỏi khác nhau

- Correlation dương: hai feature làm score của các trajectory thay đổi cùng chiều. Âm: có xu hướng ưu tiên các trajectory đối lập. Gần0: kiểu tác động khác nhau hoặc quá yếu. Báo riêng toàn bank và8 trajectory đa dạng; tương quan trên toàn bank có thể bị các đường rất xấu chi phối.
- Interaction: tác động khi đổi cả hai có khác tổng tác động riêng không? Đã chạy đủ32 tổ hợp của5 feature, ở hai mức blur0.5 và1.0. Các cửa sổ không chồng lấn pixel nên tương tác đầu vào không đến từ hai mask sửa cùng pixel. Đo cả logits trước sigmoid để tách khỏi phi tuyến xác suất.

![Correlation và interaction](../../runs/cv_deep_20261209/top5_visual_features_20261211/figures/correlation_interaction.png)

Tỷ lệ cặp thuận/nghịch được tính trong từng cảnh trước khi gộp, tránh lấy trung bình r làm mất cấu trúc. RESULTS.json có mean |r|, tỷ lệ r≥0.7, r≤−0.7, |r|≤0.3, và số chiều hiệu ứng từ SVD của5 vector tác động đã chuẩn hóa độ lớn.

Mỗi cặp có CI95% bootstrap theo log trong RESULTS.json. Ma trận trung bình không thay thế xem từng scene: tương tác cùng/đối chiều có thể bị triệt tiêu khi gộp.

## Mức blur/sắc liên hệ với scoring thế nào?

dose_response.csv lưu đủ7 mức từ blur mạnh−1 tới sharpen+1, score margin và NOC/DAC/DDC của trajectory ban đầu. Hình từng scene cho thấy đường đáp ứng có tuyến tính, bão hòa hay đổi chiều. RESULTS.json báo Spearman theo từng feature/cảnh và min/max tác động có điều kiện qua16 context của4 feature còn lại.

Attribution Shapley của5 feature được tính chính xác từ32 tổ hợp; tổng contribution bằng thay đổi khi can thiệp cả5. Đây là attribution của can thiệp trong model, không phải mức nguy hiểm thật của object.

## Dữ liệu để xem tiếp

[features.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/features.csv): mức ảnh hưởng từng feature. [pairs.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/pairs.csv): tương quan và tương tác từng cặp. [dose_response.csv](../../runs/cv_deep_20261209/top5_visual_features_20261211/dose_response.csv): mức can thiệp và confidence/score. Full scores/logits và tọa độ ở thư mục scenes.

## Ví dụ cụ thể để đọc ma trận

Ở cảnh013e20b576b25d55: F1 nằm ở đèn phanh xe trước; F2 ở nhóm người phía bên phải; F3 ở đầu xe trắng bên trái; F4 ở vùng ranh giới các xe; F5 ở đèn hậu xe trước. Tương quan score-effect trên8 trajectory đa dạng: F1–F2=-0.973, F1–F3=+0.971, F2–F5=+0.996. Đây là kết quả của cảnh minh họa đã chọn theo thứ tự token, không phải định luật chung giữa các loại object.

F1–F2 có conditional interaction RMS khoảng0.427 lần clean score std. Tức là tác động của cặp này phụ thuộc các feature khác; cộng hai tác động riêng không tái tạo đầy đủ thay đổi score. Nhãn object ở đây là diễn giải từ ảnh, không phải GT ngữ nghĩa dùng khi tìm feature.

## Các cảnh minh họa

![013e20b576b25d55](../../runs/cv_deep_20261209/top5_visual_features_20261211/figures/013e20b576b25d55.png)

![3283779184b85c5c](../../runs/cv_deep_20261209/top5_visual_features_20261211/figures/3283779184b85c5c.png)

![3afb3fe41b9552b6](../../runs/cv_deep_20261209/top5_visual_features_20261211/figures/3afb3fe41b9552b6.png)

## Giới hạn

Không dùng oracle để chọn patch; oracle chỉ phục vụ đánh giá hồi cứu.26 log đã dùng trong các nghiên cứu trước, không phải holdout mới. Candidate shortlist có thể bỏ sót feature ngoài gradient/Canny/coverage/random. Doses dùng khi discovery không phải test độc lập; ±0.25/±1, sigma7 và28×28 kiểm tra độ ổn định qua can thiệp. Sharpen không bổ sung thông tin thật. Scoring cố định bank chưa phải closed-loop.
