# CV diagnostics: convergence và tracking
Cập nhật UTC 2026-12-09 13:15:16

Test cũ chỉ có 3 log, exploratory. Checkpoint chọn theo validation regret; mọi seed đều được giữ.

## Optimization budget thực sự
Hoàn thành 12/12 cấu hình. Cùng head128/pair loss/LR/seed; patience=1000, nên không early stop trước budget. Cấu hình chưa chạy đủ epochs bị loại khỏi bảng so sánh.

| Decoder depth | Epochs | Seeds | Train regret (pp) | Val OOC (%) | Val regret (pp) | Test OOC (%) | Test regret (pp) |
|---|---:|---|---:|---:|---:|---:|---:|
| 1 | 160 | [2, 3, 5] | 2.88 | 72.48 | 10.69 | 76.42 | 8.88 |
| 1 | 480 | [2, 3, 5] | 2.88 | 72.48 | 10.69 | 76.42 | 8.88 |
| 4 | 160 | [2, 3, 5] | 2.39 | 77.44 | 8.03 | 81.07 | 6.02 |
| 4 | 480 | [2, 3, 5] | 2.39 | 77.44 | 8.03 | 81.07 | 6.02 |
Depth 1, val, seeds=[2, 3, 5]: 480−160 epochs: Δ OOC +0.00 pp; Δ regret +0.00 pp; regret log CI [0.0, 0.0].
Depth 1, test, seeds=[2, 3, 5]: 480−160 epochs: Δ OOC +0.00 pp; Δ regret +0.00 pp; regret log CI [0.0, 0.0].
Depth 4, val, seeds=[2, 3, 5]: 480−160 epochs: Δ OOC +0.00 pp; Δ regret +0.00 pp; regret log CI [0.0, 0.0].
Depth 4, test, seeds=[2, 3, 5]: 480−160 epochs: Δ OOC +0.00 pp; Δ regret +0.00 pp; regret log CI [0.0, 0.0].

Thêm epochs chỉ kiểm tra optimization budget trong kiến trúc và LR này. Không cải thiện với budget lớn chưa loại trừ mọi khả năng tối ưu khác.

## Detector-seeded visual tracking
Faster R-CNN seeds → KLT backward qua 3 bước (0.5/1.0/1.5s), forward/backward check, RANSAC similarity hoặc median-translation fallback. GT track dùng riêng để chấm. Control giữ nguyên box hiện tại trong ảnh quá khứ; track thất bại được tính IoU=0. Box GT là amodal, không phải visible-box MOT ground truth.

| Split | History | Track valid | IoU (scene mean) | Δ IoU vs hold | GT IoU≥0.5 |
|---|---:|---:|---:|---:|
| train | 0.5s | 0.702 | 0.530 | 0.110 | 0.711 |
| train | 1.0s | 0.581 | 0.477 | 0.167 | 0.615 |
| train | 1.5s | 0.504 | 0.452 | 0.196 | 0.585 |
| val | 0.5s | 0.651 | 0.526 | 0.084 | 0.675 |
| val | 1.0s | 0.494 | 0.413 | 0.087 | 0.529 |
| val | 1.5s | 0.437 | 0.370 | 0.102 | 0.436 |
| test | 0.5s | 0.639 | 0.479 | 0.092 | 0.633 |
| test | 1.0s | 0.525 | 0.442 | 0.133 | 0.567 |
| test | 1.5s | 0.458 | 0.415 | 0.154 | 0.522 |

Tổng propagated rows 16005; có projected GT match để chấm 4424. Khả năng sống của keypoints không đồng nghĩa track đúng object. GT-matched subset có selection bias về detection/localization; không gọi các số này là HOTA/IDF1.

Chi tiết theo kích thước box ở klt_tracking_strata.json. Motion nhỏ/box ít texture, occlusion và amodal localization là các nguyên nhân cần xét khi flow readout không cải thiện top-1; association này chưa phải chứng minh nhân quả cho ranking.
