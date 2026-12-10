# Tách lỗi feature, head và co-adaptation
UTC: 2026-12-09 09:31:11

Old splits exploratory. Adapter checkpoint chọn theo validation regret trước khi cache. Cache phải replay source joint-head scores. Cùng feature cache cho 2×2 swap và mọi refit. Swap giữa hai mô hình có distribution shift, nên không đủ để kết luận head nào kém nếu đứng riêng.

Completed frozen-head refits: 36/36; completed adapter-seed swaps: 3/3.

## Hoán đổi feature × head
Các hàng dùng head inference float32 để giữ cùng precision; diagonal là control cho refit. Mỗi seed được trung bình trong scene trước bootstrap.

| Split | Feature | Head | Adapter seeds | OOC (%) | Regret (pp) | Zero (%) |
|---|---|---|---|---:|---:|---:|
| val | lora | lora | [2, 3, 5] | 75.08 | 9.57 | 10.34 |
| val | lora | lora_matching | [2, 3, 5] | 74.65 | 13.47 | 12.64 |
| val | lora_matching | lora | [2, 3, 5] | 75.57 | 13.47 | 13.79 |
| val | lora_matching | lora_matching | [2, 3, 5] | 74.96 | 9.48 | 10.34 |
| test | lora | lora | [2, 3, 5] | 81.39 | 5.70 | 2.56 |
| test | lora | lora_matching | [2, 3, 5] | 81.10 | 5.13 | 2.56 |
| test | lora_matching | lora | [2, 3, 5] | 81.76 | 5.12 | 2.56 |
| test | lora_matching | lora_matching | [2, 3, 5] | 81.19 | 5.88 | 3.42 |

## Cùng readout procedure, matching features so với plain features
Cùng Head128/loss/LR/split; adapter seed và refit seed đều được ghép. Checkpoint chọn theo validation regret. CI dưới đây là uncertainty theo scene/log, chưa bao gồm training-seed uncertainty.

| Objective | Split | Adapter seeds | Matched seed pairs | Δ OOC (pp) | Δ Regret (pp) | Regret log CI (pp) |
|---|---|---|---:|---:|---:|---|
| pair | train | [2, 3, 5] | 9 | 0.67 | -0.17 | [-0.48, -0.02] |
| pair | val | [2, 3, 5] | 9 | 0.75 | -0.91 | [-1.63, 0.7] |
| pair | test | [2, 3, 5] | 9 | -0.42 | -0.61 | [-5.28, 0.09] |
| hardtop | train | [2, 3, 5] | 9 | 0.80 | -0.35 | [-0.72, -0.09] |
| hardtop | val | [2, 3, 5] | 9 | 0.48 | -0.88 | [-2.15, 1.95] |
| hardtop | test | [2, 3, 5] | 9 | -0.76 | -0.76 | [-3.89, -0.02] |

## Cách phân biệt nguyên nhân
- Refit trên feature cố định sửa ranking: thông tin hữu ích còn recoverable ở scorer features; head/optimization/co-adaptation cần xem xét.
- Matching features chỉ cải thiện CV probes nhưng không cải thiện cùng readout: auxiliary identity objective có thể không cung cấp đúng thông tin trajectory quality.
- Chỉ cross-head swap kém: có thể do distribution shift, không tự kết luận backbone/head kém.
- Refit khác joint training về batch size, optimization budget và feature stationarity. Đây là phép thử recoverability sau training, không phải so sánh budget ngang bằng với joint training.
- Không promote theo test. Các refit đủ điều kiện được chọn bằng validation và xác nhận cùng các family khác lúc 13:05 UTC.
