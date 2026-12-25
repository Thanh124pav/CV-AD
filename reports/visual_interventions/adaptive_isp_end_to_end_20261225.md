# AdaptiveISP end-to-end: RGB → quỹ đạo → PDMS

39 scene test / 3 log, ba seed CEM 2, 3, 5. Checkpoint chọn bằng validation từ lượt huấn luyện trước; không chọn lại theo kết quả end-to-end.

Mỗi phương pháp sinh mới proposals và anchor từ ảnh của chính phương pháp đó, chạy CEM 5×64 / 8 elite và chọn quỹ đạo. Đánh giá NAVSIM-v2 raw single-stage PDMS với log-replay traffic, human filter tắt. Đây chưa phải EPDMS hoặc mô phỏng lái xe closed-loop nhiều bước.

| Phương pháp | PDMS ×100 ↑ | Δ so với ảnh gốc | CI95 theo log | Tỷ lệ invalid ↓ | RGB→quỹ đạo median / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| original | 92.454 | +0.000 | [+0.000, +0.000] | 0.00% | 78.20 / 84.78 |
| global_accuracy | 92.427 | -0.027 | [-3.953, +2.840] | 0.00% | 86.75 / 94.66 |
| per_camera_efficiency | 91.105 | -1.349 | [-3.288, +0.114] | 0.00% | 85.47 / 93.37 |

CI dùng paired bootstrap 4.000 lần theo log, sau khi lấy trung bình ba seed trong từng scene. Ba log quá ít để khẳng định khả năng tổng quát hóa.

Độ trễ batch 1, model đã warmup, đầu vào RGB sẵn trên GPU, gồm ISP/normalization, sinh quỹ đạo/chấm điểm, CEM, vote và copy quỹ đạo về CPU. Không gồm đọc JPEG/log offline hoặc thời gian mô phỏng oracle. Các thành phần độ trễ và thời gian đọc dữ liệu được lưu trong timings.jsonl.

VRAM trong GPU phase gồm allocator cache tái sử dụng, được theo dõi mỗi 5 giây. CPU oracle chạy sau khi GPU phase kết thúc.

Chi tiết: results.json, protocol.json, baseline_replay.json, predictions_frozen.json, outcome_opening.json, gpu_samples.jsonl và memory.json.

## Kết luận từ lượt chạy

Chưa có bằng chứng lợi ích end-to-end từ hai checkpoint ISP đã thử. Global accuracy gần baseline (−0.027 điểm PDMS), với CI95 theo log [−3.953, +2.840] điểm, đồng thời tăng độ trễ trung vị 10.93%. Per-camera efficiency giảm 1.349 điểm PDMS và tăng độ trễ trung vị 9.30%. Khoảng tin cậy của cả hai chênh lệch đều chứa 0; ba log hạn chế độ chắc chắn. Không suy diễn giảm regret trên candidate bank thành tăng chất lượng planner.

Baseline seed 2 tái lập đúng tuyệt đối native proposals, anchor và quỹ đạo được chọn ở cả 39 scene. Đã kiểm tra đủ 351 quỹ đạo, PDMS hữu hạn trong [0, 1], hash checkpoint và ba phép đối chiếu pdm_score chính thức cho từng scene.

Mọi quỹ đạo được chấm đều không bị zero multiplier trong tập này; điều này không chứng minh an toàn ngoài tập đánh giá.

GPU phase giữ mẫu VRAM sau dự trữ trong 92.21–92.54%, gồm cache allocator; không có mẫu dưới 80% sau dự trữ. Sau GPU phase, tiến trình GPU thoát và oracle chạy trên CPU. Lượt chạy hoàn tất 13:25:36–13:26:34 UTC ngày 2026-12-25.

Độ trễ khoảng 106–107 ms trong lượt một giờ trước đo pipeline khác (xử lý ảnh rồi chấm toàn bộ candidate bank). Benchmark này đo sinh mới native proposals và CEM; không so sánh trực tiếp hai giá trị độ trễ giữa hai lượt.

[Kết quả đầy đủ](../../runs/adaptive_isp_e2e_20261225/results.json) · [Giao thức](../../runs/adaptive_isp_e2e_20261225/protocol.json) · [Kiểm tra toàn vẹn](../../runs/adaptive_isp_e2e_20261225/integrity.json)
