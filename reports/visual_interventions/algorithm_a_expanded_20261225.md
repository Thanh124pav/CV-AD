# Algorithm A — dữ liệu mở rộng và kiểm chứng top-1 / end-to-end

Đã huấn luyện và chọn **gbdt_regression**, alpha=0.2. A học chấm lại quỹ đạo từ đầu ra thị giác của DrivoR và động học; các biến thể visual còn dùng DINOv2 và vùng ảnh chiếu theo quỹ đạo. Không có oracle hay ROI teacher trong đầu vào khi triển khai.

**Dữ liệu:** 623 train / 194 validation / 150 source-test, tương ứng 88 / 39 / 25 recording session không giao nhau. Ảnh và split lấy từ artifact W&B v2; nhãn trajectory PDMS lấy từ bank/oracle local tương ứng. Artifact chứa 900 scene và 1,48 triệu cấu hình chỉnh ảnh; đây không phải 1,48 triệu ảnh độc lập. A này học trực tiếp mục tiêu quỹ đạo, không phải bản mimic cấu hình chỉnh ảnh ISP.

**Chọn mô hình:** hai LightGBM, bốn neural (hai seed cho mỗi nhóm) và hai ensemble được so sánh bằng validation. Các ứng viên cuối chạy CEM mới trên 194 scene validation × ba seed. Chọn PDMS lớn nhất với invalid không tăng, rồi đóng băng config/model trước khi mở source-test.

| Chỉ số trên 150 source-test | Original | A |
|---|---:|---:|
| Top-1 PDMS trong bank ×100 ↑ | 88.9123 | 88.9992 |
| Top-1 khớp oracle trong bank % ↑ | 38.0000 | 44.0000 |
| Top-1 cách oracle ≤1 điểm PDMS % ↑ | 41.3333 | 46.6667 |
| Regret trong bank ↓ | 0.0848 | 0.0839 |
| Quality pairwise ranking % ↑ | 59.0180 | 61.9453 |
| Native pairwise ranking % ↑ | 66.6438 | 68.7789 |
| Invalid trong bank % ↓ | 4.0000 | 4.6667 |
| End-to-end PDMS ×100 ↑ | 88.6634 | 88.5640 |
| End-to-end invalid % ↓ | 3.7778 | 4.8889 |
| RGB→quỹ đạo median ms ↓ | 90.3186 | 115.2560 |
| RGB→quỹ đạo p95 ms ↓ | 98.4366 | 128.4094 |

**End-to-end:** Δ=-0.0995 điểm PDMS, CI95 theo recording session [-1.8144, +1.1376].
**Top-1 trong bank:** Δ=+0.0869 điểm PDMS, CI95 [-1.4381, +1.1995].

Ba seed CEM 2/3/5 được lấy trung bình trong mỗi scene, rồi bootstrap 4.000 lần theo recording session. Các candidate đồng hạng oracle được tính là hit. Pairwise accuracy bỏ oracle ties và bỏ scene không có cặp phân biệt; số scene có metric xác định được ghi trong test_bank_uncertainty.json.

**Phạm vi end-to-end:** ảnh camera hiện tại → frozen backbone / native generator → A chọn native anchor → CEM 5×64, 8 elite → symmetric vote → mô phỏng NAVSIM-v2 raw single-stage PDMS, log-replay traffic, human filter tắt. Chưa phải multi-step closed-loop hoặc EPDMS. Cohort source-test đã được dùng trong nghiên cứu lịch sử; lượt huấn luyện/chọn A này không dùng các outcome đó.

**Độ trễ:** batch 1, đầu vào camera chuẩn hóa sẵn trên GPU tới quỹ đạo copy về CPU, gồm backbone/generator, A, CEM và vote. Không gồm đọc JPEG/log và oracle simulation. Các tác vụ GPU có sẵn vẫn được giữ nguyên; đây là latency trên GPU dùng chung, không phải benchmark GPU độc quyền. Không so sánh trực tiếp với latency của lượt ISP trước.

**VRAM:** occupancy gồm allocator cache tái sử dụng và các tác vụ có sẵn. Log đo mỗi 5 giây, chi tiết trong integrity.json. Không đồng nhất occupancy với dung lượng tensor của A.

**Kiểm tra:** 900 quỹ đạo E2E, 450 phép đối chiếu official pdm_score trực tiếp, hash model/config/prediction khớp; baseline seed2 tái lập với sai số lớn nhất 0.045331955.

[Kết quả đầy đủ](../../runs/algorithm_a_20261225/FINAL_RESULTS.json) · [Config A](../../runs/algorithm_a_20261225/final_config.json) · [Kiểm tra toàn vẹn](../../runs/algorithm_a_20261225/integrity.json) · [CI ranking](../../runs/algorithm_a_20261225/test_bank_uncertainty.json)
