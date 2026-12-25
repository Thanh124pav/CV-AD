# AdaptiveISP / DrivoR: thí nghiệm một giờ ngày 2026-12-25

Lượt chạy đã khởi động ngoài sandbox trên H100 80 GB của Slurm job `71471`,
PID `616237`, từ **11:04:50 đến 12:04:50 UTC**. Đây là thời gian dự kiến;
trạng thái thực tế nằm trong các tệp của lượt chạy bên dưới.

## Giải thuật và câu hỏi nghiên cứu

[AdaptiveISP, NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/cc596a803bedc7a03a87e98c77a22efe-Abstract-Conference.html)
học chọn chuỗi phép xử lý ảnh và tham số theo tác vụ phía sau. Lượt chạy này
sử dụng bản thích nghi RGB có sẵn trong CV-AD, với DrivoR đóng băng và mục tiêu
xếp hạng quỹ đạo, thay cho tác vụ phát hiện vật thể của bài gốc. Không phải đề
xuất một giải thuật hoàn toàn mới hoặc khẳng định tái lập đầy đủ bài gốc.

Mỗi scene có bốn camera, tối đa năm stage chọn từ mười phép xử lý:
exposure, white balance, color correction matrix, gamma, denoise, sharpen/blur,
tone mapping, contrast, saturation và desaturation. Actor-Critic học chọn phép;
tham số được học bằng gradient qua DrivoR. Denoise trong mã hiện tại là bộ lọc
làm trơn không gian khả vi, không phải bản tái lập đầy đủ bộ khử nhiễu bài gốc.

Hai cấu hình thăm dò xen kẽ trên cùng thứ tự scene train:

| Cấu hình | Tham số giữa camera | Phạt chi phí |
|---|---|---:|
| `global_accuracy` | Dùng chung | 0 |
| `per_camera_efficiency` | Riêng từng camera | 0.01 |

Cả kiểu tham số lẫn hệ số phạt thay đổi giữa hai cấu hình, nên so sánh này
không tách riêng ảnh hưởng nhân quả của từng thay đổi. Chi phí tương đối của
module lấy từ mã có sẵn; không phải độ trễ được đo trên H100.

## Giao thức

- Train / validation / test: 89 / 29 / 39 scene, lần lượt 7 / 2 / 3 log không giao nhau.
- Giữ nguyên candidate bank, checkpoint DrivoR và oracle PDMS đã có.
- Chọn checkpoint theo quality OOC accuracy trên validation. Test được đánh giá sau khi đóng băng checkpoint.
- OOC trong lượt chạy này là mọi candidate không native với DrivoR, không phải riêng tập common OOC.
- Theo dõi quality OOC accuracy, OOC accuracy, native accuracy, top-1 regret, selected oracle và tần suất module theo stage.
- Khoảng 55 phút huấn luyện/validation; phần ngân sách cuối đánh giá test và đo độ trễ triển khai.
- Đây là đánh giá scorer trên candidate bank, chưa phải thử nghiệm CEM mới hoặc đánh giá lái xe closed-loop.

Không diễn giải kết quả smoke test hai scene thành bằng chứng cải thiện.
Chỉ nên kết luận sau khi đọc kết quả test đầy đủ, đồng thời kiểm tra regret
và native accuracy. Bộ test chỉ có ba log; cần xác nhận trên cohort độc lập
trước khi đưa ra kết luận tổng quát.

## VRAM và thời hạn

Mục tiêu dự trữ allocator PyTorch là 92% VRAM, gồm các block cache có thể
tái sử dụng cho đồ thị huấn luyện. `nvidia-smi` đã đo khoảng 76,125 / 81,559 MiB
(93.34%) sau các bước đầu. Đây là **VRAM chiếm dụng, bao gồm cache**, không có
nghĩa là tensor đang sống chiếm 93% hoặc tải tính toán luôn đạt 100%.

Ghi mẫu GPU mỗi năm giây; trạng thái cũng ghi riêng `live_tensor_gib` và
`reserved_gib`. Cache được bổ sung sau mỗi năm vòng train. Nếu quan sát VRAM
dưới 80% liên tục tám phút, watchdog yêu cầu dừng và lưu checkpoint trước
ngưỡng mười phút. Watchdog cũng đặt giới hạn thời gian; lỗi hoặc gián đoạn
được ghi nhận thay vì coi như hoàn thành. Không đảm bảo tuyệt đối trước lỗi
node, driver hoặc tiến trình bị hệ thống kết thúc.

## Theo dõi và chạy lại

Thư mục kết quả: `runs/adaptive_isp_1h_20261225/full_1105/`.

- [Trạng thái](../../runs/adaptive_isp_1h_20261225/full_1105/status.json)
- [Giao thức đã ghi](../../runs/adaptive_isp_1h_20261225/full_1105/protocol.json)
- [Mẫu GPU](../../runs/adaptive_isp_1h_20261225/full_1105/gpu_samples.jsonl)
- [Lịch sử huấn luyện](../../runs/adaptive_isp_1h_20261225/full_1105/training.jsonl)

Mỗi cấu hình lưu `last.pt`, `best_val.pt`, `validation.json` và sau khi đánh
giá sẽ có `test.json`. Kết quả tổng hợp là `results.json`; độ trễ ở `latency.json`.
Nếu có lỗi, đọc `error.txt` cùng `status.json`.

```bash
# Chạy trên GPU đã được Slurm cấp; chọn một thư mục đầu ra chưa tồn tại.
bash scripts/run_isp_budget.sh \
  --output-dir runs/adaptive_isp_1h_20261225/another_run \
  --seconds 3600 --vram-target 0.92
```

Mã mới: [runner](../../experiments/patch_actions_cv/run_isp_budget.py) và
[shell entry](../../scripts/run_isp_budget.sh).

## Xác minh

Smoke test end-to-end một stage và năm stage đã hoàn tất trên GPU. Runner mới
đã qua kiểm tra cú pháp, preflight tệp đầu vào, tách log, gradient hữu hạn và
huấn luyện thực tế cho cả hai cấu hình. Kiểm tra cấu trúc repository đạt 4/5;
kiểm tra còn lại thất bại vì thư mục `experiments/cv_deep` đã tồn tại trước
lượt sửa này, không liên quan đến runner mới.

## Kết quả hoàn tất

Lượt chạy hoàn tất lúc **2026-12-25T12:04:50Z**, sau **3600.05 giây**; không có tệp lỗi. Hai cấu hình có lần lượt 933 và 932 bước cập nhật, checkpoint được chọn sau 617 và 718 bước bằng validation. Kết quả dưới đây là trên 39 scene test thuộc ba log, ở stage 5.

| Chỉ số | Ảnh gốc | Global accuracy | Per-camera efficiency |
|---|---:|---:|---:|
| Quality OOC accuracy (%) | 57.90 | 56.39 | 56.63 |
| OOC accuracy (%) | 67.37 | 66.41 | 66.54 |
| Native accuracy (%) | 67.89 | 65.82 | 67.12 |
| Top-1 regret (điểm PDMS, thấp hơn tốt hơn) | 5.93 | 5.35 | 6.27 |
| Selected oracle (điểm PDMS) | 92.22 | 92.79 | 91.87 |

**Diễn giải:** Global accuracy giảm regret tương đối 9.69% (5.926 xuống 5.352 điểm PDMS), nhưng quality ranking giảm 1.50 điểm phần trăm và native ranking giảm 2.08 điểm phần trăm. Per-camera efficiency kém baseline trên cả ba chỉ số này. Vì vậy chưa có cấu hình cải thiện đồng thời chất lượng xếp hạng, quyết định top-1 và bảo toàn native. Cải thiện validation của global (+1.74 điểm phần trăm quality) không chuyển thành cải thiện quality trên test; đây là dấu hiệu cần kiểm tra khả năng tổng quát hóa, chưa đủ để khẳng định nguyên nhân. Chưa có khoảng tin cậy hoặc kiểm định ý nghĩa thống kê.

**GPU:** 708 mẫu hợp lệ. Sau khi dự trữ bộ nhớ lúc 2026-12-25T11:04:56Z, các mẫu VRAM nằm trong 92.14–99.30%; không có mẫu dưới 80% sau thời điểm đó. Mẫu khởi tạo đầu tiên là 0%, sáu giây trước khi đạt ngưỡng. Occupancy bao gồm cache allocator; tải tính toán GPU trung bình các mẫu sau dự trữ là 93.06%. Giám sát kết thúc cùng lượt chạy; kết luận này chỉ áp dụng cho thời gian lượt chạy.

Độ trễ trung vị đo trên một scene train lặp lại: global 107.14 ms, per-camera 105.92 ms, gồm năm stage ISP và một lượt DrivoR; không phải benchmark toàn bộ tập test hoặc phần tăng thêm so với ảnh gốc.

[Kết quả máy đọc](../../runs/adaptive_isp_1h_20261225/full_1105/results.json) · [Độ trễ](../../runs/adaptive_isp_1h_20261225/full_1105/latency.json)

## Đánh giá end-to-end tiếp theo

Đã chạy lại toàn pipeline sinh quỹ đạo và CEM, rồi mô phỏng PDMS trên 39 scene × ba seed. Global ISP đạt 92.427 so với 92.454 điểm PDMS của ảnh gốc, kèm độ trễ trung vị tăng từ 78.20 lên 86.75 ms. Giảm regret trên candidate bank chưa chuyển thành cải thiện end-to-end. Xem [báo cáo end-to-end](adaptive_isp_end_to_end_20261225.md).
