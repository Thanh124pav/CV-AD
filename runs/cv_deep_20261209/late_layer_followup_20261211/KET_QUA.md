# Vòng tiếp theo: lặp layer có gate và khuếch đại patch sau LayerNorm

Hai phương án kiểm tra độc lập; original DrivoR frozen, bank/context577 giữ nguyên. Validation29scene chọn từng nhánh; test cũ39scene và replication103scene/14log. Nhãn14log đã đọc trong nghiên cứu trước nên không gọi là test mới khóa kín. Không fit model và không chọn lại theo replication.

## Cách sửa phép thử trước

- Recurrence: thêm beta×(block_l(x_l)−x_l) thay vì buộc nhận toàn bộ output lặp. Quét beta0.05/0.1/0.25/0.5/1 ở layer9–12, tách all/scene/patch; random residual cùng norm từng token và cùng phạm vi token là đối chứng.
- Patch enhancement: nhân V của selected patch sau LayerNorm, giữ Q/K và prefix V. Attention vẫn hoạt động bình thường, nên tránh việc nhân vector patch rồi bị LayerNorm xóa biên độ. Không lặp block trong nhánh này.
- Hai importance proxies: gradient V theo margin hai candidate scorer xếp đầu; projection corridor của8candidate scorer xếp đầu, không oracle. Top10/25% mỗi camera; alpha1.25/1.5/2.0; alpha0.75 là suppression control, không được chọn làm amplification. Có low-gradient, random17/29 và all-patch controls.
- Primary diagnostic chọn quality accuracy bằng validation; joint gate cần+2điểm% quality, native không giảm quá1điểm%, regret không xấu hơn. Có thể báo diagnostic best dù không qua gate, nhưng không gọi nó thành công.

## Cấu hình được chọn

- recurrence: diagnostic best `recur_patch_l12_b0.05`; joint gate: False; gated best: None.
- value: diagnostic best `value_grad_l12_a1.5_p0.25`; joint gate: True; gated best: value_grad_l12_a1.5_p0.25.

| Phương pháp | Split | Quality accuracy | OOC accuracy | Top1 regret ×100 |
|---|---|---:|---:|---:|
| clean | val | 53.68% | 67.40% | 8.79 |
| recur_patch_l12_b0.05 | val | 53.68% | 67.40% | 8.79 |
| value_grad_l12_a1.5_p0.25 | val | 56.79% | 69.29% | 7.84 |
| clean | test | 57.26% | 70.86% | 5.93 |
| recur_patch_l12_b0.05 | test | 57.26% | 70.86% | 5.93 |
| value_grad_l12_a1.5_p0.25 | test | 60.37% | 72.75% | 4.16 |
| clean | replication | 51.21% | 65.98% | 8.87 |
| recur_patch_l12_b0.05 | replication | 51.21% | 65.98% | 8.87 |
| value_grad_l12_a1.5_p0.25 | replication | 54.59% | 67.62% | 7.87 |

## Cải thiện hay làm hỏng ở đâu?

- recurrence/test: quality Δ+0.000điểm%, log CI95%[+0.000, +0.000]; regret Δ+0.000điểmPDMS, CI[+0.000, +0.000].
  - one_valid_other_not: baseline 98.20% → 98.20% (33scene).
  - both_valid_tiny_margin: baseline 56.48% → 56.48% (33scene).
  - both_valid_larger_margin: baseline 59.86% → 59.86% (33scene).
  - Scene top1 tốt hơn trên1điểmPDMS: 0/39; xấu hơn trên1điểm: 0/39. Không đánh đồng pair gain với cải thiện mọi scene.
- recurrence/replication: quality Δ+0.000điểm%, log CI95%[+0.000, +0.000]; regret Δ+0.000điểmPDMS, CI[+0.000, +0.000].
  - one_valid_other_not: baseline 91.29% → 91.29% (89scene).
  - both_valid_tiny_margin: baseline 48.78% → 48.78% (86scene).
  - both_valid_larger_margin: baseline 54.31% → 54.31% (94scene).
  - Scene top1 tốt hơn trên1điểmPDMS: 0/103; xấu hơn trên1điểm: 0/103. Không đánh đồng pair gain với cải thiện mọi scene.
- value/test: quality Δ+3.108điểm%, log CI95%[+1.829, +3.817]; regret Δ-1.770điểmPDMS, CI[-4.298, -0.070].
  - one_valid_other_not: baseline 98.20% → 97.71% (33scene).
  - both_valid_tiny_margin: baseline 56.48% → 61.26% (33scene).
  - both_valid_larger_margin: baseline 59.86% → 62.39% (33scene).
  - Scene top1 tốt hơn trên1điểmPDMS: 18/39; xấu hơn trên1điểm: 0/39. Không đánh đồng pair gain với cải thiện mọi scene.
- value/replication: quality Δ+3.377điểm%, log CI95%[+2.694, +3.918]; regret Δ-1.001điểmPDMS, CI[-1.466, -0.519].
  - one_valid_other_not: baseline 91.29% → 90.31% (89scene).
  - both_valid_tiny_margin: baseline 48.78% → 51.41% (86scene).
  - both_valid_larger_margin: baseline 54.31% → 58.89% (94scene).
  - Scene top1 tốt hơn trên1điểmPDMS: 25/103; xấu hơn trên1điểm: 0/103. Không đánh đồng pair gain với cải thiện mọi scene.

## Đường truyền tín hiệu

- V gain layer9, alpha2/top25%: mean max score change=42.363008.
- V gain layer10, alpha2/top25%: mean max score change=38.765119.
- V gain layer11, alpha2/top25%: mean max score change=44.012372.
- V gain layer12, alpha2/top25%: mean max score change=24.839164.

So với scalar amplification sau layer12 ở vòng trước có score delta0, V edit trước attention có đường truyền trực tiếp đến scene tokens. Điều này xác nhận phép can thiệp mới còn hiệu lực; không tự chứng minh ranking sẽ tốt hơn. Các invariant beta0/alpha1 và clean replay đều được assert khi chạy.

Gradient saliency dựa trên quyết định hiện tại nên có thể nhấn mạnh quyết định vốn sai; geometry cũng là proxy. Random-control deltas nằm trong paired.json/REPORT.md. Nếu critical không hơn random hoặc regret tăng, không quy thành “thiếu thông tin ảnh”; xem lại target importance và cách tổng hợp điểm.

Từng case được lưu trong CASES.json: top1 cũ/mới, validity, oracle regret và margin hai candidate được scorer xếp đầu. STRATA.json tách feasibility, quality và margin; TRANSPORT.json kiểm tra can thiệp có truyền tới scorer. Các nhóm này là retrospective diagnostics, không dùng oracle để tạo mask hay chọn cấu hình.

![Depth/dose curves](figures/depth_dose_curves.png)

Giới hạn: frozen checkpoint; các cohort đã từng được phân tích; test cũ chỉ3log; uncertainty bootstrap trên log, không xem từng candidate pair độc lập. Raw single-stage PDMS, không EPDMS/real-world safety benchmark.
