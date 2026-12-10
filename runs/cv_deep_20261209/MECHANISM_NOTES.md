# Vì sao OOC ranking sai — diễn giải cơ chế

Cập nhật 2026-12-09 08:26 UTC. Số liệu dưới đây thuộc split cũ: 89 train / 29 val / 39 test scene, log-disjoint. Test chỉ có 3 log và đã được xem trước, nên đây là phân tích exploratory. Không dùng test để chọn cấu hình. Các phương pháp được fit trên train; checkpoint/alpha chọn trên validation. Nhãn 103 scene / 14 log mới chưa được dùng để diễn giải hay chọn phương pháp; vòng xác nhận được lên lịch lúc 13:05 UTC.

## Proposal 2: output head hay scorer?

Bằng chứng hiện tại ủng hộ một bottleneck đáng kể ở confidence/calibration/cách tổng hợp đầu ra, cùng với vấn đề utilization; chưa đủ để quy hết cho backbone.

**Can thiệp thuần công thức:** giữ nguyên backbone, decoder và cả sáu output logits; chỉ giảm strength λ của các term log-confidence NOC/DAC/DDC. λ=0.1 được chọn theo gate validation OOC/native/regret. Validation OOC tăng 62.84% → 70.04%, regret giảm 8.79 → 7.50 điểm PDMS. Đây là thay đổi ở cách dùng output, không phải học thêm feature ảnh. Trên các cặp oracle-both-fully-valid của test cũ, 40.79% lỗi có thứ tự TTC/progress/comfort đúng nhưng bị confidence của risk terms đảo ngược. Vì vậy scorer có thể phân biệt đúng một phần quality mà công thức cuối vẫn xếp sai.

**Không thể bỏ mọi risk term:** λ=0 làm validation zero-multiplier tăng 6.90% → 13.79%, dù pair accuracy tăng. Pair-ranking tốt hơn không đồng nghĩa top-1 an toàn hơn. Cần xem đồng thời OOC, native, regret và zero-multiplier.

**Readout chỉ cần sáu logits cũng sửa được nhiều lỗi:** cùng head width 128, pair loss, checkpoint theo validation regret, trung bình 3 seeds:

| Input readout | Val OOC | Val regret (điểm) | Val zero | Test OOC | Test regret (điểm) | Test zero |
|---|---:|---:|---:|---:|---:|---:|
| Sáu component logits | 77.03% | 6.65 | 8.05% | 79.80% | 2.55 | 0.00% |
| Sáu logits + trajectory/ego | 72.31% | 7.52 | 8.05% | 75.33% | 3.93 | 0.00% |
| Chỉ trajectory/ego | 71.54% | 27.75 | 31.03% | 72.54% | 31.95 | 30.77% |

Sáu logits là đầu ra đã condition trên ảnh/scene và trajectory của scorer gốc; control này không tạo visual representation mới. Việc bổ sung raw trajectory/ego làm giảm OOC trong so sánh cùng seed/capacity cho thấy thêm input không tự động giúp readout. Trajectory-only có pair accuracy nhìn khá cao nhưng top-1 rất tệ: shortcut về hình dạng trajectory không thay được evidence của scorer. Thành công trung bình của readout sáu logits vẫn chưa loại hết tail failures, vì validation zero còn cao hơn baseline gốc.

## Proposal 1: feature sớm có thực sự tốt hơn feature muộn?

**Cần đo đúng feature path.** Scorer DrivoR nhận 16 summary tokens/camera qua neck; không nhận trực tiếp toàn bộ patch tokens. Swap patch ở block cuối có tác động bằng 0 là negative control cấu trúc. Swap summary cuối làm OOC giảm khoảng 20.14 điểm %. Swap patch ở các block sớm làm giảm khoảng 19–20 điểm %, chứng tỏ patch có thể ảnh hưởng summary về sau. Summary swap sớm ít tác động không chứng minh thiếu thông tin: patch về sau có thể tái tạo/ghi đè summary.

**Không thấy bằng chứng tổng quát cho late visual forgetting.** GT-ROI cross-view matching tăng từ khoảng 14.08% ở block 3 lên 32.74% ở block 12 khi trung bình theo scene. Trong so sánh actual-summary path, cùng decoder 4/head width 128/pair loss/3 seeds, block 12 so với block 3 tăng test OOC 6.77 điểm % nhưng validation OOC giảm 0.64 điểm % và regret tăng 3.23 điểm. Hai split không đồng thuận; không chọn depth theo test để kể câu chuyện thành công.

**Utilization có vai trò riêng:** cùng head width 128/pair loss/3 seeds, decoder depth 4 so với depth 1 làm validation OOC tăng 4.79 điểm %, regret giảm 2.66 điểm; test OOC tăng 4.65 điểm nhưng native giảm 1.85 điểm. Representation đã qua decoder processing tốt hơn cho mục tiêu OOC, song còn tradeoff. Đây không phải bằng chứng rằng một MLP lớn hơn luôn đủ.

## CV geometry: probe fail chưa phải feature fail

Ridge probes dùng box amodal GT chiếu lên ảnh, chọn alpha trên validation theo từng task. MAE là trung bình theo scene, cùng tập ROI và split:

| Input | Test distance MAE |
|---|---:|
| Hằng số median train | 15.42 m |
| Chỉ hình học box + camera | 6.93 m |
| Chỉ appearance block 3 | 9.50 m |
| Appearance block 3 + box | 6.58 m |
| Chỉ appearance block 12 | 7.68 m |
| Appearance block 12 + box | 5.61 m |

Block 12 + geometry cải thiện so với geometry-only **1.32 m**, paired log-bootstrap CI khoảng **[-1.53, -0.74] m**. Block 3 + geometry chỉ cải thiện 0.35 m, CI theo log chứa 0. Feature cuối vẫn bổ sung thông tin geometry vượt quá vị trí/kích thước box. MAE lớn của probe cũ có thể do optimization, target scaling hoặc capacity/regularization; không đủ để tuyên bố backbone mất depth. Đây là GT-box diagnostic, không phải depth benchmark dùng detector thực tế, và chưa chứng minh scorer sử dụng được tín hiệu đó.

## Các kỹ thuật CV đã thực hiện và phạm vi kết luận

- **Object detection thực:** Faster R-CNN ResNet50-FPN COCO, 4 camera × 157 scene; đối chiếu box chiếu GT và mask các detection gần hành lang trajectory. Agreement trên annotation amodal/occluded không phải detector mAP.
- **Feature matching:** cosine ROI retrieval cross-view/time, same-class negatives, sparse Hungarian association; LoRA với auxiliary semantic/geometry và supervised same-track matching. Audit riêng raw feature so với learned projector đang chạy: projector tốt hơn không tự chứng minh raw representation tốt hơn.
- **Temporal/motion:** 4 observation history, so sánh cùng capacity với repeat-current và zero-image controls. SIFT + ratio test + RANSAC affine background compensation; Farnebäck backward flow được gán ở pixel hiện tại, rồi pool theo candidate corridor. Residual flow là motion cue, không phải vận tốc 3D. Cache version 1 đã bị cách ly vì lỗi hệ tọa độ và projective compensation; chỉ version 2 được dùng cho kết luận mới.
- **Visual tracking:** đã có association có GT và history/motion readout; chưa có dense end-to-end detector–tracker benchmark hay HOTA/IDF1. Không gọi sparse association là tracking hoàn chỉnh.
- **Attribution và interventions:** object blur/mean, matched controls, patch/summary donor swaps, pair-specific integrated gradients và deletion. IG phải đạt completeness mới vào thống kê; clean labels chỉ dùng để đo sensitivity khi sửa ảnh, không biến ảnh sửa thành physical counterfactual được gán nhãn đúng.

## Các pattern lỗi đã thấy

1. Error tăng mạnh khi oracle margin nhỏ: khoảng 47.3% nếu margin <0.01, còn 1.94% nếu >0.5. Scorer phân biệt khác biệt lớn tốt hơn khác biệt nhỏ.
2. Cặp có cùng oracle multiplicative components sai khoảng 42.10%; cặp khác nhau chỉ khoảng 1.98%. Trọng tâm tiếp theo là quality ordering trong nhóm cùng feasibility và confidence làm đảo thứ tự, không chỉ phát hiện va chạm rõ rệt.
3. Novelty xa native có error cao hơn nhưng bin xa chỉ 7 scene; chưa đủ tách novelty khỏi margin và object difficulty.
4. Mask object critical chưa cho delta chắc chắn so với control. Không suy ra scorer không dùng object: projection amodal, relevance proxy, occlusion, coarse masking và redundancy đều có thể làm phép đo yếu. Detector/CV overlays được giữ để kiểm tra chất lượng can thiệp.

## Điều kiện để nhận định một đề xuất thật sự tiến bộ

Cần validation-selected configuration, lặp seeds, bảo toàn native, giảm regret/tail failures, và xác nhận trên log mới. Bank-ranking gain chưa đồng nghĩa CEM gain: nhánh λ=0.1 đã tạo CEM candidates trên 103 scene mới, có raw-score và train-moment scale controls; oracle đã tính nhưng kết quả chưa được mở để chọn phương pháp.

GPU queue ưu tiên đủ 3 seeds cho các so sánh pair-loss head/decoder/LoRA/semantic/matching/joint, sau đó hardtop và các sweep phụ. Có thêm đối chứng thực sự chạy 160 vs 480 epochs không early stop; các sweep cũ có patience=40 chưa loại trừ optimization bottleneck. Training mới ghi optimizer, RNG, best/current weights để có thể resume.

Chi tiết tự cập nhật: [INSIGHTS.md](INSIGHTS.md). Các bảng đối chiếu seed và CI nằm trong `metrics/controlled_contrasts.json`; trạng thái thực thi độc lập ở `durable_state.json`; kết quả fresh sẽ vào `CONFIRMATION.md` sau vòng xác nhận.


## Update 08:32 UTC: matching auxiliary và temporal

Seed 2, cùng regret-selected checkpoint: LoRA không auxiliary có raw cross-view matching 33.20%; LoRA + matching đạt 40.16%, còn learned matching projector đạt 53.46%. So với frozen raw feature, mức tăng raw của matching auxiliary là 7.42 điểm %, log CI [4.17, 9.52] điểm (30 test scene/3 log). Như vậy có cải thiện raw visual correspondence, không chỉ một projector học giỏi hơn. Tuy nhiên đây mới một training seed.

Cùng seed đó, test OOC ranking thay đổi 82.35% → 80.81% trong khi regret giảm 5.54 → 4.96 điểm. Cải thiện identity correspondence không tự động tăng pair ranking; top-1 và pair ranking cũng có thể đi khác hướng. Chưa được kết luận auxiliary loss tốt/xấu tổng quát; đang lặp seed 3/5 trước các sweep phụ.

Nhánh temporal đã hoàn thành 36 cấu hình dùng flow version 2. Pair loss, 3 seeds, real history so với repeat-current làm validation OOC tăng 4.29 điểm nhưng regret tăng 10.15 điểm và zero-multiplier tăng 13.79 điểm. Thêm flow vào history làm test OOC tăng 2.85 điểm nhưng regret tăng 2.27 điểm. Do đó kết luận “history/flow đã giải quyết lỗi” không được hỗ trợ. Các kết quả này cho thấy cần objective/top-1 calibration và audit motion reliability, thay vì đánh giá chỉ qua pair accuracy.

Đã bổ sung detector-seeded KLT tracking thực trên 4 history frames, với forward/backward consistency và RANSAC similarity, đối chứng giữ nguyên box. GT track chỉ dùng để chấm IoU/drift; không đưa GT vào propagation. Đây là short-horizon tracking diagnostic, chưa phải benchmark MOT hoàn chỉnh. Kết quả sẽ ghi `metrics/klt_tracking_summary.json`.


## Update 08:34 UTC: optimization và tracking đã có đối chứng hoàn chỉnh

Đã chạy **đủ 160 và 480 epochs**, không early stop, cho hai decoder depths 1/4 × ba seeds. Checkpoint chọn theo validation regret của 480 epochs trùng với checkpoint trong 160 epochs ở cả sáu cặp; OOC/regret của các checkpoint này không đổi. Tăng budget riêng lẻ không sửa bottleneck trong kiến trúc/LR đang xét. Điều này không loại trừ LR/regularization/architecture khác, nhưng đã loại được lời giải thích đơn giản “chưa chạy đủ epochs” cho phép so sánh này.

Tracking KLT hoàn thành 157 scene, 16,005 propagated detection/frame rows; 4,424 rows có GT association để chấm. Trên test cũ, sau 1.5 giây chỉ khoảng **45.8%** các detection seeds còn track hợp lệ; trong subset có GT, mean IoU **0.415**, tốt hơn giữ nguyên box khoảng **0.154**. 0.5 giây: valid 63.9%, IoU 0.479. Tracking giúp bám motion nhưng coverage/drift là hạn chế thực tế của cue; không dùng các con số này để tuyên bố motion đã giải thích trực tiếp lỗi ranking. Những detection seed có GT-match cũng thiên về object dễ phát hiện/localize.

Bảng đầy đủ, matched convergence contrasts và tracking controls: [CV_DIAGNOSTICS.md](CV_DIAGNOSTICS.md).


## Update 09:20 UTC: hai seed và phép thử head sau khi đóng băng feature

Matching auxiliary so với plain LoRA, ghép cùng seed 2/3: raw cross-view matching tăng trung bình **8.33 điểm %** trên 30 old-test scene (3 log); tương quan scene-level giữa CV gain và OOC gain chỉ khoảng **0.11**, với regret delta khoảng **−0.15**. Tương quan này mang tính mô tả; không phải causal estimate. Matching cải thiện identity cues nhưng chưa đủ để khẳng định scorer dùng chúng để xếp thứ tự chất lượng trajectory.

Các nhóm có vật thể chuyển động có dấu hiệu gain, nhưng validation chỉ có một log đóng góp cho stratum này, nên không báo CI giữa log. Nhóm hai trajectory đều fully valid vẫn không cải thiện rõ. Phân tích đầy đủ và attribution-mask controls: [VISION_RANK_COUPLING.md](VISION_RANK_COUPLING.md).

Thí nghiệm mới đóng băng feature từ checkpoint LoRA thường/LoRA+matching, swap hai joint heads, rồi fit lại cùng Head128 trên cùng train/val. Swap có thể gặp distribution shift; refit kiểm tra thông tin recoverable ở feature đã ổn định. Batch/optimization budget khác joint training, nên không quy mọi chênh lệch cho architecture. Báo cáo tiến độ và kết quả: [READOUT_FACTORIAL.md](READOUT_FACTORIAL.md).
