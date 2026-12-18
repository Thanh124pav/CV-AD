# Tổng hợp toàn bộ nghiên cứu CV và trajectory scoring

Chốt báo cáo ngày 10/12/2026; số liệu thí nghiệm thực hiện ngày 09/12/2026. Báo cáo này hợp nhất proposal 1/2 ban đầu, phân tích CV, robustness, gradient ảnh, và hai can thiệp layer cuối. Các báo cáo từng đợt giữ nguyên thời điểm viết; những câu “đang chạy/chờ xác nhận” trong tài liệu lịch sử không thay thế kết quả xác nhận đã hoàn tất dưới đây.

Bản giải thích bằng ngôn ngữ dễ hiểu, có ví dụ: [SUMMARY.md](../../SUMMARY.md).

## Cập nhật sau thí nghiệm ngày11/12/2026

Đã có biến thể **post-LayerNorm patch-V gain** cải thiện common-OOC valid-only ranking51,21→54,59% trên prior14log, nhưng gain chủ yếu nằm ở risk-confidence terms và chưa chuyển ổn định thành CEM improvement. Audit2.934sample/mean trajectories ở3case xác định search vẫn có lựa chọn tốt nhưng elite selection ưu tiên DAC-invalid paths; footprint có thể chỉ vượt biên8mm mà metric nhân về0.

Đã thêm content/norm controls,3optimizerseeds và khóa xác nhận trên **140scene/16log mới**. Primary hybrid_min_risk đạt92,43vs92,05PDMS, delta+0,38điểm, CI[-0,09,+1,08], không qua practical gate+0,5. Secondary V gain92,90cũng chưa có CI loại0. Không chọn lại primary theo kết quả mới. Xem [báo cáo11/12](../late_layer_followup/late_layer_v_gain_and_cem_audit.md) và [SUMMARY mục12](../../SUMMARY.md#12-vòng-tiếp-tục-ngày1112-có-gain-trên-bank-nhưng-đã-biết-nó-đến-từ-đâu-và-fail-ở-đâu). Phần dưới là tổng hợp vòng09/12, giữ nguyên phạm vi các nghiên cứu trước.

## 1. Kết luận chính và mức độ bằng chứng

| Câu hỏi | Kết quả | Insight thu được |
|---|---|---|
| Model có dùng thị giác không? | Có: blur corridor và thay scene tokens làm ranking suy giảm | Không thể giải thích lỗi chỉ bằng việc bỏ qua toàn bộ ảnh |
| Layer cuối có mất toàn bộ thông tin hữu ích không? | Không: object/geometry/cross-view probes thường tốt hơn ở cuối; RGB/gradient pixel dễ đọc hơn ở đầu | Khả năng tái tạo pixel và thông tin phục vụ driving là hai khả năng khác nhau |
| Truncation có sửa scorer không? | Chưa đạt gate; full-depth matched head thường tốt hơn | Giữ xử lý cuối có ích; cắt lớp không giải quyết bottleneck trong các cấu hình đã thử |
| Scorer sai chủ yếu ở đâu? | Hai đường đều hợp lệ nhưng khác quality: lỗi OOC chung trung bình 42,14%; khác multiplicative components: 4,25% | Khó khăn nổi bật là phân biệt chất lượng tương đối, không chỉ nhận ra vi phạm rõ rệt |
| Head/readout có vai trò không? | Có: nonlinear head và decoder depth giúp với feature cố định | Có thông tin recoverable, nhưng cải thiện so cặp chưa bảo đảm chọn top‑1 tốt |
| Matching/motion tốt hơn có đủ không? | CV probes/tracking cải thiện, ranking và regret không cải thiện đồng nhất | Cần kiểm tra việc sử dụng thông tin và objective, ngoài chất lượng feature |
| Thiếu intensity gradient có phải nguyên nhân chính? | Temporal supervision chỉ giúp ít; spatial cũng giúp; top‑1 chưa cải thiện chắc chắn | Có tín hiệu ngắn hạn, chưa có bằng chứng đây là bottleneck chính |
| Lặp nguyên late block có giúp không? | Cả layer 9–12 đều làm giảm quality trong phép thử frozen | Chạy cùng block thêm lần nữa không tự động tương đương sử dụng thị giác tốt hơn |
| Khuếch đại patch quan trọng có giúp không? | Cấu hình val chọn tăng 0,68 điểm %, regret xấu hơn; random controls có point estimate tốt hơn | Gradient saliency đo độ nhạy, chưa bảo đảm chỉ đúng tín hiệu có ích để xếp hạng |

Đây là kết luận cho checkpoint, dữ liệu, readout và ngân sách đã chạy. Chưa có phương pháp mới nào được xác nhận cải thiện driving downstream trên cohort mới.

## 2. Dữ liệu, metric và cách đọc các con số

- **Cohort development:** 157 cảnh NAVSIM navtrain, 89 train / 29 validation / 39 test; log-disjoint 7 / 2 / 3 log. Test held-out với head mới, chưa bảo đảm chưa xuất hiện trong pretrained training. Các thí nghiệm bổ sung sau đó trên test cũ là exploratory.
- **Candidate bank:** 577 trajectory/cảnh, 201 candidate có oracle/cảnh, tổng 31.557 nhãn canonical. Trong 201: 64 DrivoR native + 64 GTRS native top64 + 73 OOC chung. GTRS vocabulary gốc có 8192 entry; top64 không đại diện toàn bộ vocabulary.
- **Cohort xác nhận:** 103 cảnh / 14 log mới. Các family chính được khóa theo validation cũ, mở outcomes lúc 13:05 UTC, không fit lại theo kết quả. Nhánh gradient có 96 cảnh đủ cặp OOC đều hợp lệ, khác quality; regret dùng cả 103.
- **Metric oracle:** NAVSIM-v2 raw **single-stage PDMS**, human penalty filter tắt, log-replay traffic; không có two-frame extended comfort. Không gọi là EPDMS hay full benchmark NAVHARD.
- **Pair accuracy/error:** loại oracle ties; predicted ties tính nửa đúng/nửa sai; lấy trung bình theo cảnh. “Đều hợp lệ” nghĩa tích bốn oracle multiplicative components đầu bằng 1.
- **OOC phải đọc theo từng bảng:** báo cáo proposal ban đầu dùng tập ngoài native riêng của từng model, có thể gồm native model còn lại. Bảng so scorer chung và các nhánh gradient/layer mới dùng **73 OOC chung**, loại cả hai tập native. Không so trực tiếp accuracy giữa hai định nghĩa này.
- **Top‑1 regret:** oracle tốt nhất trong bank trừ oracle của candidate scorer chọn, thấp hơn tốt hơn. Giá trị 0,0593 tương đương 5,93 điểm PDMS khi nhân 100. Accuracy so cặp cao hơn không bảo đảm regret thấp hơn.
- CIs ưu tiên bootstrap nguyên log và paired comparisons; test cũ chỉ có 3 log. Khoảng tin cậy có điều kiện trên các seed đã chạy, không bao gồm mọi nguồn bất định huấn luyện.

Không cộng 72 head ban đầu, 682 cấu hình của deep sweep, 117 gradient runs và 124 layer variants thành một số “thí nghiệm độc lập”: chúng có thể dùng lại feature, checkpoint và scene. Mỗi nhóm được báo riêng.

## 3. Proposal 1: vùng ảnh liên quan có tín hiệu, enhancement chưa giải quyết ranking

Matched corridor readout so với random cùng diện tích/hàng: OOC **+3,02 điểm %**, scene CI95% **[−0,04; +6,47]**. So với global readout: **−2,72 điểm % OOC**, native giảm **10,61 điểm %**. Không qua tiêu chí kết hợp OOC gain, bảo toàn native và regret.

Blur corridor so với shifted blur làm OOC giảm **5,66 điểm % DrivoR**, **10,99 điểm % GTRS**. Sharpen corridor không giúp: tương ứng **−0,69** và **−0,42 điểm %** so clean trên định nghĩa OOC của nghiên cứu ban đầu.

**Insight:** model có dùng tín hiệu trong corridor, nhưng khả năng đáp ứng với vùng ảnh không tự chứng minh đã hiểu đủ hay đã dùng đúng để phân biệt đường tối ưu. Corridor là proxy hình học; ảnh bị sửa vẫn giữ clean labels chỉ đo sensitivity, không phải counterfactual driving correctness.

Nguồn: [kết quả ban đầu](../../runs/toad_visual_grounding_20261209_0143_v2/FINAL_REPORT.md).

## 4. Proposal 2: lớp cuối, output head và optimization

So sánh depth chọn trên validation với full-depth matched head, cùng supervision/capacity:

| Nhánh | Δ OOC accuracy | Scene CI95% |
|---|---:|---:|
| DrivoR backbone truncation, expanded supervision | −2,12 điểm % | [−4,46; +0,33] |
| GTRS scorer decoder truncation, expanded | −4,07 điểm % | [−8,54; −0,01] |
| DrivoR scorer decoder truncation, expanded | −0,97 điểm % | [−2,55; +0,53] |

Native-only GTRS có +0,53 điểm %, CI[−2,20; +2,80]: chưa xác nhận có lợi.

Các phép thử định vị bottleneck:

- RGB probe tốt hơn ở lớp sớm; final-minus-early object-center AP **+0,08**, CI[+0,04; +0,13]. Không có bằng chứng “feature càng cuối càng quên mọi thứ”.
- GT-box geometry probe: distance MAE test **6,93 m** với box/camera-only; thêm appearance block 3 **6,58 m**, block 12 **5,61 m**. Late appearance bổ sung thông tin vượt qua hình học box. Đây không phải depth benchmark deployable dùng detector.
- Cùng DrivoR decoder depth 4, nonlinear Head128 so linear làm OOC test tăng **7,60 điểm %**, log CI[2,95; 10,25]. Với Head128, decoder depth 4 so depth 1 tăng **4,65 điểm %**, CI[2,18; 8,82]. Có bằng chứng vai trò của readout và processing cuối.
- Đã chạy đủ budget 160 vs 480 epochs, không early stop, cho depth 1/4 × 3 seed. Checkpoint tốt nhất theo validation regret không đổi. Chỉ tăng epochs không sửa được trong kiến trúc/LR đó; chưa loại trừ mọi phương án optimization.
- 2×2 feature/head swaps và 36 frozen-feature refits: matching features so plain LoRA không cải thiện OOC đồng nhất sau cùng readout procedure; pair-refit test **−0,42 điểm % OOC**, regret **−0,61 điểm PDMS**. Swap riêng có distribution shift, không đủ quy lỗi cho head.

**Insight:** cả thông tin recoverable, cách đọc/tổng hợp feature và objective/top‑1 selection đều cần xem xét. Không thể kết luận toàn bộ lỗi do output head, hoặc toàn bộ do encoder.

Nguồn: [mechanism notes](../../runs/cv_deep_20261209/MECHANISM_NOTES.md), [convergence/tracking](../../runs/cv_deep_20261209/CV_DIAGNOSTICS.md), [feature × head](../../runs/cv_deep_20261209/READOUT_FACTORIAL.md), [bảng mọi cấu hình](../../runs/cv_deep_20261209/INSIGHTS.md).

## 5. Scorer đang ranking sai thế nào?

Cùng 73 OOC candidates, checkpoint gốc, cùng oracle và pairs; trung bình theo scene:

| Scorer | Error: cả hai fully valid | Error: khác multiplicative components | Error: toàn bộ OOC |
|---|---:|---:|---:|
| DrivoR | 42,74% | 1,82% | 29,14% |
| GTRS-Aug | 41,54% | 6,68% | 28,23% |
| Trung bình hai checkpoint | **42,14%** | **4,25%** | **28,68%** |

Fully-valid OOC có 35 cảnh đủ pair. Nếu gộp cả native của hai model và OOC, fully-valid error là **41,15% DrivoR**, **37,53% GTRS**, trung bình **39,34%**, trên 37 cảnh đủ pair. Con số 42,14% không bao gồm native. Không suy rộng hai checkpoint thành mọi scorer/kiểu train; đây chưa phải causal fixed-vs-dynamic comparison.

Chẩn đoán DrivoR theo oracle margin trên test cũ: lỗi **47,30%** khi margin <0,01, giảm còn **1,94%** khi margin >0,5. Bin xa native có error cao hơn nhưng bin xa nhất chỉ 7 cảnh; chưa tách được novelty khỏi margin/difficulty.

Trong nhóm cặp đều fully valid, **40,79% lỗi** có ordering TTC/progress/comfort đúng nhưng bị các term risk confidence đảo ngược. Đây là oracle-assisted diagnostic. Giảm trọng số risk là can thiệp inference riêng được chọn trên validation, không dùng oracle để chọn risk theo từng scene.

Nguồn: [common OOC](../../runs/cv_deep_20261209/CROSS_SCORER_ERROR_RATES.md), [có native](../../runs/cv_deep_20261209/NATIVE_INCLUSIVE_ERROR_RATES.md), [confidence decomposition](../../runs/cv_deep_20261209/INSIGHTS.md).

## 6. Các kỹ thuật CV đã thực hiện

| Kỹ thuật | Thực hiện | Kết quả / insight |
|---|---|---|
| Object detection | Faster R-CNN ResNet50-FPN COCO, 4 camera × 157 cảnh; detected-object masks và GT projection audit | Có detector thật; agreement với amodal GT không phải detector mAP |
| Feature matching | Cosine ROI retrieval cross-view/time, same-class negatives, Hungarian association; same-track auxiliary LoRA | Cross-view frozen block3 **14,08%**, block12 **32,74%**, 30 test scenes. Late feature không mất identity một cách tổng quát |
| Matching adaptation | Audit raw feature tách khỏi learned projector; cùng seed/control | Matching auxiliary tăng raw CV khoảng **7,35 điểm %** so plain LoRA; tương quan CV gain với OOC gain chỉ **0,101** trên test, không phải causal estimate |
| Sparse matching / motion | SIFT ratio test + RANSAC affine background compensation; backward Farnebäck flow, candidate-corridor pooling | Có motion cues; residual flow không phải vận tốc 3D. Chỉ cache v2 đã sửa hệ tọa độ được dùng |
| Visual tracking | Detector-seeded KLT backward 0,5/1/1,5s, forward/backward checks, RANSAC similarity hoặc translation fallback | Test track-valid **63,9% → 45,8%**, IoU **0,479 → 0,415** từ 0,5→1,5s; ở 1,5s hơn giữ box **0,154 IoU** |
| Attribution | Pair-specific integrated gradients, completeness checks, matched deletion | 144 pair đạt completeness, 6 không đạt bị loại khỏi diễn giải; sensitivity khác correctness |
| Token transport | Donor replacement patches/summary theo depth, control patches | Thay final summary làm OOC giảm khoảng **20,14 điểm %**; thay final patches không tác động: scorer đọc 16 summary tokens/camera |

Tracking có 16.005 propagated rows, 4.424 rows có GT association để chấm; GT-matched subset có selection bias. Đây là tracking diagnostic, chưa phải HOTA/IDF1/MOT benchmark.

History/flow readouts không tạo cải thiện đồng nhất: real history so repeat-current trong pair-loss tăng validation OOC **4,29 điểm %** nhưng regret tăng **10,15 điểm PDMS**; thêm flow tăng test OOC **2,85 điểm %** nhưng regret xấu thêm **2,27 điểm**. Có cue không đồng nghĩa scorer dùng cue đúng cho top‑1.

Nguồn: [CV diagnostics](../../runs/cv_deep_20261209/CV_DIAGNOSTICS.md), [CV gain và ranking](../../runs/cv_deep_20261209/VISION_RANK_COUPLING.md), [các raw/matched controls](../../runs/cv_deep_20261209/INSIGHTS.md).

## 7. Robustness với non-critical tokens và photometric perturbations

Original frozen DrivoR; low/high IG là saliency cho một pair chọn retrospectively, không phải định nghĩa semantic importance toàn cục.

| Xóa patch tại đầu backbone | N | Δ OOC accuracy | OOC ordering đổi |
|---|---:|---:|---:|
| 25% low-IG | 36 | +0,18 điểm % | 3,88% |
| 25% high-IG | 36 | −5,19 điểm % | 23,86% |
| 50% low-IG | 36 | −0,79 điểm % | 7,40% |
| 50% high-IG | 36 | −12,24 điểm % | 30,72% |

Vậy model có robustness tương đối với patch ít ảnh hưởng theo proxy, nhưng không bất biến hoàn toàn. Top‑1 đổi nhiều hơn pair accuracy: low-IG25% đổi top‑1 41,67%, có thể do ordering gần hòa. Geometry-outside25% cho OOC +0,31 điểm %, ordering đổi3,92% trên35 cảnh; vùng ngoài proxy không được coi chắc chắn không quan trọng.

Synthetic brightness/contrast/gamma thường làm OOC đổi ít hơn strong blur. Original DrivoR blur3: **−2,75 điểm % OOC**, blur7: **−9,93 điểm %**, top‑1 đổi **94,87%** với blur7. Đây là sensor-response sensitivity, không phải adverse-weather hoặc physical-counterfactual benchmark.

Nguồn: [paired token removal](../../runs/cv_deep_20261209/NONCRITICAL_PAIRED.md), [photometric](../../runs/cv_deep_20261209/PHOTOMETRIC_SENSITIVITY.md).

## 8. Giả thuyết temporal/spatial intensity gradient

**117 run hợp lệ**, gồm 12 pooled probes, 21 auxiliary-ranking, 24 dense early/late probes, 21 direct-CV cue readouts, 21 magnitude/sign factorized probes, 18 LoRA interventions. Ba seed/điều kiện. 626 logged windows, 4 camera, 8 future steps0,5–4s; 355 train/116 val/155 test theo cùng12log gốc. Windows có chồng lấn, không phải626 quan sát độc lập.

### Có đọc được gradient không?

- Spatial Sobel reconstruction: early block3 MAE **0,00999** vs zero **0,01764**, giảm43,4%; block12 **0,01609**, giảm8,8%.
- Future temporal gradient từ scorer-query: RMSE **0,20670**, zero-change **0,20644**; dấu biến thiên đúng khoảng50,1% trên active pixels.
- Factorized magnitude/sign head kiểm tra MSE collapse: dense patch sign khoảng57–58% ở0,5s, chỉ51% ở4s. Pooled/scorer feature vẫn quanh50%; magnitude cũng yếu. Không chỉ là triệt tiêu dấu của signed MSE.
- It-RMS tương quan với ego yaw-rate **0,702**, với lỗi quality ranking chỉ **0,118**. Near-moving-object ROI chiếm2,70% area và3,82% năng lượng It; không được coi phần ngoài ROI là vô ích. Raw intensity objective chứa nhiều chuyển động camera.

### Auxiliary có sửa ranking không?

Valid-only common-OOC accuracy, trung bình3 seed; baseline là retrained matched head, không phải original checkpoint:

| Supervision | Test cũ, frozen | Xác nhận14log, frozen | Xác nhận14log, LoRA |
|---|---:|---:|---:|
| Không gradient |75,04%|72,42%|71,89%|
| Temporal |75,73%|72,70%|72,20%|
| Spatial |76,10%|72,15%|72,45%|
| Cả hai |76,53%|72,89%|71,89%|

Frozen temporal trên cohort mới: **+0,278 điểm %**, log CI95%[−0,117; +0,706]. LoRA temporal **+0,316**, CI[+0,175; +0,438]; spatial **+0,561**, CI[+0,223; +0,912]. Temporal có lợi nhỏ trong nhánh LoRA nhưng spatial cũng giúp; chưa đạt mức+2điểm% tham chiếu. LoRA temporal regret **0,1373→0,1299**, delta CI[−0,01958; +0,00209], chưa xác nhận top‑1 benefit.

LoRA cho phép chọn checkpoint ban đầu và đa số chọn ban đầu/bước đầu; không tuyên bố encoder đã học mạnh năng lực dự báo. Direct measured-past-CV cue test: quality baseline74,78%, thêm It75,03%, flow74,55%, all71,93%.

Đã batch201 hypothetical trajectories/cảnh ×3cảnh =603 forecasts. **Chỉ logged trajectory có ảnh tương lai GT.** NAVSIM ở đây không render ảnh tương lai cho các nhánh giả định, nên không gán ảnh thật của logged path cho candidate khác.

**Quyết định:** model khó dự báo pixel-level temporal change dài hạn trong assay này; temporal supervision chưa được xác nhận là cách sửa chính cho optimal-quality ranking.

Nguồn: [gradient report hoàn chỉnh](../../runs/cv_deep_20261209/intensity_gradient/KET_QUA_GRADIENT.md), [frozen confirmation](../../runs/cv_deep_20261209/intensity_gradient/CONFIRMATION_PAIRED.json), [LoRA confirmation](../../runs/cv_deep_20261209/intensity_gradient/lora/CONFIRMATION.md).

## 9. Hai phương án late-layer riêng biệt

**124 cấu hình can thiệp ×68cảnh** (29val/39test), DrivoR frozen, layer9–12. Không có cấu hình vừa recurrence vừa amplification. Chọn từng phương án trên validation. Scorer vẫn đọc cùng577candidate, common-OOC quality dùng73OOC chung.

### A. Output layer l được chạy lại qua chính block l

| Cấu hình | Valid-only OOC accuracy | Top‑1 regret |
|---|---:|---:|
| Clean |57,26%|0,0593|
| Repeat layer9 |39,74%|0,1616|
| Repeat layer10 |47,34%|0,0871|
| Repeat layer11 (val chọn) |52,09%|0,0711|
| Repeat layer12 |43,03%|0,1089|

Selected recurrence: quality **−5,17 điểm %**, log CI[−6,44; −1,95]. Lặp nguyên block frozen không có lợi ở bốn vị trí đã thử. Chưa thử train lại recurrent block, learned gate hay residual nhỏ.

### B. Khuếch đại output tại patch quan trọng, rồi đi tiếp

Importance=abs(activation×gradient), cộng theo channels, từ margin clean top1−runnerup; không oracle. Quét alpha1,25/1,5/2 và top10/25/50% mỗi camera. Validation chọn **layer9, alpha2, top25%**.

| Can thiệp | Valid-only OOC accuracy | Top‑1 regret |
|---|---:|---:|
| Critical patches |57,94%|0,0780|
| Random17 cùng số patch |59,62%|0,0541|
| Random29 cùng số patch |59,91%|0,0536|
| All patches cùng alpha |55,58%|0,0816|

Selected critical gain: **+0,68 điểm %**, CI[−2,16; +6,97], regret xấu hơn. Random là đối chứng cố định, không chọn lại cấu hình theo test để gọi thành công. Chưa có lợi ích riêng của việc nhắm vào critical patches theo proxy này.

**Cơ chế định vị được:** khuếch đại sau layer11 gần như bị next-layer tokenwise LayerNorm triệt tiêu; trên test max score delta chỉ~1,6e−4 với alpha2/top25%. Sau layer12, final scene-token readout không nhận patch edit nên delta chính xác0. Sau9/10 còn các residual updates và attention tiếp theo để truyền ảnh hưởng sang scene tokens. Hiệu ứng này áp dụng nhân vô hướng vector patch trong kiến trúc hiện tại, không bác bỏ mọi kiểu tăng cường.

Raw saliency và predictions từng candidate được giữ tại máy để sau này xây label chọn layer cho ML regressor. Regressor cần train/validation và log test mới, không fit lên39cảnh test đã mở.

Nguồn: [late-layer report](../../runs/cv_deep_20261209/late_layer_interventions/KET_QUA.md), [paired selected comparisons](../../runs/cv_deep_20261209/late_layer_interventions/SELECTED_TEST_PAIRED.json), [mechanism audit](../../runs/cv_deep_20261209/late_layer_interventions/MECHANISM_AUDIT.json).

## 10. Xác nhận trên log mới và downstream

Family chọn trên validation cũ, không refit sau mở labels. OOC trong bảng này theo định nghĩa family chính (ngoài own-native), không thay bằng common-OOC của bảng gradient.

| Method | Fresh OOC accuracy | Top‑1 regret ×100 |
|---|---:|---:|
| Original DrivoR |61,74%|8,87|
| Original GTRS |67,75%|6,98|
| Full-depth DrivoR head512/pair được val chọn |76,65%|10,60|
| LoRA+matching/hardtop được val chọn |76,90%|13,28|
| Risk attenuation λ0,1, validation chọn |66,53%|6,93|

Risk attenuation so original DrivoR: OOC **+4,80 điểm %**, log CI[+3,36; +6,47]; native **+6,27 điểm %**; regret **−1,95 điểm PDMS**, CI[−4,05; −0,20]. Đây là tín hiệu bank-ranking/calibration đáng chú ý trên cohort mới.

Tuy nhiên CEM downstream cùng103cảnh:

| CEM method | Raw single-stage PDMS ×100 |
|---|---:|
| Native anchor |89,45|
| Original TOAD |89,64|
| Attenuated calibrated |89,45|
| Attenuated raw |89,34|

**Bank gain chưa chuyển thành CEM gain.** Không tuyên bố risk attenuation là driving improvement đã xác nhận. Nghiên cứu ban đầu trên test cũ: DrivoR native92,22→TOAD92,43; GTRS90,24→portable CEM90,30. Cohort khác nhau nên không so các mức tuyệt đối giữa hai bảng.

Nguồn: [fresh report](../../runs/cv_deep_20261209/CONFIRMATION.md), [raw confirmation và paired CIs](../../runs/cv_deep_20261209/FINAL_CONFIRMATION.json).

## 11. Audit, kết quả bị loại và giới hạn còn lại

- Oracle NumPy1.23.5 ban đầu không đạt pseudoinverse sanity check; bị cách ly. Canonical supervision dùng NumPy1.26.4 và upstream float64 LQR, đối chiếu3per-candidate official calls mỗi scene. Không trộn fork-float32 labels vào kết luận canonical.
- Temporal motion cache v1 sai hệ tọa độ/compensation bị loại; kết luận dùng v2.
- Pooled/aux gradient pilot dùng proposal context ở anchor muộn hơn cho history windows, gây rò thông tin gián tiếp. Đã cách ly và rerun **verified** với64native sinh từ đúng current memory+ego rồi append supplied plan.117run hợp lệ không gồm pilot bị loại. Dense/direct-CV không dùng context sai đó.
- SparseDriveV2 đã strict-load/native inference và native-oracle trên157scene; chưa có arbitrary-trajectory adapter giữ đúng latent path/velocity của scorer gốc. OOC comparison còn blocked, không gọi model này fail.
- GTRS-Aug teacher chưa xác nhận trùng checkpoint TableV TOAD; fixed-vs-dynamic khác architecture/objective/camera nên chưa chứng minh nguyên nhân do training regime.
- Detection/GT-assisted ROI, attribution, perturbation sensitivity, pixel forecasting và driving ranking có các target khác nhau. Không dùng thành công một task để thay thế bằng chứng task còn lại.
- Không có branch-camera GT cho hypothetical trajectories; chưa có full video/world-model counterfactual rollout.

## 12. Hướng tiếp theo được dữ liệu gợi ý

1. Giữ late processing; kiểm tra cách scene tokens nhận object/corridor evidence và objective tối ưu top‑1, thay vì mặc định cắt layer hoặc chỉ nâng cường độ pixel.
2. Nếu tăng cường patch, dùng can thiệp còn hiệu lực sau normalization (ví dụ hướng feature hoặc attention contribution) và matched controls; đây là giả thuyết tiếp theo, chưa có kết quả.
3. Nếu lặp layer, thử gate/residual được train và kiểm soát compute/supervision; kết quả hiện tại chỉ kiểm tra nguyên block frozen.
4. Tách magnitude/motion camera khỏi object-centric temporal interaction quanh candidate corridor. Chưa chứng minh raw intensity prediction là target phù hợp nhất.
5. Tối ưu bank-ranking phải đi cùng calibration, tail failures và matched CEM validation. Risk confidence cho thấy một điểm sửa có thể giúp bank mà không giúp optimizer.
6. Regressor chọn layer cần data từ train/validation; giữ log mới để kiểm chứng. Không dùng exploratory test curves làm training label rồi báo lại trên cùng test.

## 13. Artifact và tái lập

- [Mã thí nghiệm](../../experiments/), [cấu hình/số liệu canonical ban đầu](../../runs/toad_visual_grounding_20261209_0143_v2/), [deep CV/gradient/layer results](../../runs/cv_deep_20261209/).
- [Hướng dẫn môi trường và chạy lại](reproducibility.md), [upstream revisions](../metadata/upstream_revisions.json), [danh mục snapshot Git](../metadata/artifact_manifest.json).
- Git chứa báo cáo, configs, metric JSON/CSV và experiment source. Raw images, licensed dataset, feature caches, predictions NPZ, checkpoints và vendor checkouts vẫn tại `/mnt/data/thanhpv/CV-AD`; không thể chỉ clone repo rồi chạy inference nếu chưa cung cấp chúng.
- Các đường dẫn tới raw artifacts/checkpoints trong báo cáo lịch sử có thể trỏ tới file chỉ lưu tại máy. Dùng artifact manifest và hướng dẫn tái lập để phân biệt dữ liệu committed và dữ liệu local.
