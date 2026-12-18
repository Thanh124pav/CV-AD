# Thí nghiệm tiếp nối ngày11/12/2026 — giải thích và bằng chứng

## Ý nghĩa dễ hiểu

**Tăng đúng phần đóng góp của patch vào attention có thể giúp phân biệt các đường đều hợp lệ, nhưng cùng can thiệp có thể làm model quá tự tin vào một vài đường sát biên. Search khuếch đại những lỗi hiếm đó.** Giữ risk từ scorer gốc là một cách kiểm tra riêng khâu tổng hợp điểm; kết quả trên dữ liệu mới nằm cuối báo cáo.

Đây là biến thể sửa phép thử khuếch đại trước đó: nhân output patch sau layer11/12 bị normalization/đường truyền triệt tiêu; lần này nhân **V sau LayerNorm, trước attention**, giữQ/K vàprefixV. Vì thế tín hiệu patch thực sự có thể truyền vào scene tokens. Không gộp với nhánh recurrence.

## 1. Thiết kế và phạm vi

- 296cấu hình frozen trên29validation+39test development: recurrence có residual gate0.05/0.1/0.25/0.5/1, tách all/scene/patch và norm-matched random; V gain layer9–12, alpha1.25/1.5/2, top10/25%, gradient/corridor importance, random/low-gradient/all controls. Alpha0.75 chỉ là suppression control.
- Chọn riêng từng nhánh bằng validation. Gate: quality+2điểm%, native loss≤1điểm%, regret không xấu hơn. Old-test curves là exploratory.
- Replication103scene/14log đã mở ở nghiên cứu trước; không gọi đây là unseen confirmation.
- Đối chứng nội dung trên260scene (89train/29val/39test/103replication). GiữQ/K, mask và editedVnorm; chỉ đổi hướng phần V bổ sung bằng row-shuffle/donor khác log/noise. Base currentV vẫn còn, không phải xóa toàn bộ thị giác.
- CEM giữ nguyên native generator/anchor,5generation×64sample, elite8, comfort0.05. Kiểm tra context native64 vs bank và hiệu chỉnh thang điểm; oracle canonical raw single-stage PDMS.
- Primary kiểm chứng mới khóa trước outcomes: hybrid_min_risk, layer12/alpha1.5/top25%;140scene/16log không trùng old12/prior14. Toàn bộ predictions được hash trước mở oracle. Seed2 là primary; seed3/5 trên dữ liệu cũ chỉ kiểm tra optimizer robustness.

## 2. Phân biệt hai đường tốt: đã có cải thiện trên bank

Validation chọn `value_grad_l12_a1.5_p0.25`.

| Cohort | Clean quality accuracy | V gain | Top1 regret clean → V gain, điểmPDMS |
|---|---:|---:|---:|
| Validation29 | 53.68% | 56.79% | 8.79 → 7.84 |
| Test cũ39 | 57.26% | 60.37% | 5.93 → 4.16 |
| Replication103/14log | 51.21% | 54.59% | 8.87 → 7.87 |

Replication quality tăng3.38điểm%, logCI95%[2.69,3.92]; regret delta-1.00điểmPDMS, CI[-1.47,-0.52]. Random17/29 quality52.43/52.63%, thấp hơn current54.59%; all-patch54.20% gần current nhưng regret cao hơn.

**Đánh đổi:** nhóm một valid/một không valid trên replication giảm91.29→90.31% accuracy. V gain giúp quality ordering nhưng chưa bảo toàn mọi khía cạnh feasibility.

Recurrence không qua gate. Cấu hình diagnostic được validation chọn là patch-only sau layer12, một **structural no-op** vì scorer đọc scene tokens. Không coi kết quả0delta của nó là recurrence thành công. Full grid của các cấu hình thực sự thay đổi scene nằm trong metrics.json và figures/depth_dose_curves.png.

## 3. Gain đến từ đâu? Chủ yếu thay đổi risk confidence

| Thành phần thay bằng đầu ra mới; thành phần còn lại giữ gốc | Replication quality accuracy | Top1 regret, điểmPDMS |
|---|---:|---:|
| clean | 51.21% | 8.87 |
| quality_change_only | 51.22% | 8.75 |
| risk_change_only | 54.13% | 7.96 |
| value_current | 54.59% | 7.87 |

Quality-only gần như không tăng accuracy; risk-only tái hiện phần lớn net gain. Đây là diagnostic recomposition, không phải phép chia nhân quả cộng tuyến các đóng góp.

Std risk trong các trajectory OOC thật sự hợp lệ giảm3.209→2.908. Mean predictedDACconfidence tăng cho cả nhóm hợp lệ (0.924→0.943) và nhóm DAC-invalid (0.283→0.326). Điều này phù hợp với việc bớt phạt nhiễu giữa các đường hợp lệ nhưng đồng thời có thể nới confidence cho đường không hợp lệ.

Có thể hiểu: hai đường đều qua điều kiện hợp lệ vẫn có thể nhận mức “lo ngại vi phạm” khác nhau từ scorer. Thay đổi feature có thể giảm các chênh lệch confidence gây đảo thứ tự đó, mà không nhất thiết khiến head TTC/progress/comfort hiểu lợi ích tốt hơn.

Đối chứng norm-matched noise vẫn đạt53.88% quality nhưng kém current54.59%; donor khác log đạt54.45% quality gần current nhưng regret12.14điểm, cao hơn current7.87. Vì vậy accuracy so cặp đơn lẻ có thể che việc nội dung ảnh sai làm lựa chọn top1 tệ hơn. Donor/row-shuffle là perturbation có thể gây distribution shift, không tự chứng minh causal visual grounding.

Affine score surrogate giữ nguyên ranking. Ridge từ7feature/component gốc, fit bằng teacher scores trên89train và chọn ridge trên29val, không tái lập gain (replication quality45.04%). Chỉ kiểm tra được các surrogate đơn giản đó; chưa được quy toàn bộ hiệu ứng thành một phép global calibration.

## 4. Tại sao CEM vẫn fail?

| Phương pháp, prior103scene | PDMS ×100 | Số zero-multiplier scene |
|---|---:|---:|
| original_toad | 89.642 | 4 / 103 |
| value_native_raw | 88.133 | 7 / 103 |
| value_native_calibrated | 88.024 | 7 / 103 |
| value_bank_calibrated | 88.164 | 7 / 103 |
| random_native_calibrated | 89.884 | 4 / 103 |

V gain cải thiện11scene trên1điểmPDMS nhưng thêm3zero-multiplier tails; trung bình bị kéo xuống. Raw/calibrated và native/bank mask đều gặp cùng3tail chính, nên không đủ giải thích chỉ bằng thang điểm hoặc context tạo mask.

**Đã tính oracle cho2.934trajectory trong các generation của3case:** không thiếu phương án tốt. Ở case440aa8c70162595c, vòng1 có67.2%sample hợp lệ nhưng elite8 chỉ37.5%hợp lệ; đến vòng3elite không còn mẫu hợp lệ. Mỗi vòng vẫn có sample oracle100điểm, nhưng scorer ưu tiên phương án0điểm. Đây là scorer misranking bị adaptive search khuếch đại.

Footprint audit xác định vi phạm cụ thể:

| Case | Thời điểm footprint bắt đầu vượt biên | Góc xe vượt biên lớn nhất |
|---|---:|---:|
|440aa8c70162595c|3.5s|0.3789m|
|8545c805f054510b|4.0s|0.1040m|
|388cb61fa0d35738|1.3s|0.0081m|

Đường tâm nhìn gần nhau chưa đủ: metric xét cả footprint. DAC bằng0nếu một góc xe ra ngoài vùng drivable ở bất kỳ bước kiểm tra. Vì thế một case chỉ vượt khoảng8mm trong1bước cũng bị PDMS nhân về0; không diễn giải mọi zero-tail là cùng mức độ nguy hiểm vật lý.

![Footprint diagnostic](../../runs/cv_deep_20261209/late_layer_followup_20261211/cem/search_audit/440aa8c70162595c_footprint.png)

## 5. Kiểm tra sửa cơ chế: giữ risk, dùng quality từ feature tăng cường

- hybrid_original_risk: riskNOC/DAC/DDC từ modelgốc, TTC/progress/comfort từ feature mới.
- hybrid_min_risk: lấy tổng log-risk bảo thủ hơn giữa gốc/mới, dùng quality mới. Đây là guard bằng prediction, không dùng oracle và không phải bảo đảm an toàn hình thức.
- Cả hai dùng same native64 score-scale calibration và CEM. Được đề xuất sau tail analysis nên kết quả trên prior14log là development.

| Prior103scene, seed2 | PDMS×100 | Δ vs originalTOAD, điểm | LogCI95% |
|---|---:|---:|---:|
|original_toad|89.642|+0.000|[+0.000,+0.000]|
|hybrid_original_risk|89.775|+0.133|[-0.038,+0.418]|
|hybrid_min_risk|90.209|+0.567|[-0.027,+1.500]|

### Robustness với CEM optimizer seeds2/3/5

| Prior103scene, trung bình3seed | PDMS×100 | Δđiểm | LogCI95% |
|---|---:|---:|---:|
|original_toad|89.375|+0.000|[+0.000,+0.000]|
|hybrid_original_risk|89.290|-0.085|[-0.636,+0.376]|
|hybrid_min_risk|89.829|+0.454|[-0.441,+1.508]|

## 6. Kiểm chứng140scene/16log mới đối với nghiên cứu này

Không trùng log old12/prior14; tất cả predictions được hash trước mở oracle. Primary hybrid_min_risk đã khóa trước outcomes; không chọn lại theo bảng này.

| Method | PDMS×100 | ΔvsTOAD, điểm | LogCI95% | Zero% |
|---|---:|---:|---:|---:|
|anchor|92.416|+0.364|[-0.538,+1.323]|1.43|
|hybrid_min_risk|92.433|+0.381|[-0.091,+1.082]|1.43|
|hybrid_original_risk|92.345|+0.294|[-0.068,+0.939]|1.43|
|original_toad|92.052|+0.000|[+0.000,+0.000]|1.43|
|random_native_calibrated|92.592|+0.540|[-0.423,+1.607]|1.43|
|value_native_calibrated|92.901|+0.850|[-0.325,+2.218]|1.43|

So với native anchor, hybrid_min chỉ đổi +0.017điểmPDMS, CI[-0.830,+0.777]. Đây là diagnostic hậu kiểm, không thay primary gate; không được coi gain so TOAD là đã vượt native policy.

Primary practical gate (+0.5điểmPDMS, zero increase≤0.5điểm%): **False**. Được hỗ trợ thêm bởi logCI lower>0: **False**. Gate không đạt/CI chứa0không đồng nghĩa bác bỏ mọi can thiệp thị giác.

## Artifact và giới hạn

- [Main curves/paired results](../../runs/cv_deep_20261209/late_layer_followup_20261211/KET_QUA.md), [content controls](../../runs/cv_deep_20261209/late_layer_followup_20261211/content/REPORT.md), [risk audit](../../runs/cv_deep_20261209/late_layer_followup_20261211/content/RISK_AUDIT.md).
- [CEM](../../runs/cv_deep_20261209/late_layer_followup_20261211/cem/REPORT.md), [generation audit](../../runs/cv_deep_20261209/late_layer_followup_20261211/cem/search_audit/REPORT.md), [footprint](../../runs/cv_deep_20261209/late_layer_followup_20261211/cem/search_audit/FOOTPRINT.md), [risk hybrid](../../runs/cv_deep_20261209/late_layer_followup_20261211/cem_risk_hybrid/REPORT.md).
- [New-cohort report](../../runs/cv_deep_20261209/late_confirm_20261211/REPORT.md) ; [precommit](../../runs/cv_deep_20261209/late_confirm_20261211/PRECOMMIT.json).
- Frozen DrivoR, raw single-stage PDMS, không EPDMS/full benchmark; pretrained overlap có thể còn. Norm/content controls, selected tail diagnostics và simple score surrogates không phải causal proof duy nhất. Không gộp các run dùng chung scene thành độc lập.
- Raw NPZ/checkpoints/images ở máy; các link hình có thể là artifact local, không mặc định nằm trong Git snapshot cũ.
