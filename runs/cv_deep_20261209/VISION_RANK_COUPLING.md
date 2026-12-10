# Visual evidence và lỗi ranking
Cập nhật UTC: 2026-12-09 09:33:45

Old test exploratory, chỉ 3 log; mọi checkpoint chọn theo validation. Auxiliary so với plain LoRA phải ghép cùng seed. CI theo log điều kiện trên số seed hiện có; 2–3 log cho CI rất thô, 1 log không đủ để ước lượng biến thiên giữa log. Tương quan lọc các scene có ranking không xác định vì mọi oracle score bằng nhau.

## CV gain có đi cùng ranking gain?
Tương quan Spearman là mô tả theo scene, không phải causal attribution. Không diễn giải p-value như independent object/pair samples.

| Auxiliary | Split | Seeds | Scenes | Δ raw CV (pp) | Corr(CV gain, OOC gain) | Corr(CV gain, regret delta) |
|---|---|---|---:|---:|---:|---:|
| lora_semantic | val | [2, 3, 5] | 26 | 1.89 | 0.156 | -0.028 |
| lora_semantic | test | [2, 3, 5] | 30 | 2.71 | -0.044 | -0.069 |
| lora_matching | val | [2, 3, 5] | 26 | 9.30 | 0.127 | -0.004 |
| lora_matching | test | [2, 3, 5] | 30 | 7.35 | 0.101 | -0.188 |
| lora_both | val | [2, 3, 5] | 26 | 10.01 | -0.168 | -0.083 |
| lora_both | test | [2, 3, 5] | 30 | 8.25 | 0.114 | 0.032 |

## Matching auxiliary giúp nhóm pair nào?
Delta là accuracy auxiliary − plain LoRA; average seeds trong từng scene trước bootstrap. Near-object/moving là annotation diagnostic, không phải input deployable.

| Split / nhóm | Seeds | N scene / log | Δ OOC (pp) | Log CI (pp) |
|---|---|---:|---:|---|
| val/feasibility/both_fully_valid | [2, 3, 5] | 25 / 2 | -1.64 | [-2.05, -0.79] |
| val/feasibility/both_invalid | [2, 3, 5] | 6 / 2 | 3.40 | [1.2, 5.6] |
| val/feasibility/different_validity | [2, 3, 5] | 25 / 2 | -0.77 | [-0.82, -0.64] |
| val/interaction/conflicting_proximity | [2, 3, 5] | 17 / 2 | 1.53 | [0.15, 1.62] |
| val/interaction/near_moving | [2, 3, 5] | 6 / 1 | 7.70 | không đủ log |
| val/interaction/near_stationary_only | [2, 3, 5] | 12 / 2 | -0.93 | [-3.26, -0.72] |
| val/interaction/no_near_objects | [2, 3, 5] | 18 / 2 | -1.08 | [-1.32, -0.92] |
| val/margin/0.01:0.05 | [2, 3, 5] | 25 / 2 | -1.59 | [-2.38, 0.08] |
| val/margin/0.05:0.2 | [2, 3, 5] | 25 / 2 | -2.30 | [-2.34, -2.24] |
| val/margin/0.2:0.5 | [2, 3, 5] | 15 / 2 | -5.46 | [-7.67, -2.92] |
| val/margin/0.5:1.01 | [2, 3, 5] | 25 / 2 | -0.53 | [-0.73, -0.01] |
| val/margin/0:0.01 | [2, 3, 5] | 25 / 2 | 1.13 | [-0.46, 1.88] |
| test/feasibility/both_fully_valid | [2, 3, 5] | 36 / 3 | -0.97 | [-7.67, 2.28] |
| test/feasibility/both_invalid | [2, 3, 5] | 2 / 1 | 0.00 | không đủ log |
| test/feasibility/different_validity | [2, 3, 5] | 33 / 3 | -0.06 | [-1.49, 0.33] |
| test/interaction/conflicting_proximity | [2, 3, 5] | 15 / 3 | -0.72 | [-3.71, 5.1] |
| test/interaction/near_moving | [2, 3, 5] | 9 / 3 | 0.85 | [-5.34, 4.44] |
| test/interaction/near_stationary_only | [2, 3, 5] | 10 / 3 | -1.39 | [-8.13, 3.33] |
| test/interaction/no_near_objects | [2, 3, 5] | 35 / 3 | -0.90 | [-4.21, 1.7] |
| test/margin/0.01:0.05 | [2, 3, 5] | 35 / 3 | -0.31 | [-7.47, 3.01] |
| test/margin/0.05:0.2 | [2, 3, 5] | 33 / 3 | 0.37 | [-1.31, 1.02] |
| test/margin/0.2:0.5 | [2, 3, 5] | 25 / 3 | 2.25 | [-0.48, 8.99] |
| test/margin/0.5:1.01 | [2, 3, 5] | 33 / 3 | -0.09 | [-1.66, 0.33] |
| test/margin/0:0.01 | [2, 3, 5] | 35 / 3 | -1.66 | [-10.13, 2.67] |

## Scorer nhạy với đúng vùng object liên quan trajectory pair không?
IG chỉ giữ các pair đạt completeness. Critical masks dựng riêng cho chính hai trajectories của từng IG pair; control có cùng hàng/diện tích. Excess = attribution fraction trong mask − trung bình 64 row controls. Đây là sensitivity, không phải attention/correctness.

| Split / pair | N / log | Excess fraction | Log CI |
|---|---:|---:|---|
| val/wrong | 8 / 2 | 0.0621 | [0.0432, 0.0648] |
| val/correct_margin_novelty_matched | 10 / 2 | 0.0657 | [0.0652, 0.0704] |
| val/paired_close_covariates_wrong_minus_correct | 7 / 2 | -0.0030 | [-0.0272, 0.001] |
| val/paired_close_covariates_and_area_wrong_minus_correct | 7 / 2 | -0.0030 | [-0.0272, 0.001] |
| test/wrong | 11 / 3 | 0.0060 | [-0.0047, 0.0424] |
| test/correct_margin_novelty_matched | 14 / 3 | 0.0359 | [0.0005, 0.0746] |
| test/paired_close_covariates_wrong_minus_correct | 11 / 3 | -0.0061 | [-0.0132, -0.004] |
| test/paired_close_covariates_and_area_wrong_minus_correct | 11 / 3 | -0.0061 | [-0.0132, -0.004] |

Đối chiếu với feature-path audit: summary tokens có tác động mạnh, nhưng chất lượng appearance, phân bổ sensitivity và cách tổng hợp confidence là ba khâu khác nhau. Các strata/correlation giúp định vị giả thuyết; chưa tự chứng minh nguyên nhân.
