# Phân tích cơ chế CV — đang cập nhật
Cập nhật UTC: 2026-12-09 13:20:27

**Phạm vi:** test cũ đã mở, mọi kết quả dưới đây là exploratory. Không dùng test để fit/chọn cấu hình. Annotation-assisted ROI matching không phải detector hay dense tracking benchmark. Mask/activation edits với clean labels đo sensitivity, không đo counterfactual correctness.

## Điểm quan trọng trong đường đi feature
Audit runtime xác nhận DrivoR lấy 16 summary tokens/camera, qua neck, làm memory cho scorer. Patch probes trước đây không trực tiếp đo cùng feature mà scorer nhận. Can thiệp patch ở block cuối phải có tác động bằng 0 (negative control cấu trúc). So sánh patch và summary replacement ở block sớm hơn để kiểm tra truyền bằng chứng.

## CV correspondence theo depth
| Tác vụ (box annotation) | Depth | Accuracy trung bình theo scene | Scene CI | Số scene |
|---|---:|---:|---|---:|
| cross_view | 3 | 14.08% | [5.63, 24.2] | 30 |
| cross_view | 6 | 7.56% | [0.48, 17.56] | 30 |
| cross_view | 9 | 16.82% | [8.5, 25.89] | 30 |
| cross_view | 12 | 32.74% | [22.93, 43.8] | 30 |
| temporal | 3 | 22.46% | [13.03, 32.34] | 23 |
| temporal | 6 | 17.87% | [9.31, 27.88] | 23 |
| temporal | 9 | 20.75% | [11.28, 31.68] | 23 |
| temporal | 12 | 24.98% | [16.16, 34.71] | 23 |
| temporal_hungarian | 3 | 14.68% | [7.08, 24.15] | 26 |
| temporal_hungarian | 6 | 12.95% | [6.86, 19.94] | 26 |
| temporal_hungarian | 9 | 14.76% | [6.98, 24.38] | 26 |
| temporal_hungarian | 12 | 15.29% | [7.91, 25.25] | 26 |

Không đồng nhất appearance recovery với semantics hoặc ranking. Cross-view retrieval còn thấp và phụ thuộc GT ROI/amodal projection; cần đối chiếu projection, size, distance và class-matched negatives. Chỉ có 3 old test logs.

## Can thiệp object và token (test cũ)
| Can thiệp − control | Δ OOC (điểm %) | Scene CI | N |
|---|---:|---|---:|
| test/annotation_objects/exclusive_objects_blur/all | -0.54 | [-1.98, 0.53] | 39 |
| test/annotation_objects/relevant_objects_blur/all | -0.85 | [-2.42, 0.1] | 39 |
| test/detected_objects/critical_detected/all | -1.66 | [-5.78, 1.83] | 39 |
| test/token_transport/d12_all_patches/all | 0.00 | [0.0, 0.0] | 39 |
| test/token_transport/d12_control_patches/all | 0.00 | [0.0, 0.0] | 39 |
| test/token_transport/d12_object_patches/all | 0.00 | [0.0, 0.0] | 39 |
| test/token_transport/d12_summary/all | -20.14 | [-28.41, -12.26] | 39 |
| test/token_transport/d3_all_patches/all | -19.94 | [-28.29, -12.06] | 39 |
| test/token_transport/d3_control_patches/all | 0.59 | [-1.92, 3.61] | 39 |
| test/token_transport/d3_object_patches/all | -0.95 | [-2.85, 0.41] | 39 |
| test/token_transport/d3_summary/all | -0.00 | [-0.09, 0.09] | 39 |
| test/token_transport/d6_all_patches/all | -19.94 | [-28.28, -12.01] | 39 |
| test/token_transport/d6_control_patches/all | 0.60 | [-2.04, 3.61] | 39 |
| test/token_transport/d6_object_patches/all | -0.82 | [-2.72, 0.5] | 39 |
| test/token_transport/d6_summary/all | 0.25 | [-0.29, 0.85] | 39 |
| test/token_transport/d9_all_patches/all | -19.49 | [-27.65, -11.6] | 39 |
| test/token_transport/d9_control_patches/all | 0.65 | [-2.0, 4.16] | 39 |
| test/token_transport/d9_object_patches/all | -0.76 | [-2.71, 0.53] | 39 |
| test/token_transport/d9_summary/all | -0.48 | [-2.37, 1.39] | 39 |

Object relevance dùng constant-velocity proximity proxy, không phải oracle collision. Các scene mask rỗng được giữ trong số liệu all; số liệu nonempty riêng có trong JSON. Không suy luận object absence từ việc mask rỗng.

## Lỗi theo margin, novelty và thành phần metric
| Nhóm | Error rate | Scene CI | N scene |
|---|---:|---|---:|
| test/oracle_margin/0:0.01 | 47.30% | [41.78, 52.45] | 35 |
| test/oracle_margin/0.01:0.05 | 41.13% | [34.39, 47.53] | 35 |
| test/oracle_margin/0.05:0.2 | 38.28% | [30.79, 45.86] | 33 |
| test/oracle_margin/0.5:1.01 | 1.94% | [0.79, 3.5] | 33 |
| test/native_distance/0:0.25 | 32.10% | [24.85, 39.85] | 38 |
| test/native_distance/0.25:1 | 33.28% | [27.17, 39.38] | 39 |
| test/native_distance/1:2 | 33.56% | [25.77, 41.62] | 29 |
| test/native_distance/2:5 | 44.69% | [25.48, 68.0] | 7 |
| test/component/multiplicative_difference | 1.98% | [0.83, 3.53] | 33 |
| test/component/same_multiplicative | 42.10% | [35.58, 48.93] | 36 |
| test/oracle_margin/0.2:0.5 | 29.33% | [17.51, 42.21] | 25 |

## Readout, capacity, loss và adaptation
Cả checkpoint accuracy và regret được chọn bằng validation. Bảng dưới chọn theo validation regret trong mỗi nhóm, chưa áp gate bảo toàn native/OOC; không được tự coi các hàng này là online improvements.

| Nhóm | Cấu hình chọn bằng val | Val regret | Test regret | Test OOC | Test zero-multiplier |
|---|---|---:|---:|---:|---:|
| control/components_only/hardtop | control_components_only_w128_hardtop_s2 (regret) | 6.74 | 3.48 | 71.03% | 0.00% |
| control/components_only/listwise | control_components_only_w512_listwise_s5 (regret) | 5.08 | 2.62 | 80.21% | 0.00% |
| control/components_only/pair | control_components_only_w128_pair_s3 (regret) | 5.26 | 2.07 | 84.96% | 0.00% |
| control/components_trajectory/hardtop | control_components_trajectory_w0_hardtop_s2 (regret) | 6.49 | 5.34 | 71.58% | 0.00% |
| control/components_trajectory/listwise | control_components_trajectory_w128_listwise_s5 (regret) | 4.61 | 8.55 | 81.73% | 7.69% |
| control/components_trajectory/pair | control_components_trajectory_w0_pair_s2 (regret) | 6.32 | 4.80 | 72.46% | 0.00% |
| control/trajectory_only/hardtop | control_trajectory_only_w0_hardtop_s3 (regret) | 17.30 | 14.23 | 56.50% | 10.26% |
| control/trajectory_only/listwise | control_trajectory_only_w0_listwise_s3 (regret) | 17.66 | 11.93 | 56.34% | 7.69% |
| control/trajectory_only/pair | control_trajectory_only_w0_pair_s3 (regret) | 17.30 | 11.86 | 56.81% | 7.69% |
| dec/drivor/hardtop | dec_drivor_d3_w128_hardtop_s3_e160 (regret) | 5.55 | 4.47 | 80.93% | 2.56% |
| dec/drivor/listwise | dec_drivor_d3_w128_listwise_s5_e160 (accuracy) | 8.91 | 5.54 | 77.95% | 2.56% |
| dec/drivor/pair | dec_drivor_d4_w512_pair_s5_e160 (regret) | 5.40 | 4.37 | 79.57% | 2.56% |
| dec/gtrs/hardtop | dec_gtrs_d3_w512_hardtop_s2_e160 (regret) | 7.14 | 4.89 | 81.12% | 2.56% |
| dec/gtrs/listwise | dec_gtrs_d3_w512_listwise_s2_e160 (regret) | 8.27 | 12.58 | 72.24% | 10.26% |
| dec/gtrs/pair | dec_gtrs_d1_w128_pair_s5_e160 (regret) | 10.01 | 10.91 | 77.37% | 7.69% |
| rep/decoder/hardtop | rep_decoder_hardtop_s2 (regret) | 9.57 | 4.64 | 81.65% | 2.56% |
| rep/decoder/pair | rep_decoder_pair_s2 (regret) | 9.25 | 5.44 | 81.93% | 2.56% |
| rep/head/hardtop | rep_head_hardtop_s2 (regret) | 10.75 | 5.40 | 80.74% | 2.56% |
| rep/head/pair | rep_head_pair_s3 (regret) | 10.36 | 5.42 | 79.26% | 2.56% |
| rep/lora/hardtop | rep_lora_hardtop_s2 (regret) | 8.80 | 5.65 | 80.30% | 2.56% |
| rep/lora/pair | rep_lora_pair_s5 (regret) | 9.41 | 5.57 | 81.55% | 2.56% |
| rep/lora_both/hardtop | rep_lora_both_hardtop_s2 (regret) | 6.38 | 5.26 | 80.90% | 2.56% |
| rep/lora_both/pair | rep_lora_both_pair_s2 (regret) | 7.49 | 4.61 | 80.21% | 2.56% |
| rep/lora_matching/hardtop | rep_lora_matching_hardtop_s2 (regret) | 6.10 | 5.08 | 82.65% | 2.56% |
| rep/lora_matching/pair | rep_lora_matching_pair_s5 (regret) | 8.86 | 7.38 | 81.53% | 5.13% |
| rep/lora_semantic/hardtop | rep_lora_semantic_hardtop_s2_lr0.0001_aux1.0 (regret) | 8.14 | 7.15 | 82.70% | 5.13% |
| rep/lora_semantic/pair | rep_lora_semantic_pair_s5 (regret) | 8.84 | 5.51 | 82.49% | 2.56% |
| spatial/attention/hardtop | spatial_d6_attention_hardtop_s3 (regret) | 14.76 | 20.42 | 61.11% | 15.38% |
| spatial/attention/pair | spatial_d3_attention_pair_s5 (regret) | 11.52 | 23.44 | 71.78% | 20.51% |
| spatial/geometry/hardtop | spatial_d9_geometry_hardtop_s3 (regret) | 5.66 | 17.50 | 64.40% | 12.82% |
| spatial/geometry/pair | spatial_d9_geometry_pair_s5 (regret) | 9.23 | 20.88 | 70.78% | 17.95% |
| spatial/global/hardtop | spatial_d6_global_hardtop_s2 (regret) | 15.47 | 21.08 | 71.63% | 17.95% |
| spatial/global/pair | spatial_d6_global_pair_s3 (regret) | 18.81 | 21.18 | 63.58% | 17.95% |
| summary/drivor_summary_12/hardtop | summary_b12_dec3_w128_hardtop_s3 (regret) | 5.55 | 4.47 | 80.93% | 2.56% |
| summary/drivor_summary_12/pair | summary_b12_dec4_w512_pair_s5 (regret) | 5.40 | 4.37 | 79.57% | 2.56% |
| summary/drivor_summary_3/hardtop | summary_b3_dec4_w128_hardtop_s5 (regret) | 4.55 | 7.39 | 75.61% | 5.13% |
| summary/drivor_summary_3/pair | summary_b3_dec4_w512_pair_s5 (regret) | 4.48 | 8.67 | 75.90% | 5.13% |
| summary/drivor_summary_6/hardtop | summary_b6_dec3_w512_hardtop_s2 (regret) | 4.48 | 8.50 | 76.31% | 5.13% |
| summary/drivor_summary_6/pair | summary_b6_dec3_w128_pair_s5 (regret) | 4.53 | 8.04 | 75.11% | 5.13% |
| summary/drivor_summary_9/hardtop | summary_b9_dec3_w128_hardtop_s5 (regret) | 5.56 | 8.08 | 76.03% | 5.13% |
| summary/drivor_summary_9/pair | summary_b9_dec4_w128_pair_s5 (regret) | 6.69 | 6.02 | 75.82% | 2.56% |
| temporal/current/hardtop | temporal_current_hardtop_s3 (regret) | 14.55 | 14.31 | 63.48% | 10.26% |
| temporal/current/listwise | temporal_current_listwise_s2 (regret) | 13.81 | 10.61 | 72.62% | 7.69% |
| temporal/current/pair | temporal_current_pair_s5 (regret) | 13.68 | 13.52 | 72.93% | 10.26% |
| temporal/temporal/hardtop | temporal_temporal_hardtop_s5 (regret) | 15.63 | 23.05 | 62.06% | 17.95% |
| temporal/temporal/listwise | temporal_temporal_listwise_s3 (regret) | 17.11 | 23.15 | 56.18% | 17.95% |
| temporal/temporal/pair | temporal_temporal_pair_s3 (regret) | 25.05 | 22.14 | 58.29% | 17.95% |
| temporal/temporal_flow/hardtop | temporal_temporal_flow_hardtop_s2 (regret) | 15.11 | 22.62 | 59.10% | 17.95% |
| temporal/temporal_flow/listwise | temporal_temporal_flow_listwise_s5 (regret) | 13.66 | 28.94 | 59.29% | 23.08% |
| temporal/temporal_flow/pair | temporal_temporal_flow_pair_s2 (regret) | 20.46 | 14.45 | 66.36% | 10.26% |
| temporal/zero/hardtop | temporal_zero_hardtop_s5 (regret) | 21.46 | 17.39 | 66.41% | 15.38% |
| temporal/zero/listwise | temporal_zero_listwise_s3 (regret) | 21.07 | 17.26 | 73.43% | 15.38% |
| temporal/zero/pair | temporal_zero_pair_s2 (regret) | 24.38 | 17.50 | 69.58% | 15.38% |

## So sánh giữ nguyên các yếu tố còn lại
Mỗi hàng dùng checkpoint chọn theo validation regret, ghép cùng seed và hyperparameter. Delta = cấu hình sau − trước. Trung bình seeds trong từng scene trước bootstrap; CI theo log không bao gồm bất định do training seed. Chỉ bảng rút gọn đủ 3 seeds; toàn bộ so sánh nằm trong controlled_contrasts.json.

| Thay đổi | Controls | Seeds | Δ Val OOC (pp) | Δ Test OOC (pp) | Δ Test regret (pp) | Test log CI OOC |
|---|---|---|---:|---:|---:|---|
| decoder depth: 1 → 4 | {'model': 'drivor', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 4.79 | 4.65 | -2.86 | [2.18, 8.82] |
| decoder depth: 1 → 4 | {'model': 'drivor', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 4.96 | 4.65 | -2.86 | [2.18, 8.82] |
| decoder depth: 1 → 4 | {'model': 'drivor', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 4.96 | 4.65 | -2.86 | [2.18, 8.82] |
| fixed optimization budget: 160 → 480 | {'depth': 1, 'model': 'drivor', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 0.00 | 0.00 | 0.00 | [0.0, 0.0] |
| fixed optimization budget: 160 → 480 | {'depth': 4, 'model': 'drivor', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 0.00 | 0.00 | 0.00 | [0.0, 0.0] |
| head capacity: 128 → 512 | {'depth': 1, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 0.19 | -1.06 | 2.86 | [-1.71, 0.17] |
| head capacity: 128 → 512 | {'depth': 2, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 0.36 | -0.26 | 1.32 | [-1.08, 0.44] |
| head capacity: 128 → 512 | {'depth': 3, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | -1.60 | -1.13 | 0.59 | [-2.01, 0.14] |
| head capacity: 128 → 512 | {'depth': 4, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 0.06 | -0.77 | -1.36 | [-2.12, 0.62] |
| head capacity: 128 → 512 | {'depth': 1, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | -0.90 | 1.08 | 0.22 | [-3.39, 4.24] |
| head capacity: 128 → 512 | {'depth': 2, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | -0.69 | -0.93 | -0.33 | [-2.66, 1.63] |
| head capacity: 128 → 512 | {'depth': 3, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | 1.69 | -1.74 | -0.46 | [-2.64, 1.28] |
| head nonlinearity: 0 → 128 | {'depth': 1, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 4.53 | 5.07 | -4.45 | [3.21, 6.5] |
| head nonlinearity: 0 → 128 | {'depth': 2, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 8.37 | 6.46 | -2.17 | [3.6, 12.24] |
| head nonlinearity: 0 → 128 | {'depth': 3, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 8.06 | 5.53 | -1.13 | [2.23, 7.58] |
| head nonlinearity: 0 → 128 | {'depth': 4, 'model': 'drivor', 'objective': 'pair'} | [2, 3, 5] | 8.65 | 7.60 | -1.70 | [2.95, 10.25] |
| head nonlinearity: 0 → 128 | {'depth': 1, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | 5.14 | 8.06 | -6.64 | [2.61, 14.4] |
| head nonlinearity: 0 → 128 | {'depth': 2, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | -1.24 | -3.25 | -1.75 | [-5.8, -1.75] |
| head nonlinearity: 0 → 128 | {'depth': 3, 'model': 'gtrs', 'objective': 'pair'} | [2, 3, 5] | 0.15 | 0.30 | -3.34 | [-2.16, 2.9] |
| ranking objective: pair → hardtop | {'depth': 1, 'model': 'drivor', 'width': 128} | [2, 3, 5] | -0.07 | 0.11 | -2.32 | [-0.36, 0.86] |
| ranking objective: pair → hardtop | {'depth': 2, 'model': 'drivor', 'width': 128} | [2, 3, 5] | -0.74 | -1.51 | 2.00 | [-4.35, -0.66] |
| ranking objective: pair → hardtop | {'depth': 3, 'model': 'drivor', 'width': 128} | [2, 3, 5] | 0.06 | -0.41 | 0.40 | [-0.98, 0.2] |
| ranking objective: pair → hardtop | {'depth': 4, 'model': 'drivor', 'width': 128} | [2, 3, 5] | 0.00 | -0.64 | -0.20 | [-0.76, -0.02] |
| ranking objective: pair → hardtop | {'depth': 1, 'model': 'gtrs', 'width': 128} | [2, 3, 5] | -3.08 | -0.93 | 4.11 | [-3.45, 0.14] |
| ranking objective: pair → hardtop | {'depth': 2, 'model': 'gtrs', 'width': 128} | [2, 3, 5] | -0.80 | -0.18 | 0.26 | [-0.36, -0.02] |
| ranking objective: pair → hardtop | {'depth': 3, 'model': 'gtrs', 'width': 128} | [2, 3, 5] | 0.27 | 0.13 | -1.98 | [-0.15, 0.25] |
| summary backbone depth: 3 → 12 | {'depth': 4, 'model': 'drivor_summary', 'objective': 'pair', 'width': 128} | [2, 3, 5] | -0.64 | 6.77 | -3.37 | [-1.35, 15.34] |
| summary decoder depth: 1 → 4 | {'backbone_depth': 12, 'model': 'drivor_summary', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 4.96 | 4.65 | -2.86 | [2.18, 8.82] |
| summary decoder depth: 1 → 4 | {'backbone_depth': 3, 'model': 'drivor_summary', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 2.99 | 7.05 | -8.35 | [5.2, 8.93] |
| summary decoder depth: 1 → 4 | {'backbone_depth': 6, 'model': 'drivor_summary', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 2.02 | 6.47 | -9.32 | [1.9, 11.25] |
| summary decoder depth: 1 → 4 | {'backbone_depth': 9, 'model': 'drivor_summary', 'objective': 'pair', 'width': 128} | [2, 3, 5] | 1.49 | 4.75 | -6.02 | [0.44, 6.88] |
| summary capacity: 128 → 512 | {'backbone_depth': 12, 'depth': 1, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.20 | -1.06 | 2.86 | [-1.71, 0.17] |
| summary capacity: 128 → 512 | {'backbone_depth': 12, 'depth': 2, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.37 | -0.26 | 1.32 | [-1.08, 0.44] |
| summary capacity: 128 → 512 | {'backbone_depth': 12, 'depth': 3, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -1.66 | -1.13 | 0.59 | [-2.01, 0.14] |
| summary capacity: 128 → 512 | {'backbone_depth': 12, 'depth': 4, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.06 | -0.77 | -1.36 | [-2.12, 0.62] |
| summary capacity: 128 → 512 | {'backbone_depth': 3, 'depth': 1, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -0.45 | -0.75 | 0.90 | [-3.87, 0.08] |
| summary capacity: 128 → 512 | {'backbone_depth': 3, 'depth': 2, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 1.09 | -1.24 | 3.17 | [-2.26, 1.09] |
| summary capacity: 128 → 512 | {'backbone_depth': 3, 'depth': 3, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -1.24 | -1.79 | 0.64 | [-2.55, -1.26] |
| summary capacity: 128 → 512 | {'backbone_depth': 3, 'depth': 4, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -0.13 | 0.61 | 0.22 | [-0.39, 1.89] |
| summary capacity: 128 → 512 | {'backbone_depth': 6, 'depth': 1, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.13 | -0.19 | 4.14 | [-1.28, 0.63] |
| summary capacity: 128 → 512 | {'backbone_depth': 6, 'depth': 2, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.06 | -0.65 | 3.72 | [-1.09, 0.17] |
| summary capacity: 128 → 512 | {'backbone_depth': 6, 'depth': 3, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -0.46 | -1.00 | 1.87 | [-2.19, 0.6] |
| summary capacity: 128 → 512 | {'backbone_depth': 6, 'depth': 4, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.72 | -0.76 | 3.05 | [-3.32, 0.68] |
| summary capacity: 128 → 512 | {'backbone_depth': 9, 'depth': 1, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | 0.15 | -1.63 | 1.98 | [-2.87, -0.45] |
| summary capacity: 128 → 512 | {'backbone_depth': 9, 'depth': 2, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -2.17 | -3.89 | 6.98 | [-6.2, -2.32] |
| summary capacity: 128 → 512 | {'backbone_depth': 9, 'depth': 3, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -1.10 | -0.25 | 1.09 | [-1.55, 0.04] |
| summary capacity: 128 → 512 | {'backbone_depth': 9, 'depth': 4, 'model': 'drivor_summary', 'objective': 'pair'} | [2, 3, 5] | -0.53 | -1.81 | 2.23 | [-5.85, -0.77] |
| component trajectory input: components_only → components_trajectory | {'depth': 1, 'objective': 'pair', 'width': 128} | [2, 3, 5] | -4.73 | -4.47 | 1.38 | [-7.38, -2.6] |
| components versus trajectory: trajectory_only → components_trajectory | {'depth': 1, 'objective': 'pair', 'width': 128} | [2, 3, 5] | 0.76 | 2.80 | -28.02 | [-11.78, 14.2] |
| temporal evidence: current → temporal | {'objective': 'pair'} | [2, 3, 5] | 4.29 | -1.74 | -4.64 | [-13.9, 0.26] |
| motion evidence: temporal → temporal_flow | {'objective': 'pair'} | [2, 3, 5] | -0.35 | 2.85 | 2.27 | [1.35, 12.76] |
| image versus zero: zero → current | {'objective': 'pair'} | [2, 3, 5] | -6.53 | -4.60 | -1.65 | [-8.42, 0.84] |
| decoder adaptation: head → decoder | {'objective': 'pair'} | [2, 3, 5] | 0.42 | 0.51 | 0.50 | [-1.03, 3.13] |
| LoRA adaptation: head → lora | {'objective': 'pair'} | [2, 3, 5] | -0.83 | 0.04 | 0.85 | [-3.24, 3.87] |
| semantic auxiliary: lora → lora_semantic | {'objective': 'pair'} | [2, 3, 5] | 0.72 | 1.11 | 0.56 | [0.11, 1.94] |
| matching auxiliary: lora → lora_matching | {'objective': 'pair'} | [2, 3, 5] | -0.14 | -0.19 | 0.18 | [-3.31, 1.92] |
| joint CV auxiliary: lora → lora_both | {'objective': 'pair'} | [2, 3, 5] | 1.35 | -0.20 | -0.28 | [-2.79, 1.63] |

## Confidence trong scorer làm đảo ranking ở đâu?
Risk strength λ chỉ thay hệ số của log confidence NOC/DAC/DDC; giữ nguyên backbone và sáu đầu ra. λ = 0.1 được chọn bằng validation với gate OOC/native/regret cho nhánh xác nhận. Các test cũ dưới đây chỉ hỗ trợ chẩn đoán.

| Split | λ | OOC (%) | Native (%) | Regret (pp) | Zero multiplier (%) |
|---|---:|---:|---:|---:|---:|
| val | 0 | 73.03 | 74.33 | 13.05 | 13.79 |
| val | 0.1 | 70.04 | 72.98 | 7.50 | 6.90 |
| val | 0.25 | 67.63 | 70.92 | 7.84 | 6.90 |
| val | 0.5 | 65.35 | 69.06 | 8.27 | 6.90 |
| val | 1 | 62.84 | 67.16 | 8.79 | 6.90 |
| val | 2 | 60.76 | 65.25 | 9.83 | 6.90 |
| test | 0 | 77.69 | 82.21 | 2.73 | 0.00 |
| test | 0.1 | 73.37 | 76.97 | 3.63 | 0.00 |
| test | 0.25 | 71.23 | 73.70 | 3.94 | 0.00 |
| test | 0.5 | 69.41 | 70.81 | 5.16 | 0.00 |
| test | 1 | 67.37 | 67.89 | 5.93 | 0.00 |
| test | 2 | 65.30 | 65.07 | 6.33 | 0.00 |

Trong các cặp mà oracle xác nhận cả hai trajectory đều fully valid, 40.79% lỗi ranking có thứ tự TTC/progress/comfort đúng nhưng bị các term risk confidence đảo ngược. Đây là diagnostic dùng oracle, chưa phải quy tắc inference. Bỏ hoàn toàn risk có thể tăng ranking nhưng làm tăng zero-multiplier trên validation; không chọn λ=0 theo test.

## Trạng thái thực thi
Slurm 69465.1; heartbeat 2026-12-09T13:20:26Z. Lịch xác nhận fresh logs lúc 13:05 UTC; allocation hết 13:24:04 UTC. Trạng thái chi tiết: durable_state.json.

## Appearance và hình học box
Các probe ridge dùng cùng train/val/test và chọn alpha theo validation cho từng task. Box là annotation chiếu amodal, không phải output detector. Các MAE dưới đây là trung bình theo scene.

| Input | Val distance MAE (m) | Test distance MAE (m) | Test balanced class accuracy |
|---|---:|---:|---:|
| constant | 15.97 | 15.42 | 14.29% |
| geometry | 6.09 | 6.93 | 37.26% |
| appearance_d3 | 9.57 | 9.50 | 30.28% |
| appearance_geometry_d3 | 6.54 | 6.58 | 36.14% |
| appearance_d12 | 7.71 | 7.68 | 37.41% |
| appearance_geometry_d12 | 5.36 | 5.61 | 40.88% |

Feature block 12 + hình học giảm MAE test khoảng cách so với geometry-only. Xem paired scene/log CI trong geometry_controls.json. Geometry-only đã mạnh: probe cũ có MAE cao chưa chứng minh backbone mất depth. Class accuracy cũng phụ thuộc tín hiệu box/camera; không đồng nhất với object detection mAP.

## Auxiliary CV loss: raw feature hay projector?
Checkpoint cố định theo validation regret. Raw ROI extraction được kiểm tra khớp cache frozen trước khi đo adapted model. So sánh projector có thêm tham số/supervision; không dùng riêng nó để tuyên bố raw representation tốt hơn.

| Model | Raw cross-view test (%) | Δ raw vs frozen (pp) | Learned projector (%) |
|---|---:|---:|---:|
| rep_lora_both_pair_s2 | 43.57 | 10.83 | 40.29 |
| rep_lora_both_pair_s3 | 39.88 | 7.14 | 50.11 |
| rep_lora_both_pair_s5 | 42.21 | 9.46 | 49.25 |
| rep_lora_matching_pair_s2 | 40.16 | 7.42 | 53.46 |
| rep_lora_matching_pair_s3 | 43.22 | 10.48 | 44.94 |
| rep_lora_matching_pair_s5 | 39.55 | 6.81 | 49.77 |
| rep_lora_pair_s2 | 33.20 | 0.46 | — |
| rep_lora_pair_s3 | 33.52 | 0.78 | — |
| rep_lora_pair_s5 | 34.17 | 1.43 | — |
| rep_lora_semantic_pair_s2 | 35.23 | 2.49 | — |
| rep_lora_semantic_pair_s3 | 37.21 | 4.47 | — |
| rep_lora_semantic_pair_s5 | 36.59 | 3.85 | — |

Đối chiếu thêm matched LoRA vs auxiliary-LoRA trong controlled_contrasts.json. Một seed chưa đủ để quy nguyên nhân cho auxiliary loss. Không dùng các kết quả CV này để fit trên test.

## Độ tin cậy attribution
75 scene eligible; 144 pair đạt completeness, 6 pair chưa đạt. Heatmap không đạt bị loại khỏi thống kê diễn giải. Tối đa 256 integration steps; threshold abs error ≤ 0.05 + 0.1×abs(score delta).
Deletion so top 10% attribution với mask ngẫu nhiên cùng hàng/diện tích. Đây là sensitivity của scorer, không phải correctness trên cảnh can thiệp. Kết quả và CIs trong attribution_quality_summary.json.

## Giới hạn convergence
Các sweep cũ ghi epochs=480 vẫn có early stopping patience=40; không thể coi là đã chạy đủ 480 epochs. Chưa dùng các cấu hình này để kết luận đã loại trừ lỗi optimization.

Completed model configurations: 682. ROI probes saved separately in metrics/probe_*.json, with predictions and checkpoints.

## Cách diễn giải fail
- Patch semantics/correspondence tốt nhưng summary intervention khác patch intervention: xem xét khâu truyền/compress evidence, không tự quy lỗi backbone.
- Head capacity hoặc convergence sửa được lỗi với feature cố định: bằng chứng cho readout/optimization bottleneck, chưa phải representation formation.
- Thay objective/checkpoint giảm regret mà pair accuracy không tăng: mục tiêu huấn luyện/selection không khớp top-1.
- Auxiliary CV loss cải thiện probe nhưng không cải thiện ranking: information recoverability chưa đủ; cần kiểm tra utilization.
- LoRA + auxiliary CV cải thiện cả val ranking/regret và fresh logs: hỗ trợ khả năng sửa bằng representation adaptation, cần kiểm soát extra supervision và nhiều seeds.

## Artifacts
PLAN.md; configs/queue.json; queue_state.json; objects/; objects_pair/; detections/; token_transport/; metrics/; checkpoints/; fresh/. Resource utilization in resource_usage.csv when monitor is active.


## Separate late-layer recurrence / patch amplification, completed 2026-12-09
124 intervention configurations ×68development scenes (29val,39test). Original DrivoR frozen; layer9–12. Validation chooses repeat11 and critical gain layer9 alpha2 top25%. Test valid-only OOC: clean57.26%, repeat9/10/11/12=39.74/47.34/52.09/43.03%; criticalgain57.94%, matchedrandom17/29=59.62/59.91%. Selected recurrence delta−5.17pp CI[-6.44,-1.95]. Selectedgain +0.68pp CI[-2.16,+6.97], regret worsens .0593→.0780. Gain after11 nearly canceled by next pre-attention LayerNorm; after12 cannot reach prefix scene readout. Full results: late_layer_interventions/KET_QUA.md. No mixed recurrence+gain arms, no oracle-based saliency.


## Follow-up11Dec: post-LN V gain, confidence mechanism and genuinely new16log confirmation
296frozen configurations on29val/39test; no recurrence benefit. Selected V gain layer12 alpha1.5 top25%: prior14log valid-only OOC51.21→54.59%, regret8.87→7.87PDMSpoints. Risk-only recomposition54.13%, quality-only51.22%; invalidDAC mean probability.283→.326. CEM drops89.64→88.02due3newDACzero tails; all5x64samples/means in3cases independently labelled(2934trajectories), valid samples remain but elites often invalid. Official footprint outside.3789/.1040/.0081m. Risk-preserving hybrid across3optimizerseeds2/3/5 prior14logs+0.454PDMSpoints CI[-.441,+1.508]. Frozen new140scenes16logs: primary hybrid_min92.433vsTOAD92.052, +.381CI[-.091,+1.082], practical gate false. Native anchor92.416; no confirmed search gain beyond native. New-cohort inference hashed before outcomes opened; no reselection. Full accessible report: ../../reports/EXPERIMENTS_20261211.md.
