# Xác nhận trên log mới
Scenes=103, logs=14. Model selection chỉ dùng validation cũ; không fit/tune bằng các nhãn này.

| Method | OOC % | Regret (PDMS points) | Zero multiplier % |
|---|---:|---:|---:|
| control_components_only_w512_listwise_s5_regret | 71.34 | 8.69 | 6.80 |
| control_components_trajectory_w128_listwise_s5_regret | 75.25 | 9.18 | 8.74 |
| control_trajectory_only_w0_hardtop_s3_regret | 57.82 | 22.88 | 21.36 |
| dec_drivor_d3_w128_pair_s3_e160_regret | 76.77 | 15.71 | 14.56 |
| dec_drivor_d4_w512_pair_s5_e160_regret | 76.65 | 10.60 | 8.74 |
| dec_gtrs_d1_w128_pair_s5_e160_regret | 75.38 | 17.02 | 16.50 |
| dec_gtrs_d3_w512_hardtop_s2_e480_regret | 76.19 | 13.00 | 11.65 |
| original_drivor | 61.74 | 8.87 | 5.83 |
| original_gtrs | 67.75 | 6.98 | 4.85 |
| rehead_lora_adapter2_pair_s2_regret | 76.20 | 14.28 | 12.62 |
| rehead_lora_matching_adapter3_pair_s2_regret | 76.79 | 11.91 | 10.68 |
| rep_decoder_pair_s2_regret | 76.06 | 11.46 | 10.68 |
| rep_head_pair_s3_regret | 75.55 | 12.69 | 11.65 |
| rep_lora_both_hardtop_s2_regret | 76.43 | 13.18 | 12.62 |
| rep_lora_hardtop_s2_regret | 71.31 | 12.51 | 10.68 |
| rep_lora_matching_hardtop_s2_regret | 76.90 | 13.28 | 11.65 |
| rep_lora_semantic_hardtop_s2_lr0.0001_aux1.0_regret | 75.32 | 21.14 | 20.39 |
| risk_attenuation_validation_selected | 66.53 | 6.93 | 4.85 |
| spatial_d3_attention_pair_s5_regret | 66.35 | 27.94 | 27.18 |
| spatial_d6_global_hardtop_s2_regret | 66.95 | 22.94 | 22.33 |
| spatial_d9_geometry_hardtop_s3_regret | 61.83 | 22.74 | 22.33 |
| summary_b12_dec4_w512_pair_s5_regret | 76.65 | 10.60 | 8.74 |
| summary_b3_dec4_w512_pair_s5_regret | 71.56 | 22.23 | 21.36 |
| summary_b6_dec3_w512_hardtop_s2_regret | 71.38 | 20.23 | 19.42 |
| summary_b9_dec3_w128_hardtop_s5_regret | 71.11 | 15.40 | 12.62 |

## CEM downstream (fresh logs)
| Method | Raw single-stage PDMS x100 | Delta vs original TOAD |
|---|---:|---:|
| anchor | 89.45 | -0.19 |
| attenuated_calibrated | 89.45 | -0.20 |
| attenuated_raw | 89.34 | -0.30 |
| original_toad | 89.64 | 0.00 |

Paired scene/log confidence intervals and val gates are in FINAL_CONFIRMATION.json. A descriptive bank-ranking result alone is not a CEM/online success.
