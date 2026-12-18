# CV-AD — visual grounding và trajectory scoring

Thông tin về dataset giám sát cho giải thuật A, cấu trúc input→label, thống kê split và backbone policy dùng để sinh nhãn nằm trong [Dataset A và backbone policy](reports/DATASET_A_AND_BACKBONE.md). Dataset được lưu thành W&B Artifact [cv-ad-a-image-patch-actions:v2](https://wandb.ai/hust_edu_vn/cv-ad-visual-interactions/artifacts/dataset/cv-ad-a-image-patch-actions/v2).

[Giải thích dễ hiểu: SUMMARY.md](SUMMARY.md) — đọc ý nghĩa kết quả và ví dụ trước.

[Tổng hợp toàn bộ kết quả, insight và giới hạn](reports/TONG_HOP_KET_QUA.md) — cập nhật ngày 11/12/2026.

[Vòng11/12: V gain, risk confidence, CEM failure audit và kiểm chứng140cảnh/16log mới](reports/EXPERIMENTS_20261211.md).

[Pilot feature refiner theo decision potential: mã mới, 89 cảnh train, 29 validation, 39 test development](runs/cv_deep_20261209/decision_feature_refiner_v2_20261211/REPORT.md).

[V3 track-aware refiner: feature matching, KLT, gradient/flow, utility hướng blur/sharpen; kết quả flow-fixed và giới hạn](runs/cv_deep_20261209/decision_feature_refiner_v3_flowfixed_20261211/REPORT.md).

| Nhóm nghiên cứu | Báo cáo |
|---|---|
| Proposal 1/2 ban đầu | [Kết quả](runs/toad_visual_grounding_20261209_0143_v2/KET_QUA.md), [full report](runs/toad_visual_grounding_20261209_0143_v2/FINAL_REPORT.md) |
| CV mechanisms, head/readout, matching/tracking | [Insights](runs/cv_deep_20261209/INSIGHTS.md), [CV diagnostics](runs/cv_deep_20261209/CV_DIAGNOSTICS.md) |
| Lỗi ranking OOC và khi thêm native | [Common OOC](runs/cv_deep_20261209/CROSS_SCORER_ERROR_RATES.md), [native-inclusive](runs/cv_deep_20261209/NATIVE_INCLUSIVE_ERROR_RATES.md) |
| Non-critical patch robustness | [Paired results](runs/cv_deep_20261209/NONCRITICAL_PAIRED.md) |
| Temporal/spatial gradient và auxiliary heads | [Tổng hợp](runs/cv_deep_20261209/intensity_gradient/KET_QUA_GRADIENT.md) |
| Lặp layer và khuếch đại patch, hai nhánh riêng | [Kết quả](runs/cv_deep_20261209/late_layer_interventions/KET_QUA.md) |
| Xác nhận trên 103 cảnh/14 log mới và CEM | [Confirmation](runs/cv_deep_20261209/CONFIRMATION.md) |

Thí nghiệm development trên NAVSIM navtrain; oracle là **raw single-stage PDMS**, không phải EPDMS. Báo cáo phân biệt OOC riêng từng scorer với OOC chung, accuracy so cặp với top‑1 regret, và probe/sensitivity với driving improvement.

Mã chạy ở [`experiments/`](experiments/). Git lưu reports, configurations và numerical evidence; ảnh, model weights, feature caches và vendor checkouts giữ tại máy thí nghiệm. Xem [tái lập](reports/REPRODUCIBILITY.md), [upstream revisions](reports/upstream_revisions.json) và [artifact manifest](reports/artifact_manifest.json).
