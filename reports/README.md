# Reports Index

All research reports, experiment logs, and reproducibility metadata are organized by topic:

## 1. Overview & Reproducibility (`overview/`)
- [research_synthesis.md](overview/research_synthesis.md) — Master synthesis of Proposals 1/2, CV probes, robustness, gradients, late-layer interventions, and confirmation studies.
- [dataset_a_and_backbone.md](overview/dataset_a_and_backbone.md) — Supervised dataset for Algorithm A (`cv-ad-a-image-patch-actions:v2`), input→label schema, splits, and backbone policy.
- [reproducibility.md](overview/reproducibility.md) — Git vs local artifact scope, upstream revisions, and re-run instructions.

## 2. Late-Layer Follow-Up (`late_layer_followup/`)
- [late_layer_v_gain_and_cem_audit.md](late_layer_followup/late_layer_v_gain_and_cem_audit.md) — Post-LN V gain, risk confidence audit, CEM failure/footprint audit, and 140-scene / 16-log confirmation.

## 3. Visual & Patch Interventions (`visual_interventions/`)
- [decision_confidence_interventions.md](visual_interventions/decision_confidence_interventions.md) — 2×3/cam blur/sharpen interventions measuring decision-making potential & confidence shifts.
- [relative_blur_interventions.md](visual_interventions/relative_blur_interventions.md) — Keeping salient patterns sharp while blurring background (12 dev + 103 confirmation scenes).
- [top5_visual_features_study.md](visual_interventions/top5_visual_features_study.md) — Top-5 56×56 & 28×28 visual patches, controls, pairwise interaction, and dose-response.
- [top5_visual_features_insights.md](visual_interventions/top5_visual_features_insights.md) — Plain-language digest of Top-5 visual features and brightness/edge controls.
- [patch_interaction_bruteforce.md](visual_interventions/patch_interaction_bruteforce.md) — Brute-force patch interaction landscapes (239,460 configs + 9-level fine sweep).
- [multipatch_labels_and_cnn.md](visual_interventions/multipatch_labels_and_cnn.md) — 211,236 multi-patch interaction labels (3–5th order) and CNN+MLP experiments.
- [independent_logs_expansion_plan.md](visual_interventions/independent_logs_expansion_plan.md) — Pre-registered 300-log / 900-scene independent expansion plan.
- [independent_logs_expansion_results.md](visual_interventions/independent_logs_expansion_results.md) — Results summary for the 300-log / 900-scene independent expansion.

## 4. Paper Visual-Interactions Study (`paper_visual_interactions/`)
- [study_protocol.md](paper_visual_interactions/study_protocol.md) — Pre-registered experimental design & protocol (300 scenes / 100 logs).
- [interim_development_snapshot.md](paper_visual_interactions/interim_development_snapshot.md) — Preliminary 85-scene / 32-log dev snapshot prior to unblinding.
- [visual_interactions_paper_results.md](paper_visual_interactions/visual_interactions_paper_results.md) — Complete 300-scene / 100-log study results, controls, and cross-scorer evaluation.

## 5. Reproducibility & Audit Metadata (`metadata/`)
- [followup_validation.json](metadata/followup_validation.json)
- [artifact_manifest.json](metadata/artifact_manifest.json)
- [local_artifacts.json](metadata/local_artifacts.json)
- [snapshot_validation.json](metadata/snapshot_validation.json)
- [upstream_revisions.json](metadata/upstream_revisions.json)
