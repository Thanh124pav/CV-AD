# Experiments Directory (Clustered by Purpose)

All experiment scripts are organized into 13 domain clusters under `experiments/`, while shell and Slurm job wrappers live in [`scripts/`](../scripts/) and reusable Lightning/Hydra modules live in [`src/`](../src/) and [`configs/`](../configs/).

## Clusters

| Cluster | Files | Purpose |
|---|---:|---|
| [`core/`](core/) | 19 | Shared runtime (`common.py`), bank building (`build_bank.py`), NAVSIM raw-PDMS oracles, queue/supervisor orchestration |
| [`cross_architecture/`](cross_architecture/) | 13 | DrivoR, GTRS-Aug, and SparseDriveV2 scoring, depth extraction, and downstream oracles |
| [`readout_training/`](readout_training/) | 10 | Frozen-feature readout head training (DrivoR, GTRS, decoder-prefix, fallbacks) and wait-launchers |
| [`visual_grounding/`](visual_grounding/) | 16 | Visual interventions, scene-shuffle/context controls, linear probes, validation diagnosis, and study reporting |
| [`cv_diagnostics/`](cv_diagnostics/) | 20 | Deep CV mechanism probes, detection/tracking/photometric audits, token transport, and cross-scorer error rates |
| [`representation_adaptation/`](representation_adaptation/) | 12 | Head diagnosis, LoRA representation adaptation, spatial/summary/temporal readouts |
| [`confirmation_and_risk/`](confirmation_and_risk/) | 12 | Fresh/expanded/independent-log confirmation runs and risk-aware CEM pipelines |
| [`gradient_forecasting/`](gradient_forecasting/) | 26 | Spatial/temporal vision-gradient forecasting, dense/factorized heads, and gradient-auxiliary LoRA |
| [`late_layer_interventions/`](late_layer_interventions/) | 19 | Late-layer V-gain interventions, followup CEM/hybrid audits, and 140-scene confirmation |
| [`visual_feature_interventions/`](visual_feature_interventions/) | 12 | Noncritical token pruning, Top-5 visual features, and relative-blur interventions |
| [`decision_refinement/`](decision_refinement/) | 9 | Decision-confidence interventions and coarse / causal-patch decision-feature refiners |
| [`patch_interactions/`](patch_interactions/) | 12 | Brute-force patch interaction landscapes and multi-patch CNN/MLP studies (Algorithm A) |
| [`paper_visual_interactions/`](paper_visual_interactions/) | 18 | Self-contained 300-scene / 100-log visual-interactions paper pipeline |

## Renamed Versioned Scripts

All ambiguous `v2` (and `v3`) filenames were renamed to specify their exact role (NAVSIM raw single-stage PDMS oracle, shared 201-candidate common bank, or causal track-aware patch refiner):

| Previous Path | New Path |
|---|---|
| `experiments/v2_canonical.py` | `experiments/core/oracle_navsim_official_raw_pdms.py` |
| `experiments/v2_oracles.py` | `experiments/core/oracle_toad_raw_pdms.py` |
| `experiments/v2_audit.py` | `experiments/core/audit_raw_pdms_metric_cache.py` |
| `experiments/profile_v2.py` | `experiments/core/profile_raw_pdms_scorer.py` |
| `experiments/prepare_v2_common.py` | `experiments/core/prepare_shared_common_bank.py` |
| `experiments/train_heads_v2.py` | `experiments/readout_training/train_heads_shared_bank.py` |
| `experiments/train_gtrs_heads_v2.py` | `experiments/readout_training/train_gtrs_heads_shared_bank.py` |
| `experiments/train_drivor_decoder_v2.py` | `experiments/readout_training/train_drivor_decoder_shared_bank.py` |
| `experiments/launch_v2_heads.py` | `experiments/readout_training/launch_shared_bank_heads.py` |
| `experiments/launch_v2_gtrs.py` | `experiments/readout_training/launch_shared_bank_gtrs.py` |
| `experiments/launch_v2_fallback.py` | `experiments/readout_training/launch_shared_bank_fallback.py` |
| `experiments/visual_interventions_v2.py` | `experiments/visual_grounding/visual_interventions_shared_bank.py` |
| `experiments/scene_shuffle_v2.py` | `experiments/visual_grounding/scene_shuffle_shared_bank.py` |
| `experiments/dev_diagnosis_v2.py` | `experiments/visual_grounding/dev_diagnosis_shared_bank.py` |
| `experiments/cv_deep/decision_feature_refiner_v3.py` | `experiments/decision_refinement/decision_feature_refiner_causal_patch.py` |
