# CV-AD — Visual Grounding & Trajectory Scoring for Autonomous Driving

**CV-AD** is an empirical research codebase investigating how camera-based autonomous driving trajectory scorers use visual representations to rank candidate trajectories. Built on **NAVSIM** (`navtrain` / `navtest` from OpenScene) and organized following the **[Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template)**, the repository studies visual grounding, deep computer-vision mechanisms, representation adaptation, late-layer interventions, and multi-patch visual interactions.

---

## Research Motivation & Key Finding

Offline trajectory scorers take current multi-camera images, ego history, and a candidate trajectory bank, and must score hypothetical futures without rendered future frames. Cross-scorer diagnostics on shared out-of-collection (OOC) candidates expose the central bottleneck:

| Ranking Task (Common OOC Candidates) | DrivoR | GTRS-Aug | Mean |
|---|---:|---:|---:|
| One fully valid vs. one invalid trajectory | **98.20%** | **93.34%** | **95.77%** |
| Both trajectories fully valid, differing in quality | **57.26%** | **58.46%** | **57.86%** |

Scorers reliably filter out invalid trajectories, yet struggle to distinguish *good* from *better* among fully valid candidates. CV-AD systematically diagnoses this gap and evaluates whether visual interventions, readout heads, LoRA adaptation, late-layer scaling, or learned patch-level policies improve trajectory ranking and downstream CEM planning.

---

## Datasets Used in Experiments

All driving scenes are sourced from **NAVSIM / OpenScene** (`OpenDriveLab/OpenScene`, revision `a76f840b`) with 4 synchronized RGB cameras (`CAM_F0`, `CAM_B0`, `CAM_L0`, `CAM_R0`, resized to `1148×672`) and evaluated with **NAVSIM-v2 raw single-stage PDMS** (`LogReplayTrafficAgents`, human penalty filter disabled; not EPDMS or NAVHARD).

| Dataset / Cohort | Scale & Splits | Candidate Bank / Labels | Purpose |
|---|---|---|---|
| **Canonical Development Cohort** (`navtrain`) | 157 scenes / 12 logs (89 train / 29 val / 39 test; log-disjoint 7 / 2 / 3) | 577 candidates/scene; 201 oracle-labelled/scene (64 DrivoR native + 64 GTRS top-64 + 73 common OOC; 31,557 labels) | Proposals 1 & 2, readout heads, CV mechanism probes, LoRA, gradient & patch studies |
| **Held-Out Confirmation Cohort I** (`navtrain`) | 103 scenes / 14 new logs | Frozen validation-selected configs; pre-committed outcome opening | Cross-architecture, gradient, late-layer, relative-blur, and CEM confirmation |
| **Held-Out Confirmation Cohort II** (`navtrain`) | 140 scenes / 16 new logs | Pre-committed primary gate (`PRECOMMIT.json` + SHA-256 `OUTCOME_OPENING.json`) | Post-LayerNorm V-gain & hybrid risk-CEM follow-up confirmation |
| **Paper Visual-Interactions Study** (`navtrain` + `navtest`) | 300 scenes / 100 logs (plus official `navtest` unblinding) | Matched multi-camera patch controls, cross-scorer & downstream CEM | Full visual-feature interaction study |
| **Independent-Logs Expansion** (`navtrain`) | 900 scenes / 300 independent logs / 108 new recording sessions | Session-disjoint expansion benchmark | Out-of-session generalization of multi-patch CNN / HGB policies |
| **Supervised Dataset A** ([W&B `cv-ad-a-image-patch-actions:v2`](https://wandb.ai/hust_edu_vn/cv-ad-visual-interactions/artifacts/dataset/cv-ad-a-image-patch-actions/v2)) | 900 scenes (681 train / 219 val; 623 / 194 with quality supervision), 3,600 RGB images | 1,480,457 teacher-measured patch intervention configs (`a ∈ [-1, 1]` blur/sharpen); ~785 MB, release `v1_2341c3c3b598` | Supervised patch-action learning for Algorithm A (see [dataset_a_and_backbone.md](reports/overview/dataset_a_and_backbone.md)) |

---

## Policy Backbones & Scorers Evaluated

Upstream source repositories and exact commits are pinned in [reports/metadata/upstream_revisions.json](reports/metadata/upstream_revisions.json).

| Policy / Scorer | Upstream Repo & Commit | Visual Encoder & Checkpoint | Role in Experiments |
|---|---|---|---|
| **DrivoR / TOAD** *(Primary)* | [`valeoai/TOAD`](https://github.com/valeoai/TOAD) (`cfa88e00`) | **DINOv2 ViT-S/14 Reg4** (`vit_small_patch14_reg4_dinov2.lvd142m`) + DrivoR NAVSIM-v2 scorer (`epoch_29_54.6.ckpt`, SHA-256 `fecabf4c…`) | Primary frozen backbone, CEM trajectory optimizer, readout/LoRA/late-layer target, and teacher policy generating Dataset A labels |
| **GTRS-Aug** | [`NVlabs/GTRS`](https://github.com/NVlabs/GTRS) (`92a740de`) | **VoVNet** visual backbone (`gtrs_aug_vov.ckpt`, `gtrs_teacher_backbone.pt`) + 8,192-trajectory vocabulary (top-64 native set) | Cross-architecture scorer comparison, visual-depth readout training, and cross-scorer visual intervention checks |
| **SparseDriveV2** | [`swc-17/SparseDriveV2`](https://github.com/swc-17/SparseDriveV2) (`696ef779`) | Sparse end-to-end driving backbone | Cross-architecture canonical native & shared-bank oracle comparison |
| **NAVSIM-Official** | [`autonomousvision/navsim`](https://github.com/autonomousvision/navsim) (`0a380a90`) | `PDMSimulator`, `PDMScorer`, `LogReplayTrafficAgents` | Canonical raw single-stage PDMS oracle evaluator |

---

## Core Research Tracks

1. **Visual Grounding & Readout Heads** ([`experiments/visual_grounding/`](experiments/visual_grounding/), [`experiments/readout_training/`](experiments/readout_training/)) — Corridor blur/sharpen interventions, route/ego-matched cross-log scene shuffling, linear probes, and matched-capacity frozen-feature readouts across backbone depths.
2. **CV Diagnostics & Representation Adaptation** ([`experiments/cv_diagnostics/`](experiments/cv_diagnostics/), [`experiments/representation_adaptation/`](experiments/representation_adaptation/)) — Faster R-CNN detection, cross-view/temporal feature matching, SIFT/RANSAC, Farnebäck optical flow, detector-seeded KLT tracking, integrated gradients, and LoRA adaptation.
3. **Gradient Forecasting & Late-Layer Interventions** ([`experiments/gradient_forecasting/`](experiments/gradient_forecasting/), [`experiments/late_layer_interventions/`](experiments/late_layer_interventions/)) — Spatial/temporal intensity-gradient auxiliary heads, post-LN patch-V gain, risk-confidence calibration, and CEM footprint/search audits.
4. **Patch Interactions & Algorithm A** ([`experiments/visual_feature_interventions/`](experiments/visual_feature_interventions/), [`experiments/decision_refinement/`](experiments/decision_refinement/), [`experiments/patch_interactions/`](experiments/patch_interactions/), [`experiments/paper_visual_interactions/`](experiments/paper_visual_interactions/)) — Non-critical token pruning, Top-5 visual features, relative blur, brute-force multi-patch interaction landscapes, and CNN/MLP patch-action learners.

---

## Repository Structure (Lightning-Hydra-Template)

```text
CV-AD/
├── configs/                # Hydra configs (train.yaml, eval.yaml, data/, model/, trainer/, experiment/)
├── data/                   # Scene manifest (manifest.json)
├── experiments/            # 198 experiment scripts clustered into 13 purpose-based packages
├── reports/                # Reconstructed research reports & reproducibility metadata
├── runs/                   # Preserved historical run outputs, metrics, configs, and figures
├── scripts/                # Environment setup & Slurm job scripts (env.sh, *.sbatch)
├── src/                    # Core Python package (LightningDataModule, LightningModule, Hydra entrypoints)
├── tests/                  # Repository structure, syntax, and markdown link verification tests
├── pyproject.toml          # Package metadata & dependencies
└── requirements.txt        # Core Python requirements
```

See [experiments/README.md](experiments/README.md) for all 13 experiment clusters and [reports/README.md](reports/README.md) for the complete report catalog.

---

## Quick Start

```bash
# 1. Install package & configure local paths
pip install -e ".[dev]"
cp .env.example .env

# 2. Train a shared-bank readout head with Hydra + PyTorch Lightning
python src/train.py experiment=visual_grounding/drivor_readout_shared_bank

# 3. Override trainer or seed from CLI
python src/train.py trainer=cpu seed=3

# 4. Evaluate a checkpoint
python src/eval.py ckpt_path=/path/to/checkpoint.ckpt

# 5. Run repository verification tests
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

---

## Reports & Reproducibility

Start with the plain-language walkthrough in [SUMMARY.md](SUMMARY.md) or the master synthesis in [reports/overview/research_synthesis.md](reports/overview/research_synthesis.md).

| Topic | Report / Reference |
|---|---|
| Plain-language guide & examples | [SUMMARY.md](SUMMARY.md) |
| Full research synthesis | [reports/overview/research_synthesis.md](reports/overview/research_synthesis.md) |
| Dataset A & frozen DrivoR backbone | [reports/overview/dataset_a_and_backbone.md](reports/overview/dataset_a_and_backbone.md) |
| Late-layer V-gain, risk confidence & 140-scene confirmation | [reports/late_layer_followup/late_layer_v_gain_and_cem_audit.md](reports/late_layer_followup/late_layer_v_gain_and_cem_audit.md) |
| Patch interventions, Top-5 features, relative blur & CNN | [reports/README.md](reports/README.md#3-visual--patch-interventions-visual_interventions) |
| Paper Visual Interactions study (300 scenes / 100 logs) | [reports/paper_visual_interactions/visual_interactions_paper_results.md](reports/paper_visual_interactions/visual_interactions_paper_results.md) |
| Initial Proposal 1/2 study | [FINAL_REPORT.md](runs/toad_visual_grounding_20261209_0143_v2/FINAL_REPORT.md), [KET_QUA.md](runs/toad_visual_grounding_20261209_0143_v2/KET_QUA.md) |
| CV mechanisms, error rates & confirmation | [INSIGHTS.md](runs/cv_deep_20261209/INSIGHTS.md), [CROSS_SCORER_ERROR_RATES.md](runs/cv_deep_20261209/CROSS_SCORER_ERROR_RATES.md), [CONFIRMATION.md](runs/cv_deep_20261209/CONFIRMATION.md) |
| Reproducibility & artifact provenance | [reproducibility.md](reports/overview/reproducibility.md), [upstream_revisions.json](reports/metadata/upstream_revisions.json), [artifact_manifest.json](reports/metadata/artifact_manifest.json) |

Git tracks source code, Hydra configs, reports, and compact numerical evidence; raw sensor images, model weights, feature caches, and external checkouts stay on the experiment host.
