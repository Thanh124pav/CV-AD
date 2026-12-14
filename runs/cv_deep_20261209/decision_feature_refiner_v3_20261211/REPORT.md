# Track-aware decision feature refiner V3

**Superseded:** this run used cached flow velocity (pixels/second) directly as frame displacement when warping prior patch features. The corrected rerun is in [`../decision_feature_refiner_v3_flowfixed_20261211/REPORT.md`](../decision_feature_refiner_v3_flowfixed_20261211/REPORT.md). Numbers below are retained for audit only and must not be used as the final result.

**Status: research prototype, not enabled in the driving policy.** The utility-guided version yields a small gain on this old fixed-bank cohort, but its scene-bootstrap interval includes zero and the test set contains only three logs. It needs fresh-log and downstream/CEM confirmation before deployment.

## What changed from V2

- 12×21 patch grid per camera instead of 2×3 coarse cells. Eight object or motion/gradient proposals per scene are perturbed with blur and unsharp masking; the label is the finite-difference change in top-eight trajectory score margins. A high-impact proposal pair is also probed for non-additive response.
- Current and previous frozen ViT block-3/block-12 patches are matched after backward-flow warping. Inputs also include camera-motion-compensated residual flow, signed photometric temporal derivative, spatial image gradient, detector confidence, and forward/backward-validated KLT reliability. A 15,714-parameter local-attention network combines these mid/late and CV features.
- Decision potential alone does **not** specify whether to sharpen or blur. A separate 1,362-parameter head learns the train-only oracle ranking utility of each edit direction, and selects the sign per patch. Validation chose the gentler 0.15 edit strength; 0.30 failed the regret guard. Oracle labels are not model inputs at inference.

The data loader reads only current/past visual cache fields. It deliberately excludes `moving_object_roi`, `gt_overlap`, GT track IDs and future annotations from inference. Frozen DrivoR, 577 trajectories and raw single-stage PDMS oracle are unchanged.

## Fixed-bank results

Quality and native are pairwise ranking accuracies. Regret is raw PDMS points; lower is better. All values are scene means.

| Split | Method | Quality | Native | Regret |
|---|---|---:|---:|---:|
| Validation, 29 scenes / 2 logs | Clean | 53.68% | 61.34% | 8.79 |
| Validation | Potential-only, sharpen top 25% | 51.92% | 58.32% | 8.98 |
| Validation | Utility-guided, edit strength 0.15 | 53.87% | 61.37% | 8.65 |
| Validation | Same edits, shuffled positions | 53.46% | 60.86% | 8.65 |
| Old test, 39 scenes / 3 logs | Clean | 57.26% | 64.41% | 5.93 |
| Old test | Potential-only, sharpen top 25% | 57.21% | 63.94% | 5.57 |
| Old test | Utility-guided, edit strength 0.15 | 57.42% | 64.42% | 5.91 |
| Old test | Same edits, shuffled positions | 57.29% | 64.25% | 5.91 |

The utility policy's old-test quality gain versus clean is **+0.16 percentage points** (paired scene-bootstrap 95% interval **−0.01 to +0.34 pp**, 35 eligible scenes); native gain is +0.01 pp (interval −0.10 to +0.13 pp). This is suggestive, not a reliable positive result. The shuffled-position control shows that edit location matters on validation, but the old-test difference is small. Only one interacting proposal pair per scene was measured; this is not a full causal interaction graph.

The old test was used in prior experiments, and 2–3 logs do not establish scene-to-scene or log-to-log generalization. These numbers are fixed-candidate ranking results, not closed-loop safety, CEM, or driving score improvement. Runtime also depends on CV tracking/matching caches; parameter count alone is not end-to-end latency.

## Reproduce

```bash
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py probe --train-count 89 --val-count 29
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py train --steps 300
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py evaluate --val-count 29 --test-count 39
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py augment_utility
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py train_utility --steps 300
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py utility_val
"$PY" -u experiments/cv_deep/decision_feature_refiner_v3.py utility_test
```

Checkpoints, per-scene scores, masks, interventions and validation policy are in this directory; `.npz` and `.pt` files are ignored by git.
