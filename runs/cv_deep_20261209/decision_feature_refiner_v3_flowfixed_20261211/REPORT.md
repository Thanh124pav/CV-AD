# Flow-fixed track-aware decision feature refiner

**Pilot only; not integrated into the driving policy.** This run corrects an earlier unit error: cached Farneback cue flow is pixels/second, so warping previous-frame features must multiply by the observed frame interval before converting to patch coordinates. The [earlier V3 run](../decision_feature_refiner_v3_20261211/REPORT.md) is superseded.

## Method

The refiner operates on four 12×21 patch grids. Eight detector-object or high-motion/gradient proposals per scene receive paired blur/sharpen interventions. Decision potential is the finite-difference change in top-eight frozen trajectory score margins; one high-potential proposal pair per scene is additionally measured for non-additive response.

Inputs are current RGB/edge intensity, camera-motion-compensated residual flow, signed photometric temporal derivative, current-to-previous block-3/block-12 ViT feature matches warped with backward flow, detector confidence, and forward/backward-validated KLT track reliability. The potential network uses local spatial attention (15,714 parameters). A second 1,362-parameter head learns train-only oracle ranking utility for edit direction. At inference no oracle, future annotation, GT track ID, `gt_overlap`, or `moving_object_roi` is read. The scorer and 577-trajectory bank remain frozen.

Training uses 89 scenes, checkpoint selection uses 29 validation scenes from two logs, and exploratory evaluation uses 39 old test scenes from three logs. Validation selected an edit strength of 0.15; strength 0.30 failed the regret guard. The edited locations are the top 25% positive-utility patches per camera. In practice this head selected **249.9 sharpen versus 1.2 blur patches per validation scene** on average, so directional adaptation remains very limited.

## Results

Quality/native are pairwise ranking accuracies; regret is raw PDMS points, lower is better. All are scene means.

| Cohort | Method | Quality | Native | Regret |
|---|---|---:|---:|---:|
| Validation, 29 scenes / 2 logs | Clean | 53.68% | 61.34% | 8.79 |
| Validation | Potential-only, sharpen top 25% at 0.60 | 51.97% | 58.25% | 8.99 |
| Validation | Utility-guided, strength 0.15 | 53.86% | 61.35% | 8.65 |
| Validation | Identical edits spatially shuffled | 53.48% | 60.87% | 8.65 |
| Old test, 39 scenes / 3 logs | Clean | 57.26% | 64.41% | 5.93 |
| Old test | Potential-only, sharpen top 25% at 0.60 | 57.35% | 63.88% | 5.57 |
| Old test | Utility-guided, strength 0.15 | 57.45% | 64.43% | 5.91 |
| Old test | Identical edits spatially shuffled | 57.27% | 64.22% | 5.91 |

The old-test utility-minus-clean quality difference is **+0.19 percentage points** (paired scene bootstrap 95% CI **+0.01 to +0.39 pp**, 35 eligible scenes). Versus the same edits at shuffled locations it is +0.19 pp (CI +0.01 to +0.38 pp). Native gain versus clean is only +0.02 pp (CI −0.08 to +0.14 pp), and regret changes by −0.02 PDMS points (CI −0.05 to 0.00). Each of the three test logs has a positive quality difference, but three logs are far too few for a reliable population-level estimate.

## Transfer across logs and map locations

After locking the checkpoint and 0.15 strength, we recomputed the same detector, KLT, flow, photometric-gradient and temporal feature-matching cues from current and immediately prior images on 103 scenes in 14 logs **outside V3 train/validation/test**. The earlier project had already inspected these logs for other hypotheses, so this is an out-of-training-log transfer test, not pristine pre-registered confirmation. Their canonical oracle labels 201 of the 577 bank trajectories per scene; compare methods **within** these cohorts, not absolute accuracies against the 577-labelled old test.

| Cohort / map | Scenes | Logs | Clean quality | V3 quality | Spatial shuffle quality | Clean → V3 regret |
|---|---:|---:|---:|---:|---:|---:|
| Additional Las Vegas | 6 | 2 | 68.76% | 68.95% | 68.60% | 2.79 → 2.79 |
| Expanded, four maps | 97 | 12 | 50.04% | 50.06% | 50.04% | 9.25 → 9.10 |
| └ Singapore One North | 10 | 1 | 51.58% | 51.53% | 51.47% | 5.37 → 5.42 |
| └ Boston | 24 | 3 | 51.77% | 51.85% | 51.78% | 12.19 → 12.17 |
| └ Las Vegas Strip | 33 | 5 | 56.76% | 56.80% | 56.65% | 4.93 → 4.92 |
| └ Pittsburgh Hazelwood | 30 | 3 | 40.72% | 40.69% | 40.86% | 12.94 → 12.48 |

Across **all 103 scenes / 14 logs**, quality is 51.21% clean versus **51.24% V3** versus 51.20% shuffled. Paired V3-minus-clean quality is **+0.03 pp**, 95% log-cluster bootstrap interval **−0.07 to +0.12 pp** (96 scenes with defined quality). Native changes by +0.001 pp (interval −0.08 to +0.08 pp), and regret by −0.14 PDMS points (interval −0.44 to +0.01). Thus the apparent old-test quality gain does **not** replicate convincingly across logs or cities. Singapore and Pittsburgh show slight quality decreases; the Pittsburgh regret improvement is a different metric and does not rescue the quality claim. Top-1 zero-multiplier rate is unchanged at 6/103.

Potential-only sharpen worsens validation considerably; sensitivity is **not** the same as beneficial direction. Even the utility-guided result remains exploratory: its gain does not convincingly transfer to 14 additional logs, the head mostly chooses sharpening, and one pair per scene does not establish a complete interaction graph. No CEM, closed-loop, adverse-weather, or end-to-end latency claim is made. Keep the native scorer as deployment default until those checks pass.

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
"$PY" -u experiments/cv_deep/decision_feature_refiner_fetch_history.py fresh
"$PY" -u experiments/cv_deep/decision_feature_refiner_fetch_history.py fresh_expanded
"$PY" -u experiments/cv_deep/decision_feature_refiner_transfer.py fresh
"$PY" -u experiments/cv_deep/decision_feature_refiner_transfer.py fresh_expanded
```

`results.json`, `utility_val_results.json`, `utility_test_results.json`, `utility_policy.json`, and `transfer_{fresh,fresh_expanded}/summary.json` contain metrics and the locked choice. Per-scene transfer JSON also records the map, detector/KLT diagnostics and number of edits. Large `.npz` and checkpoint `.pt` files are ignored by git.
