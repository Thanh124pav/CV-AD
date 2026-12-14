# Decision potential feature refiner: pilot result

A 2×3 region grid per camera was probed with blur and unsharp masking on fixed 577 trajectory candidates. The target combines score-margin change, top-1 change and the non-additive response of a neighboring pair. A small CNN reads RGB statistics and layer-9 region features, predicts decision potential and train-only ranking benefit, then sharpens the highest-ranked 25% of regions per camera.

Training: 89 train scenes; checkpoint chosen on 29 validation scenes; 8658 parameters. Frozen DrivoR and candidate bank.

| Split | Method | Quality accuracy | OOC accuracy | Native accuracy | Regret (PDMS points) |
|---|---|---:|---:|---:|---:|
| val | clean | 53.68% | 67.40% | 61.34% | 8.79 |
| val | learned | 52.71% | 66.85% | 59.26% | 8.97 |
| val | uniform | 52.59% | 66.93% | 58.85% | 9.50 |
| val | random | 53.93% | 67.70% | 61.25% | 8.73 |
| test | clean | 57.26% | 70.86% | 64.41% | 5.93 |
| test | learned | 57.82% | 71.27% | 63.83% | 5.80 |
| test | uniform | 57.86% | 71.29% | 63.54% | 6.00 |
| test | random | 57.84% | 71.24% | 64.12% | 5.59 |

Paired learned-minus-clean changes (log bootstrap, 95% CI):

| Split | Quality pp | Native pp | Regret points | Top-1 changed |
|---|---:|---:|---:|---:|
| val | -0.98 [-1.61, +0.37] | -2.09 [-3.02, +0.24] | +0.18 [+0.05, +0.23] | 13/29 |
| test | +0.56 [-0.04, +2.36] | -0.58 [-1.84, +1.17] | -0.13 [-0.22, +0.00] | 10/39 |

Validation worsens quality and regret, and random masking is competitive on the old test. This pilot does not justify enabling the refiner in the driving policy. The old test has only three logs and has been examined in prior studies. These fixed-bank results do not measure CEM or closed-loop driving. Only one neighboring pair per scene was explicitly probed, so this is not a complete interaction map.

## Reproduce on the experiment node

```bash
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
"$PY" -u experiments/cv_deep/decision_feature_refiner.py probe --train-count 89 --val-count 29
"$PY" -u experiments/cv_deep/decision_feature_refiner.py train --steps 300
"$PY" -u experiments/cv_deep/decision_feature_refiner.py evaluate --val-count 29 --test-count 39
"$PY" -u experiments/cv_deep/decision_feature_refiner_report.py
```

Raw probes, masks, predictions, checkpoint and paired numerical analysis are in this directory.
