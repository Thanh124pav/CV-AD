# Intensity-gradient hypothesis: controlled experiments
Future camera frames are ground truth only. All inputs are current/history features, ego state and supplied planned trajectory. Signed It is a finite difference at fixed camera pixels; Ix/Iy are signed Sobel derivatives. These are image changes, not absolute world velocities.
626 real logged trajectory windows, overlapping within logs only; train/val/test separate logs. A window has only its real executed trajectory as camera ground truth. Alternate candidates do not have branch-camera ground truth.
Pilot masks missing future frames. Full phase refreshes the same precommitted windows after acquisition. Best checkpoint selected on old validation only; old test is exploratory.

## Forecast heads
Phase / mode | seeds | temporal RMSE | zero-change baseline RMSE | temporal active sign accuracy | spatial Ix RMSE | spatial Iy RMSE
---|---:|---:|---:|---:|---:|---:
verified/current_summary | 3 | 0.20673 | 0.20644 | 0.501 | 0.02713 | 0.03139
verified/history_summary | 3 | 0.20673 | 0.20644 | 0.501 | 0.02713 | 0.03137
verified/scorer_query | 3 | 0.20670 | 0.20644 | 0.501 | 0.02710 | 0.03138
verified/trajectory_only | 3 | 0.20660 | 0.20644 | 0.499 | 0.02713 | 0.03144

## Ranking auxiliary supervision
Phase / mode | seeds | test common OOC accuracy % | test top1 regret | validation regret | valid-only OOC accuracy %
---|---:|---:|---:|---:|---:
verified/both | 3 | 82.38 | 0.0469 | 0.0863 | 76.53
verified/history_both | 3 | 81.81 | 0.0488 | 0.0866 | 75.54
verified/history_none | 3 | 80.67 | 0.0516 | 0.0871 | 73.74
verified/none | 3 | 81.49 | 0.0487 | 0.0862 | 75.04
verified/shuffled_temporal | 3 | 80.82 | 0.0517 | 0.0879 | 74.21
verified/spatial | 3 | 81.95 | 0.0485 | 0.0854 | 76.10
verified/temporal | 3 | 81.89 | 0.0464 | 0.0863 | 75.73

## Interpretation rules
- Forecasting alone tests accessibility of image-change information; it does not establish the cause of ranking error.
- Temporal auxiliary supervision must improve held-out ranking versus no auxiliary AND spatial-only/shuffled controls to support temporal supervision as the mechanism.
- History-none vs current-none isolates actual additional past visual evidence; history-both vs history-none isolates its auxiliary loss.
- No gradient truth is reused across alternate trajectories from the same start. All candidate forecasts without real branch images remain predictions.
- Three independent old-test logs give broad uncertainty; paired log-cluster bootstrap intervals are in metrics.json.
- Per-horizon derivative magnitude/sign metrics and exact masks are saved in individual model files and cache/.

verified coverage (complete 4-camera It/Ix/Iy per horizon):
{"train": [355, 355, 355, 355, 355, 355, 355, 355], "val": [116, 116, 116, 116, 116, 116, 116, 116], "test": [155, 155, 155, 155, 155, 155, 155, 155]}
