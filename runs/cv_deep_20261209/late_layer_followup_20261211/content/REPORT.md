# Visual-content and score-component controls
Same selected V mask/alpha, equal edited-token norm. Controls change direction/content; they can introduce distribution shift and are not physical counterfactuals. Surrogates fit only89train, choose ridge by29val teacher-score RMSE.
Method | split | quality % | OOC % | regret x100
---|---|---:|---:|---:
affine_surrogate | val | 53.68 | 67.40 | 8.79
clean | val | 53.68 | 67.40 | 8.79
component_surrogate | val | 40.54 | 60.95 | 7.25
quality_change_only | val | 53.79 | 67.53 | 8.73
risk_change_only | val | 56.35 | 68.91 | 8.26
value_current | val | 56.79 | 69.29 | 7.84
value_donor | val | 51.83 | 64.97 | 9.93
value_noise | val | 55.41 | 68.52 | 8.81
value_rowshuffle | val | 54.24 | 67.41 | 8.70
affine_surrogate | test | 57.26 | 70.86 | 5.93
clean | test | 57.26 | 70.86 | 5.93
component_surrogate | test | 38.40 | 56.88 | 10.26
quality_change_only | test | 56.26 | 70.22 | 5.74
risk_change_only | test | 60.79 | 73.09 | 4.28
value_current | test | 60.37 | 72.75 | 4.16
value_donor | test | 63.53 | 74.05 | 6.76
value_noise | test | 59.27 | 71.90 | 6.94
value_rowshuffle | test | 60.79 | 72.83 | 6.59
affine_surrogate | replication | 51.21 | 65.98 | 8.87
clean | replication | 51.21 | 65.98 | 8.87
component_surrogate | replication | 45.04 | 61.40 | 12.79
quality_change_only | replication | 51.22 | 65.98 | 8.75
risk_change_only | replication | 54.13 | 67.39 | 7.96
value_current | replication | 54.59 | 67.62 | 7.87
value_donor | replication | 54.45 | 65.20 | 12.14
value_noise | replication | 53.88 | 67.33 | 8.16
value_rowshuffle | replication | 53.02 | 65.88 | 8.22
