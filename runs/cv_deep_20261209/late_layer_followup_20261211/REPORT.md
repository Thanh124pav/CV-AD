# Late-layer follow-up: gated recurrence and patch-value amplification
Frozen original DrivoR, fixed candidate bank. Two arms run separately, never combined. Replication14logs were already opened in prior studies; not a new sealed holdout. Validation-only selection.
Method | split | N | quality % | OOC % | native % | regret x100
---|---|---:|---:|---:|---:|---:
clean | val | 29 | 53.68 | 67.40 | 61.34 | 8.79
recur_patch_l12_b0.05 | val | 29 | 53.68 | 67.40 | 61.34 | 8.79
recur_randompatch_l12_b0.05 | val | 29 | 53.68 | 67.40 | 61.34 | 8.79
value_all_l12_a1.5 | val | 29 | 56.47 | 69.13 | 62.67 | 7.88
value_grad_l12_a1.5_p0.25 | val | 29 | 56.79 | 69.29 | 63.43 | 7.84
value_lowgrad_l12_a1.5_p0.25 | val | 29 | 53.85 | 67.52 | 61.65 | 8.65
value_random17_l12_a1.5_p0.25 | val | 29 | 55.10 | 68.47 | 63.15 | 8.94
value_random29_l12_a1.5_p0.25 | val | 29 | 55.17 | 68.46 | 63.13 | 8.91
clean | test | 39 | 57.26 | 70.86 | 64.41 | 5.93
recur_patch_l12_b0.05 | test | 39 | 57.26 | 70.86 | 64.41 | 5.93
recur_randompatch_l12_b0.05 | test | 39 | 57.26 | 70.86 | 64.41 | 5.93
value_all_l12_a1.5 | test | 39 | 60.60 | 72.93 | 67.88 | 6.26
value_grad_l12_a1.5_p0.25 | test | 39 | 60.37 | 72.75 | 67.97 | 4.16
value_lowgrad_l12_a1.5_p0.25 | test | 39 | 57.30 | 70.91 | 64.52 | 5.92
value_random17_l12_a1.5_p0.25 | test | 39 | 58.77 | 71.89 | 66.11 | 4.90
value_random29_l12_a1.5_p0.25 | test | 39 | 58.74 | 71.84 | 66.05 | 4.92
clean | replication | 103 | 51.21 | 65.98 | 58.20 | 8.87
recur_patch_l12_b0.05 | replication | 103 | 51.21 | 65.98 | 58.20 | 8.87
recur_randompatch_l12_b0.05 | replication | 103 | 51.21 | 65.98 | 58.20 | 8.87
value_all_l12_a1.5 | replication | 103 | 54.20 | 67.39 | 61.64 | 8.02
value_grad_l12_a1.5_p0.25 | replication | 103 | 54.59 | 67.62 | 62.03 | 7.87
value_lowgrad_l12_a1.5_p0.25 | replication | 103 | 51.30 | 66.04 | 58.35 | 8.88
value_random17_l12_a1.5_p0.25 | replication | 103 | 52.43 | 66.65 | 60.37 | 8.25
value_random29_l12_a1.5_p0.25 | replication | 103 | 52.63 | 66.78 | 60.49 | 8.26
