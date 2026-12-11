# Downstream CEM: post-normalization patch-value intervention
Validation-selected intervention; reused old-validation29scene and prior14log replication103scene. No tuning based on these outcomes. Same native generator, seed, CEM5x64elite8. Raw single-stage PDMS, not EPDMS.
Method | split | N | PDMS x100 | delta vs original TOAD pp | log CI95% pp
---|---|---:|---:|---:|---:
all_native_calibrated | val | 29 | 87.236 | +0.991 | [+0.683, +1.676]
anchor | val | 29 | 87.352 | +1.107 | [+0.673, +2.071]
original_toad | val | 29 | 86.245 | +0.000 | [+0.000, +0.000]
random_native_calibrated | val | 29 | 87.400 | +1.154 | [+0.834, +1.866]
value_bank_calibrated | val | 29 | 87.369 | +1.124 | [+0.785, +1.876]
value_native_calibrated | val | 29 | 87.360 | +1.115 | [+0.776, +1.868]
value_native_raw | val | 29 | 87.427 | +1.182 | [+0.844, +1.933]
all_native_calibrated | replication | 103 | 88.139 | -1.504 | [-4.327, +1.057]
anchor | replication | 103 | 89.451 | -0.191 | [-1.440, +0.695]
original_toad | replication | 103 | 89.642 | +0.000 | [+0.000, +0.000]
random_native_calibrated | replication | 103 | 89.884 | +0.242 | [+0.062, +0.551]
value_bank_calibrated | replication | 103 | 88.164 | -1.479 | [-4.301, +1.099]
value_native_calibrated | replication | 103 | 88.024 | -1.618 | [-4.477, +1.073]
value_native_raw | replication | 103 | 88.133 | -1.509 | [-4.346, +1.077]
