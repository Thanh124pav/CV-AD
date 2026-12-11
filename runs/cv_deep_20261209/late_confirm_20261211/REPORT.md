# New16log confirmation: frozen visual-value and risk-preserving methods
Scenes=140, logs=16. Primary hybrid_min_risk. All predictions fixed before oracle opening; no tuning on this cohort. Raw single-stage PDMS, not EPDMS.
Method | PDMS x100 | Δ vs originalTOAD pp | log CI95% pp | zero %
---|---:|---:|---:|---:
anchor | 92.416 | +0.364 | [-0.538, +1.323] | 1.43
hybrid_min_risk | 92.433 | +0.381 | [-0.091, +1.082] | 1.43
hybrid_original_risk | 92.345 | +0.294 | [-0.068, +0.939] | 1.43
original_toad | 92.052 | +0.000 | [+0.000, +0.000] | 1.43
random_native_calibrated | 92.592 | +0.540 | [-0.423, +1.607] | 1.43
value_native_calibrated | 92.901 | +0.850 | [-0.325, +2.218] | 1.43

Primary practical gate: False; supported (also CI lower>0): False. Failure to meet the gate is not universal falsification.
