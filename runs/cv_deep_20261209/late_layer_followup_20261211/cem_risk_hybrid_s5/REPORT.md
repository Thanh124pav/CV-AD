# Downstream CEM: risk-preserving visual-quality intervention
Post-hoc mechanism experiment motivated by previous CEM tail failures. Same29val/103prior scenes reused, NOT independent confirmation; no per-scene oracle-based guard or fitting. Same native generator, seed, CEM5x64elite8. Raw single-stage PDMS, not EPDMS.
Method | split | N | PDMS x100 | delta vs original TOAD pp | log CI95% pp
---|---|---:|---:|---:|---:
anchor | val | 29 | 87.352 | +0.965 | [+0.547, +1.895]
hybrid_min_risk | val | 29 | 86.789 | +0.402 | [-0.168, +1.669]
hybrid_original_risk | val | 29 | 86.392 | +0.005 | [-0.047, +0.120]
original_toad | val | 29 | 86.387 | +0.000 | [+0.000, +0.000]
anchor | replication | 103 | 89.451 | -0.127 | [-1.452, +0.932]
hybrid_min_risk | replication | 103 | 89.669 | +0.092 | [-1.679, +1.559]
hybrid_original_risk | replication | 103 | 89.080 | -0.498 | [-1.981, +0.389]
original_toad | replication | 103 | 89.578 | +0.000 | [+0.000, +0.000]
