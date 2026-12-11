# Downstream CEM: risk-preserving visual-quality intervention
Post-hoc mechanism experiment motivated by previous CEM tail failures. Same29val/103prior scenes reused, NOT independent confirmation; no per-scene oracle-based guard or fitting. Same native generator, seed, CEM5x64elite8. Raw single-stage PDMS, not EPDMS.
Method | split | N | PDMS x100 | delta vs original TOAD pp | log CI95% pp
---|---|---:|---:|---:|---:
anchor | val | 29 | 87.352 | +1.126 | [+0.663, +2.154]
hybrid_min_risk | val | 29 | 86.646 | +0.420 | [-0.180, +1.752]
hybrid_original_risk | val | 29 | 86.742 | +0.516 | [-0.050, +1.772]
original_toad | val | 29 | 86.226 | +0.000 | [+0.000, +0.000]
anchor | replication | 103 | 89.451 | +0.546 | [-0.130, +1.214]
hybrid_min_risk | replication | 103 | 89.609 | +0.705 | [+0.023, +1.608]
hybrid_original_risk | replication | 103 | 89.014 | +0.110 | [-0.056, +0.404]
original_toad | replication | 103 | 88.905 | +0.000 | [+0.000, +0.000]
