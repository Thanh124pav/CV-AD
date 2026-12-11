# Downstream CEM: risk-preserving visual-quality intervention
Post-hoc mechanism experiment motivated by previous CEM tail failures. Same29val/103prior scenes reused, NOT independent confirmation; no per-scene oracle-based guard or fitting. Same native generator, seed, CEM5x64elite8. Raw single-stage PDMS, not EPDMS.
Method | split | N | PDMS x100 | delta vs original TOAD pp | log CI95% pp
---|---|---:|---:|---:|---:
anchor | val | 29 | 87.352 | +1.107 | [+0.673, +2.071]
hybrid_min_risk | val | 29 | 86.664 | +0.419 | [-0.146, +1.675]
hybrid_original_risk | val | 29 | 86.277 | +0.032 | [-0.042, +0.196]
original_toad | val | 29 | 86.245 | +0.000 | [+0.000, +0.000]
anchor | replication | 103 | 89.451 | -0.191 | [-1.440, +0.695]
hybrid_min_risk | replication | 103 | 90.209 | +0.567 | [-0.027, +1.500]
hybrid_original_risk | replication | 103 | 89.775 | +0.133 | [-0.038, +0.418]
original_toad | replication | 103 | 89.642 | +0.000 | [+0.000, +0.000]
