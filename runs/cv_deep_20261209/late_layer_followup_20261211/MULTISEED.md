# CEM robustness across optimizer seeds2/3/5
Old cohorts reused; no new method selection. Seeds matched across methods; average within scene then log bootstrap.
Method | split | PDMS x100 | Δ pp | CI95% pp
---|---|---:|---:|---:
original_toad | val | 86.286 | +0.000 | [+0.000, +0.000]
hybrid_original_risk | val | 86.470 | +0.184 | [-0.046, +0.696]
hybrid_min_risk | val | 86.700 | +0.414 | [-0.164, +1.699]
original_toad | replication | 89.375 | +0.000 | [+0.000, +0.000]
hybrid_original_risk | replication | 89.290 | -0.085 | [-0.636, +0.376]
hybrid_min_risk | replication | 89.829 | +0.454 | [-0.441, +1.508]
