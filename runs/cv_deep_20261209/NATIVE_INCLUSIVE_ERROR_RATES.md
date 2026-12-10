# Khi gộp native và OOC
Same fixed scoring context and canonical oracle, old test 39 scenes/3 logs; fully valid iff product of first four oracle multiplicative components is 1; oracle ties excluded, scorer ties half error. all_labelled_pairs includes own-native, other-model-native and shared OOC; equal weight per scene. Own-native-only compares different native sets and eligible scenes for the two models; do not interpret a difference as a causal OOC effect. GTRS native subset is top64, not its whole 8192 vocabulary. No fresh labels accessed.

| Tập cặp (hai đường đều fully valid) | DrivoR | GTRS-Aug | Trung bình hai scorer |
|---|---:|---:|---:|
| shared_ooc_only | 42.74% (N=35) | 41.54% (N=35) | 42.14% (N=35) |
| native_union_only | 42.10% (N=37) | 35.84% (N=37) | 38.97% (N=37) |
| native_union_vs_ooc | 39.60% (N=37) | 38.51% (N=37) | 39.06% (N=37) |
| all_labelled_pairs | 41.15% (N=37) | 37.53% (N=37) | 39.34% (N=37) |

Own-native-only rates and all CIs/pair counts are in metrics/native_inclusive_error_rates.json. Native union means either model’s native subset in this bank; comparison uses the same pairs across scorers.
