# Lỗi xếp hạng trên cùng tập OOC
Original checkpoints only, shared OOC candidates excluding both native subsets; same canonical 4s raw single-stage PDMS labels and pairs. Equal weight per scene; two-model mean is descriptive of these two checkpoints, not universal. Oracle ties excluded, predicted ties half error. Both fully valid = product of first four oracle multiplicative components equals 1. Different multiplicative is any difference in these components. Old test 39 scenes/3 logs. SparseDriveV2 OOC scoring remains unavailable. GTRS-Aug teacher is not verified identical to TOAD Table V checkpoint.

| Scorer | Cả hai fully valid | Khác multiplicative | Toàn bộ OOC |
|---|---:|---:|---:|
| DrivoR | 42.74% (N=35) | 1.82% (N=33) | 29.14% (N=39) |
| GTRS-Aug | 41.54% (N=35) | 6.68% (N=33) | 28.23% (N=39) |
| two_scorer_mean | 42.14% (N=35) | 4.25% (N=33) | 28.68% (N=39) |

CI, eligible pair counts, ties và paired model differences nằm trong metrics/cross_scorer_error_rates.json. Con số DrivoR 42.10% trước đó dùng tập OOC riêng của DrivoR; ở đây dùng tập chung để so sánh công bằng. Không suy ra nguyên nhân do kiểu train từ hai architecture khác nhau.
