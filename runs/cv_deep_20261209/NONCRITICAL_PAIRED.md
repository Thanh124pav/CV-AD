# Non-critical patch robustness: paired old-test analysis
Scenes: 39; logs: 3. All original trajectory candidates and labels fixed. OOC excludes both native candidate sets. Original model, no retraining.
Attribution measures one retrospectively selected wrong pair. Geometry outside excludes all candidate corridors and GT object boxes, with dilation. Neither is guaranteed semantic irrelevance.
Variant | N | OOC accuracy % | OOC accuracy change pp | OOC ordering changed % | top1 changed % | oracle regret change
---|---:|---:|---:|---:|---:|---:
drop_d0_geometry_outside_10 | 37 | 71.15 | +0.16 | 1.77 | 29.73 | -0.0001
drop_d0_geometry_outside_25 | 35 | 71.46 | +0.31 | 3.92 | 45.71 | -0.0010
drop_d0_high_ig_10 | 36 | 69.71 | +0.05 | 18.00 | 88.89 | +0.0005
drop_d0_high_ig_25 | 36 | 64.47 | -5.19 | 23.86 | 97.22 | +0.0273
drop_d0_high_ig_50 | 36 | 57.42 | -12.24 | 30.72 | 100.00 | +0.0465
drop_d0_low_ig_10 | 36 | 69.83 | +0.17 | 1.76 | 19.44 | +0.0007
drop_d0_low_ig_25 | 36 | 69.84 | +0.18 | 3.88 | 41.67 | -0.0040
drop_d0_low_ig_50 | 36 | 68.87 | -0.79 | 7.40 | 58.33 | -0.0038
drop_d0_random17_10 | 39 | 71.04 | +0.17 | 2.13 | 25.64 | -0.0008
drop_d0_random17_25 | 39 | 70.91 | +0.04 | 4.40 | 51.28 | -0.0032
drop_d0_random17_50 | 39 | 70.63 | -0.24 | 8.66 | 58.97 | -0.0020
drop_d0_random29_10 | 39 | 70.92 | +0.06 | 2.61 | 30.77 | -0.0041
drop_d0_random29_25 | 39 | 71.05 | +0.19 | 4.62 | 51.28 | +0.0014
drop_d0_random29_50 | 39 | 70.92 | +0.05 | 8.55 | 69.23 | -0.0033
drop_d0_random43_10 | 39 | 71.19 | +0.32 | 2.31 | 25.64 | -0.0006
drop_d0_random43_25 | 39 | 72.05 | +1.19 | 4.55 | 51.28 | -0.0062
drop_d0_random43_50 | 39 | 70.97 | +0.10 | 8.66 | 69.23 | -0.0012
drop_d0_row_matched_low_ig_10 | 35 | 69.16 | +0.08 | 1.58 | 28.57 | +0.0002
drop_d0_row_matched_low_ig_25 | 35 | 69.28 | +0.20 | 3.43 | 40.00 | -0.0002
drop_d0_row_matched_low_ig_50 | 35 | 69.21 | +0.14 | 6.26 | 62.86 | +0.0020
rgb_geometry_outside_25 | 35 | 71.21 | +0.06 | 3.43 | 31.43 | -0.0016
rgb_high_ig_25 | 36 | 66.13 | -3.54 | 22.97 | 100.00 | +0.0300
rgb_high_ig_50 | 36 | 57.44 | -12.23 | 31.39 | 100.00 | +0.0515
rgb_low_ig_25 | 36 | 69.93 | +0.27 | 3.25 | 30.56 | -0.0000
rgb_low_ig_50 | 36 | 69.18 | -0.49 | 5.08 | 55.56 | +0.0013
rgb_random17_25 | 39 | 70.90 | +0.04 | 3.88 | 38.46 | -0.0002
rgb_random17_50 | 39 | 70.42 | -0.45 | 7.23 | 58.97 | -0.0014
rgb_random29_25 | 39 | 70.64 | -0.22 | 3.79 | 38.46 | +0.0024
rgb_random29_50 | 39 | 70.41 | -0.45 | 7.62 | 66.67 | -0.0025
rgb_random43_25 | 39 | 71.53 | +0.67 | 4.10 | 51.28 | -0.0068
rgb_random43_50 | 39 | 70.24 | -0.62 | 7.89 | 74.36 | -0.0053
rgb_row_matched_low_ig_25 | 35 | 68.95 | -0.12 | 3.17 | 51.43 | +0.0003
rgb_row_matched_low_ig_50 | 35 | 68.80 | -0.27 | 5.38 | 62.86 | -0.0004

Intervals and paired contrasts versus 3 random seeds are in metrics/noncritical_paired.json. Bootstrap samples entire logs; only 3 logs are available. Zero-token no-op and final patch structural controls are checked exactly.
