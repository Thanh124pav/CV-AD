# Independent-log gradient-supervision confirmation
Scenes: 103; independent logs: 14. Prespecified current-only arms and seeds2,3,5; no post-confirmation fitting.
Method | shared-OOC accuracy % | valid-only OOC accuracy % | top1 regret
---|---:|---:|---:
both_ensemble3 | 75.43 | 72.66 | 0.1213
none_ensemble3 | 74.99 | 72.36 | 0.1192
original_drivor | 65.98 | 51.21 | 0.0887
shuffled_temporal_ensemble3 | 74.46 | 71.27 | 0.1307
spatial_ensemble3 | 74.73 | 72.50 | 0.1442
temporal_ensemble3 | 75.21 | 72.91 | 0.1358

Paired seed-average differences use entire-log bootstrap4000; see CONFIRMATION_PAIRED.json. Check temporal versus spatial/shuffled controls before attributing a gain to temporal-gradient information.
