# Independent-log vision-encoder LoRA gradient confirmation
Scenes: 103; independent logs: 14. Current-only LoRA arms, seeds2,3,5; fitting stopped12:55, outcomes opened13:05. Precision replay matched saved predictions exactly. Means below average three independent seed runs, not an ensemble.
Method | shared-OOC accuracy % | valid-only OOC accuracy % | top1 regret
---|---:|---:|---:
none | 74.27 | 71.89 | 0.1373
temporal | 74.35 | 72.20 | 0.1299
spatial | 74.53 | 72.45 | 0.1320
both | 74.27 | 71.89 | 0.1373
shuffled_temporal | 74.26 | 71.87 | 0.1373
factorized_temporal | 74.26 | 71.87 | 0.1373

Paired seed-average differences use entire-log bootstrap4000; see CONFIRMATION_PAIRED.json. Check temporal versus spatial/shuffled controls before attributing a gain to temporal-gradient information.
