# Vision-encoder LoRA gradient intervention
Same frozen candidate generator/bank; only LoRA image-encoder weights and matched readout train. Same warm ranking head and auxiliary-decoder initialization per seed. Future images are targets only; actual-current native65 context for logged-plan query. BF16 batch2, FP16 stored images, F32 readout; checkpoint selected on old validation regret.
Mode | seeds | steps | OOC accuracy % | valid-only OOC accuracy % | regret x100
---|---:|---:|---:|---:|---:
both | 3 | [201, 201, 201] | 81.53 | 74.93 | 4.87
factorized_temporal | 3 | [201, 201, 201] | 81.52 | 74.92 | 4.87
none | 3 | [201, 201, 201] | 81.53 | 74.92 | 4.87
shuffled_temporal | 3 | [201, 201, 201] | 81.53 | 74.93 | 4.87
spatial | 3 | [400, 201, 201] | 81.97 | 75.68 | 4.84
temporal | 3 | [201, 201, 201] | 81.65 | 75.33 | 4.85
