# Direct observed CV cue intervention
Only past/current images supply signed intensity derivatives and backward Farneback flow. No future camera input. Candidate-corridor pooling; every control retains the same coverage input. Same model, optimizer, ranking batches and supervision across modes. Validation-regret checkpoint selection. Old-test exploratory.
Mode | seeds | OOC accuracy % | valid-only OOC accuracy % | top1 regret
---|---:|---:|---:|---:
all | 3 | 79.81 | 71.93 | 0.0445
flow | 3 | 80.67 | 74.55 | 0.0484
none | 3 | 80.83 | 74.78 | 0.0503
row_shifted_all | 3 | 81.25 | 73.96 | 0.0539
shuffled_all | 3 | 80.48 | 74.77 | 0.0504
spatial | 3 | 80.78 | 74.92 | 0.0489
temporal | 3 | 81.32 | 75.03 | 0.0496
