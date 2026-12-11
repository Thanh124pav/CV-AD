# Risk-confidence audit
Do valid trajectories become easier to rank because quality terms improve or risk confidence varies less? Retrospective targets used only here.
split/method | valid risk std | valid quality std | DAC squared error | valid mean DAC prob | invalid mean DAC prob | quality-right but risk-flips pair fraction
---|---:|---:|---:|---:|---:|---:
val/clean | 2.45698 | 0.12657 | 0.02552 | 0.95363 | 0.23940 | 0.15318
val/value_current | 2.39270 | 0.12745 | 0.02656 | 0.96472 | 0.25612 | 0.13327
val/value_rowshuffle | 3.01809 | 0.13503 | 0.03429 | 0.95268 | 0.25661 | 0.11803
val/value_donor | 3.07653 | 0.11615 | 0.04572 | 0.93805 | 0.30456 | 0.14403
val/value_noise | 2.64528 | 0.13107 | 0.02712 | 0.95816 | 0.22748 | 0.13551
test/clean | 2.38973 | 0.10288 | 0.03882 | 0.94771 | 0.22216 | 0.15709
test/value_current | 2.41289 | 0.11415 | 0.04162 | 0.95744 | 0.25987 | 0.11606
test/value_rowshuffle | 2.15305 | 0.11572 | 0.03772 | 0.95907 | 0.31420 | 0.12371
test/value_donor | 1.85998 | 0.10301 | 0.03991 | 0.95861 | 0.40727 | 0.12745
test/value_noise | 2.56773 | 0.11305 | 0.04197 | 0.95427 | 0.24484 | 0.12299
replication/clean | 3.20882 | 0.11926 | 0.04494 | 0.92406 | 0.28287 | 0.13470
replication/value_current | 2.90825 | 0.11461 | 0.04510 | 0.94350 | 0.32565 | 0.12980
replication/value_rowshuffle | 2.76292 | 0.11176 | 0.04772 | 0.92875 | 0.33504 | 0.13194
replication/value_donor | 2.70448 | 0.11369 | 0.06243 | 0.92810 | 0.41266 | 0.12583
replication/value_noise | 3.08282 | 0.11877 | 0.04539 | 0.93632 | 0.30074 | 0.12968
