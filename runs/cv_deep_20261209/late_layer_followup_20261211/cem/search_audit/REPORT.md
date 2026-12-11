# CEM tail diagnosis: what failed and when?
Three catastrophic scenes chosen retrospectively from CEM failures; no fitting. For each scene, oracle labels cover5x64samples+6means for original/value/random. These are diagnostics, not a new held-out benchmark.
token | method | gen | sample valid % | elite valid % | mean PDMS | elite DAC % | best available PDMS
---|---|---:|---:|---:|---:|---:|---:
440aa8c70162595c | original_toad | 1 | 67.2 | 100.0 | 100.0 | 100.0 | 100.0
440aa8c70162595c | original_toad | 2 | 71.9 | 100.0 | 100.0 | 100.0 | 100.0
440aa8c70162595c | original_toad | 3 | 65.6 | 100.0 | 100.0 | 100.0 | 100.0
440aa8c70162595c | original_toad | 4 | 54.7 | 87.5 | 100.0 | 87.5 | 100.0
440aa8c70162595c | original_toad | 5 | 59.4 | 87.5 | 100.0 | 87.5 | 100.0
440aa8c70162595c | value_native_calibrated | 1 | 67.2 | 37.5 | 0.0 | 37.5 | 100.0
440aa8c70162595c | value_native_calibrated | 2 | 54.7 | 37.5 | 0.0 | 37.5 | 100.0
440aa8c70162595c | value_native_calibrated | 3 | 32.8 | 0.0 | 0.0 | 0.0 | 100.0
440aa8c70162595c | value_native_calibrated | 4 | 32.8 | 12.5 | 0.0 | 12.5 | 100.0
440aa8c70162595c | value_native_calibrated | 5 | 26.6 | 0.0 | 0.0 | 0.0 | 100.0
440aa8c70162595c | random_native_calibrated | 1 | 67.2 | 100.0 | 100.0 | 100.0 | 100.0
440aa8c70162595c | random_native_calibrated | 2 | 68.8 | 100.0 | 100.0 | 100.0 | 100.0
440aa8c70162595c | random_native_calibrated | 3 | 56.2 | 87.5 | 100.0 | 87.5 | 100.0
440aa8c70162595c | random_native_calibrated | 4 | 48.4 | 75.0 | 100.0 | 75.0 | 100.0
440aa8c70162595c | random_native_calibrated | 5 | 57.8 | 87.5 | 100.0 | 87.5 | 100.0
8545c805f054510b | original_toad | 1 | 51.6 | 100.0 | 98.1 | 100.0 | 99.1
8545c805f054510b | original_toad | 2 | 50.0 | 100.0 | 97.8 | 100.0 | 98.9
8545c805f054510b | original_toad | 3 | 50.0 | 100.0 | 97.7 | 100.0 | 98.4
8545c805f054510b | original_toad | 4 | 48.4 | 87.5 | 97.6 | 87.5 | 98.1
8545c805f054510b | original_toad | 5 | 53.1 | 100.0 | 97.4 | 100.0 | 98.0
8545c805f054510b | value_native_calibrated | 1 | 51.6 | 75.0 | 83.7 | 75.0 | 99.1
8545c805f054510b | value_native_calibrated | 2 | 46.9 | 50.0 | 83.4 | 50.0 | 99.0
8545c805f054510b | value_native_calibrated | 3 | 29.7 | 25.0 | 0.0 | 25.0 | 98.3
8545c805f054510b | value_native_calibrated | 4 | 34.4 | 50.0 | 0.0 | 50.0 | 97.8
8545c805f054510b | value_native_calibrated | 5 | 32.8 | 37.5 | 0.0 | 37.5 | 97.6
8545c805f054510b | random_native_calibrated | 1 | 51.6 | 100.0 | 98.1 | 100.0 | 99.1
8545c805f054510b | random_native_calibrated | 2 | 51.6 | 100.0 | 97.8 | 100.0 | 98.8
8545c805f054510b | random_native_calibrated | 3 | 43.8 | 87.5 | 97.7 | 87.5 | 98.5
8545c805f054510b | random_native_calibrated | 4 | 48.4 | 87.5 | 97.6 | 87.5 | 98.1
8545c805f054510b | random_native_calibrated | 5 | 50.0 | 87.5 | 97.5 | 87.5 | 98.0
388cb61fa0d35738 | original_toad | 1 | 17.2 | 0.0 | 0.0 | 0.0 | 65.7
388cb61fa0d35738 | original_toad | 2 | 14.1 | 0.0 | 0.0 | 0.0 | 66.5
388cb61fa0d35738 | original_toad | 3 | 15.6 | 0.0 | 0.0 | 0.0 | 65.5
388cb61fa0d35738 | original_toad | 4 | 21.9 | 12.5 | 0.0 | 12.5 | 65.5
388cb61fa0d35738 | original_toad | 5 | 35.9 | 62.5 | 65.1 | 62.5 | 65.4
388cb61fa0d35738 | value_native_calibrated | 1 | 17.2 | 0.0 | 0.0 | 0.0 | 65.7
388cb61fa0d35738 | value_native_calibrated | 2 | 14.1 | 0.0 | 0.0 | 0.0 | 66.6
388cb61fa0d35738 | value_native_calibrated | 3 | 14.1 | 0.0 | 0.0 | 0.0 | 65.7
388cb61fa0d35738 | value_native_calibrated | 4 | 14.1 | 12.5 | 0.0 | 12.5 | 65.9
388cb61fa0d35738 | value_native_calibrated | 5 | 29.7 | 50.0 | 0.0 | 50.0 | 66.1
388cb61fa0d35738 | random_native_calibrated | 1 | 17.2 | 0.0 | 0.0 | 0.0 | 65.7
388cb61fa0d35738 | random_native_calibrated | 2 | 14.1 | 0.0 | 0.0 | 0.0 | 66.5
388cb61fa0d35738 | random_native_calibrated | 3 | 15.6 | 0.0 | 0.0 | 0.0 | 65.5
388cb61fa0d35738 | random_native_calibrated | 4 | 18.8 | 12.5 | 0.0 | 12.5 | 65.6
388cb61fa0d35738 | random_native_calibrated | 5 | 39.1 | 62.5 | 65.3 | 62.5 | 65.6

![Generation curves](generation_curves.png)

![440aa8c70162595c](440aa8c70162595c_case.png)

![8545c805f054510b](8545c805f054510b_case.png)

![388cb61fa0d35738](388cb61fa0d35738_case.png)
