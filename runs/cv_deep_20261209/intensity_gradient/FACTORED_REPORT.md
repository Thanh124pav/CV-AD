# Separate temporal magnitude and direction
Magnitude uses nonnegative log-amplitude regression; sign uses active-pixel BCE; activity uses BCE. Avoids mistaking signed-MSE cancellation for absence of magnitude information. All contexts verified current-only.
Mode | seeds | magnitude RMSE | train mean-map magnitude RMSE | magnitude skill % | active sign accuracy % | reconstructed signed RMSE
---|---:|---:|---:|---:|---:|---:
verified_factored_current_summary | 3 | 0.17057 | 0.17088 | 0.36 | 50.24 | 0.20648
verified_factored_dense_current | 3 | 0.17255 | 0.17088 | -1.97 | 53.44 | 0.20580
verified_factored_dense_cv_history | 3 | 0.17360 | 0.17088 | -3.21 | 53.73 | 0.20571
verified_factored_dense_history | 3 | 0.17386 | 0.17088 | -3.52 | 53.62 | 0.20579
verified_factored_history_summary | 3 | 0.16945 | 0.17088 | 1.67 | 50.22 | 0.20650
verified_factored_scorer_query | 3 | 0.17142 | 0.17088 | -0.63 | 50.21 | 0.20648
verified_factored_trajectory_only | 3 | 0.17220 | 0.17088 | -1.55 | 50.15 | 0.20647
