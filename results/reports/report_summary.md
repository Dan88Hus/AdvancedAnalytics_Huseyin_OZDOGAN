# Retail Demand Forecasting — Empirical Evaluation Report (Weekly)

## 1. Executive Summary & Experimental Protocol

- **Dataset & Cleaning Audit**: From `1,067,371` raw transaction rows in `online_retail_II.xlsx`, `63,954` invalid/duplicate/non-merchandise rows were removed, retaining `1,003,417` merchandise rows across `4,731` unique SKUs (`226,838` guest-checkout rows retained; `7` extreme quantity anomalies flagged without target leakage).
- **Zero-Leakage Locked Test Protocol**: All hyperparameters were locked strictly from `train -> val` (`moving_average` window `k = 12`, `seasonal_periods = 4`, `lgbm_tweedie` `tweedie_variance_power = 1.7`, `random_state = 42`). Final evaluation refit all `9` models on `train + val` (`test_fit_mode = train_val`) with **zero test-set tuning**, evaluated against train-only SKU segments (`segment_fit_split = train`), and verified exact 9-model `(stock_code, date)` and `y_true` alignment (`alignment_verified = true`).
- **Q4 Holiday Demand Shift**: Total demand rose from `1,479,189` units in `val` (`47,954` rows, `39.89%` zero-demand) to `2,367,682` units in `test` (`45,966` rows, `25.20%` zero-demand; `+60.1%` volume surge).

## 2. Overall Leaderboard (`val` vs. `test`)

- **Best Validation RMSE**: `lgbm_tweedie` (`RMSE = 78.40`, `MAE = 25.09`, `WAPE = 81.33%`, `Masked MAPE = 232.09%`).
- **Best Test RMSE**: `lgbm_tweedie` (`RMSE = 394.35`, `MAE = 42.41`, `WAPE = 82.34%`, `Masked MAPE = 310.05%`).
- **Best Test MAE & WAPE**: `lgbm_l1` achieved the lowest test `MAE = 37.72` and `lgbm_l1` achieved the lowest test `WAPE = 73.22%`.
- **Top Classical Baseline on Test**: `ses` (`test_rank = #2`, `RMSE = 395.94`, `WAPE = 80.14%`).
- **Global LightGBM Objective Comparison on Test**: `lgbm_tweedie` (`RMSE = 394.35`, `WAPE = 82.34%`), `lgbm_l1` (`RMSE = 396.12`, `WAPE = 73.22%`), `lgbm_l2` (`RMSE = 396.34`, `WAPE = 88.22%`), versus `moving_average` (`RMSE = 396.13`, `WAPE = 78.24%`).

## 3. Segment Performance & Cold-Start Analysis (`test`)

- **Distinct Cold-Start Accounting**: In `val`, `240` SKUs were unseen in `train`. In `test`, **`505` SKUs belong to the train-derived `unseen` evaluation segment** (comprising `237` SKUs first introduced in `val` that have history during `train_val` refit, plus **`268` true `train_val` fit-time cold-start SKUs** with zero prior observations in `train + val`).
- **ABC Volume Segments (Test)**: `A` best=`lgbm_tweedie` (`RMSE = 168.60`, `moving_average = 178.03`, `lgbm_tweedie = 168.60`); `B` best=`lgbm_tweedie` (`RMSE = 59.18`, `lgbm_tweedie = 59.18`); `C` best=`ses` (`RMSE = 30.42`, `lgbm_tweedie = 30.54`).
- **Train-Unseen Evaluation Segment (`unseen`, `6,363` rows)**: Best model is `lgbm_tweedie` (`RMSE = 1029.79`), with `lgbm_tweedie` `RMSE = 1029.79`, `lgbm_l1` `RMSE = 1031.36`, and `moving_average` `RMSE = 1031.51` (`lgbm_tweedie` vs. `moving_average`: `-0.17%` RMSE).
- **Intermittency Segments & Heavy-Tail Sensitivity (Test)**: `smooth` (`7.5%` zeros): best=`ses` (`RMSE = 124.04`); `moderate` (`27.4%` zeros): best=`lgbm_l2` (`RMSE = 96.30`); `intermittent` (`55.3%` zeros): best=`lgbm_tweedie` (`RMSE = 51.92`, while `lgbm_l2` reaches `RMSE = 76.80`).

## 4. Global LightGBM Feature Importance (`train_val` Refit)

- **`lgbm_tweedie` Top-5 by Gain Share**: `ewma_4` (35.0%), `stock_code_cat` (23.9%), `ewma_12` (14.8%), `rolling_mean_8` (8.9%), `iso_week` (3.4%).
- **`lgbm_l1` Top-5 by Gain Share**: `rolling_mean_8` (29.1%), `rolling_zero_rate_12` (14.4%), `rolling_mean_4` (10.0%), `iso_week` (9.5%), `stock_code_cat` (6.3%).

## 5. Zero-Demand & Exposé Risk #4 Metric Divergence Diagnostics

- Across the locked `test` split, `25.20%` of observations have zero demand and are excluded from `Masked MAPE` (rising to `55.31%` in the `intermittent` segment).
- **`naive` Metric Divergence**: On `test`, `naive` ranks `#3` on `Masked MAPE` (`186.09%`) while ranking `#8` on `RMSE` (`399.84`) and recording `WAPE = 89.21%`, demonstrating why scale-aware `WAPE` and `RMSE` must accompany `Masked MAPE`.

## 6. Deterministically Selected Representative SKUs (`fig4`)

- **`smooth`**: `stock_code = 22111` (`seen in train`, `16` test periods, total test volume `3,007` units, test zero-demand rate `0.0%`).
- **`intermittent`**: `stock_code = 17084R` (`seen in train`, `16` test periods, total test volume `1,008` units, test zero-demand rate `50.0%`).
- **`unseen`**: `stock_code = 23431` (`true train+val cold-start`, `15` test periods, total test volume `1,449` units, test zero-demand rate `0.0%`).

## 7. Generated Artifacts

- **Figures (`figures/`)**: `fig1_model_comparison.png`, `fig2_segment_performance.png`, `fig3_feature_importance.png`, `fig4_forecast_trajectories.png`, `fig5_zero_demand_diagnostics.png`.
- **Tables (`tables/`)**: `table1_overall_leaderboard.{csv,md,tex}`, `table2_segment_comparison.{csv,md,tex}`, `table3_dataset_and_risk_summary.{csv,md,tex}`.
- **Audit Manifest**: `report_manifest.json` (strict RFC 8259 JSON with SHA-256 checksums and locked hyperparameters).
