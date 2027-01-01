# baseline-models Specification

## Purpose

Provides classical statistical retail demand forecasting baselines (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`) with explicit seasonality-cycle and deterministic short-history/cold-start fallback policies, strict non-negative finite forecast guarantees, leak-free chronological validation tuning and test evaluation, seamless `src/evaluation.py` integration, and reproducible CLI artifact generation under `results/baselines/`.

## Requirements

### Requirement: Classical baseline model suite and unified forecasting interface
The system MUST provide a modular forecasting interface in `src/baseline_models.py` supporting `moving_average`, `ses` (`SimpleExpSmoothing`), `holt` (`Holt`), `holt_winters` (`ExponentialSmoothing`), `naive`, and `seasonal_naive`. Each model MUST produce multi-step forecasts aligned to exact target `(stock_code, date)` pairs from a historical fit DataFrame and target DataFrame.

#### Scenario: Moving average produces exact trailing-window forecasts
- **WHEN** `moving_average` with window `k = 4` is fit on a SKU with training demand `[10.0, 20.0, 30.0, 40.0, 50.0]` and forecasts 3 future periods
- **THEN** all 3 forecast steps equal `(20.0 + 30.0 + 40.0 + 50.0) / 4 = 35.0`

#### Scenario: SES, Holt, and Holt-Winters match statsmodels reference outputs
- **WHEN** `ses`, `holt`, and `holt_winters` are fit on valid non-constant synthetic series (constant-level, linear-trend, and periodic seasonal series respectively) with sufficient history
- **THEN** `holt` recovers linear trend behavior, `holt_winters` recovers additive periodic patterns, and all three match direct `statsmodels.tsa.holtwinters` reference forecasts (after non-negative clipping) within floating-point tolerance

#### Scenario: Holt and Holt-Winters default to damped trend and additive seasonality
- **WHEN** `holt` and `holt_winters` are invoked with default configuration
- **THEN** `holt` uses `damped_trend=True` to prevent runaway linear extrapolation over multi-step horizons, and `holt_winters` uses additive seasonality (`seasonal="add"`) with `damped_trend=True` so zero-demand periods never trigger multiplicative-seasonality errors

#### Scenario: Reference anchor baselines compute exact persistence and seasonal-naive forecasts
- **WHEN** `naive` and `seasonal_naive` (`seasonal_periods = 4`) are fit on training demand `[10.0, 20.0, 30.0, 40.0]` and forecast 5 future steps
- **THEN** `naive` outputs `[40.0, 40.0, 40.0, 40.0, 40.0]` and `seasonal_naive` outputs `[10.0, 20.0, 30.0, 40.0, 10.0]`

### Requirement: Configurable seasonality cycle length policy
The system MUST expose a configurable `seasonal_periods` parameter for seasonal models (`holt_winters` and `seasonal_naive`), defaulting to `4` for `weekly` granularity and `7` for `daily` granularity rather than assuming `52` weeks (`74 < 2 * 52`). Values `< 2` MUST raise a descriptive `ValueError`.

#### Scenario: Default seasonal periods match granularity without crashing on 74-week histories
- **WHEN** `holt_winters` runs with default settings on `weekly` data whose longest SKU series has 74 weeks (requiring at least `2 * 4 = 8` weeks for `m = 4`, or `2 * 7 = 14` days for `daily` `m = 7`)
- **THEN** it uses `seasonal_periods = 4`, fits natively on every non-constant SKU with at least 8 training weeks, and completes without raising a `statsmodels` seasonal-initialization error

#### Scenario: Explicitly configured large seasonal period falls back gracefully instead of crashing
- **WHEN** a caller explicitly configures `seasonal_periods = 52` for `holt_winters` on a dataset whose SKUs have at most 74 training weeks (`< 2 * 52`)
- **THEN** the system does not raise an unhandled exception; instead every affected SKU deterministically follows the fallback chain and increments the exact fallback count in run metadata

### Requirement: Deterministic short-history, constant-series, and cold-start fallback chain
The system MUST implement a deterministic, leak-free per-SKU fallback chain for absent (`0.0`), constant (analytical `max(0.0, y[-1])`), short-history, or numerically failing series (`holt_winters` -> `holt` -> `ses` -> `train_mean`; `moving_average` -> `short_history_mean`; `seasonal_naive` -> `naive`) and record exact terminal resolution counts summing to `n_target_skus` in run metadata.

#### Scenario: Short-history SKU cascades cleanly through the fallback hierarchy
- **WHEN** `holt_winters` (`seasonal_periods = 4`, requiring `n >= 8`, `holt` requiring `n >= 4`, `ses` requiring `n >= 2`) forecasts SKUs with training lengths `n = 6`, `n = 3`, `n = 1`, and `n = 0`
- **THEN** `n = 6` falls back to `holt`, `n = 3` falls back to `ses`, `n = 1` falls back to `train_mean`, `n = 0` predicts `0.0` (`cold_start_zero`), and the run metadata resolution counts sum to exactly `4`

#### Scenario: Moving average and seasonal naive fall back cleanly on short histories
- **WHEN** `moving_average` (`k = 4`) and `seasonal_naive` (`seasonal_periods = 4`) forecast a SKU with `n = 2` training observations
- **THEN** `moving_average` averages both available observations (`short_history_mean`) and `seasonal_naive` falls back to `naive` (`y[-1]`), recording exact resolution counts in run metadata

#### Scenario: All-zero and constant-demand series remain finite and warning-free
- **WHEN** `ses`, `holt`, and `holt_winters` forecast an all-zero training series `[0.0, ..., 0.0]` or constant series `[5.0, ..., 5.0]`
- **THEN** every model outputs exact `[0.0, ...]` or `[5.0, ...]` (`constant_series`) with zero `NaN`/`inf` values and zero unhandled `RuntimeWarning` or `ConvergenceWarning` exceptions

#### Scenario: Numerical failure in statsmodels triggers deterministic fallback
- **WHEN** a `statsmodels` fit raises an exception or yields a non-finite forecast for a SKU
- **THEN** the model catches the failure, falls back to the next simpler model in the chain down to `train_mean`, produces finite non-negative predictions, and increments the corresponding numerical fallback counter in run metadata

### Requirement: Non-negative finite demand forecast enforcement
Every baseline forecaster MUST enforce finite numeric predictions (zero `NaN` or `inf` values) and non-negative demand values via lower-bound clipping at `0.0` (normalizing `-0.0` to `0.0`), recording the count of clipped negative point predictions in run metadata.

#### Scenario: Downward trend extrapolation is clipped at zero
- **WHEN** `holt` with `damped_trend=False` is fit on a steeply declining series `[100.0, 70.0, 40.0, 10.0]` and forecasts 4 future periods
- **THEN** raw negative extrapolations are clipped to `0.0`, all returned `y_pred` values satisfy `y_pred >= 0.0` and `isfinite(y_pred)`, and `clipped_negative_prediction_count` in run metadata reports the exact number of clipped forecast points

### Requirement: Strict temporal leak-freedom and exact calendar horizon alignment
The system MUST reject duplicate `(stock_code, date)` keys in fit or target inputs, sort per-SKU fit histories chronologically, enforce `max(fit_df.date) < min(target_df.date)`, never read `target_df["total_quantity"]` during fitting, and index forecasts by exact integer calendar step offsets `h = (target_date - last_fit_date) / freq_delta`.

#### Scenario: Mutating future target demand values leaves all predictions identical
- **WHEN** baseline models fit on `train_df` and forecast `target_df`, and `target_df["total_quantity"]` is subsequently modified arbitrarily (e.g., multiplied by `1000` or replaced with random numbers)
- **THEN** every model produces bit-for-bit identical `y_pred` values on the modified `target_df`

#### Scenario: Overlapping fit and target date ranges or duplicate fit keys fail fast
- **WHEN** `fit_df` contains any date greater than or equal to the minimum date in `target_df`, or `fit_df` (including `concat([train_df, val_df])`) contains duplicate `(stock_code, date)` keys
- **THEN** the forecasting function raises a descriptive `ValueError` without producing predictions

#### Scenario: Unsorted fit rows are sorted chronologically per SKU before fitting
- **WHEN** `fit_df` rows for a SKU are supplied in scrambled date order
- **THEN** the forecaster sorts each SKU's history ascending by `date` before fitting and produces predictions identical to a pre-sorted `fit_df`

#### Scenario: Non-adjacent train-only forecast onto test aligns exact calendar step offsets
- **WHEN** `seasonal_naive` (`seasonal_periods = 4`) fits on `train` ending at week `t` and forecasts `test` starting at week `t + 17` (`train_only` mode)
- **THEN** week `t + 17` is evaluated at horizon `h = 17` (`(17 - 1) mod 4 = 0`, matching the first element of the last 4-week cycle) rather than assuming an incorrect offset

### Requirement: Leak-free validation hyperparameter tuning and configurable test refit protocol
The system MUST provide `tune_moving_average_window` selecting the optimal window `k` strictly by fitting on `train` and scoring on `val` via `src/evaluation.py` (tie-breaking by smallest `k`, never touching `test`). For `test` evaluation, the system MUST support configurable `"train_val"` refit (default, using `val`-locked hyperparameters) and `"train_only"` modes.

#### Scenario: Moving average window tuning selects optimal k strictly on validation data
- **WHEN** `tune_moving_average_window` evaluates candidate windows `[2, 4, 8]` on `train` and `val`
- **THEN** it returns the window `k` achieving the lowest validation `rmse` (breaking exact ties by smallest `k`), returns the full per-candidate validation comparison table, and never reads or requires `test`

#### Scenario: Test evaluation supports both train_val refit and train_only modes
- **WHEN** baselines are evaluated on `test` under `test_fit_mode="train_val"` vs. `test_fit_mode="train_only"`
- **THEN** `train_val` fits on validated, duplicate-free `concat([train, val])` with hyperparameters locked from `val`, `train_only` fits strictly on `train`, both enforce `max(fit.date) < min(test.date)`, and the active `test_fit_mode` is recorded in run metadata

### Requirement: Standardized forecast output contract and evaluation module integration
Every baseline forecaster MUST return a canonical forecast DataFrame (`date`, `stock_code`, `y_true`, `y_pred`, `model_name`) with normalized nullable-string `stock_code`, unique `(model_name, stock_code, date)` keys, and exact 1-to-1 `(stock_code, date)` coverage of `target_df`, passing `src/evaluation.py`'s `validate_forecasts_df`, `evaluate_forecasts`, and `compare_models(..., require_aligned_keys=True)`.

#### Scenario: Multi-baseline forecasts integrate directly with src/evaluation.py compare_models
- **WHEN** all baseline models forecast the same target split and their outputs are passed to `compare_models(forecasts, sku_segments=build_sku_segments(train_df), require_aligned_keys=True)`
- **THEN** `compare_models` succeeds with zero validation errors, ranks all models deterministically overall and across both `abc_segment` (`A`, `B`, `C`, `unseen`) and `intermittency_segment` (`smooth`, `moderate`, `intermittent`, `unseen`), and produces zero `inf` metric values

### Requirement: Reproducible CLI runner and baseline artifact persistence
The system MUST provide a CLI entry point in `src/baseline_models.py` with configurable paths, granularity (`weekly`/`daily`), split (`val`/`test`/`both`), `test_fit_mode`, model subset, MA tuning, seasonality, damping, and ranking metric. It MUST default to `use_brute=False` for fast execution and write forecast CSVs, `export_evaluation_results` summaries, and strict RFC 8259 `run_metadata.json` under `--output-dir`.

#### Scenario: CLI runner writes reproducible baseline forecasts, comparison summaries, and run metadata
- **WHEN** the CLI executes on a valid processed data directory for `weekly` `val` with default `--output-dir results/baselines`
- **THEN** `<output_dir>` contains per-model forecast CSVs (`weekly_val_forecasts_<model_name>.csv`), `weekly_val_overall.{csv,json}`, `weekly_val_by_abc_segment.{csv,json}`, `weekly_val_by_intermittency_segment.{csv,json}`, `weekly_val_by_sku.{csv,json}`, `weekly_val_summary.json`, and valid RFC 8259 JSON (`allow_nan=False`) at `weekly_val_run_metadata.json` containing hyperparameters, MA tuning results, per-model runtimes, fallback breakdowns, and clipping/warning counts
