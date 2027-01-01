# advanced-models Specification

## Purpose

Provides zero-leakage feature engineering (`src/features.py`) and global LightGBM multi-step retail demand forecasters (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1` in `src/advanced_models.py`) with true leak-free recursive multi-step forecasting, validation-only hyperparameter tuning, configurable `train_val` and `train_only` test refit modes, gain/split feature importance persistence, seamless `src/evaluation.py` and baseline comparison integration, and strict RFC 8259 JSON artifacts under `results/advanced/`.

## Requirements

### Requirement: Strict zero-leakage target-period column exclusion and temporal validation
The system MUST validate `fit_df` and `target_df` for required columns, normalized nullable-string `stock_code`, unique `(stock_code, date)` keys, chronological per-SKU ordering, and `max(fit_df.date) < min(target_df.date)`. During feature generation and forecasting, it MUST exclude target-period `total_quantity`, `total_revenue`, `order_count`, and `avg_price` so no target-split observation leaks into features or predictions.

#### Scenario: Mutating all target-period demand and auxiliary columns leaves predictions identical
- **WHEN** a model fits on `train_df` and forecasts `target_df`, and `target_df["total_quantity"]`, `target_df["order_count"]`, `target_df["total_revenue"]`, and `target_df["avg_price"]` are then arbitrarily mutated (e.g., scaled, randomized, or set to `NaN`)
- **THEN** every advanced model produces bit-for-bit identical `y_pred` values on the mutated `target_df`

#### Scenario: Overlapping fit and target dates or duplicate keys fail fast
- **WHEN** `fit_df` contains any date `>= min(target_df.date)` or either `fit_df` (including `concat([train_df, val_df])`) or `target_df` contains duplicate `(stock_code, date)` rows
- **THEN** the system raises a descriptive `ValueError` without fitting a model or emitting predictions

#### Scenario: Unsorted fit rows are sorted chronologically before feature construction
- **WHEN** `fit_df` rows for a SKU are supplied in scrambled date order
- **THEN** the feature builder sorts each SKU ascending by `date` prior to lag and rolling calculations and yields features identical to a pre-sorted `fit_df`

### Requirement: Deterministic calendar and annual seasonality features
The system MUST derive deterministic calendar and annual seasonality features solely from `date` in `src/features.py`, including week/month/quarter indices, cyclical `sin`/`cos` encodings, and Q4/year-end holiday indicators for `weekly` granularity, plus day-of-week and day-of-year cyclical features for `daily` granularity, enabling annual seasonality learning on 74-week histories.

#### Scenario: Weekly calendar features match exact hand-calculated values
- **WHEN** weekly calendar features are computed for Monday dates `2010-11-29` (ISO week 48, November, Q4) and `2011-05-02` (ISO week 18, May, Q2)
- **THEN** `2010-11-29` receives `iso_week == 48`, `month == 11`, `quarter == 4`, `is_year_end_q4 == 1.0`, `is_peak_nov_dec == 1.0`, `week_sin == sin(2*pi*48/52)`, `week_cos == cos(2*pi*48/52)`, and `month_sin`/`month_cos` matching `month = 11`, while `2011-05-02` receives `is_year_end_q4 == 0.0` and `is_peak_nov_dec == 0.0`

#### Scenario: Daily calendar features include day-of-week and weekend indicators
- **WHEN** daily calendar features are computed for Saturday `2011-05-07` and Monday `2011-05-09`
- **THEN** `2011-05-07` has `day_of_week == 5` and `is_weekend == 1.0`, `2011-05-09` has `day_of_week == 0` and `is_weekend == 0.0`, and both include finite `dow_sin`, `dow_cos`, `doy_sin`, and `doy_cos` values

### Requirement: Strictly causal lag, rolling, intermittency, and historical SKU features
The system MUST compute demand lags (including year-over-year `lag_52` weekly / `lag_364` daily), rolling demand statistics (`mean`, `std`, `max`, `ewma`, `yoy_rolling_mean`), intermittency metrics (`rolling_zero_rate`, `periods_since_last_sale`), and SKU historical summaries (`sku_history_length`, `sku_expanding_mean`, `sku_expanding_zero_rate`, `sku_last_known_price`, historical orders/revenue) strictly from `date < t` during training and `date <= fit_cutoff` at inference.

#### Scenario: Hand-calculated lag, rolling, and intermittency features have zero off-by-one errors
- **WHEN** training features are built for a weekly SKU with demand `[10.0, 0.0, 20.0, 0.0, 30.0]` and prices `[2.0, NaN, 2.5, NaN, 3.0]`
- **THEN** row index `0` has `sku_history_length == 0`, `sku_is_cold_start == 1.0`, `lag_1 == NaN`, and `sku_last_known_price == NaN`, while row index `4` (`y = 30.0`, never used in its own features) has `lag_1 == 0.0`, `lag_2 == 20.0`, `lag_4 == 10.0`, `rolling_mean_4 == 7.5`, `rolling_max_4 == 20.0`, `rolling_zero_rate_4 == 0.5`, `periods_since_last_sale == 2.0`, `sku_history_length == 4`, `sku_expanding_mean == 7.5`, and `sku_last_known_price == 2.5`

#### Scenario: Altering future training rows never changes earlier training row features
- **WHEN** the last two rows of `fit_df` for a SKU are modified in `total_quantity` and `avg_price`
- **THEN** all computed feature values for every strictly earlier row of that SKU remain bit-for-bit unchanged, proving zero within-fit causal leakage

### Requirement: Global LightGBM model suite and deterministic cold-start SKU encoding
The system MUST provide a unified global ML forecasting interface in `src/advanced_models.py` built on `.venv` `lightgbm` supporting `lgbm_tweedie` (primary compound Poisson-Gamma objective), `lgbm_l2` (squared-error objective), and `lgbm_l1` (absolute-error objective). It MUST encode `stock_code` using a fit-only categorical vocabulary with an explicit `"__UNSEEN__"` bucket so cold-start SKUs forecast deterministically without errors.

#### Scenario: Cold-start unseen SKUs forecast cleanly without leaking target SKU IDs
- **WHEN** `target_df` contains cold-start SKUs absent from `fit_df` alongside seen SKUs
- **THEN** every unseen SKU maps to category `"__UNSEEN__"` with `sku_history_length == 0`, `sku_is_cold_start == 1.0`, and `NaN` historical stats, and all three LightGBM models produce finite non-negative predictions for every target row without raising key or category errors

#### Scenario: Invalid model name or Tweedie variance power fails fast
- **WHEN** a caller requests an unsupported model name or configures `tweedie_variance_power` outside `(1.0, 2.0)`
- **THEN** the system raises a descriptive `ValueError`

### Requirement: True leak-free recursive multi-step forecasting protocol
The system MUST generate multi-step forecasts over `val` and `test` via true leak-free recursive step-by-step rollout (never 1-step teacher forcing), advancing one calendar period at a time, feeding prior clipped predictions into dynamic demand lags and rolling windows, reading year-over-year lags from observed `fit_df` history when available, and freezing actual-only price, order, and intermittency statistics at `fit_cutoff`.

#### Scenario: Recursive rollout updates step-2 lag_1 from step-1 prediction rather than target actuals
- **WHEN** a fitted model forecasts 3 future weekly steps `[t+1, t+2, t+3]` for a seen SKU whose actual demand at `t+1` is `999.0` while the model predicts `y_hat_1` at `t+1`
- **THEN** feature construction at `t+2` sets `lag_1 == y_hat_1` (never `999.0`), keeps cutoff-frozen `sku_last_known_price` and `sku_expanding_zero_rate` fixed at `fit_cutoff`, and feeds clipped predictions through `t+3`

#### Scenario: Non-adjacent train-only test forecasting bridges the unobserved validation gap recursively
- **WHEN** a model fit strictly on `train_df` forecasts `test_df` starting 17 weeks after `max(train_df.date)` under `test_fit_mode="train_only"`
- **THEN** the recursive forecaster rolls forward across the unobserved gap using only its own prior predictions (never reading `val_df`), aligns `lag_52` to observed `train_df` history, and returns predictions for the exact `(stock_code, date)` keys in `test_df`

### Requirement: Deterministic reproducibility and non-negative finite forecast enforcement
Every advanced forecaster MUST enforce deterministic fixed-seed execution (`random_state`, `deterministic=True`, `force_col_wise=True`), guarantee finite numeric predictions (zero `NaN` or `inf`), clip negative raw predictions at `0.0` (normalizing `-0.0` to `0.0`), and record exact clipped-prediction and cold-start counts in run metadata.

#### Scenario: Repeated runs with the same seed produce bit-for-bit identical predictions
- **WHEN** `lgbm_tweedie`, `lgbm_l2`, and `lgbm_l1` are fit and rolled out twice on identical `fit_df` and `target_df` with `random_state=42`
- **THEN** both runs produce bit-for-bit identical `y_pred` arrays and identical feature importance vectors

#### Scenario: Negative raw model predictions are clipped to exact non-negative zero
- **WHEN** an `lgbm_l2` or `lgbm_l1` model outputs raw negative point predictions for sparse SKUs
- **THEN** every returned `y_pred` satisfies `y_pred >= 0.0` and `isfinite(y_pred)`, `-0.0` is normalized to `0.0`, and `clipped_negative_prediction_count` records the exact count of clipped points

### Requirement: Leak-free validation hyperparameter tuning and configurable test refit modes
The system MUST tune per-model hyperparameters strictly by fitting on `train_df` and scoring true recursive multi-step forecasts on `val_df` via `src/evaluation.py` (never touching `test_df`, with deterministic tie-breaking). For `test` evaluation, it MUST support `"train_val"` refit (default, refitting on duplicate-free `concat([train_df, val_df])` with `val`-locked hyperparameters) and `"train_only"` modes.

#### Scenario: Validation tuning selects the lowest-error configuration strictly on train to val
- **WHEN** hyperparameter tuning evaluates a candidate grid for `lgbm_tweedie` on `train_df` and `val_df` with `rank_by="rmse"`
- **THEN** every candidate is evaluated via true recursive multi-step rollout on `val_df`, the configuration achieving the lowest validation `rmse` (breaking ties deterministically by grid order) is locked, all candidate results are recorded in tuning metadata, and `test_df` is never read

#### Scenario: Test evaluation supports locked train_val refit and train_only modes
- **WHEN** advanced models evaluate `test_df` under `test_fit_mode="train_val"` versus `test_fit_mode="train_only"`
- **THEN** `train_val` refits on validated `concat([train_df, val_df])` using hyperparameters locked from `val`, `train_only` fits strictly on `train_df`, both enforce `max(fit.date) < min(test.date)`, and `run_metadata.json` records the active `test_fit_mode` and `segment_fit_split="train"`

### Requirement: Feature importance extraction and evaluation module integration
Every advanced forecaster MUST return a canonical forecast DataFrame (`date`, `stock_code`, `y_true`, `y_pred`, `model_name`) passing `src/evaluation.py`'s `validate_forecasts_df`, `evaluate_forecasts`, and `compare_models(..., require_aligned_keys=True)`, and MUST extract per-model native `gain` and `split` feature importances (with normalized shares and gain rank) for downstream reporting.

#### Scenario: Advanced forecasts integrate with src/evaluation.py and baseline forecasts side by side
- **WHEN** advanced model forecasts and baseline model forecasts covering the same target split are passed together to `compare_models(..., sku_segments=build_sku_segments(train_df), require_aligned_keys=True)`
- **THEN** `compare_models` succeeds without alignment errors, ranks all classical and ML models deterministically overall and across `abc_segment` (`A`, `B`, `C`, `unseen`) and `intermittency_segment` (`smooth`, `moderate`, `intermittent`, `unseen`), and produces zero `inf` metrics

#### Scenario: Native gain and split feature importances are extracted for every fitted model
- **WHEN** `lgbm_tweedie`, `lgbm_l2`, and `lgbm_l1` finish training
- **THEN** the feature importance table contains every model's full feature list with non-negative finite `importance_gain`, `importance_split`, `importance_gain_share`, `importance_split_share`, and `rank_by_gain`

### Requirement: Reproducible CLI runner and strict RFC 8259 artifact persistence
The system MUST provide a CLI entry point (`python -m src.advanced_models`) with configurable paths, granularity, split (`val`/`test`/`both`), `test_fit_mode`, model subset, tuning toggle, seed, rank metric, and optional `--baselines-dir`. It MUST write forecast CSVs, `export_evaluation_results` summaries, feature importances (`CSV` and JSON), optional combined baseline comparison tables, and strict RFC 8259 JSON (`allow_nan=False`) metadata under `--output-dir`.

#### Scenario: CLI runner writes reproducible forecasts, feature importances, metadata, and combined comparison
- **WHEN** `python -m src.advanced_models` runs on processed weekly splits for `val` with `--output-dir results/advanced` and `--baselines-dir results/baselines`
- **THEN** `<output_dir>` contains per-model forecast CSVs (`weekly_val_forecasts_<model_name>.csv`), advanced evaluation summaries (`weekly_val_overall.{csv,json}`, `by_abc_segment`, `by_intermittency_segment`, `by_sku`, `summary.json`), combined baseline+ML summaries (`weekly_val_combined_overall.{csv,json}`, `combined_by_abc_segment`, `combined_by_intermittency_segment`, `combined_summary.json`), `weekly_val_feature_importance.{csv,json}`, and `weekly_val_run_metadata.json`, with every JSON file parsing strictly under `json.loads(..., parse_constant=...)`
