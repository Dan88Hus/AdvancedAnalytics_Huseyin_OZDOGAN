# Design

## Context

See `proposal.md` for motivation and scope. The completed `data-prep`, `evaluation`, and `baseline-models` capabilities provide verified gap-free SKU demand splits (`data/processed/`), standardized multi-model evaluation (`src/evaluation.py`), and classical benchmark results (`results/baselines/`).

Empirical inspection of `data/processed/`, `results/baselines/`, and the `.venv` runtime (`lightgbm 4.7.0`, `scikit-learn 1.10.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `pytest 9.2.0`; `xgboost`, `catboost`, and `optuna` are **not** installed) establishes six concrete constraints governing this design:

1. **Verified Classical Benchmark to Beat (`results/baselines/weekly_val_overall.csv`)**:
   - #1 `moving_average (k=12)`: `RMSE = 79.89`, `MAE = 25.48`, `WAPE = 82.62%`, masked `MAPE = 222.35%`.
   - #2 `ses`: `RMSE = 81.28`, `MAE = 27.21`, `WAPE = 88.20%`.
   - #3 `holt`: `RMSE = 83.20`, `MAE = 27.39`, `WAPE = 88.78%`.
   - #4 `holt_winters (m=4)`: `RMSE = 86.44`, `MAE = 28.48`, `WAPE = 92.33%` (unable to initialize `m = 52` on 74 training weeks).
   - Segment breakdown highlights where ML has the largest headroom: `A`-class (`RMSE = 125.56`, `WAPE = 74.52%`, `64.4%` of val volume), `B`-class (`RMSE = 45.35`, `WAPE = 94.00%`), `C`-class (`RMSE = 20.37`, `WAPE = 99.42%`), and `unseen` (`240` SKUs, `2,484` rows, `195,135` units = `13.2%` of val volume; baselines predict `0.0`, yielding `RMSE = 165.88`, `MAE = 78.56`, `WAPE = 100.0%`).
2. **Exact Target-Period `avg_price` Leakage Trap**:
   - Verified across **100% of rows** in `weekly_train.csv` (`229,914` rows), `weekly_val.csv` (`47,954` rows), and `weekly_test.csv` (`45,966` rows): `avg_price.isna() == (total_quantity == 0)` holds identically! Because `data-prep` leaves `avg_price = NaN` whenever no sales occurred in a period, passing target-period `avg_price` (even just its missingness indicator!) into a model would leak exact zero-demand status (`total_quantity == 0`) with 100% accuracy. Target-period `total_quantity`, `total_revenue`, `order_count`, and `avg_price` MUST therefore be dropped structurally before target feature construction.
3. **Zero-Inflated, Heavy-Tailed Retail Demand Distribution**:
   - `weekly_train.csv`: `42.11%` zeros, median `2.0`, p95 `144.0`, p99 `434.0`, max `74,215.0`.
   - `weekly_val.csv`: `39.89%` zeros, median `2.0`, p95 `150.0`, p99 `442.5`, max `4,562.0`.
   - `weekly_test.csv` (Aug–Dec 2011 Q4 holiday surge): `25.20%` zeros, median `8.0`, p95 `225.0`, p99 `562.3`, max `80,995.0`.
4. **Exact Year-Over-Year Lag Availability on 74-Week History**:
   - `weekly_train.csv` spans `2009-11-30` to `2011-04-25` (`74` weeks), giving `22` weeks inside `train` with exact `lag_52` observations (`t - 52` weeks).
   - For `weekly_val.csv` (`2011-05-02` to `2011-08-15`), `t - 52` weeks (`2010-05-03` to `2010-08-16`) lies **100% inside `weekly_train.csv`**.
   - For `weekly_test.csv` (`2011-08-22` to `2011-12-05`), `t - 52` weeks (`2010-08-23` to `2010-12-06`) also lies **100% inside `weekly_train.csv`** (and `train + val`), making `lag_52` and `yoy_rolling_mean_4` (`lag_50..lag_53`) 100% observed actuals with zero recursive approximation in both `train_val` and `train_only` modes!
5. **Chronological Continuity of Seen SKUs**:
   - Verified empirically: for all `2,967` seen SKUs in `weekly_val.csv`, `min(val_date - last_train_date) == 7 days` (`h = 1`), `max == 16`, and **0 SKUs** have internal gaps or `first_h > 1`.
6. **Verified Library Constraints (`.venv`)**:
   - `lightgbm 4.7.0` natively handles `4,224`-level Pandas `CategoricalDtype` (`stock_code_cat` with `"__UNSEEN__"`), supports `objective` in `{"tweedie", "regression", "regression_l1"}`, guarantees determinism via `deterministic=True`, `force_col_wise=True`, `random_state`, `n_jobs=1`, and exposes native `gain` and `split` feature importances via `booster_.feature_importance(...)`.
   - Verified empirically: `scikit-learn 1.10.0`'s `HistGradientBoostingRegressor` raises `ValueError` when a categorical feature exceeds `255` categories (`4,223` SKUs fails immediately) and provides no native tree gain/split feature importance attributes.

## Goals / Non-Goals

**Goals:**
- Build a clean, modular, strictly zero-leakage feature engineering module (`src/features.py`) and global LightGBM forecasting/tuning/evaluation module (`src/advanced_models.py`).
- Capture annual retail seasonality (calendar cyclical encodings, Q4/holiday flags, `lag_52`, `yoy_rolling_mean_4`), cross-SKU patterns, historical price/order/intermittency signals, and cold-start `"unseen"` SKUs using strictly past (`date <= fit_cutoff`) information.
- Enforce true leak-free recursive multi-step forecasting (zero teacher forcing), strict determinism (`random_state=42`), finite non-negative outputs, and seamless apples-to-apples integration with `src/evaluation.py` and `results/baselines/`.
- Persist comprehensive forecasts, evaluation tables, optional combined baseline+ML rankings, gain/split feature importances, and strict RFC 8259 JSON run/tuning metadata under `results/advanced/`.

**Non-Goals:**
- Installing external packages not present in `.venv` (`xgboost`, `catboost`, `optuna`, `torch`, `neuralforecast`).
- Deep learning / sequence neural architectures or per-SKU ML models (out of scope for `.venv` and paper focus on global tabular GBDT vs. classical statistical baselines).
- Generating matplotlib/seaborn figures or LaTeX paper tables (covered by the upcoming `reporting` capability consuming `results/advanced/` and `results/baselines/`).

## Decisions

### 1. Modular Two-File Architecture (`src/features.py` + `src/advanced_models.py`)
- **Decision**: Separate feature engineering (`src/features.py`) from model training, recursive forecasting, hyperparameter tuning, evaluation, and CLI orchestration (`src/advanced_models.py`).
- **Rationale**: Isolating feature transformations makes exact hand-calculated feature tests, within-train causal leakage verification, and recursive step-feature updates clean, independently testable, and reusable across all model objectives without code duplication.

### 2. Global ML Model Suite (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`)
- **Decision**: Implement three global LightGBM regressors trained on the exact same feature matrix (`SUPPORTED_ADVANCED_MODELS = ("lgbm_tweedie", "lgbm_l2", "lgbm_l1")`):
  - **`lgbm_tweedie` (primary model)**: `LGBMRegressor(objective="tweedie", tweedie_variance_power=p, ...)` with $p \in (1.0, 2.0)$ (tuned over `{1.2, 1.5, 1.7}`). Models compound Poisson-Gamma zero-inflated right-skewed demand with a log link, naturally handling both `42.1%` zeros and multi-order-of-magnitude SKU scales (`A` vs. `C` class).
  - **`lgbm_l2`**: `LGBMRegressor(objective="regression", ...)` directly minimizing squared error (`RMSE`), serving as a rigorous controlled ablation against `lgbm_tweedie`.
  - **`lgbm_l1`**: `LGBMRegressor(objective="regression_l1", ...)` minimizing absolute error (`MAE`/`WAPE`), testing robustness to extreme bulk wholesale spikes (`74,215` units in `train`, `80,995` in `test`).
- **Rationale**: All three models run on verified `.venv` `lightgbm 4.7.0`, share identical native high-cardinality `stock_code_cat` support, provide exact `gain` and `split` feature importances, and directly contrast the three canonical loss paradigms for retail demand forecasting (`Tweedie` vs. `L2` vs. `L1`) in the seminar paper.
- **Alternatives Considered**:
  - `XGBoost` / `CatBoost` — unavailable in `.venv` (and not required).
  - `scikit-learn` `HistGradientBoostingRegressor` — rejected after empirical testing confirmed `ValueError` on `> 255` categories (`4,223` SKUs) and lack of native gain/split feature importance extraction.

### 3. Strictly Zero-Leakage Feature Engineering Design (`src/features.py`)
- **Decision**: Partition features into four strictly causal groups, parameterized by `granularity` (`"weekly"`, `step_days=7` or `"daily"`, `step_days=1`), and enforce structural exclusion of target-period `total_quantity`, `total_revenue`, `order_count`, and `avg_price` by slicing `target_keys = target_df[["date", "stock_code"]].copy()` before any target feature computation:
  1. **Group A — Deterministic Calendar & Annual Seasonality Features (from `date` alone)**:
     - `weekly`: `iso_week` (`1..53`), `month` (`1..12`), `quarter` (`1..4`), `week_of_month` (`1..5`), `week_sin = sin(2π * iso_week / 52.0)`, `week_cos = cos(2π * iso_week / 52.0)`, `month_sin = sin(2π * month / 12.0)`, `month_cos = cos(2π * month / 12.0)`, `is_year_end_q4` (`month >= 10`), `is_peak_nov_dec` (`month >= 11`).
     - `daily`: `month`, `quarter`, `month_sin`, `month_cos`, `is_year_end_q4`, `is_peak_nov_dec`, `day_of_week` (`0..6`), `dow_sin`, `dow_cos`, `is_weekend` (`day_of_week >= 5`), `day_of_year` (`1..366`), `doy_sin`, `doy_cos`.
     - *Deliberate omission*: Omit raw unbounded monotonic `time_idx` because decision trees cannot extrapolate linear trends beyond `max(train.time_idx)` and would overfit April 2011 levels onto Q4 2011.
  2. **Group B — Dynamic Strictly-Past Demand Lag & Rolling Features (updated recursively during multi-step rollout)**:
     - `weekly` lags: `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`, `lag_12`, `lag_26`, `lag_52` (computed by exact calendar date offset `date - k * step_days`, guaranteeing zero off-by-one or gap-induced shift errors).
     - `daily` lags: `lag_1`, `lag_2`, `lag_3`, `lag_7`, `lag_14`, `lag_28`, `lag_364`.
     - Strictly past trailing rolling statistics (`shift(1)` on contiguous per-SKU calendar history):
       - `weekly` windows `(4, 8, 12)` / `daily` windows `(7, 14, 28)`: `rolling_mean_{w}` (`min_periods=1`), `rolling_std_{w}` (`ddof=1`, `min_periods=2`), `rolling_max_{w}` (`min_periods=1`).
     - Strictly past exponentially weighted moving averages: `ewma_4`, `ewma_12` (`weekly`) / `ewma_7`, `ewma_28` (`daily`) via `y.shift(1).ewm(span=s, adjust=False, min_periods=1).mean()`.
     - Denoised year-over-year seasonal anchor: `yoy_rolling_mean_4` = nanmean of `{lag_50, lag_51, lag_52, lag_53}` (`weekly`) / `yoy_rolling_mean_7` = nanmean of `{lag_361..lag_367}` (`daily`). For all horizons `h <= 50` weeks (covering 16-week `val`, 16-week `train_val -> test`, and 32-week `train_only -> test`), every term in `yoy_rolling_mean_4` and `lag_52` comes **100% from observed `fit_df` actuals**!
  3. **Group C — Strictly Causal Intermittency & Historical Price/Order/SKU Summary Features (computed from `date < t` during training; frozen at `date <= fit_cutoff` during multi-step inference)**:
     - `sku_history_length`: count of observed periods strictly before `t` (`0` on launch week and for unseen SKUs).
     - `sku_is_cold_start`: `1.0` if `sku_history_length == 0` else `0.0`.
     - `sku_expanding_mean`, `sku_expanding_std` (`ddof=1`, `min_periods=2`), `sku_expanding_zero_rate`: expanding stats strictly over `date < t` (`shift(1).expanding()`).
     - `rolling_zero_rate_4`, `rolling_zero_rate_12` (`weekly`) / `rolling_zero_rate_7`, `rolling_zero_rate_28` (`daily`): fraction of exact `0.0` demand over the trailing $w$ strictly past observed actuals.
     - `periods_since_last_sale`: integer count of periods since the most recent observed `total_quantity > 0` strictly prior to `t` (`1.0` if `y[t-1] > 0`, `2.0` if `y[t-1] == 0` and `y[t-2] > 0`, `NaN` if never sold prior to `t`).
     - `sku_last_known_price`: most recent non-null `avg_price` strictly prior to `t` (causal forward-fill after `shift(1)`, `NaN` if never priced before `t`).
     - `sku_expanding_mean_price`: expanding mean of non-null `avg_price` strictly prior to `t`.
     - `sku_expanding_mean_orders`: expanding mean of `order_count` strictly prior to `t` (`NaN` if optional column absent).
     - `sku_expanding_mean_revenue`: expanding mean of `total_revenue` strictly prior to `t` (`NaN` if optional column absent).
  4. **Group D — Cross-SKU Categorical Encoding**:
     - `stock_code_cat`: `pd.Categorical` whose categories are strictly `sorted(fit_df["stock_code"].unique()) + ["__UNSEEN__"]` (validating that `"__UNSEEN__"` does not collide with a real SKU). Unseen SKUs in `target_df` map deterministically to `"__UNSEEN__"`.
- **Rationale**:
  - Using causal `shift(1).expanding()` inside `fit_df` prevents within-train target leakage (where full-fit SKU means would leak future training weeks into earlier rows).
  - Freezing Group C features at `date <= fit_cutoff` during multi-step inference solves two critical problems simultaneously: (1) target-period `avg_price`, `order_count`, and `total_revenue` are never needed or touched, and (2) continuous positive predictions $\hat{y} > 0$ from Tweedie/L2 regression never collapse `rolling_zero_rate` to `0.0` or reset `periods_since_last_sale` to `1` during recursive rollout!

### 4. True Leak-Free Recursive Multi-Step Forecasting Protocol (NO Teacher Forcing)
- **Decision**: Use **vectorized recursive step-by-step multi-step forecasting** (`multi_step_strategy = "recursive"`):
  1. Fit one global model on `fit_df` (`229,914` rows on `weekly_train`, `277,868` on `weekly_train+val`).
  2. Build a `RecursiveForecastState` strictly from `fit_df`:
     - Per-SKU observed demand history buffer (contiguous calendar array indexed by integer step from `origin_date` through `fit_cutoff`, storing `NaN` before each SKU's `first_fit_date` and actuals through `fit_cutoff`) plus per-SKU cutoff-frozen `ewma` state and Group C static/frozen snapshot at `fit_cutoff`, and the fit-only `stock_code_cat` vocabulary.
  3. Determine the contiguous rollout calendar dates from `fit_cutoff + step_days` through `target_df["date"].max()` (e.g., `16` dates for `train -> val` and `train_val -> test`; `32` dates for `train_only -> test`).
  4. At each rollout date `d` (only `16` or `32` loop iterations total, vectorized across all active SKUs at date `d`):
     - Active SKUs at date `d`: all seen target SKUs with `d <= sku_max_target_date`, plus unseen cold-start target SKUs with `sku_min_target_date <= d <= sku_max_target_date` (so cold-start SKUs start cleanly at their first requested date with `sku_is_cold_start = 1.0` and `lag_1 = NaN`, rather than fabricating predictions before they exist).
     - Assemble `X_step` vectorized across active SKUs: Group A calendar features for date `d`, Group B lags/rolling/EWMA/YoY from the history buffer (strictly `<= d - step_days`, where entries `<= fit_cutoff` are observed actuals and entries `> fit_cutoff` are prior clipped predictions $\hat{y}$), Group C cutoff-frozen snapshot, and Group D `stock_code_cat`.
     - Predict `y_hat_raw = model.predict(X_step)`, record clipped count `int(np.sum(y_hat_raw < 0.0))` on requested target rows, clip via `y_hat = np.clip(y_hat_raw, 0.0, None)` (normalizing `-0.0` to `0.0`), assert `np.all(np.isfinite(y_hat))`, and append `y_hat` to the history buffer (updating per-SKU `ewma` state) for subsequent steps.
  5. After the loop completes, join predictions strictly onto the exact `(stock_code, date)` keys of `target_df` and assemble the canonical `date, stock_code, y_true, y_pred, model_name` DataFrame.
- **Rationale**:
  - Compared to **Direct Horizon-Aware** stacking (`(origin, h ∈ 1..16)`), recursive rollout keeps training data at `1x` size (`229,914` rows instead of `~2.6M`), completes a full 16-week multi-step rollout over `47,954` rows in `< 0.5s` (16 vectorized steps), scales trivially to `daily` (`112` steps) and `train_only -> test` (`32` steps bridging the `val` gap without reading `val`), and pairs cleanly with exact `lag_52` / `yoy_rolling_mean_4` actual lookups from `fit_df`.
  - Compared to 1-step teacher forcing, recursive rollout guarantees 100% comparability with `baseline-models` (`moving_average`, `ses`, `holt`, `holt_winters`) over identical 16-week horizons.
- **Alternative Considered**: Direct horizon-aware stacked multi-horizon models — rejected due to `~11x` training expansion on weekly (`~2.6M` rows, making multi-model validation tuning slow) and `~112x` blowup on daily (`~180M` rows), plus out-of-range `horizon_step` extrapolation (`h = 17..32`) under `train_only -> test`.

### 5. Leak-Free `train -> val` Hyperparameter Tuning, `train_val` Test Refit & Determinism
- **Decision**:
  - **Curated, fast, leak-free validation grid per model family** (`tune_advanced_model`, strictly `train_df -> val_df`, NEVER touching `test_df`):
    - Every candidate is fit on `train_df` with fixed `n_estimators` (never passing `val_df` as a 1-step teacher-forced `eval_set`), rolled out recursively over `val_df`, and scored via `src.evaluation.compare_models(..., rank_by=rank_by, require_aligned_keys=True)`.
    - Default curated grids (small enough to finish in ~45–90s total on `weekly`, broad enough to cover capacity, regularization, and Tweedie variance power):
      - `lgbm_tweedie` (6 candidates): varying `tweedie_variance_power` ∈ `{1.2, 1.5, 1.7}`, `learning_rate` ∈ `{0.03, 0.05}`, `num_leaves` ∈ `{31, 63}`, `min_child_samples` ∈ `{30, 50}`, `n_estimators` ∈ `{250, 400}`, with `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `reg_lambda=1.0`.
      - `lgbm_l2` (4 candidates): varying `learning_rate` ∈ `{0.03, 0.05}`, `num_leaves` ∈ `{31, 63}`, `min_child_samples` ∈ `{30, 50}`, `n_estimators` ∈ `{200, 350}`, with `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `reg_lambda=1.0`.
      - `lgbm_l1` (4 candidates): matching 4-candidate grid for `objective="regression_l1"`.
    - Deterministic tie-breaking: `rank_by` ascending, then `candidate_index` ascending (preserving explicit grid order). Callers can override grids or pass `--no-tune` to run explicit default hyperparameters cleanly (useful for fast smoke runs or ablations).
  - **Test evaluation (`test_fit_mode`)**:
    - `"train_val"` (default, matching `baseline-models`): locks the best hyperparameter config selected on `train -> val`, refits each model on validated duplicate-free `concat([train_df, val_df])`, and rolls out recursively on `test_df`.
    - `"train_only"`: uses the model fit strictly on `train_df` (with `val`-locked hyperparameters) and rolls out recursively across `32` weeks (`h = 1..32`), slicing exact `test_df` keys (`h = 17..32`).
  - **Deterministic reproducibility**:
    - Every `LGBMRegressor` sets `random_state=config.random_state` (default `42`), `deterministic=True`, `force_col_wise=True`, `n_jobs=config.n_jobs` (default `1`), `verbosity=-1`, ensuring bit-for-bit reproducible predictions and feature importances across runs and zero noisy stdout logs or warnings under `pytest -W error`.

### 6. Feature Importance Extraction, `src/evaluation.py` Integration & Artifact Layout
- **Decision**:
  - **Feature Importances**: Immediately after fitting each LightGBM model, extract `booster_.feature_importance(importance_type="gain")` and `booster_.feature_importance(importance_type="split")` aligned to `feature_columns`. Compute normalized `importance_gain_share` (`gain / sum(gain)`, `0.0` if sum is `0`), `importance_split_share`, and 1-based `rank_by_gain` (descending by `importance_gain`, tie-breaking by `importance_split` descending then `feature` ascending). Persist both `<prefix>feature_importance.csv` and strict RFC 8259 `<prefix>feature_importance.json` (`allow_nan=False`).
  - **Evaluation & Baseline Comparison**:
    - Always derive `sku_segments = build_sku_segments(train_df)` strictly from `train_df` (`segment_fit_split = "train"`), matching `baseline-models` and `openspec/specs/evaluation/spec.md`.
    - Call `compare_models(advanced_forecasts, sku_segments=sku_segments, rank_by=rank_by, require_aligned_keys=True)` and export via `export_evaluation_results(..., output_dir=output_dir, prefix=f"{granularity}_{split}_")`.
    - When `--baselines-dir` is specified and contains matching `<granularity>_<split>_forecasts_*.csv` files, load them with `dtype={"stock_code": "string"}` and `parse_dates=["date"]`, verify disjoint model names, run `compare_models(combined_forecasts, sku_segments=sku_segments, rank_by=rank_by, require_aligned_keys=True)`, and export via `export_evaluation_results(..., output_dir=output_dir, prefix=f"{granularity}_{split}_combined_")`.
  - **Artifact Layout under `results/advanced/`**:
    - `<granularity>_<split>_forecasts_<model_name>.csv`
    - `<granularity>_<split>_{overall,by_abc_segment,by_intermittency_segment,by_sku}.{csv,json}` & `<granularity>_<split>_summary.json`
    - `<granularity>_<split>_combined_{overall,by_abc_segment,by_intermittency_segment,by_sku}.{csv,json}` & `<granularity>_<split>_combined_summary.json` (when `--baselines-dir` is supplied and found)
    - `<granularity>_<split>_feature_importance.{csv,json}`
    - `<granularity>_<split>_run_metadata.json` (strict RFC 8259 JSON via `allow_nan=False`, reusing/mirroring `src.evaluation._sanitize_for_json`)

## Risks / Trade-offs

- **[Recursive drift over 16–32 steps vs. 1-step training]** → Feeding continuous predicted $\hat{y}$ back into dynamic demand lags (`lag_1..lag_12`, `rolling_mean/std/max`) can smooth short-term variance over longer horizons. Mitigation: (1) anchor every SKU with cutoff-frozen historical summary statistics (`sku_expanding_mean`, `sku_expanding_zero_rate`, `rolling_zero_rate_12`, `sku_last_known_price`) that never drift, (2) include `lag_52` and `yoy_rolling_mean_4` which read **100% observed `fit_df` actuals** across the entire 16-week `val`/`test` (and 32-week `train_only`) horizon, and (3) tune all hyperparameters via **true recursive multi-step validation loss** so tuning directly penalizes any recursive instability.
- **[Extreme outlier spikes in `weekly_train.csv` (`max = 74,215`) distorting L2 loss]** → Under squared-error (`lgbm_l2`), a handful of extreme wholesale invoices can dominate gradient splits and degrade RMSE on typical SKUs. Mitigation: Include `lgbm_tweedie` (log-link variance scaling `Var(Y) ∝ μ^p` naturally dampens extreme outliers) as the primary model alongside `lgbm_l2` and `lgbm_l1` (median/absolute loss), with `min_child_samples >= 30` and `reg_lambda = 1.0` preventing single-outlier leaves.
- **[Cold-start `"unseen"` SKU launch-week bias]** → In `data/processed/`, every SKU's first training row (`sku_history_length == 0`) is its first active sale week (`total_quantity > 0`), whereas unseen SKUs in `val` have `13.0%` zero weeks and average `78.56` units/week. Mitigation: `sku_is_cold_start = 1.0`, `stock_code_cat = "__UNSEEN__"`, and `NaN` historical features allow LightGBM to learn an empirical calendar-conditioned global launch prior rather than blindly predicting `0.0` (which yielded `RMSE = 165.88`, `WAPE = 100%` for baselines), and we evaluate the `"unseen"` segment explicitly in `by_abc_segment` and `by_intermittency_segment` to inspect actual performance transparently.
- **[Wall-clock runtime during validation grid tuning on `daily` granularity]** → `daily_train.csv` has `1,595,960` rows (~`7x` weekly). Mitigation: Default granularity is `weekly` (~60–90s full tuned suite across all 3 models); provide `--no-tune`, `--models`, and `--n-jobs` flags so callers can run fast subsets or parallel threads when experimenting on `daily` data.
