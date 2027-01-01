# Design

## Context

See `proposal.md` for motivation and scope. The completed `data-prep` (`openspec/specs/data-prep/spec.md`) and `evaluation` (`openspec/specs/evaluation/spec.md`) capabilities produce verified, gap-free SKU-level splits under `data/processed/` and standardized multi-model evaluation tooling in `src/evaluation.py`.

Empirical inspection of the verified `data/processed/` datasets and the `.venv` runtime (`statsmodels 0.15.0`, `pandas 3.1.2`, `numpy 2.5.5`, `pytest 9.2.0`) establishes five concrete engineering realities that govern this design:

1. **Exact Split Dimensions & Cold-Start Counts**:
   - `weekly_train.csv`: `229,914` rows, `4,223` SKUs, `74` weeks (`2009-11-30` to `2011-04-25`), `42.1%` zero-demand rows, `146` constant-demand SKUs (`std == 0`).
   - `weekly_val.csv`: `47,954` rows, `3,207` SKUs, `16` weeks (`2011-05-02` to `2011-08-15`), `39.9%` zero-demand rows, `240` cold-start `"unseen"` SKUs (`len == 0` in `train`), `13` SKUs with `len == 1`, `292` SKUs with `len < 4`, and `305` SKUs with `len < 8`.
   - `weekly_test.csv`: `45,966` rows, `3,206` SKUs, `16` weeks (`2011-08-22` to `2011-12-05`), `505` SKUs unseen in `train`, `268` SKUs unseen in `train + val`.
   - `daily_train.csv`: `1,595,960` rows, `4,223` SKUs, `517` days (`2009-12-01` to `2011-05-01`), `78.1%` zero-demand rows. `daily_val.csv`: `334,094` rows (`112` days). `daily_test.csv`: `311,360` rows (`110` days).
2. **Exact Chronological Continuity**: For every SKU present in both `fit` and `target`, `first_val - last_train == 7 days` (weekly) / `1 day` (daily) and `first_test - last_(train+val) == 7 days` / `1 day` with **0 non-adjacent gaps**. When evaluating `test` in `train_only` mode (skipping `val`), `first_test - last_train == 119 days` (`17` weeks) / `113 days` (`113` days).
3. **`statsmodels 0.15.0` Length & Warning Constraints**:
   - `SimpleExpSmoothing(y, initialization_method="estimated")` fails at `n = 1` (`ValueError`) and succeeds for `n >= 2`.
   - `Holt(y, damped_trend=True, initialization_method="estimated")` fails at `n = 1` (`IndexError`) and is over-parameterized at `n <= 3` (estimating level, trend, `alpha`, `beta`, `phi`); enforcing `n >= 4` prevents unstable 2–3 point trend fits.
   - `ExponentialSmoothing(..., seasonal="add", seasonal_periods=m, initialization_method="estimated")` requires `n >= 2 * m` (`8` for `m = 4`, `14` for `m = 7`, `104` for `m = 52`), while `initialization_method="heuristic"` additionally requires `n >= max(10, ...)` (failing up to `n = 12` even for `m = 4`).
   - On constant or zero-SSE series (`np.ptp(y) == 0.0` or noiseless synthetic lines), `statsmodels` emits `RuntimeWarning: divide by zero encountered in log` during AIC/BIC calculation, which breaks `-W error` test runs unless guarded.
4. **Runtime Reality**: Empirical benchmarking on 200 real `weekly_train` SKUs shows default `use_brute=True` makes `holt_winters` take ~`143.5s` for 3,000 SKUs, whereas `use_brute=False` (direct L-BFGS-B MLE optimization) drops `ses` to ~`6.1s`, `holt` (`damped_trend=True`) to ~`13.8s`, and `holt_winters` (`m = 4`, `damped_trend=True`, `estimated`) to ~`31.9s` (~`52s` total for the full suite across all `3,207` `weekly_val` SKUs on a single core).

## Goals / Non-Goals

**Goals:**
- Implement a clean, deterministic, reusable classical baseline forecasting library and CLI runner in `src/baseline_models.py`.
- Cover all Exposé classical baseline families (`moving_average`, `ses`, `holt`, `holt_winters`) plus zero-parameter reference anchors (`naive`, `seasonal_naive`).
- Guarantee zero crashes, zero `NaN`/`inf` outputs, non-negative forecasts, zero unhandled `statsmodels` warnings under `pytest -W error`, exact calendar horizon alignment, and 100% transparent fallback accounting across all 3,207 SKUs.
- Integrate natively with `src/evaluation.py` (`build_sku_segments`, `evaluate_forecasts`, `compare_models`, `export_evaluation_results`) and persist reproducible artifacts under `results/baselines/`.

**Non-Goals:**
- Building intermittent-demand specialized baselines (Croston / SBA / TSB), ARIMA/SARIMA, or ML/tree/neural models (covered by subsequent capabilities).
- Per-SKU hyperparameter grid search or rolling-origin cross-validation loops across 3,200+ SKUs (computationally expensive and unnecessary for classical baselines; global window tuning for `moving_average` on `train -> val` is sufficient and fast).
- Generating plots or LaTeX tables (downstream reporting scripts/notebooks consume `results/baselines/` CSV/JSON directly).

## Decisions

### 1. Model Suite & Mathematical Definitions
- **Decision**: Support six named models via a unified registry (`SUPPORTED_BASELINE_MODELS = ("naive", "seasonal_naive", "moving_average", "ses", "holt", "holt_winters")`), where every model implements the same single-SKU forecast contract `(y_train: np.ndarray, steps: np.ndarray, config: BaselineConfig) -> SingleSkuForecast`:
  - **`naive`**: $\hat{y}_{T+h} = \max(0, y_T)$ for all $h \ge 1$.
  - **`seasonal_naive`**: given period $m \ge 2$ and $n \ge m$, $\hat{y}_{T+h} = \max(0, y_{n - m + ((h - 1) \bmod m)})$; falls back to `naive` when $1 \le n < m$.
  - **`moving_average`**: given trailing window $k \ge 1$, direct flat multi-step trailing mean $\hat{y}_{T+h} = \max\left(0, \frac{1}{\min(n, k)} \sum_{i=\max(0, n-k)}^{n-1} y_i\right)$ for all $h \ge 1$ (recording `short_history_mean` when $1 \le n < k$).
  - **`ses`**: `SimpleExpSmoothing(y, initialization_method=init_method).fit(optimized=True, use_brute=use_brute)` producing flat forecast level for $h = 1 \dots H_{\max}$, indexed at `steps - 1`.
  - **`holt`**: `Holt(y, damped_trend=damped_trend, initialization_method=init_method).fit(optimized=True, use_brute=use_brute)` with default `damped_trend=True` (Gardner & McKenzie damped additive trend) to prevent explosive linear drift across 16-week / 112-day horizons.
  - **`holt_winters`**: `ExponentialSmoothing(y, trend="add", damped_trend=damped_trend, seasonal="add", seasonal_periods=m, initialization_method=init_method).fit(optimized=True, use_brute=use_brute)` with mandatory additive seasonality (`seasonal="add"`) and default `damped_trend=True`.
- **Rationale**: Direct trailing mean for `moving_average` is closed-form, stationary, and exact for multi-step horizons without artificial drift. Damped additive trend + additive seasonality is the gold-standard retail forecasting baseline configuration (Hyndman & Athanasopoulos, FPP3) for series containing zero-demand periods.
- **Alternative Considered**: Multiplicative seasonality (`seasonal="mul"`) or undamped Holt by default — rejected because `seasonal="mul"` immediately fails on any series containing `0.0` demand, and undamped Holt frequently extrapolates steeply upward or below zero across 16-week horizons on noisy intermittent SKUs.

### 2. Seasonality Cycle Length Policy (`m = 4` Weekly, `m = 7` Daily)
- **Decision**:
  - Default `seasonal_periods = 4` for `weekly` granularity (capturing 4-week / monthly consumer pay-cycle and retail billing rhythm; requires `n >= 2 * 4 = 8` weeks, satisfied by `2,902 / 3,207 = 90.5%` of `weekly_val` SKUs and `97.8%` of seen SKUs).
  - Default `seasonal_periods = 7` for `daily` granularity (capturing day-of-week retail purchasing rhythm; requires `n >= 2 * 7 = 14` days, satisfied by `2,931 / 3,207 = 91.4%` of `daily_val` SKUs and `98.8%` of seen SKUs).
  - Reject `seasonal_periods < 2` with `ValueError`. Allow explicit overrides (e.g., `seasonal_periods = 13` quarterly or `seasonal_periods = 52`), letting the deterministic fallback chain handle any SKU with `n < 2 * seasonal_periods` cleanly without crashing.
- **Rationale**: `weekly_train.csv` has at most `74` weeks (`train + val` has `90` weeks), both strictly below the `2 * 52 = 104` weeks mathematically required by `statsmodels` to estimate initial annual seasonal indices. Choosing `m = 4` (weekly) / `m = 7` (daily) is statistically defensible, fits >90% of target SKUs natively, and avoids silent 100% fallback.
- **Alternative Considered**: Hardcoding `seasonal_periods = 52` or zero-padding artificial pre-history to reach 104 weeks — rejected because `52` fails on 100% of weekly SKUs and synthetic zero-padding fabricates fake demand history and corrupts initial level/seasonal estimates.

### 3. Deterministic Fallback Chain, Constant-Series Short-Circuit & Warning Governance
- **Decision**:
  - Define an explicit, deterministic per-SKU resolution pipeline with canonical resolution labels recorded in `ModelRunMetadata.resolution_counts`:
    1. **Cold-start (`n == 0`)**: predict `0.0` for all target dates → `cold_start_zero`.
    2. **Constant series (`np.ptp(y) == 0.0`, for `ses`, `holt`, `holt_winters`)**: return exact analytical MLE constant `max(0.0, float(y[-1]))` directly without invoking SciPy optimization → `constant_series`.
    3. **Exponential smoothing cascade**:
       - `holt_winters` (`n >= 2 * m`) → if `n < 2 * m` (`fallback_to_holt_insufficient_history`) or `statsmodels` exception / non-finite forecast (`fallback_to_holt_numerical`), cascade to `holt`.
       - `holt` (`n >= 4`) → if `n < 4` (`fallback_to_ses_insufficient_history`) or `statsmodels` exception / non-finite forecast (`fallback_to_ses_numerical`), cascade to `ses`.
       - `ses` (`n >= 2`) → if `n < 2` (`fallback_to_train_mean_insufficient_history`) or `statsmodels` exception / non-finite forecast (`fallback_to_train_mean_numerical`), cascade to `train_mean` (`max(0.0, float(np.mean(y)))`).
       - Note on multi-hop fallback accounting: when `holt_winters` receives `n = 3`, it checks `holt` (`3 < 4`) and resolves at `ses` (`fallback_to_ses_insufficient_history`); at `n = 1` it resolves at `train_mean` (`fallback_to_train_mean_insufficient_history`). Every target SKU increments **exactly one** terminal resolution bucket so `sum(resolution_counts.values()) == n_target_skus`.
    4. **Non-ETS baselines**:
       - `moving_average`: `n >= k` → `native`; `1 <= n < k` → `short_history_mean`.
       - `seasonal_naive`: `n >= m` → `native`; `1 <= n < m` → `fallback_to_naive_insufficient_history`.
       - `naive`: `n >= 1` → `native`.
  - **Warning governance (`pytest -W error` compatibility)**: Wrap `statsmodels` `.fit(...)` calls inside `warnings.catch_warnings(record=True)` with `warnings.simplefilter("always")` so internal `ConvergenceWarning` and `RuntimeWarning` (e.g., `log(0)` on exact zero-residual series) never crash execution or tests. Increment `convergence_warning_count` whenever a `ConvergenceWarning` is emitted; check `np.all(np.isfinite(raw_forecast))` and fall back to the next simpler model if non-finite.
  - **Non-negative enforcement**: Clip final forecast vector via `np.clip(raw_forecast, 0.0, None)` (converting `-0.0` to `+0.0`), counting `int(np.sum(raw_forecast < 0.0))` in `clipped_negative_prediction_count`.
- **Rationale**: Analytical short-circuit for constant series is mathematically identical to exact MLE under SES/Holt/additive Holt-Winters, eliminates zero-SSE `log(0)` warnings, and speeds up fitting on the 146 constant weekly SKUs. Terminal single-bucket resolution accounting guarantees exact reconciliation (`sum == n_target_skus`) in paper tables and audits.

### 4. Exact Calendar Step-Offset Horizon Alignment & Temporal Leak-Freedom
- **Decision**:
  - Before fitting, normalize `stock_code` via nullable string coercion (strip + uppercase, matching `src/data_prep.py` and `src/evaluation.py`), parse `date` via `pd.to_datetime`, validate non-empty inputs, finite non-negative `total_quantity`, and unique `(stock_code, date)` keys in both `fit_df` and `target_df`.
  - Assert strict global chronological ordering: `fit_df["date"].max() < target_df["date"].min()`. Raise `ValueError` on any overlap or inversion.
  - Never read `target_df["total_quantity"]` during fitting or forecasting — isolate target actuals strictly as `y_true` when assembling the canonical output DataFrame.
  - For each target SKU present in `fit_df`, compute integer calendar step offsets relative to that SKU's last fit date `last_fit_date`:
    `delta_days = (target_dates - last_fit_date).dt.days`
    using `step_days = 7` (`weekly`) or `1` (`daily`). Validate that every `delta_days > 0` and `delta_days % step_days == 0` (raising `ValueError` if misaligned with granularity), compute `steps = (delta_days // step_days).astype(int)`, call `.forecast(int(steps.max()))`, and index `preds = full_forecast[steps - 1]`.
- **Rationale**: Indexing by exact calendar step offset `h` automatically handles adjacent `train -> val` (`h = 1..16`), partial-span SKUs (`h = 1..9`), and non-adjacent `train_only -> test` (`h = 17..32`) with exact trend horizon and seasonal phase alignment (eliminating Risk #3 index misalignment).

### 5. Runtime Efficiency (`use_brute=False`) & Initialization Method
- **Decision**:
  - Default `use_brute: bool = False` and `initialization_method: str = "estimated"` in `BaselineConfig` (both configurable for callers or ablations).
- **Rationale**: `initialization_method="estimated"` enables `ses` down to `n = 2`, `holt` down to `n = 4`, and `holt_winters` down to `n = 2 * m` (whereas `"heuristic"` fails on `n < 10` for all models and `n <= 12` for `m = 4`). Disabling `use_brute` removes SciPy's per-SKU brute-force grid search while retaining L-BFGS-B MLE optimization, cutting total runtime across all 3,207 `weekly_val` SKUs from >`180s` to ~`50s` with full `statsmodels` parity.

### 6. Leak-Free Validation Tuning, Test Refit Modes & `src/evaluation.py` Integration
- **Decision**:
  - **`tune_moving_average_window(train_df, val_df, candidate_windows, granularity, rank_by="rmse", sku_segments=None)`**:
    - Fits `moving_average` for each `k` strictly on `train_df`, forecasts `val_df`, compares candidates via `src.evaluation.compare_models(..., rank_by=rank_by, require_aligned_keys=True)`, and returns `(best_k, tuning_df, tuning_metadata)` breaking exact ties by smallest `k`. Never touches `test_df`.
  - **Test evaluation modes (`test_fit_mode`)**:
    - `"train_val"` (default): concatenates `train_df` and `val_df` (verifying `max(train.date) < min(val.date) < min(test.date)`), locks hyperparameters selected on `val` (e.g., `best_k`), refits each baseline on `train + val`, and forecasts `test_df`.
    - `"train_only"`: fits strictly on `train_df` and forecasts `test_df` at exact step offsets (`h = 17..32` weekly).
  - **SKU Segmentation invariance**: Always compute `sku_segments = build_sku_segments(train_df)` strictly from `train_df` (matching `openspec/specs/evaluation/spec.md`) so ABC and intermittency segment definitions remain 100% consistent across `val` and `test` without leaking validation or test demand into segment labels; record `"segment_fit_split": "train"` in run metadata.
  - **Evaluation & Artifact Export**:
    - Reuse `src.evaluation.compare_models` and `src.evaluation.export_evaluation_results(..., output_dir=output_dir, prefix=f"{granularity}_{split}_")` directly — zero re-implementation of metrics or RFC 8259 JSON serialization.
    - Write per-model forecast CSVs at `<output_dir>/<granularity>_<split>_forecasts_<model_name>.csv` with canonical columns `date,stock_code,y_true,y_pred,model_name`.
    - Write strict RFC 8259 JSON metadata at `<output_dir>/<granularity>_<split>_run_metadata.json` using `allow_nan=False` (reusing or mirroring `src.evaluation`'s JSON sanitizer) containing: `granularity`, `eval_split`, `fit_split`, `test_fit_mode`, `segment_fit_split`, `rank_by`, `config`, `ma_tuning` (when tuned), `total_runtime_seconds`, `models` (per-model `ModelRunMetadata`), and `artifact_paths`.

### 7. Module Architecture (`src/baseline_models.py`)
- **Decision**: Structure `src/baseline_models.py` cleanly into six cohesive sections:
  1. Constants & dataclasses (`SUPPORTED_BASELINE_MODELS`, `DEFAULT_SEASONAL_PERIODS`, `DEFAULT_MA_CANDIDATE_WINDOWS`, `BaselineConfig`, `ModelRunMetadata`, `BaselineForecastOutput`, `BaselineSuiteResult`).
  2. Input validation, nullable `stock_code` normalization, chronological split checks, and calendar step-offset computation.
  3. Single-SKU baseline forecasters & deterministic fallback engine (`_forecast_sku_naive`, `_forecast_sku_seasonal_naive`, `_forecast_sku_moving_average`, `_forecast_sku_ses`, `_forecast_sku_holt`, `_forecast_sku_holt_winters`).
  4. Dataset-level forecasting (`forecast_baseline`, `run_baseline_suite`) and leak-free MA tuning (`tune_moving_average_window`).
  5. Evaluation & artifact persistence (`evaluate_and_export_baselines` integrating `src.evaluation.build_sku_segments`, `compare_models`, `export_evaluation_results`, plus per-model forecast CSVs and `run_metadata.json`).
  6. CLI entry point (`build_arg_parser`, `main`, `if __name__ == "__main__": main()`).

## Risks / Trade-offs

- **[`daily` granularity runtime across 3,207 SKUs × 517 days]** → Fitting `holt_winters` (`m = 7`) on 3,207 daily series of length 517 takes longer than weekly (~2–4 minutes single-core). Mitigation: Default CLI granularity is `weekly` (~50s total), `use_brute=False` avoids brute-force overhead, constant-series short-circuit skips constant SKUs, and `--models` allows running subsets when experimenting on daily data.
- **[`seasonal_periods = 4` vs. annual seasonality (`m = 52`)]** → A 4-week cycle captures monthly pay-cycle seasonality rather than annual Christmas retail peaks (e.g., Q4 holiday surge in `weekly_test.csv` spanning Aug–Dec 2011). Mitigation: Document this explicitly in `design.md` and `run_metadata.json` as an inherent constraint of classical Holt-Winters on a 74-week training span (`< 104` weeks), motivating why downstream ML models with calendar/month/week-of-year features are evaluated against these classical baselines in the seminar paper.
- **[`train_val` refit changes effective cold-start count on `test` relative to `train`-only segments]** → In `weekly_test.csv`, `505` SKUs are unseen in `train` (labeled `"unseen"` by `build_sku_segments(train_df)`), whereas `237` of those `505` SKUs first appeared during `val` and therefore have training history under `test_fit_mode="train_val"` (leaving `268` true cold-start SKUs at forecast time). Mitigation: Keep `sku_segments` strictly `train`-derived for leak-free invariance, and record both `segment_fit_split: "train"` and exact `cold_start_zero` counts in `run_metadata.json` so the distinction between train-unseen segment membership (`505`) and fit-time cold-start count (`268` in `train_val` vs. `505` in `train_only`) is 100% transparent.
- **[`statsmodels` `ConvergenceWarning` on spiky intermittent SKUs]** → Some highly sparse SKUs may trigger optimizer `ConvergenceWarning` while still returning valid finite parameters and forecasts. Mitigation: Capture warnings cleanly (never failing `-W error`), record exact `convergence_warning_count` in `ModelRunMetadata`, and fall back automatically whenever an exception occurs or any forecasted value is non-finite.
