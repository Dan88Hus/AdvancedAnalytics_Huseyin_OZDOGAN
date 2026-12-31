# Design

## Context

See `proposal.md` for motivation and scope. The completed `data-prep` capability (`openspec/specs/data-prep/spec.md`) produces six processed CSV splits under `data/processed/` (`daily_{train,val,test}.csv` and `weekly_{train,val,test}.csv`) with schema `date`, `stock_code`, `total_quantity`, `total_revenue`, `avg_price`, and `order_count`.

Empirical inspection of the generated `data/processed/` splits highlights two quantitative realities that directly shape this design:
1. **Pervasive zero-demand periods (Exposé Risk #4)**: `78.1%` of `daily_train.csv` rows (`77.7%` val, `66.0%` test) and `42.1%` of `weekly_train.csv` rows (`39.9%` val, `25.2%` test) have `total_quantity == 0.0`. Naive `MAPE` would fail immediately on almost every SKU.
2. **Cold-start / unseen SKUs across chronological splits (Exposé Risk #1)**: Because `data-prep` resamples each SKU strictly over its own `[min_date, max_date]` span and splits chronologically, `val` contains `240 / 3,207` SKUs absent from `train`, and `test` contains `505 / 3,206` SKUs absent from `train`. Train-only SKU segmentation must handle unseen SKUs explicitly without touching future splits.

The `.venv` environment provides `pandas 3.1.2`, `numpy 2.5.5`, and `pytest 9.2.0`; no new third-party dependencies are required.

## Goals / Non-Goals

**Goals:**
- Deliver a clean, pure, zero-dependency (beyond `numpy`/`pandas`) evaluation module in `src/evaluation.py` reusable across all upcoming forecasting models (naive/seasonal baselines, statistical models, ML/gradient-boosting models, notebooks, and paper scripts).
- Eliminate silent failure modes: Pandas index misalignment, `MAPE` division-by-zero / `inf`, non-finite inputs, apples-to-oranges multi-model comparison on mismatched keys, and segment-boundary leakage from validation/test splits.
- Produce reproducible, publication-ready summary tables (overall, per-segment, per-SKU) and strict RFC 8259 JSON / UTF-8 CSV exports.

**Non-Goals:**
- Implementing forecasting models, feature engineering, or cross-validation split generators (handled by upcoming forecasting capabilities).
- Building plotting/charting dashboards or LaTeX table formatters (downstream reporting can consume the exported DataFrames/CSV/JSON directly).
- Probabilistic / quantile pinball-loss metrics (can be added as a separate extension if quantile forecasting is introduced later).

## Decisions

### 1. Percentage Scale Convention (`0.0` to `100.0+`) for `MAPE` and `WAPE`
- **Decision**: Both `mape` and `wape` return percentage values on a `0–100+` scale (e.g., `22.5` means `22.5%`), matching standard retail forecasting literature (Vandeput, 2020; Hyndman & Athanasopoulos, FPP3) and seminar paper reporting conventions.
- **Rationale**: Keeping `MAPE` and `WAPE` on the exact same percentage scale avoids 100x misinterpretation when comparing them side-by-side in summary tables.
- **Alternative Considered**: Returning decimal fractions (`0.225`) like `scikit-learn`'s `mean_absolute_percentage_error` — rejected because `sklearn`'s convention frequently confuses readers in business/academic tables and silently uses an epsilon (`2.22e-16`) that produces astronomically large numbers (~`1e16`) on zero-demand rows.

### 2. Zero-Demand Policy for `MAPE` + Mandatory Companion Diagnostics (Exposé Risk #4)
- **Decision**:
  - `mape(y_true, y_pred, zero_handling="masked")` supports an explicit `zero_handling` parameter whose default (and primary documented policy) is `"masked"`: filter strictly to $P = \{i : y_i > 0\}$, compute `100.0 * np.mean(np.abs(y_true[P] - y_pred[P]) / y_true[P])`, and return `float("nan")` when $|P| == 0$.
  - Negative `y_true` values raise `ValueError` in `mape` and `wape` because retail unit demand (`total_quantity`) is non-negative and negative actuals break percentage-error and total-demand denominators; `y_pred` is allowed to be any finite float (e.g., negative raw outputs from linear/regression models are validly penalized rather than silently clipped).
  - Companion `wape(y_true, y_pred)` computes `100.0 * np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)` across **all** observations (including zero-demand periods where over-forecasting still contributes $|0 - \hat{y}_i|$ to the numerator), returning `float("nan")` if `np.sum(y_true) == 0.0`.
  - Every summary row computed by `compute_metric_summary` / `evaluate_forecasts` / `compare_models` always reports:
    `mae`, `rmse`, `mape`, `wape`, `n_obs`, `zero_demand_count`, `zero_demand_rate`, `mape_n_obs`, `total_actual_demand`.
- **Rationale**: Masked `MAPE` directly avoids division-by-zero and `inf` while remaining faithful to the seminar exposé's `MAPE` definition; pairing it with `zero_demand_count`/`mape_n_obs` and `WAPE` makes zero-demand over-forecasting immediately visible (addressing masked `MAPE`'s blind spot on `y_true == 0` days).
- **Alternative Considered**: Adding a small epsilon $\epsilon = 10^{-8}$ to the denominator (`|y - y_hat| / max(y, eps)`) or `y_true + 1` — rejected because epsilon explodes errors to $10^8\%$ on small over-forecasts and `+1` distorts low-volume SKUs (demand = 1 unit has its denominator doubled). Also considered sMAPE — rejected as primary metric because sMAPE is asymmetric between under- and over-forecasting and is undefined at `0/0`; `WAPE` is strictly cleaner and directly recommended by Vandeput (2020).

### 3. Input Validation & Pandas Index Alignment Guard
- **Decision**: Centralize validation in `_validate_and_align_arrays(y_true, y_pred, allow_negative_actuals=True) -> tuple[np.ndarray, np.ndarray]`:
  1. If both inputs are `pd.Series`, assert `y_true.index.equals(y_pred.index)`; if not, raise `ValueError` with a clear message showing index mismatch (preventing silent label-alignment bugs when users pass shuffled or sliced Series).
  2. Reject boolean arrays/Series (`pd.api.types.is_bool_dtype` / `arr.dtype == bool`), non-numeric object arrays, non-1D inputs (`ndim != 1`), empty inputs (`size == 0`), and mismatched lengths.
  3. Convert to `float64` arrays and verify `np.all(np.isfinite(...))` — rejecting any `NaN`, `+inf`, or `-inf` in either `y_true` or `y_pred`.
  4. When `allow_negative_actuals=False` (for `mape` and `wape`), reject any `y_true < 0`.
- **Rationale**: One shared validation gate ensures identical, rock-solid error semantics across `mae`, `rmse`, `mape`, `wape`, and DataFrame-level summaries.
- **Alternative Considered**: Allowing Pandas automatic index alignment or silently dropping `NaN` rows — rejected because silent realignment hides date-shift bugs (Risk #3) and silent `NaN` dropping hides broken model predictions.

### 4. Leak-Free Train-Only SKU Segmentation (Exposé Risk #1)
- **Decision**: Provide pure train-only segmentation functions that accept ONLY `train_df` (with `stock_code` and `total_quantity` / `total_revenue` columns) and return a canonical per-SKU segment table (`stock_code`, segment column, plus diagnostic training stats):
  - `assign_abc_segments(train_df, value_col="total_quantity", thresholds=(0.80, 0.95), segment_col="abc_segment") -> pd.DataFrame`:
    - Aggregates `train_total = sum(value_col)` per normalized `stock_code`.
    - Validates non-negative totals and `0 < thresholds[0] < thresholds[1] < 1`.
    - Sorts deterministically by `train_total` descending, then `stock_code` ascending.
    - Computes `cum_share = cumsum(train_total) / grand_total`.
    - Assigns `"A"` where `train_total > 0` and (`cum_share <= t_a + 1e-12` or top-ranked SKU `rank == 0`, preventing an empty `"A"` class when one dominant SKU exceeds 80%), `"B"` for remaining positive-total SKUs where `cum_share <= t_b + 1e-12`, and `"C"` otherwise (including zero-total SKUs).
  - `assign_intermittency_segments(train_df, quantity_col="total_quantity", thresholds=(0.20, 0.50), segment_col="intermittency_segment") -> pd.DataFrame`:
    - Computes per-SKU `train_n_obs`, `train_zero_count`, `train_zero_rate = mean(quantity == 0)`, and `train_mean_demand = mean(quantity)`.
    - Assigns `"smooth"` (`train_zero_rate < thresholds[0]`), `"moderate"` (`thresholds[0] <= train_zero_rate < thresholds[1]`), `"intermittent"` (`train_zero_rate >= thresholds[1]`).
  - `build_sku_segments(train_df, ...) -> pd.DataFrame`: convenience helper returning both `abc_segment` and `intermittency_segment` plus train diagnostics indexed/keyed by `stock_code`.
  - **Cold-start / unseen SKU handling**: When joining `sku_segments` onto evaluation forecasts (`left` join on normalized `stock_code`), any missing segment value is filled with `"unseen"` (`UNSEEN_SEGMENT_LABEL = "unseen"`).
- **Rationale**:
  - Using `prev_cum_share < threshold` for ABC assignment is standard Pareto/ABC inventory practice (a single blockbuster SKU contributing 85% of revenue belongs in class A, not class B).
  - Configurable `(0.20, 0.50)` intermittency thresholds partition weekly data cleanly (`Q25=0.10`, `median=0.36`, `Q75=0.66`) and can easily be adjusted (e.g., `(0.50, 0.85)` for daily series where median zero-rate is `0.83`) without modifying code.
  - Labeling cold-start SKUs `"unseen"` keeps 100% of evaluation rows accounted for (so sum of per-segment `n_obs` == overall `n_obs`) while strictly honoring Exposé Risk #1 (zero test-set leakage).
- **Alternative Considered**: Computing ABC segments on the full dataset (`train + val + test`) or dropping unseen SKUs — rejected because full-dataset ABC leaks future demand volumes into segment definitions and dropping unseen SKUs biases overall test accuracy upward.

### 5. Canonical Forecast Contract, Evaluation Result Container, and Multi-Model Alignment
- **Decision**:
  - Define canonical forecast schema constant:
    `REQUIRED_FORECAST_COLUMNS = ("date", "stock_code", "y_true", "y_pred", "model_name")`.
  - Normalize `stock_code` safely (preserving nulls via nullable string handling so missing stock codes fail fast instead of becoming `"nan"`, matching the `data-prep` guardrail) and parse `date` via `pd.to_datetime`.
  - Reject duplicate `(model_name, stock_code, date)` keys so no observation is silently double-counted.
  - Define an immutable dataclass `EvaluationResult` containing:
    - `overall: pd.DataFrame`
    - `by_segment: dict[str, pd.DataFrame]` (mapping each segment column name, e.g. `"abc_segment"`, `"intermittency_segment"`, to its per-segment summary DataFrame; empty dict when no segments are supplied)
    - `by_sku: pd.DataFrame`
    - `metadata: dict[str, Any]` (e.g., `zero_handling`, `rank_by`, `models`, `segment_columns`, `require_aligned_keys`)
  - `evaluate_forecasts(forecasts_df, sku_segments=None, segment_cols=None, zero_handling="masked") -> EvaluationResult`:
    - Evaluates one or more models present in `forecasts_df`.
    - Computes pooled metrics (evaluating all observations in the group jointly — exact overall/segment `MAE`, `RMSE`, masked `MAPE`, `WAPE`) rather than unweighted macro-averages of per-SKU metrics (which would over-weight 1-day SKUs and fail on all-zero SKUs).
  - `compare_models(forecasts, sku_segments=None, segment_cols=None, rank_by="rmse", require_aligned_keys=True, zero_handling="masked") -> EvaluationResult`:
    - Accepts either a single multi-model `pd.DataFrame`, a `Sequence[pd.DataFrame]`, or a `Mapping[str, pd.DataFrame]` (injecting `model_name` from mapping key if omitted in per-model frames).
    - When `require_aligned_keys=True`, verifies that every model covers the exact same `(stock_code, date)` key set and identical `y_true` values (within floating-point tolerance `1e-12`), failing fast with a descriptive `ValueError` otherwise.
    - Sorts `overall` and each `by_segment` table deterministically by `(segment, rank_by ascending, model_name ascending)` with `NaN` values placed last (`na_position="last"`), and adds an explicit `rank` column (`1, 2, ...`) in `overall` and within each segment.
- **Rationale**:
  - Pooled group metrics satisfy exact conservation (`sum(group.n_obs) == overall.n_obs`, `sum(group.zero_demand_count) == overall.zero_demand_count`, `sum(group.total_actual_demand) == overall.total_actual_demand`) and align with Vandeput (2020) for retail demand evaluation.
  - Default `require_aligned_keys=True` prevents a classic forecasting pitfall where a lag-based ML model drops warm-up dates and appears artificially better than a naive baseline evaluated on more dates.

### 6. Deterministic Export Helper (`export_evaluation_results`)
- **Decision**: Provide `export_evaluation_results(result: EvaluationResult, output_dir: Path | str, prefix: str = "") -> dict[str, Path]` writing:
  - `<prefix>overall.csv` and `<prefix>overall.json`
  - `<prefix>by_<segment_col>.csv` and `<prefix>by_<segment_col>.json` for each segment table
  - `<prefix>by_sku.csv` and `<prefix>by_sku.json`
  - `<prefix>summary.json` (combined structured report containing `metadata`, `overall`, `by_segment`, and summary counts)
  - Use a custom NaN/NumPy sanitizer before `json.dumps(..., allow_nan=False, indent=2)` so every `NaN` becomes strict JSON `null` and `np.integer`/`np.floating`/`pd.Timestamp` serialize cleanly.
- **Rationale**: `allow_nan=False` guarantees RFC 8259 compliant JSON that works in every parser (Python, JS, jq, LaTeX tooling) and avoids Python's non-standard bare `NaN` output.

### 7. Module Architecture (`src/evaluation.py`)
- **Decision**: Organize `src/evaluation.py` into five clean sections:
  1. Constants & `EvaluationResult` dataclass (`REQUIRED_FORECAST_COLUMNS`, `UNSEEN_SEGMENT_LABEL`, `VALID_ZERO_HANDLING`, `DEFAULT_ABC_THRESHOLDS`, `DEFAULT_INTERMITTENCY_THRESHOLDS`).
  2. Validation & pure scalar metrics (`mae`, `rmse`, `mape`, `wape`, `compute_metric_summary`).
  3. Train-only SKU segmentation (`assign_abc_segments`, `assign_intermittency_segments`, `build_sku_segments`).
  4. Forecast DataFrame evaluation & multi-model comparison (`validate_forecasts_df`, `evaluate_forecasts`, `compare_models`).
  5. Deterministic CSV/JSON persistence (`export_evaluation_results`).
- **Rationale**: Pure functions with zero global state enable fast, exhaustive synthetic unit tests in `tests/test_evaluation.py` and straightforward imports in downstream forecasting scripts and notebooks.

## Risks / Trade-offs

- **[Masked `MAPE` ignores errors on `y_true == 0` days]** → A model predicting huge positive demand on zero-demand days could still score a low masked `MAPE`. Mitigation: Always report `zero_demand_count`, `zero_demand_rate`, `mape_n_obs`, and companion `WAPE` (which penalizes every zero-demand over-forecast in its numerator) alongside `MAPE` in every summary table.
- **[Intermittency thresholds differ between daily and weekly granularities]** → In UCI Online Retail II, daily median per-SKU zero-demand share is `82.6%` whereas weekly median is `36.4%`. Fixed defaults `(0.20, 0.50)` work naturally on weekly data while placing most daily SKUs into `"intermittent"`. Mitigation: Expose `thresholds` as a first-class configurable parameter in `assign_intermittency_segments` and `build_sku_segments`, and document both default weekly-calibrated thresholds and daily calibration options clearly.
- **[`stock_code` dtype drift on CSV reload]** → Loading CSVs without `dtype={"stock_code": str}` can turn numeric-looking stock codes (e.g., `"10002"`) into integers, breaking joins against string `stock_code` segments. Mitigation: Normalize `stock_code` consistently via nullable string coercion (strip + uppercase, preserving nulls as `<NA>`) inside segmentation and forecast validation helpers, matching `src/data_prep.py`.
- **[Per-SKU summary size on full dataset]** → With ~3,200 test SKUs × N models, `by_sku` has ~3,200×N rows, which is small in pandas (<1 MB CSV) and fast with vectorized groupby/aggregation; avoid slow Python loops over thousands of SKUs by using vectorized NumPy/Pandas group operations in `evaluate_forecasts`.
