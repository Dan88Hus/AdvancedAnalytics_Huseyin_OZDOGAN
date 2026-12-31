# evaluation Specification

## Purpose

Evaluates retail demand forecasts using validated, zero-demand-safe accuracy metrics (`MAE`, `RMSE`, masked `MAPE`, and companion `WAPE`), leak-free train-only SKU product segmentation, and standardized multi-model comparison and export tables across overall, per-segment, and per-SKU views.

## Requirements

### Requirement: Strict metric input validation and index alignment
The system MUST validate all metric inputs (`y_true`, `y_pred`) before computation, rejecting empty inputs, non-1D inputs, mismatched lengths, non-numeric or boolean values, and non-finite values (`NaN`, `+inf`, `-inf`) with descriptive validation errors. When both `y_true` and `y_pred` are labeled series with indices, the system MUST verify exact index equality and raise a validation error on any index mismatch or reordering rather than silently realigning or ignoring labels.

#### Scenario: Misaligned Pandas Series indices fail fast
- **WHEN** `y_true` and `y_pred` are Pandas Series of equal length whose indices differ in labels or order (e.g., `[0, 1, 2]` vs. `[0, 2, 1]`)
- **THEN** the metric function raises a `ValueError` describing the index mismatch instead of computing a silently misaligned error

#### Scenario: NaN, infinite, empty, or mismatched-length inputs fail fast
- **WHEN** `y_true` or `y_pred` is empty, has different lengths, is multi-dimensional, or contains `NaN` or `inf` values
- **THEN** the metric function raises a descriptive `ValueError`

### Requirement: Core error metrics (MAE and RMSE)
The system MUST provide pure metric functions `mae(y_true, y_pred)` and `rmse(y_true, y_pred)` computing mean absolute error $\frac{1}{n}\sum |y_i - \hat{y}_i|$ and root mean squared error $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ over all valid observations, returning `0.0` for perfect forecasts and treating under-forecasts and over-forecasts of equal magnitude symmetrically.

#### Scenario: Hand-calculated MAE and RMSE match exact values
- **WHEN** `y_true = [10.0, 0.0, 5.0, 15.0]` and `y_pred = [8.0, 2.0, 5.0, 11.0]`
- **THEN** `mae` returns `2.0` and `rmse` returns `sqrt((4 + 4 + 0 + 16) / 4) = sqrt(6.0)`

#### Scenario: Perfect forecasts produce exact zero error
- **WHEN** `y_pred` equals `y_true` across all observations including zero-demand periods
- **THEN** both `mae` and `rmse` return `0.0`

#### Scenario: Equal-magnitude under- and over-forecasts produce identical MAE and RMSE
- **WHEN** one forecast series shifts `y_true` by `+delta` and another shifts `y_true` by `-delta`
- **THEN** both series yield identical `mae` and identical `rmse` values

### Requirement: Zero-demand-safe MAPE policy
The system MUST provide a zero-demand-safe `mape(y_true, y_pred, ...)` function on a percentage scale (`0.0` to `100.0+`) that never raises `ZeroDivisionError` or returns `inf`. Under the default `"masked"` policy, it MUST compute $100 \times \frac{1}{|P|}\sum_{i \in P} \frac{|y_i - \hat{y}_i|}{y_i}$ over $P = \{i : y_i > 0\}$, return `NaN` when $|P| = 0$, and reject negative `y_true` with a `ValueError`.

#### Scenario: Partial zero-demand observations are masked without division-by-zero
- **WHEN** `y_true = [10.0, 0.0, 20.0, 0.0]` and `y_pred = [12.0, 5.0, 15.0, 0.0]`
- **THEN** `mape` evaluates only the two positive-demand observations (`|10-12|/10 = 0.20` and `|20-15|/20 = 0.25`) and returns `22.5` without raising an error or returning `inf`

#### Scenario: All-zero actual demand returns NaN cleanly
- **WHEN** `y_true = [0.0, 0.0, 0.0]` and `y_pred = [0.0, 1.5, 2.0]`
- **THEN** `mape` returns `NaN` without raising `ZeroDivisionError` or returning `inf`

#### Scenario: Negative actual demand is rejected
- **WHEN** `y_true` contains any value `< 0`
- **THEN** `mape` raises a descriptive `ValueError`

### Requirement: Zero-demand transparency diagnostics
Whenever the system computes a metric summary record (at overall, per-segment, or per-SKU granularity), it MUST report `n_obs`, `zero_demand_count`, `zero_demand_rate`, `mape_n_obs`, and `total_actual_demand` alongside `mae`, `rmse`, `mape`, and `wape` so the exact share of observations excluded from masked `MAPE` is always visible.

#### Scenario: Metric summary reports exact zero-demand counts alongside masked MAPE
- **WHEN** a metric summary is computed over 4 observations where 2 observations have `y_true == 0.0`
- **THEN** the summary reports `n_obs == 4`, `zero_demand_count == 2`, `zero_demand_rate == 0.5`, and `mape_n_obs == 2` alongside `mae`, `rmse`, `mape`, and `wape`

### Requirement: Scale-aware zero-safe companion metric (WAPE)
The system MUST provide `wape(y_true, y_pred)` computing weighted absolute percentage error $100 \times \frac{\sum |y_i - \hat{y}_i|}{\sum y_i}$ across all observations (including zero-demand periods in the numerator), returning `NaN` when $\sum y_i = 0$, never raising `ZeroDivisionError` or returning `inf`, and rejecting negative `y_true` values with a `ValueError`.

#### Scenario: WAPE includes zero-demand over-forecast errors in numerator
- **WHEN** `y_true = [10.0, 0.0, 20.0, 0.0]` and `y_pred = [12.0, 5.0, 15.0, 0.0]`
- **THEN** `wape` returns `100.0 * (2.0 + 5.0 + 5.0 + 0.0) / 30.0 = 40.0`

#### Scenario: All-zero actual demand returns NaN for WAPE
- **WHEN** `y_true = [0.0, 0.0]` and `y_pred = [0.0, 3.0]`
- **THEN** `wape` returns `NaN` without raising an error or returning `inf`

### Requirement: Leak-free train-only SKU segmentation
The system MUST compute SKU segments strictly from training split data without using validation or test observations, supporting ABC tiers (`A`, `B`, `C`) by cumulative training volume or revenue (default thresholds `0.80`, `0.95`) and demand-intermittency tiers (`smooth`, `moderate`, `intermittent`) by training zero-demand share (default thresholds `0.20`, `0.50`). Any evaluation SKU absent from training MUST be labeled `"unseen"`.

#### Scenario: ABC segments are derived strictly from training totals with deterministic tie-breaking
- **WHEN** training data contains SKUs with total demand `[70, 20, 10]` (cumulative shares `0.70`, `0.90`, `1.00`)
- **THEN** with thresholds `(0.80, 0.95)`, the SKUs are assigned to segments `A`, `B`, and `C` respectively, and altering validation or test demand values does not change any SKU's assigned segment

#### Scenario: Intermittency segments classify SKUs by training zero-demand share
- **WHEN** training SKUs have zero-demand shares of `0.10`, `0.35`, and `0.80`
- **THEN** with default thresholds `(0.20, 0.50)`, those SKUs are assigned to `"smooth"`, `"moderate"`, and `"intermittent"` respectively

#### Scenario: Cold-start SKUs unseen in training receive an explicit unseen segment
- **WHEN** an evaluation forecast table contains a SKU absent from the training-derived segment mapping
- **THEN** that SKU is retained in evaluation and assigned the segment label `"unseen"` without raising a key error or leaking evaluation targets

### Requirement: Standardized forecast evaluation tables
The system MUST provide `evaluate_forecasts(...)` accepting a standardized forecast DataFrame with required columns `date`, `stock_code`, `y_true`, `y_pred`, and `model_name` (validating required columns, non-empty data, finite numeric `y_true`/`y_pred`, non-negative `y_true`, and unique `(model_name, stock_code, date)` keys) and returning overall, per-segment (when segment assignments are supplied), and per-SKU metric summary DataFrames.

#### Scenario: Single-model forecast DataFrame produces overall, per-segment, and per-SKU summaries
- **WHEN** `evaluate_forecasts` is called with a valid forecast DataFrame and a train-derived SKU segment mapping
- **THEN** it returns overall, per-segment, and per-SKU DataFrames containing `model_name`, `mae`, `rmse`, `mape`, `wape`, `n_obs`, `zero_demand_count`, `zero_demand_rate`, `mape_n_obs`, and `total_actual_demand`

#### Scenario: Duplicate forecast keys or missing required columns fail fast
- **WHEN** the forecast DataFrame is missing a required column or contains duplicate `(model_name, stock_code, date)` rows
- **THEN** `evaluate_forecasts` raises a descriptive `ValueError`

### Requirement: Multi-model comparison with key-alignment verification
The system MUST provide `compare_models(...)` accepting multiple models' forecasts (a combined DataFrame or mapping/sequence of DataFrames) and returning overall, per-segment, and per-SKU tables ranked by a configurable metric (default `rmse` ascending, tie-breaking by `model_name`). By default, it MUST verify identical `(stock_code, date)` keys and `y_true` values across all models and raise `ValueError` on mismatch unless alignment enforcement is disabled.

#### Scenario: Multiple models are ranked deterministically overall and by segment
- **WHEN** two models are compared over identical `(stock_code, date)` keys where Model B has lower `rmse` than Model A
- **THEN** the overall comparison table ranks Model B ahead of Model A and includes per-segment and per-SKU breakdowns for both models

#### Scenario: Mismatched evaluation keys or differing actuals across models fail fast
- **WHEN** Model A and Model B are compared with default strict alignment enabled but cover different `(stock_code, date)` subsets or report different `y_true` values for the same `(stock_code, date)`
- **THEN** `compare_models` raises a descriptive `ValueError` preventing invalid apples-to-oranges comparison

### Requirement: Deterministic CSV and JSON export of evaluation summaries
The system MUST provide an export helper that writes overall, per-segment, and per-SKU evaluation or comparison summary tables to CSV and valid RFC 8259 JSON files under a target directory, encoding `NaN` metric values as JSON `null` (never non-standard `NaN` literals) and creating parent directories if needed.

#### Scenario: Summary tables export cleanly to CSV and valid JSON including NaN metrics
- **WHEN** an evaluation result containing an all-zero SKU (whose `mape` and `wape` are `NaN`) is exported to CSV and JSON
- **THEN** the exported CSV files are readable with all expected columns and the exported JSON files parse strictly with `json.loads(..., parse_constant=...)` rejecting non-standard constants, encoding `NaN` metrics as `null`
