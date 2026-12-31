# Proposal

## Why

The completed `data-prep` capability produces continuously indexed daily and weekly SKU-level demand splits under `data/processed/` where `total_quantity` is explicitly zero-filled on inactive periods (78.1% of daily training rows and 42.1% of weekly training rows are `0.0`), and where `val`/`test` splits contain hundreds of unseen cold-start SKUs (240 in `val`, 505 in `test`). Before building baseline and ML forecasting models, the project requires a standardized, zero-demand-safe, leak-free `evaluation` capability (`MAE`, `RMSE`, zero-safe `MAPE`, and companion `WAPE`) across models and product segments to neutralize Exposé Risk #4 (MAPE division-by-zero / infinite errors on zero-demand periods) and Exposé Risk #1 (segment-boundary data leakage from future splits).

## What Changes

- Introduce a modular `evaluation` library (`src/evaluation.py`) implementing pure, validated core error metric functions: `mae`, `rmse`, zero-demand-safe `mape`, and scale-aware zero-safe `wape` (Vandeput, 2020), enforcing strict shape validation, Pandas index alignment checks, non-empty input checks, and finite numeric validation (`NaN`/`inf` rejection).
- Establish an explicit, transparent zero-demand policy for `MAPE` (masked `MAPE` computed strictly over `y_true > 0` observations, returning `NaN` when zero positive-demand observations exist, never raising `ZeroDivisionError` or returning `inf`) while explicitly reporting `n_obs`, `zero_demand_count`, `zero_demand_rate`, and `mape_n_obs` alongside every metric summary.
- Add strictly train-only SKU segmentation helpers (`assign_abc_segments` by training volume/revenue and `assign_intermittency_segments` by training zero-demand share / demand velocity) that never touch validation or test targets and map unseen/cold-start SKUs in evaluation splits to an explicit `"unseen"` segment label rather than leaking future totals or silently dropping rows.
- Provide standardized forecast evaluation and multi-model comparison workflows (`evaluate_forecasts`, `compare_models`, and CSV/JSON export helpers) operating on canonical forecast DataFrames (`date`, `stock_code`, `y_true`, `y_pred`, `model_name`) to produce overall, per-segment, and per-SKU metric summary tables.
- Add a comprehensive, hand-calculated unit test suite (`tests/test_evaluation.py`) verifying all metrics, train-only segmentation invariants, multi-model comparisons, and edge cases (partial zero-demand periods, all-zero actuals, perfect forecasts, under/over-forecast symmetry, misaligned Pandas indices, `NaN`/`inf` inputs, and cold-start/unseen SKUs) using `pytest.approx`.

## Capabilities

### New Capabilities
- `evaluation`: Validated, zero-demand-safe forecast accuracy metrics (`MAE`, `RMSE`, masked `MAPE`, companion `WAPE`), leak-free train-only SKU segmentation (ABC tiers and intermittency/velocity segments with explicit cold-start handling), multi-model overall/per-segment/per-SKU evaluation tables, and deterministic CSV/JSON export helpers.

### Modified Capabilities
<!-- None — `data-prep` requirements remain unchanged; `evaluation` consumes its processed split schema read-only. -->

## Impact

- **New Source Code**: `src/evaluation.py` (pure metric functions, input validation, train-only segmentation helpers, forecast evaluation/comparison tables, and export helpers).
- **New Tests**: `tests/test_evaluation.py` (miniature hand-calculated synthetic tests with `pytest.approx` covering core formulas and all Risk #1 / Risk #4 edge cases).
- **Dependencies**: Uses existing `.venv` packages (`pandas`, `numpy`, `pytest`); no new third-party dependencies required.
- **Downstream Consumers**: Establishes the canonical forecast DataFrame contract (`date`, `stock_code`, `y_true`, `y_pred`, `model_name`) and standardized evaluation reporting consumed by upcoming baseline, statistical, and ML forecasting models as well as seminar paper result tables.
