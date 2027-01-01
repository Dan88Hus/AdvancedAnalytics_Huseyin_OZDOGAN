# Proposal

## Why

With the `data-prep` (`openspec/specs/data-prep/spec.md`) and `evaluation` (`openspec/specs/evaluation/spec.md`) capabilities completed and verified, the project requires a rigorous suite of classical statistical baseline forecasters aligned with the seminar paper exposé before advancing to machine learning models. On the verified UCI Online Retail II processed splits (`data/processed/`), baseline modeling must handle three real-world empirical constraints without crashing, leaking future information, or silently producing `NaN`/`inf` outputs:

1. **Pervasive zero-demand periods**: `42.1%` of `weekly_train.csv` rows and `78.1%` of `daily_train.csv` rows equal `0.0`, ruling out multiplicative seasonality and requiring explicit non-negative forecast enforcement.
2. **Finite training horizon & heterogeneous SKU histories**: `weekly_train.csv` spans at most 74 weeks (`2009-11-30` to `2011-04-25`), which is strictly shorter than the `2 * 52 = 104` weeks required by `statsmodels` to initialize annual weekly seasonality; moreover, `weekly_val.csv` (`3,207` SKUs) contains `240` cold-start `"unseen"` SKUs (`0` training weeks) and `65` additional short-history SKUs with fewer than 8 training weeks (and `weekly_test.csv` contains `505` SKUs unseen in `train`, `268` unseen in `train + val`).
3. **Strict chronological evaluation & runtime feasibility**: Multi-step horizons (`16` weeks for weekly `val`/`test`; `112`/`110` days for daily) must align exact calendar step offsets with zero future leakage, produce canonical forecast DataFrames directly consumable by `src/evaluation.py`, and execute across all `3,207` weekly SKUs in reasonable wall-clock time without excessive per-SKU brute-force grid search.

## What Changes

- Introduce a modular statistical baseline forecasting module (`src/baseline_models.py`) implementing a unified, leak-free multi-step forecasting interface for all required Exposé classical baseline families plus lightweight reference anchors:
  - **Moving Average (`moving_average`)**: configurable trailing window `k`, with optional leak-free window tuning strictly on `train -> val` (never `test`).
  - **Simple Exponential Smoothing (`ses`)**: `statsmodels.tsa.holtwinters.SimpleExpSmoothing`.
  - **Holt's Linear Trend (`holt`)**: `statsmodels.tsa.holtwinters.Holt` with damped trend enabled by default (`damped_trend=True`) to prevent runaway linear extrapolation across 16-week / 112-day horizons.
  - **Holt-Winters Seasonal (`holt_winters`)**: `statsmodels.tsa.holtwinters.ExponentialSmoothing` with mandatory additive seasonality (`seasonal="add"`) and default damped additive trend (`trend="add"`, `damped_trend=True`).
  - **Reference Anchor Baselines (`naive`, `seasonal_naive`)**: zero-parameter persistence and seasonal-cycle repetition anchors for rigorous paper benchmarking.
- Establish an explicit, configurable seasonality cycle length policy (`seasonal_periods=4` for weekly 4-week/monthly cycles and `seasonal_periods=7` for daily day-of-week cycles, documenting why `seasonal_periods=52` is mathematically infeasible on `< 104` training weeks) paired with a deterministic, leak-free fallback chain (`holt_winters -> holt -> ses -> moving_average / train_mean -> 0.0` for unseen cold-start SKUs) and exact per-model fallback/clipping/convergence accounting in structured run metadata.
- Enforce finite, non-negative demand forecasts (`clip(lower=0.0)` with zero `NaN`/`inf` outputs), exact calendar step-offset horizon alignment, and strict chronological temporal separation supporting both `val` evaluation (fit on `train`) and `test` evaluation (configurable `train_val` refit with `val`-locked hyperparameters or `train_only` direct multi-step forecast).
- Integrate seamlessly with `src/evaluation.py` (`build_sku_segments`, `evaluate_forecasts`, `compare_models`, `export_evaluation_results`) and provide a reproducible CLI runner in `src/baseline_models.py` that generates per-model forecast CSVs, overall and segmented (ABC + intermittency) comparison summaries (CSV & RFC 8259 JSON), and structured run/fallback metadata JSON under `results/baselines/`.
- Add a comprehensive mathematical and `statsmodels` verification suite (`tests/test_baseline_models.py`) covering exact hand-calculated synthetic series, direct `statsmodels` reference cross-checks (`pytest.approx`), short-history fallback chains, cold-start `"unseen"` SKUs, all-zero/constant series stability with zero warnings (`-W error` clean), strict temporal leak-freedom, and end-to-end `src/evaluation.py` `compare_models` compatibility.

## Capabilities

### New Capabilities
- `baseline-models`: Classical statistical demand forecasting baselines (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`), configurable seasonality-period and deterministic short-history/cold-start fallback policies, leak-free chronological `train -> val` tuning and `test` evaluation workflows, `src/evaluation.py` integration, and reproducible artifact export under `results/baselines/`.

### Modified Capabilities
<!-- None — `data-prep` and `evaluation` specifications remain unchanged; `baseline-models` consumes `data/processed/` CSVs and `src/evaluation.py` read-only. -->

## Impact

- **New Source Code**: `src/baseline_models.py` (reusable baseline forecasters, fallback/metadata engine, leak-free `val` window tuner, evaluation integration pipeline, and CLI runner).
- **New Tests**: `tests/test_baseline_models.py` (hand-calculated synthetic verification, `statsmodels` parity checks, fallback/cold-start/zero-demand stability tests, leak-freedom tests, and `compare_models` integration tests).
- **Generated Artifacts** (when CLI is executed): `results/baselines/` containing per-model forecast CSVs, overall/segment/SKU evaluation CSV & strict JSON files, and structured run/fallback metadata JSON.
- **Dependencies**: Uses existing `.venv` packages (`statsmodels 0.15.0`, `pandas 3.1.2`, `numpy 2.5.5`, `pytest`); no new third-party dependencies required.
- **Downstream Consumers**: Establishes quantitative classical benchmark results (`MAE`, `RMSE`, masked `MAPE`, `WAPE` overall and by ABC / intermittency segments) that upcoming ML forecasting models must beat in the seminar paper evaluation.
