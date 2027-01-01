# Proposal

## Why

With `data-prep` (`openspec/specs/data-prep/spec.md`), `evaluation` (`openspec/specs/evaluation/spec.md`), and `baseline-models` (`openspec/specs/baseline-models/spec.md`) completed and verified, the seminar paper requires a global machine learning forecasting capability (`advanced-models`) designed to overcome the structural limitations exposed by the classical per-SKU benchmarks on `data/processed/weekly_{train,val,test}.csv`:

1. **Annual retail seasonality on a 74-week training span**: Classical `holt_winters` could not initialize annual weekly seasonality (`m = 52` requires `>= 104` weeks vs. `74` available in `weekly_train.csv`), forcing `m = 4` and finishing #4 (`RMSE = 86.44`) behind `moving_average (k=12)` (`RMSE = 79.89`, `MAE = 25.48`, `WAPE = 82.62%`) and `ses` (`RMSE = 81.28`). A global tree model pooling all `4,223` SKUs can learn shared calendar seasonality (`iso_week`, `month`, cyclical `sin`/`cos`, Q4/Nov–Dec peak indicators) and exact year-over-year lags (`lag_52`, `yoy_rolling_mean_4`) directly from `74` weeks — critical for the Q4 holiday period in `weekly_test.csv` (Aug–Dec 2011).
2. **Zero-inflated, heavy-tailed demand & cold-start SKUs**: Demand exhibits `42.1%` zeros in `weekly_train.csv` alongside extreme right-skew (median `2.0`, p95 `144.0`, max `74,215.0`). Furthermore, `weekly_val.csv` contains `240` unseen SKUs (`195,135` units, `13.2%` of total validation demand) where per-SKU classical baselines predict `0.0` (`RMSE = 165.88`, `WAPE = 100%`), and `weekly_test.csv` contains `505` SKUs unseen in `train` (`268` unseen in `train + val`). A global LightGBM model with Tweedie vs. L2/L1 objectives and cross-SKU historical/cold-start features can learn across all products and handle zero-inflation and cold-start SKUs deterministically.
3. **Strict zero-leakage & true multi-step comparability**: Empirical inspection of `data/processed/weekly_{train,val,test}.csv` confirms that `avg_price.isna() == (total_quantity == 0)` holds on **100% of rows across every split**. Any inadvertent use of target-period `avg_price`, `order_count`, `total_revenue`, or 1-step teacher-forced `val`/`test` demand lags would produce invalid, leaked results incomparable to `baseline-models`.

## What Changes

- Introduce a modular zero-leakage feature engineering module (`src/features.py`) computing:
  - **Deterministic calendar & annual seasonality features** strictly from `date` (`iso_week`, `month`, `quarter`, `week_of_month`, cyclical `sin`/`cos`, `is_year_end_q4`, `is_peak_nov_dec`, plus day-of-week/day-of-year features for `daily`).
  - **Strictly past dynamic demand lags & rolling features** (`lag_1..lag_52` weekly / `lag_1..lag_364` daily, `rolling_mean`/`rolling_std`/`rolling_max`, `ewma`, and year-over-year `yoy_rolling_mean_4`) with guaranteed shift `>= 1` and zero off-by-one leakage.
  - **Causal intermittency, historical price/order/revenue, & SKU summary features** (`sku_history_length`, `sku_is_cold_start`, `sku_expanding_mean`/`std`/`zero_rate`, `rolling_zero_rate`, `periods_since_last_sale`, `sku_last_known_price`, `sku_expanding_mean_price`, `sku_expanding_mean_orders`, `sku_expanding_mean_revenue`) computed strictly from `date < t` during training and frozen at `date <= fit_cutoff` during multi-step forecasting, structurally dropping target-period `total_quantity`, `total_revenue`, `order_count`, and `avg_price`.
  - **Deterministic cross-SKU categorical encoding** (`stock_code_cat` with explicit `"__UNSEEN__"` bucket for cold-start SKUs).
- Introduce a global gradient-boosted forecasting, tuning, and evaluation module (`src/advanced_models.py`) built strictly on packages verified in `.venv` (`lightgbm 4.7.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`), implementing three controlled global `LightGBM` objective variants on the identical feature matrix:
  - **`lgbm_tweedie` (primary model)**: Compound Poisson-Gamma Tweedie objective (`objective="tweedie"`, tunable `tweedie_variance_power`) tailored to zero-inflated, right-skewed retail demand.
  - **`lgbm_l2`**: Squared-error objective (`objective="regression"`) directly targeting `RMSE`.
  - **`lgbm_l1`**: Absolute-error objective (`objective="regression_l1"`) targeting `MAE`/`WAPE` and robust to extreme wholesale spikes.
- Enforce a **true leak-free recursive multi-step forecasting protocol** (zero teacher forcing): models roll forward one calendar period at a time over the target horizon, feeding strictly clipped prior predictions $\hat{y}$ into dynamic demand lags/rolling windows while reading `lag_52` / `yoy_rolling_mean_4` from observed `fit_df` history and keeping actual-only price/order/intermittency stats frozen at `fit_cutoff`, supporting adjacent `train -> val` (`16` weeks), `train_val -> test` (`16` weeks), and non-adjacent `train_only -> test` (`32`-week rollout slicing `h = 17..32`).
- Implement **leak-free `train -> val` multi-step hyperparameter tuning** (never touching `test`), configurable `test_fit_mode` (`"train_val"` refit with `val`-locked hyperparameters or `"train_only"`), deterministic fixed-seed execution (`deterministic=True`, `force_col_wise=True`), native `gain` and `split` feature importance extraction, strict RFC 8259 JSON (`allow_nan=False`) persistence under `results/advanced/`, and a CLI runner (`python -m src.advanced_models`) integrating `src/evaluation.py` with optional `--baselines-dir` combined side-by-side ranking.
- Add a comprehensive unit and leakage-verification test suite (`tests/test_advanced_models.py`) covering target-mutation leakage proofs (`total_quantity`, `order_count`, `total_revenue`, `avg_price`), exact hand-calculated feature checks, cold-start `"unseen"` stability, fixed-seed determinism, `train_val` vs. `train_only` test modes, `compare_models` integration, and strict RFC 8259 JSON validation.

## Capabilities

### New Capabilities
- `advanced-models`: Zero-leakage retail demand feature engineering (`src/features.py`), global LightGBM multi-step forecasters (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`) with leak-free recursive rollout and `train -> val` tuning (`src/advanced_models.py`), gain/split feature importance persistence, `src/evaluation.py` integration with optional baseline side-by-side comparison, and reproducible CLI artifacts under `results/advanced/`.

### Modified Capabilities
<!-- None — `data-prep`, `evaluation`, and `baseline-models` specifications remain unchanged; `advanced-models` consumes `data/processed/` CSVs, `src/evaluation.py`, and optionally `results/baselines/` forecast CSVs read-only. -->

## Impact

- **New Source Code**: `src/features.py` (strictly causal feature engineering and recursive step feature state) and `src/advanced_models.py` (global LightGBM models, recursive multi-step forecaster, leak-free `train -> val` tuner, feature importance extractor, evaluation & baseline-comparison pipeline, and CLI runner).
- **New Tests**: `tests/test_advanced_models.py` (target-mutation leakage proofs, hand-calculated feature verification, cold-start stability, determinism, `train_val`/`train_only` modes, `compare_models` parity, and strict JSON export checks).
- **Generated Artifacts** (when CLI is executed): `results/advanced/` containing per-model forecast CSVs, overall/segment/SKU evaluation CSV & strict JSON summaries, optional combined baseline+ML comparison tables, `feature_importance.{csv,json}`, and `run_metadata.json`.
- **Dependencies**: Uses existing `.venv` packages (`lightgbm 4.7.0`, `pandas 3.1.2`, `numpy 2.5.5`, `pytest 9.2.0`); no new packages required.
- **Downstream Consumers**: Supplies verified ML forecasts, combined baseline-vs-ML rankings across ABC and intermittency segments, and gain/split feature importances directly to the upcoming `reporting` capability.
