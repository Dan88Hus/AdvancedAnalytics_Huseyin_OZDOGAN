# Proposal

## Why

With the first four capabilities completed, verified, and archived — `data-prep` (`openspec/specs/data-prep/spec.md`), `evaluation` (`openspec/specs/evaluation/spec.md`), `baseline-models` (`openspec/specs/baseline-models/spec.md`), and `advanced-models` (`openspec/specs/advanced-models/spec.md`) — all `weekly / val` benchmark artifacts are persisted under `results/baselines/` and `results/advanced/`, while the final holdout split `data/processed/weekly_test.csv` (`45,966` rows, `3,206` SKUs, `16` weeks spanning `2011-08-22` to `2011-12-05` covering the Q4 holiday surge, with `505` SKUs unseen in `train` and `268` unseen in `train + val`) has **never** been used for tuning or model selection.

To complete the seminar paper and presentation slides reproducibly and with zero data leakage, the project needs its fifth and final capability, `reporting`:

1. **Zero-Leakage Final Test-Set Orchestration**: Running the locked final `test` evaluation for all `6` classical baselines and `3` global LightGBM models requires extracting the exact `val`-locked hyperparameters (`moving_average` `k = 12`, `lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`) directly from `results/{baselines,advanced}/weekly_val_run_metadata.json`, refitting on `train + val` (`test_fit_mode="train_val"`) with zero tuning on `test`, keeping `sku_segments` strictly derived from `train_df`, and verifying exact 9-model `(stock_code, date)` and `y_true` alignment via `src/evaluation.py`.
2. **Publication-Ready Visuals Built Strictly for `.venv`**: Empirical inspection confirms `.venv` provides `matplotlib 3.11.2`, `pandas 3.1.2`, and `numpy 2.5.5`, while `seaborn`, `tabulate`, and `jinja2` are **not** installed. Generating 300 DPI publication-ready figures headless (`matplotlib.use("Agg")`) and clean CSV/Markdown/LaTeX tables without external optional dependencies guarantees reproducible CLI runs and zero warnings under `.venv/bin/pytest -v -W error`.
3. **Traceable, Artifact-Grounded Empirical Synthesis**: Every number, figure, table, and risk diagnostic in the seminar paper — including overall `val` vs. `test` rankings, ABC and intermittency segment dynamics (cold-start `"unseen"` gains and `lgbm_l2` heavy-tail degradation), global LightGBM feature importances, Q4 peak forecast trajectories, and Exposé Risk #4 (`Masked MAPE` vs. `WAPE` divergence under zero-inflated demand) — must be computed programmatically from persisted artifacts and anchored by a strict RFC 8259 JSON reproducibility manifest with SHA-256 input/output hashes.

## What Changes

- Introduce a deterministic reporting and locked final test-set orchestration module (`src/reporting.py`) that:
  - Extracts locked `val` hyperparameters from `<baselines_dir>/<granularity>_val_run_metadata.json` and `<advanced_dir>/<granularity>_val_run_metadata.json`, and supports executing (via `--run-test-eval`) or loading persisted `test` evaluations for all `6` classical baselines (`src/baseline_models.py`) and `3` global LightGBM models (`src/advanced_models.py`) under `test_fit_mode="train_val"` with zero tuning on `test` and train-only `sku_segments = build_sku_segments(train_df)`.
  - Verifies exact `(stock_code, date)` and `y_true` alignment across all `9` models on both `val` and `test` via `src.evaluation.compare_models(..., require_aligned_keys=True)` and persists combined `<granularity>_test_combined_*` summaries under `--advanced-dir`.
  - Generates **5 publication-ready 300 DPI PNG figures** under `results/reports/figures/` using pure `matplotlib` with the headless `Agg` backend:
    1. `fig1_model_comparison.png`: Side-by-side `val` vs. `test` `RMSE` and `WAPE (%)` leaderboard across all `9` models distinguishing classical baselines vs. global LightGBM variants.
    2. `fig2_segment_performance.png`: `ABC` (`A`, `B`, `C`, `unseen`) and `intermittency` (`smooth`, `moderate`, `intermittent`, `unseen`) segment comparison highlighting cold-start (`unseen`) ML gains and `lgbm_l2` heavy-tail degradation.
    3. `fig3_feature_importance.png`: Top-15 normalized gain-share features comparing `lgbm_tweedie` and `lgbm_l1` (highlighting `iso_week`, `stock_code_cat`, `ewma`, and intermittency features).
    4. `fig4_forecast_trajectories.png`: Weekly aggregate demand (`train` tail + `val` + `test` Q4 peak) comparing Actual vs. `moving_average`, `lgbm_tweedie`, and `lgbm_l1`, plus a compact 3-panel view of deterministically selected representative SKUs (`smooth`, `intermittent`, `unseen`).
    5. `fig5_zero_demand_diagnostics.png`: Exposé Risk #4 diagnostic contrasting per-segment zero-demand share against `Masked MAPE (%)` vs. `WAPE (%)` divergence across all `9` models.
  - Exports **3 formatted summary tables** in CSV (`.csv`), Markdown (`.md`), and LaTeX `booktabs` (`.tex`) under `results/reports/tables/` using pure Python formatting (no `tabulate`/`jinja2`, proper LaTeX escaping, zero `NaN`/`inf` strings):
    1. `table1_overall_leaderboard.{csv,md,tex}` (`val` & `test` RMSE, MAE, WAPE, Masked MAPE for all `9` models).
    2. `table2_segment_comparison.{csv,md,tex}` (segment performance across ABC and intermittency tiers on `test`).
    3. `table3_dataset_and_risk_summary.{csv,md,tex}` (data cleaning stats from `cleaning_summary.json`, split sizes, zero-demand shares, cold-start counts, and fallback/clipping/warning summaries).
  - Synthesizes a structured, artifact-grounded Markdown report (`results/reports/report_summary.md`) with zero hardcoded metrics and writes a strict RFC 8259 JSON reproducibility manifest (`results/reports/report_manifest.json`, `allow_nan=False`) recording all generated outputs, input artifact SHA-256 hashes, locked hyperparameters, representative SKU IDs, and runtime.
  - Provides a configurable CLI entry point (`python -m src.reporting`).
- Add comprehensive synthetic unit tests (`tests/test_reporting.py`) verifying locked hyperparameter extraction, zero test-set tuning, 9-model alignment enforcement, headless `Agg` PNG generation with zero warnings under `pytest -W error`, CSV/Markdown/LaTeX escaping and formatting, `report_summary.md` numeric consistency, strict RFC 8259 `report_manifest.json` compliance, and CLI end-to-end execution.

## Capabilities

### New Capabilities
- `reporting`: Locked final `test`-set evaluation orchestration (`train_val` refit, zero tuning, 9-model key alignment), headless `matplotlib` publication-ready figure generation (`results/reports/figures/`), pure-Python CSV/Markdown/LaTeX summary tables (`results/reports/tables/`), artifact-grounded empirical synthesis (`results/reports/report_summary.md`), strict RFC 8259 reproducibility manifest (`results/reports/report_manifest.json`), and CLI (`python -m src.reporting`).

### Modified Capabilities
<!-- None — `data-prep`, `evaluation`, `baseline-models`, and `advanced-models` specifications and source modules remain unchanged; `reporting` orchestrates and consumes their verified public APIs and persisted artifacts read-only (plus writing `test` evaluation artifacts via their existing export helpers when `--run-test-eval` is requested). -->

## Impact

- **New Source Code**: `src/reporting.py` (locked hyperparameter loader, zero-leakage test orchestrator, 9-model alignment verifier, pure-`matplotlib` figure generators, pure-Python CSV/Markdown/LaTeX table formatters, `report_summary.md` synthesizer, RFC 8259 manifest writer, and CLI runner).
- **New Tests**: `tests/test_reporting.py` (synthetic unit and integration tests covering locked hyperparameter extraction, zero-tuning verification, alignment checks, valid PNG & `Agg` backend checks, table escaping/formatting, summary numeric consistency, strict JSON manifest checks, and CLI smoke runs).
- **Generated Artifacts** (when CLI is executed with `--run-test-eval`):
  - Locked `test` evaluation artifacts under `results/baselines/weekly_test_*` and `results/advanced/weekly_test_*` (including `weekly_test_combined_*`).
  - Publication-ready reporting artifacts under `results/reports/` (`figures/fig1..fig5.png`, `tables/table1..table3.{csv,md,tex}`, `report_summary.md`, and `report_manifest.json`).
- **Dependencies**: Strictly uses existing `.venv` packages (`matplotlib 3.11.2`, `pandas 3.1.2`, `numpy 2.5.5`, `lightgbm 4.7.0`, `statsmodels 0.15.0`, `pytest 9.2.0`); no new packages required.
