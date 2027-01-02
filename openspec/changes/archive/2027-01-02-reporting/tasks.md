# Tasks

## 1. Locked Hyperparameter Extraction, Zero-Leakage Test Orchestration & Alignment Verification (`src/reporting.py`)

- [x] 1.1 Create `src/reporting.py` with headless `matplotlib` setup (`MPLCONFIGDIR` writable fallback + `matplotlib.use("Agg")` prior to `pyplot` import), model family metadata/display constants (`CLASSICAL_MODELS`, `ADVANCED_MODELS`, `ALL_MODELS`, colorblind-friendly palette), and typed dataclasses (`LockedHyperparameters`, `ReportingConfig`, `LoadedReportingArtifacts`, `ReportingResult`).
- [x] 1.2 Implement `extract_locked_hyperparameters(baselines_dir, advanced_dir, granularity)` reading `<granularity>_val_run_metadata.json` from both directories, validating `eval_split == "val"` and `fit_split == "train"`, extracting locked `moving_average` `k` + baseline config and locked `lgbm_tweedie`/`lgbm_l2`/`lgbm_l1` hyperparameters + `random_state`/`rank_by`, and failing fast with `ValueError` on missing or malformed metadata.
- [x] 1.3 Implement `ensure_test_evaluation(...)` supporting both loading persisted `test` artifacts and executing locked `test` evaluation (`--run-test-eval` / `--force-test-eval`) via `src.baseline_models.run_baseline_suite(..., eval_split="test", tune_ma=False)` and `src.advanced_models.run_advanced_suite(..., eval_split="test", tune=False, hyperparameters_by_model=..., baseline_forecasts=...)` in `train_val` refit mode with zero tuning on `test` and train-only `sku_segments`.
- [x] 1.4 Implement `load_and_verify_artifacts(...)` loading `cleaning_summary.json`, processed splits, all `9` `val` and `9` `test` forecast CSVs, feature importances, and metadata; validating `test` metadata parity against locked `val` hyperparameters (`test_fit_mode == "train_val"`, `segment_fit_split == "train"`); running `src.evaluation.compare_models(..., sku_segments=build_sku_segments(train_df), require_aligned_keys=True)` on both `val` and `test`; and persisting `<granularity>_test_combined_*` summaries under `--advanced-dir` if not yet present.

## 2. Publication-Ready Pure-Matplotlib Figures (`results/reports/figures/`)

- [x] 2.1 Implement deterministic representative SKU selection (`select_representative_skus`) choosing one `smooth`, one `intermittent`, and one `unseen` SKU strictly from `build_sku_segments(train_df)` and `test_df` with deterministic tie-breaking by `stock_code` ascending and graceful fallback for small synthetic datasets.
- [x] 2.2 Implement all 5 pure-`matplotlib` (`Agg` backend, configurable `dpi`, default `300`, explicit `plt.close(fig)`) figure generators under `<output_dir>/figures/`:
  - `plot_model_comparison` → `fig1_model_comparison.png` (`val` vs. `test` `RMSE` and `WAPE (%)` across all `9` models distinguishing classical baselines vs. global LightGBM variants).
  - `plot_segment_performance` → `fig2_segment_performance.png` (`ABC` and `intermittency` segment annotated heatmaps on `test`, highlighting cold-start `unseen` gains and `lgbm_l2` heavy-tail degradation).
  - `plot_feature_importance` → `fig3_feature_importance.png` (Top-15 normalized gain-share features comparing `lgbm_tweedie` and `lgbm_l1` with semantic feature-group labels).
  - `plot_forecast_trajectories` → `fig4_forecast_trajectories.png` (weekly aggregate demand over `train` tail + `val` + `test` Q4 peak comparing Actual vs. `moving_average`, `lgbm_tweedie`, `lgbm_l1`, plus the 3 deterministically selected SKU panels).
  - `plot_zero_demand_diagnostics` → `fig5_zero_demand_diagnostics.png` (Exposé Risk #4: per-segment zero-demand share vs. `Masked MAPE (%)` and `WAPE (%)` divergence across all `9` models).

## 3. Pure-Python CSV/Markdown/LaTeX Tables, Report Summary & Strict RFC 8259 Manifest

- [x] 3.1 Implement pure-Python table exporters (`format_markdown_table`, `format_latex_table`, `escape_latex`, `export_table_bundle`) requiring zero `tabulate`/`jinja2` dependencies, using `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), proper LaTeX character escaping, `--` fallback for any `NaN` cells, and asserting zero literal `NaN`/`inf` strings.
- [x] 3.2 Implement table builders and export all 3 table bundles (9 files total) under `<output_dir>/tables/`:
  - `build_table1_overall_leaderboard` → `table1_overall_leaderboard.{csv,md,tex}` (`val` and `test` `RMSE`, `MAE`, `WAPE (%)`, `Masked MAPE (%)` for all `9` models).
  - `build_table2_segment_comparison` → `table2_segment_comparison.{csv,md,tex}` (`ABC` and `intermittency` segment comparison on `test`).
  - `build_table3_dataset_and_risk_summary` → `table3_dataset_and_risk_summary.{csv,md,tex}` (`cleaning_summary.json` stats, split sizes, zero-demand shares, cold-start counts, and fallback/clipping/warning totals).
- [x] 3.3 Implement `generate_report_summary` writing `<output_dir>/report_summary.md` strictly from computed artifact tables and metadata (zero hardcoded numbers), and `write_report_manifest` computing SHA-256 checksums for all input and output files and persisting strict RFC 8259 JSON (`allow_nan=False`) to `<output_dir>/report_manifest.json`.
- [x] 3.4 Implement `run_reporting_pipeline` and CLI entry point (`build_arg_parser`, `main`, `if __name__ == "__main__": main()`) in `src/reporting.py` supporting `--data-dir`, `--baselines-dir`, `--advanced-dir`, `--output-dir` (`results/reports`), `--granularity` (`weekly` | `daily`, default `weekly`), `--run-test-eval`, `--force-test-eval`, and `--dpi` (`300`).

## 4. Non-Trivial Unit Tests & End-to-End Verification (`tests/test_reporting.py`)

- [x] 4.1 Create `tests/test_reporting.py` verifying:
  - Locked hyperparameter extraction from `val` metadata and fail-fast validation on malformed/non-`val` metadata.
  - Zero-leakage locked `test` orchestration confirming `tune_moving_average_window` and `tune_advanced_model` are never called (monkeypatch spies), `train_val` refit is used, `sku_segments` come strictly from `train_df`, and persisted `test` artifacts can be reused without `--run-test-eval`.
  - Exact 9-model `(stock_code, date)` and `y_true` alignment verification (passing on aligned forecasts and raising `ValueError` on corrupted keys or `y_true`) plus `<granularity>_test_combined_*` persistence.
  - Deterministic figure generation: all 5 PNGs exist, start with valid 8-byte PNG signature `\x89PNG\r\n\x1a\n`, have non-zero size, use headless `Agg` backend, produce repeatable representative SKU selection, and emit zero warnings under `pytest -W error`.
  - CSV/Markdown/LaTeX table formatting: all 9 files exist, proper alignment and `booktabs` LaTeX escaping (`\_`, `\%`, `\&`), `--` rendering for `NaN` metrics, and zero literal `NaN`/`inf` strings.
  - `report_summary.md` numeric consistency against `table1`, `table2`, `table3`, and `cleaning_summary.json`.
  - Strict RFC 8259 `report_manifest.json` compliance (`json.loads(..., parse_constant=...)`), verified SHA-256 checksums, locked hyperparameters, and end-to-end CLI smoke test.
- [x] 4.2 Run the full test suite (`.venv/bin/pytest -v -W error`) to confirm all `data-prep`, `evaluation`, `baseline-models`, `advanced-models`, and `reporting` tests pass with zero warnings.
- [x] 4.3 Execute the CLI end-to-end on the verified weekly dataset (`.venv/bin/python -m src.reporting --granularity weekly --run-test-eval --output-dir results/reports`) to run the locked final `test`-set evaluation once, persist `results/baselines/weekly_test_*`, `results/advanced/weekly_test_*` (including `weekly_test_combined_*`), and all `results/reports/` figures, tables, `report_summary.md`, and `report_manifest.json`, verifying every JSON file parses strictly as RFC 8259 JSON and all 5 PNGs render cleanly at 300 DPI.
