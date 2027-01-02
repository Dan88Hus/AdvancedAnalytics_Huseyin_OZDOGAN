# reporting Specification

## Purpose

Orchestrates reproducible, zero-leakage final `test`-set evaluation using validation-locked hyperparameters across all 9 forecasting models, verifies exact cross-model key alignment, generates 5 publication-ready headless 300 DPI PNG figures, exports 3 formatted CSV/Markdown/LaTeX tables, and writes an artifact-grounded seminar report summary and strict RFC 8259 JSON manifest under `results/reports/`.

## Requirements

### Requirement: Locked validation hyperparameter extraction and zero-leakage test orchestration
The system MUST extract locked hyperparameters from `<baselines_dir>/<granularity>_val_run_metadata.json` and `<advanced_dir>/<granularity>_val_run_metadata.json`, verifying `eval_split == "val"` and `fit_split == "train"`. When test execution is requested, it MUST run all 6 baselines and 3 global LightGBM models on `test` in `train_val` refit mode with zero test-set tuning and train-only `sku_segments`.

#### Scenario: Locked hyperparameters are extracted from validation metadata without touching test
- **WHEN** `extract_locked_hyperparameters` reads valid `weekly_val_run_metadata.json` files from `results/baselines/` and `results/advanced/`
- **THEN** it returns the exact `val`-selected `moving_average` window (`k = 12`), baseline config fields, and per-model LightGBM hyperparameters (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`) with `random_state` and `rank_by`, and fails fast with `ValueError` if metadata is malformed or not derived from `train -> val`

#### Scenario: Locked test orchestration executes train_val refit with zero tuning calls
- **WHEN** locked `test` evaluation runs via `src/reporting.py` with `--run-test-eval` on synthetic splits
- **THEN** neither `tune_moving_average_window` nor `tune_advanced_model` is invoked, both suites refit on validated `concat([train_df, val_df])` using the `val`-locked hyperparameters, `sku_segments` are derived strictly from `train_df` (`segment_fit_split == "train"`), and test artifacts are persisted under `baselines_dir` and `advanced_dir`

#### Scenario: Existing persisted test artifacts are reused cleanly or fail fast when absent
- **WHEN** `src/reporting.py` runs without `--run-test-eval`
- **THEN** it loads persisted `test` artifacts when all required files are present, and raises a descriptive `FileNotFoundError` instructing `--run-test-eval` if any required `test` artifact is missing

### Requirement: Strict nine-model alignment verification and combined test summary persistence
The system MUST load all 6 classical baseline and 3 global LightGBM forecast CSVs for both `val` and `test`, verify identical `(stock_code, date)` keys and `y_true` values across all 9 models via `src.evaluation.compare_models(..., sku_segments=build_sku_segments(train_df), require_aligned_keys=True)`, and persist combined `<granularity>_test_combined_*` summaries under `--advanced-dir`.

#### Scenario: Aligned nine-model test forecasts pass verification and persist combined summaries
- **WHEN** all 6 baseline and 3 LightGBM `test` forecast CSVs cover identical `(stock_code, date)` keys and `y_true` values
- **THEN** `compare_models(..., require_aligned_keys=True)` succeeds across all 9 models, writes `<granularity>_test_combined_{overall,by_abc_segment,by_intermittency_segment,by_sku}.{csv,json}` and `<granularity>_test_combined_summary.json` under `--advanced-dir`, and marks `alignment_verified` true in the manifest

#### Scenario: Corrupted or misaligned forecast keys across models fail fast
- **WHEN** one of the 9 model forecast CSVs drops a row, alters a `(stock_code, date)` key, or reports a differing `y_true` value
- **THEN** alignment verification raises a descriptive `ValueError` and halts report generation before emitting figures or tables

### Requirement: Headless publication-ready figure generation pipeline
The system MUST configure `matplotlib` with the headless `Agg` backend (never importing `seaborn` or requiring a display server) and generate all 5 consistently styled, clearly labeled PNG figures under `<output_dir>/figures/` at configurable `--dpi` (default `300`), closing every figure cleanly so CLI runs and tests pass with zero warnings under `pytest -W error`.

#### Scenario: All five figures render cleanly on headless Agg backend with zero warnings
- **WHEN** the reporting figure pipeline executes in a headless environment under `.venv/bin/pytest -v -W error`
- **THEN** `matplotlib.get_backend().lower()` equals `"agg"`, all 5 PNG files exist under `<output_dir>/figures/` with valid 8-byte PNG signatures (`\x89PNG\r\n\x1a\n`) and non-zero file sizes, no figures remain open, and zero warnings are emitted

#### Scenario: Invalid DPI configuration is rejected before rendering
- **WHEN** a caller supplies `--dpi 0` or a negative integer
- **THEN** the system raises a descriptive `ValueError` without creating partial figure files

### Requirement: Publication-ready visualizations and deterministic representative SKU selection
The system MUST generate `fig1_model_comparison.png` (`val` vs. `test` RMSE and WAPE across 9 models), `fig2_segment_performance.png` (`ABC` and `intermittency` segment comparison), `fig3_feature_importance.png` (Top-15 gain share comparing `lgbm_tweedie` vs. `lgbm_l1`), `fig4_forecast_trajectories.png` (aggregate + deterministic `smooth`, `intermittent`, and `unseen` SKUs), and `fig5_zero_demand_diagnostics.png` (zero-demand share vs. `Masked MAPE`/`WAPE`).

#### Scenario: Representative SKUs for fig4 are selected deterministically from train-only segments
- **WHEN** `select_representative_skus` runs twice on identical `train_df` and `test_df` inputs
- **THEN** it selects the exact same three `stock_code` identifiers — one `smooth`, one `intermittent`, and one `unseen` SKU from `build_sku_segments(train_df)` — breaking ties deterministically by `stock_code` ascending and recording the chosen SKUs in `report_manifest.json`

#### Scenario: All five required figures cover specified diagnostic narratives cleanly
- **WHEN** the reporting pipeline runs on a complete 9-model `val` and `test` artifact set
- **THEN** `fig1` distinguishes classical vs. global ML families across `val` and `test`, `fig2` covers `A`/`B`/`C`/`unseen` and `smooth`/`moderate`/`intermittent`/`unseen`, `fig3` compares Top-15 gain-share features for `lgbm_tweedie` and `lgbm_l1`, `fig4` plots aggregate demand across `train` tail + `val` + `test` plus the 3 SKUs, and `fig5` plots per-segment zero-demand share alongside `Masked MAPE` vs. `WAPE`

### Requirement: Formatted CSV, Markdown, and LaTeX summary tables
The system MUST export `table1_overall_leaderboard`, `table2_segment_comparison`, and `table3_dataset_and_risk_summary` in `.csv`, `.md`, and `.tex` under `<output_dir>/tables/` using pure Python formatting (no `tabulate` or `jinja2`). Formatted `.md` and `.tex` tables MUST use proper alignment, `booktabs` rules, LaTeX special-character escaping, and zero `NaN` or `inf` strings.

#### Scenario: All three summary tables export cleanly across CSV, Markdown, and LaTeX
- **WHEN** table export completes on valid `val`, `test`, and `cleaning_summary.json` inputs
- **THEN** all 9 files (`table1`, `table2`, `table3` in `.csv`, `.md`, `.tex`) exist under `<output_dir>/tables/`, CSV files parse cleanly with expected columns, Markdown files contain pipe-delimited header and separator rows, LaTeX files contain `\toprule`, `\midrule`, `\bottomrule` with escaped underscores and percent signs (`\_`, `\%`), and none contain literal `NaN` or `inf` strings

#### Scenario: Missing or all-zero segment metrics render safely without NaN literals
- **WHEN** an input evaluation table contains an all-zero segment whose `mape` or `wape` is `NaN`
- **THEN** the Markdown and LaTeX exporters render that cell as `--` (never `nan`, `NaN`, or `inf`) while preserving numeric formatting for all finite cells

### Requirement: Artifact-grounded empirical seminar report summary
The system MUST generate `<output_dir>/report_summary.md` synthesizing key empirical findings across `val` and `test` — including overall leaderboard shifts, Q4 peak behavior, ABC/intermittency/cold-start performance, `lgbm_l2` heavy-tail effects, LightGBM feature importances, and Exposé Risk #4 zero-demand metric divergence — computed strictly from verified artifacts with zero hardcoded values.

#### Scenario: Report summary numbers match input tables and cleaning metadata exactly
- **WHEN** `report_summary.md` is generated from synthetic or real evaluation tables and `cleaning_summary.json`
- **THEN** every headline metric (`val` and `test` top-model `RMSE`, `MAE`, `WAPE`, `Masked MAPE`, `unseen` segment metrics, row/SKU counts, and zero-demand percentages) matches the exact rounded values computed from `table1`, `table2`, `table3`, and `cleaning_summary.json`

### Requirement: Strict RFC 8259 reproducibility manifest
The system MUST write `<output_dir>/report_manifest.json` as strict RFC 8259 JSON (`allow_nan=False`, sanitizing any non-finite float to JSON `null`) listing every generated figure and table, SHA-256 checksums and paths of all input and output artifacts, locked hyperparameters, representative SKU IDs, alignment verification status, and execution runtime.

#### Scenario: Manifest parses strictly as RFC 8259 JSON with verified artifact checksums
- **WHEN** `report_manifest.json` is parsed with `json.loads(..., parse_constant=...)` rejecting `NaN` and `Infinity`
- **THEN** parsing succeeds with zero non-standard constants, every listed figure and table exists on disk with an exact matching SHA-256 hex digest, and `locked_hyperparameters` matches the `val` metadata inputs

### Requirement: Configurable CLI entry point
The system MUST provide a CLI entry point (`python -m src.reporting`) supporting `--data-dir`, `--baselines-dir`, `--advanced-dir`, `--output-dir` (default `results/reports`), `--granularity` (`weekly` or `daily`, default `weekly`), `--run-test-eval`, `--force-test-eval`, and `--dpi` (default `300`), validating arguments and printing a concise summary of generated artifacts.

#### Scenario: CLI orchestrates full end-to-end reporting pipeline on synthetic workspace
- **WHEN** `python -m src.reporting` is invoked with `--data-dir`, `--baselines-dir`, `--advanced-dir`, `--output-dir`, `--granularity weekly`, `--run-test-eval`, and `--dpi 150`
- **THEN** it executes locked `test` evaluation without tuning, verifies 9-model alignment, generates all 5 PNG figures, 9 table files, `report_summary.md`, and `report_manifest.json`, and exits with status `0`
