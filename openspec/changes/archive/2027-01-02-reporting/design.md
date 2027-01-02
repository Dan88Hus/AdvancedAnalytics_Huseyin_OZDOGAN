# Design

## Context

See `proposal.md` for motivation and scope. Four upstream capabilities are completed, verified, and archived:
- `data-prep` (`src/data_prep.py`): verified `data/processed/weekly_{train,val,test}.csv` and `data/processed/cleaning_summary.json`.
- `evaluation` (`src/evaluation.py`): zero-demand-safe metrics (`MAE`, `RMSE`, masked `MAPE`, `WAPE`), train-only `build_sku_segments(train_df)`, strict key-aligned `compare_models(..., require_aligned_keys=True)`, and RFC 8259 JSON export (`export_evaluation_results`, `_sanitize_for_json`).
- `baseline-models` (`src/baseline_models.py`): `6` classical baselines (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`) with verified `results/baselines/weekly_val_*` artifacts and locked `moving_average` window `k = 12` in `weekly_val_run_metadata.json`.
- `advanced-models` (`src/features.py`, `src/advanced_models.py`): `3` global LightGBM objective variants (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`) with verified `results/advanced/weekly_val_*` and `weekly_val_combined_*` artifacts and locked validation hyperparameters in `weekly_val_run_metadata.json`.

Empirical inspection of the `.venv` environment and processed splits establishes five key constraints shaping this design:

1. **Verified `.venv` Package Constraints (No Optional Plot/Table Libraries)**:
   - Installed: `matplotlib 3.11.2`, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `lightgbm 4.7.0`, `statsmodels 0.15.0`, `pytest 9.2.0`.
   - **Not installed**: `seaborn`, `tabulate`, `jinja2`.
   - Consequently:
     - All 5 figures MUST be built strictly with pure `matplotlib` using the headless non-interactive backend `matplotlib.use("Agg")`.
     - Because `/home/devhus/.config/matplotlib` can be non-writable in restricted environments (causing a stderr notice on import), `src/reporting.py` sets `os.environ.setdefault("MPLCONFIGDIR", ...)` to a writable temporary directory before importing `matplotlib` when the default config directory is not writable, and calls `matplotlib.use("Agg")` before importing `matplotlib.pyplot`.
     - Because `pandas.DataFrame.to_markdown()` requires `tabulate` and `pandas.DataFrame.to_latex()` requires `jinja2`, all Markdown and LaTeX (`booktabs`) table exporters MUST be implemented in clean, dependency-free pure Python with explicit escaping and formatting.
2. **Verified Final Holdout Split Characteristics (`data/processed/weekly_test.csv`)**:
   - `weekly_train.csv`: `229,914` rows, `4,223` SKUs, `74` weeks (`2009-11-30`..`2011-04-25`), `42.11%` zeros, `7,341,253` total units.
   - `weekly_val.csv`: `47,954` rows, `3,207` SKUs, `16` weeks (`2011-05-02`..`2011-08-15`), `39.89%` zeros, `1,479,189` total units, `240` SKUs unseen in `train`.
   - `weekly_test.csv`: `45,966` rows, `3,206` SKUs, `16` weeks (`2011-08-22`..`2011-12-05` — Q4 holiday peak), `25.20%` zeros, `2,367,682` total units, `505` SKUs unseen in `train` (`237` first seen in `val`, `268` completely unseen in `train + val`).
3. **Zero-Leakage Contract Across Existing APIs**:
   - `src.baseline_models.run_baseline_suite(..., eval_split="test", config=locked_baseline_cfg, tune_ma=False)` accepts an explicit `ma_window` from `val` metadata and refits on duplicate-checked `concat([train_df, val_df])` (`test_fit_mode="train_val"`), deriving `sku_segments` strictly from `train_df`.
   - `src.advanced_models.run_advanced_suite(..., eval_split="test", config=locked_adv_cfg, tune=False, hyperparameters_by_model=locked_adv_params, baseline_forecasts=baseline_test_forecasts)` accepts exact `val`-locked per-model hyperparameters, refits on `concat([train_df, val_df])` (`test_fit_mode="train_val"`), derives `sku_segments` strictly from `train_df`, and computes `combined_evaluation` across all `9` models with `require_aligned_keys=True`.
   - Therefore, zero changes to `src/data_prep.py`, `src/evaluation.py`, `src/baseline_models.py`, `src/features.py`, or `src/advanced_models.py` are needed!
4. **Verified `val` Empirical Story to Contrast Against `test`**:
   - On `weekly_val`: `lgbm_tweedie` ranks #1 on `RMSE` (`78.40`, `WAPE = 81.33%`, `0` clipped negatives, `-14.07` RMSE improvement on `unseen` SKUs over classical `0.0` baselines), `moving_average (k=12)` ranks #2 (`RMSE = 79.89`, `WAPE = 82.62%`), `lgbm_l1` ranks #4 on `RMSE` (`82.22`) while achieving the best `MAE` (`23.34`) and `WAPE` (`75.67%`), `lgbm_l2` degrades to #7 (`RMSE = 93.52`, `intermittent` `WAPE = 232.77%`), and `naive` ranks #8 (`RMSE = 95.99`, `WAPE = 89.68%`) despite looking #2 on `Masked MAPE` (`176.46%` vs. `lgbm_tweedie` `232.09%`) — directly illustrating Exposé Risk #4.
   - `src/reporting.py` computes every metric dynamically from persisted `val` and `test` artifacts so all figures, tables, and prose reflect verified empirical numbers with zero hardcoding.
5. **Warning-Free Execution Under `.venv/bin/pytest -v -W error`**:
   - Under `pandas 3.1.2` and `matplotlib 3.11.2`, all plotting calls must avoid deprecated matplotlib APIs (e.g., use `tick_labels=` instead of deprecated `labels=`, avoid `tight_layout` conflicts with `constrained_layout`, explicitly close figures with `plt.close(fig)`, and avoid calling `set_xticklabels` without `set_xticks`).

## Goals / Non-Goals

**Goals:**
- Implement a clean, single-module reporting and locked-test orchestrator (`src/reporting.py`) integrating seamlessly with the four existing capabilities.
- Enforce zero leakage during locked `test` evaluation: hyperparameters come strictly from `val` metadata, tuning functions are never invoked on `test`, refitting uses `train_val` mode, `sku_segments` are derived strictly from `train_df`, and all `9` models undergo strict `compare_models(..., require_aligned_keys=True)` alignment verification.
- Generate 5 crisp, publication-ready 300 DPI PNG figures (`results/reports/figures/`) using pure headless `matplotlib` (`Agg` backend), 3 cleanly formatted summary tables (`results/reports/tables/`) in CSV, Markdown, and LaTeX (`booktabs`), a numbers-grounded `results/reports/report_summary.md`, and a strict RFC 8259 `results/reports/report_manifest.json` with SHA-256 hashes.
- Deliver comprehensive synthetic unit tests (`tests/test_reporting.py`) passing cleanly under `.venv/bin/pytest -v -W error`.

**Non-Goals:**
- Modifying any existing upstream module (`src/data_prep.py`, `src/evaluation.py`, `src/baseline_models.py`, `src/features.py`, `src/advanced_models.py`) or their archived specs.
- Adding third-party visualization/templating dependencies (`seaborn`, `plotly`, `tabulate`, `jinja2`).
- Re-tuning hyperparameters on `test` or modifying `data/processed/`.
- Writing the final seminar LaTeX manuscript inside `paper/` (this capability produces the figures, `.tex`/`.md`/`.csv` tables, and empirical synthesis that `paper/` will directly include).

## Decisions

### 1. Locked Validation Hyperparameter Extraction & Test-Set Orchestration (`src/reporting.py`)
- **Decision**: Define typed dataclasses `LockedHyperparameters`, `LoadedSplitArtifacts`, `ReportingConfig`, and `ReportingResult`, plus explicit orchestration helpers:
  - `extract_locked_hyperparameters(baselines_dir, advanced_dir, granularity)`:
    - Reads `<baselines_dir>/<granularity>_val_run_metadata.json` and `<advanced_dir>/<granularity>_val_run_metadata.json`.
    - Validates `eval_split == "val"` and `fit_split == "train"` in both files (raising `ValueError` otherwise).
    - Extracts baseline locked config: `ma_window` from `ma_tuning.best_window` (fallback `models.moving_average.hyperparameters.window`, then `config.ma_window`), plus `seasonal_periods`, `damped_trend`, `initialization_method`, `use_brute`, `rank_by`.
    - Extracts advanced locked config: for each model in `SUPPORTED_ADVANCED_MODELS` (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`), extracts `tuning[model].best_hyperparameters` (fallback `models[model].hyperparameters`), plus `random_state`, `n_jobs`, and `rank_by`.
  - `ensure_test_evaluation(data_dir, baselines_dir, advanced_dir, granularity, locked_params, *, run_test_eval=False, force_test_eval=False)`:
    - Checks whether complete persisted `test` artifacts exist: all `6` baseline forecast CSVs + `<granularity>_test_run_metadata.json` in `baselines_dir`, and all `3` advanced forecast CSVs + `<granularity>_test_feature_importance.csv` + `<granularity>_test_run_metadata.json` in `advanced_dir`.
    - If missing and `not run_test_eval`: raises `FileNotFoundError` listing the missing paths and advising `--run-test-eval`.
    - If `force_test_eval` or (`run_test_eval` and incomplete):
      1. Loads `(train_df, val_df, test_df)` via `src.baseline_models.load_processed_splits(data_dir, granularity)`.
      2. Calls `run_baseline_suite(train_df, val_df, test_df=test_df, eval_split="test", config=BaselineConfig(..., ma_window=locked.ma_window, test_fit_mode="train_val"), tune_ma=False)` and exports via `export_baseline_suite_results(baseline_res, baselines_dir)`.
      3. Calls `run_advanced_suite(train_df, val_df, test_df=test_df, eval_split="test", config=AdvancedModelConfig(..., test_fit_mode="train_val"), tune=False, hyperparameters_by_model=locked.advanced_hyperparameters, baseline_forecasts=baseline_res.forecasts)` and exports via `evaluate_and_export_advanced(adv_res, advanced_dir)`.
    - **Strict 9-Model Verification (Always Executed)**:
      - Regardless of whether `test` was freshly run or loaded from disk, loads all `9` forecast CSVs for `val` and all `9` forecast CSVs for `test`, builds `sku_segments = build_sku_segments(train_df)` strictly from `train_df`, and calls `compare_models(nine_model_forecasts, sku_segments=sku_segments, rank_by=locked.rank_by, require_aligned_keys=True)` on BOTH `val` and `test`.
      - If `<advanced_dir>/<granularity>_test_combined_overall.csv` (or any companion combined test summary file) is absent, persists the verified `test` combined `EvaluationResult` via `export_evaluation_results(test_combined, advanced_dir, prefix=f"{granularity}_test_combined_")`.
      - Validates that `test` metadata matches `test_fit_mode == "train_val"`, `segment_fit_split == "train"`, and locked hyperparameters (raising `ValueError` on mismatch so stale or leaked test runs cannot slip into reports).
- **Rationale**: Reusing `run_baseline_suite` and `run_advanced_suite` directly eliminates duplicate modeling code, makes unit testing zero-tuning trivial (monkeypatching `tune_moving_average_window` and `tune_advanced_model` to raise if called), and guarantees bit-for-bit consistency with upstream specs.

### 2. Pure-`matplotlib` Headless Visual Design System & Five Figures
- **Decision**: Configure headless rendering at module import time:
  - If default `~/.config/matplotlib` is unwritable and `MPLCONFIGDIR` is unset, point `MPLCONFIGDIR` to `Path(tempfile.gettempdir()) / "matplotlib-cache"` before importing `matplotlib`.
  - Call `matplotlib.use("Agg")` unconditionally before importing `matplotlib.pyplot`.
  - Apply a clean, locally scoped `matplotlib.rc_context(...)` (never mutating global rcParams permanently in ways that affect unrelated tests) using an academic colorblind-friendly palette (Okabe-Ito inspired):
    - **Classical Baselines**: Cool steel/slate-blue palette (`#4E79A7` primary highlight for `moving_average`, muted `#7FA6C9` / `#A0CBE8` / `#8C96A0` for other classical models).
    - **Global LightGBM Models**: Warm distinct accent colors — `lgbm_tweedie` deep emerald/teal (`#009E73`), `lgbm_l1` warm amber/orange (`#E69F00`), `lgbm_l2` vermilion/crimson (`#D55E00`, highlighting heavy-tail contrast) — plus distinct line styles / hatches so figures remain legible in grayscale printing.
    - Clean typography (`DejaVu Sans`), subtle dashed light-gray gridlines (`alpha=0.35`), top/right spines removed (`ax.spines["top"].set_visible(False)`), readable font sizes (`10–13 pt`), and `bbox_inches="tight"`, `facecolor="white"`.
  - **Figure Specifications** (saved under `<output_dir>/figures/`):
    1. **`fig1_model_comparison.png` — Overall Model Leaderboard (`val` vs. `test`)**:
       - `1 × 2` horizontal grouped bar chart (`figsize=(13.5, 6.2)`): Left panel = `RMSE`, Right panel = `WAPE (%)`.
       - All `9` models ordered bottom-to-top by `test` `RMSE` (best at top), with paired bars per model for `val` (lighter/hatched) vs. `test` (solid) colored by model family (Classical vs. Global LightGBM), exact value labels at bar ends, and a shared family/split legend.
    2. **`fig2_segment_performance.png` — Segment Performance Heatmap (`ABC` & `Intermittency` on `test`)**:
       - `1 × 2` annotated heatmaps (`figsize=(14.0, 6.4)`): Left panel = `ABC` segments (`A`, `B`, `C`, `unseen`), Right panel = `Intermittency` segments (`smooth`, `moderate`, `intermittent`, `unseen`).
       - Rows = all `9` models (grouped or ordered by overall `test` `RMSE`, with a visual horizontal divider or `[ML]`/`[Classical]` prefix), Columns = segment tiers.
       - Cell color encodes column-normalized relative `WAPE (%)` (or column-normalized `RMSE` rank/ratio so `A` vs. `C` scales do not wash out color contrast!), while **each cell prints both exact `RMSE` and `WAPE (%)`** (`"125.3\n(75.1%)"`) with bold emphasis / box highlight on the best model per column — directly showcasing global ML cold-start (`unseen`) gains vs. classical `100% WAPE` and `lgbm_l2` degradation on intermittent/heavy-tail demand.
    3. **`fig3_feature_importance.png` — Global LightGBM Feature Importance (Top-15 by Gain Share)**:
       - Horizontal paired bar chart (`figsize=(11.5, 7.2)`) reading `<granularity>_test_feature_importance.csv` (the `train_val` refit importances).
       - Selects the Top-15 features ranked by `max(lgbm_tweedie_gain_share, lgbm_l1_gain_share)` (with deterministic tie-breaking by `lgbm_tweedie` gain share descending, then `feature` ascending) and plots paired bars for `lgbm_tweedie` (`#009E73`) and `lgbm_l1` (`#E69F00`) expressed as `%` of total gain.
       - Annotates each feature's semantic group tag (`[Calendar]`, `[SKU ID]`, `[EWMA/Recency]`, `[Rolling/Lag]`, `[Intermittency]`, `[SKU History]`) so the paper's key signals (`iso_week`, `stock_code_cat`, `ewma_4`/`ewma_12`, `rolling_zero_rate_12`) stand out immediately.
    4. **`fig4_forecast_trajectories.png` — Aggregate & Representative SKU Forecast Trajectories**:
       - `2`-row `GridSpec` layout (`figsize=(14.0, 9.2)`, height ratio `[1.15, 1.0]`):
         - **Top full-width panel**: Aggregate demand across `train` tail (last `26` periods of `train_df` for historical Q4/level context) + `val` + `test` Q4 peak, plotting `Actual` (solid black line) vs. `moving_average` (dashed steel-blue), `lgbm_tweedie` (solid emerald), and `lgbm_l1` (dash-dot amber) over `val` and `test`, with shaded `val`/`test` regions and vertical split boundary lines.
         - **Bottom `1 × 3` sub-panels**: Individual `test` trajectories (with a short trailing `val` actual lead-in when present in `val`) for three **deterministically selected representative SKUs** from `train`-derived `sku_segments`:
           - `smooth`: Among `smooth` SKUs present in `test`, prefer SKUs with full/maximal `test` period coverage and positive variance, selecting the SKU closest to the 90th-percentile `test` total volume (avoiding single extreme wholesale anomalies while ensuring high-signal trajectories), tie-breaking by `stock_code` ascending.
           - `intermittent`: Among `intermittent` SKUs present in `test`, prefer SKUs with maximal `test` coverage, `0.40 <= test_zero_rate <= 0.85`, and `>= 2` positive `test` periods, selecting the highest `test` total volume (fallback: highest total volume among all `intermittent` `test` SKUs), tie-breaking by `stock_code` ascending.
           - `unseen`: Among `unseen` (absent from `train`) SKUs present in `test`, prefer SKUs also absent from `val` (true cold-start in `train_val` mode) with `>= 4` `test` periods (fallback: any `unseen` SKU in `test`), selecting the SKU at the 80th–90th percentile of `test` total volume (high-signal, non-extreme), tie-breaking by `stock_code` ascending.
           - Each SKU panel title includes `stock_code`, segment label, and `test` actual sum / zero rate.
    5. **`fig5_zero_demand_diagnostics.png` — Zero-Demand & Metric Divergence Diagnostic (Exposé Risk #4)**:
       - `1 × 2` diagnostic figure (`figsize=(13.5, 5.8)`):
         - **Left panel**: Per-segment (`intermittency`: `smooth`, `moderate`, `intermittent`, `unseen`, plus `Overall` reference line) zero-demand share (`zero_demand_rate * 100%`) on `test` (paired with `val` markers/bars for context), explicitly annotating the share of observations excluded from `Masked MAPE` (`n_obs` vs. `mape_n_obs`).
         - **Right panel**: Side-by-side / paired horizontal bars (or annotated scatter) of `Masked MAPE (%)` vs. `WAPE (%)` across all `9` models on `test`, annotated with each model's `RMSE` rank (`#1..#9`), directly exposing why `naive` can appear misleadingly strong on `Masked MAPE` while underperforming on `RMSE` and `WAPE`.
- **Rationale**: Pure `matplotlib` avoids adding `seaborn`, satisfies strict `Agg` headless execution, gives full fine-grained control over text contrast, layout, annotations, and DPI, and remains fast (`< 2s` for all 5 figures).

### 3. Pure-Python CSV, Markdown & LaTeX (`booktabs`) Table Formatting
- **Decision**: Implement reusable formatters `export_table_bundle(df, tables_dir, stem, *, caption, label, align, formatters)` in `src/reporting.py`:
  - **CSV (`.csv`)**: Writes clean numeric/string columns via `df.to_csv(path, index=False, na_rep="")` (no literal `"NaN"` or `"inf"` strings).
  - **Markdown (`.md`)**: Pure-Python GFM pipe table (`| Col1 | Col2 |` with alignment separator row `| :--- | ---: |`), escaping literal `|` as `\|`, rendering any missing/`NaN` cell as `--`, and validating zero `NaN`/`inf` substrings in the serialized output.
  - **LaTeX (`.tex`)**: Pure-Python `booktabs` table (`\begin{table}[htbp]`, `\centering`, `\caption{...}`, `\label{...}`, `\begin{tabular}{...}`, `\toprule`, header row, `\midrule`, formatted data rows, `\bottomrule`, `\end{tabular}`, `\end{table}`). Escapes all LaTeX special characters (`\` -> `\textbackslash{}`, `_` -> `\_`, `%` -> `\%`, `&` -> `\&`, `#` -> `\#`, `$` -> `\$`, `^` -> `\textasciicircum{}`, `~` -> `\textasciitilde{}`, `{` -> `\{`, `}` -> `\}`) on text cells and formats finite numbers cleanly (e.g. `,.2f` for RMSE/MAE, `.2f` for WAPE/MAPE `%`, `,.0f` for integer counts), rendering any missing/`NaN` value as `--`.
  - **Three Table Schemas**:
    1. `table1_overall_leaderboard`: Columns = `test_rank`, `model_name`, `model_family`, `val_rmse`, `val_mae`, `val_wape_pct`, `val_mape_pct`, `test_rmse`, `test_mae`, `test_wape_pct`, `test_mape_pct` (sorted by `test_rank` ascending across all `9` models).
    2. `table2_segment_comparison`: One row per segment across `abc_segment` (`A`, `B`, `C`, `unseen`) and `intermittency_segment` (`smooth`, `moderate`, `intermittent`, `unseen`) on `test`: `segment_scheme`, `segment`, `n_obs`, `zero_demand_pct`, `best_model_rmse`, `best_rmse`, `moving_average_rmse`, `lgbm_tweedie_rmse`, `lgbm_l1_rmse`, `lgbm_l2_rmse`, `best_wape_pct`, `tweedie_vs_ma_rmse_pct` (percentage delta of `lgbm_tweedie` vs. `moving_average`).
    3. `table3_dataset_and_risk_summary`: Structured multi-section audit table (`category`, `metric`, `value`, `notes`) synthesized strictly from `cleaning_summary.json`, processed split CSVs (`train`, `val`, `test`), and `val`/`test` `run_metadata.json` files — covering data cleaning counts, split sizes/dates/zero-demand shares, cold-start SKU counts (`val` unseen in `train`, `test` unseen in `train`, `test` unseen in `train+val`), and per-model fallback, negative-clipping, and convergence-warning totals.
- **Rationale**: Zero external dependencies (`tabulate`/`jinja2` not installed in `.venv`), exact LaTeX paper compatibility (`\input{...}` ready with `booktabs`), and guaranteed absence of `NaN`/`inf` strings.

### 4. Artifact-Grounded `report_summary.md` & Strict RFC 8259 `report_manifest.json`
- **Decision**:
  - `generate_report_summary(...)` builds `results/reports/report_summary.md` strictly from the in-memory verified DataFrames (`table1`, `table2`, `table3`, `val`/`test` combined evaluations, feature importances, `cleaning_summary.json`, and `locked_params`) — never hardcoding any dataset or model figure. Every inline number uses the exact same formatting precision as `table1`–`table3` so automated consistency tests can verify exact parity.
  - `build_report_manifest(...)` computes SHA-256 checksums (`hashlib.sha256`) and byte sizes for every input artifact (`cleaning_summary.json`, split CSVs, `val`/`test` metadata JSONs, forecast CSVs, feature importance CSVs) and every generated output (`figures/*.png`, `tables/*.{csv,md,tex}`, `report_summary.md`), sanitizes all values via RFC 8259 recursive sanitization (converting `NaN`/`±inf` to `None`/`null` and `Path`/`Timestamp`/`np.generic` to native JSON types), and writes `results/reports/report_manifest.json` with `json.dumps(..., indent=2, allow_nan=False)`.

### 5. CLI Interface (`python -m src.reporting`)
- **Decision**: Provide `build_arg_parser()` and `main(argv=None)` exposing:
  - `--data-dir` (default `data/processed`)
  - `--baselines-dir` (default `results/baselines`)
  - `--advanced-dir` (default `results/advanced`)
  - `--output-dir` (default `results/reports`)
  - `--granularity` (`weekly` | `daily`, default `weekly`)
  - `--run-test-eval` (`action="store_true"` — run locked `test` evaluation if not yet persisted)
  - `--force-test-eval` (`action="store_true"` — force re-running locked `test` evaluation even if persisted files exist; implies `--run-test-eval`)
  - `--dpi` (`int`, default `300`, validated `>= 50`)

## Risks / Trade-offs

- **[Matplotlib font/cache warnings under `pytest -W error`]** → Non-writable `~/.config/matplotlib` or deprecated API kwargs could trigger warnings or stderr noise. Mitigation: Set writable `MPLCONFIGDIR` fallback before importing `matplotlib`, force `matplotlib.use("Agg")`, use strictly current `matplotlib 3.11.2` APIs, call `plt.close(fig)` inside `try...finally`, and test explicitly under `.venv/bin/pytest -v -W error`.
- **[Long figure labels or dense 9-model heatmaps clipping text]** → 9 model names × 4 segments or 15 long feature names can crowd labels. Mitigation: Use generous figure widths (`11.5–14.0 in`), human-readable display labels alongside canonical IDs where helpful, explicit `subplots_adjust` / `constrained_layout`, and `bbox_inches="tight"`.
- **[Stale or mismatched `test` artifacts on disk]** → A user might re-run `val` tuning and forget that older `test` artifacts exist on disk. Mitigation: Always cross-check `test_run_metadata.json`'s hyperparameters, `test_fit_mode`, and `segment_fit_split` against the locked `val` hyperparameters and raise a clear `ValueError` advising `--force-test-eval` if a mismatch is detected.
- **[Representative SKU edge cases on tiny synthetic unit-test datasets]** → Small synthetic fixtures in `tests/test_reporting.py` may have only 1–2 SKUs per segment or short horizons. Mitigation: `select_representative_skus` uses ranked preference rules with deterministic fallbacks down to any available SKU in each segment (and handles missing segments gracefully without crashing), while preserving strict determinism on the real 3,206-SKU weekly dataset.
