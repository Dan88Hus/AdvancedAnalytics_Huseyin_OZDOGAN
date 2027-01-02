> **Consolidation Note (2027-01-02):** This file was consolidated on 2027-01-02 from `openspec/config.yaml` and session prompts after discovering that the initial placeholder `AGENTS.md` file committed at repository initialization (`76407d0`) was empty (0 bytes).

# Project Agent Instructions & Guardrails

## 1. OpenSpec Spec-Driven Workflow (`openspec/config.yaml`)

- **Schema:** `spec-driven` (`skillsScope: project`).
- **Mandatory Change Lifecycle:** Every capability follows `propose` (`proposal.md`, `design.md`, `specs/<capability>/spec.md`, `tasks.md`) -> **human review & approval** -> `apply` (implementation + tests) -> **human verification** -> `archive`.
- **Specification Hygiene:** Run `openspec validate --all --strict` (locally if unavailable in the agent sandbox) and keep every OpenSpec requirement paragraph concise (`< 500` characters) so strict validation passes with zero warnings.
- **Git Governance:** Never run `git commit`, `git push`, `git commit --amend`, or `git rebase` automatically without explicit human instruction.

## 2. Capability & Module Boundaries

Maintain strict separation across the five project capabilities:

1. `data-prep` (`src/data_prep.py`, `tests/test_data_prep.py`): multi-sheet Excel ingestion, exact deduplication, cleaning, anomaly flagging/filtering, gap-free daily/weekly SKU resampling, Monday-aligned chronological `train`/`val`/`test` splitting, and `cleaning_summary.json`.
2. `evaluation` (`src/evaluation.py`, `tests/test_evaluation.py`): validated metrics (`MAE`, `RMSE`, zero-demand-safe masked `MAPE`, companion `WAPE`), zero-demand diagnostics, train-only `ABC` and `intermittency` SKU segmentation (`"unseen"` cold-start label), single-model evaluation, strict key-aligned multi-model comparison, and CSV/JSON export.
3. `baseline-models` (`src/baseline_models.py`, `tests/test_baseline_models.py`): six classical baselines (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`), granularity-aware seasonality (`m=4` weekly, `m=7` daily), deterministic fallback cascade, `train -> val` MA window tuning, and `train_val` / `train_only` test refit modes.
4. `advanced-models` (`src/features.py`, `src/advanced_models.py`, `tests/test_advanced_models.py`): strictly causal calendar/lag/rolling/intermittency/SKU features, global LightGBM suite (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`), true recursive multi-step forecasting, validation-only hyperparameter tuning, and gain/split feature importances.
5. `reporting` (`src/reporting.py`, `tests/test_reporting.py`): extraction of `val`-locked hyperparameters, zero-tuning `train_val` test orchestration, strict 9-model alignment checks, headless `Agg` 300 DPI PNG figures (`fig1`–`fig5`), CSV/Markdown/LaTeX tables (`table1`–`table3`), artifact-grounded `report_summary.md`, and SHA-256 `report_manifest.json`.

## 3. Zero-Leakage & Statistical Integrity Rules

- **Chronological Partitioning Only:** Never randomly shuffle time-series splits; enforce `max(fit.date) < min(target.date)` and prevent partial-week leakage across weekly split cutoffs.
- **Train-Only Segmentation:** Derive `ABC` and `intermittency` SKU segments strictly from `train` (`segment_fit_split == "train"`). Label any SKU absent from `train` as `"unseen"`.
- **Target-Period Column Exclusion:** Never read target-period `total_quantity`, `total_revenue`, `order_count`, or `avg_price` during fitting or inference (note that `avg_price.isna()` coincides with `total_quantity == 0` and would leak demand zeros).
- **Causal Features & True Recursive Rollout:** Compute all training lags, rolling statistics, and expanding SKU summaries strictly from `date < t` (`shift(1)`). At inference, freeze actual-only Group C history statistics at `fit_cutoff` and feed prior clipped predictions step-by-step (never teacher-forced target actuals).
- **Locked Test Protocol:** Tune hyperparameters strictly on `train -> val`. Never tune on `test`; locked final `test` evaluation must refit on `train + val` (`test_fit_mode="train_val"`) using `val`-locked hyperparameters.
- **Distinct Cold-Start Accounting:** Distinguish explicitly between the train-derived `unseen` evaluation segment (`505` SKUs on `weekly_test.csv`) and `train_val` fit-time true cold-start SKUs (`268` SKUs absent from both `train` and `val`).

## 4. Data Contracts, Serialization & Runtime Guardrails

- **Nullable String Identifiers:** Handle `Invoice` and `StockCode` with nullable string dtypes (`string`) so genuine missing values never cast to literal `"nan"` or `"None"` strings prior to validation/filtering.
- **Input Validation & Ordering:** Reject duplicate `(stock_code, date)` keys in `fit_df` (including `concat([train_df, val_df])`) and `target_df`, and sort per-SKU fit histories chronologically ascending before modeling or feature generation.
- **LightGBM Parity & Determinism:** Preserve exact feature column ordering and identical `CategoricalDtype` (including explicit `"__UNSEEN__"` bucket) between `.fit()` and `.predict()` under `lightgbm 4.7.0`. Enforce fixed seeds (`deterministic=True`, `force_col_wise=True`), finite non-negative predictions (`-0.0` normalized to `0.0`), and exact clipped-prediction accounting.
- **Strict RFC 8259 JSON:** Serialize all JSON outputs with `allow_nan=False`, converting `NaN` metrics to JSON `null` so every JSON artifact parses cleanly with `parse_constant` rejecting non-standard `NaN`/`Infinity`.
- **Table & Figure Formatting:** Scope LaTeX special-character escaping (`\_`, `\%`, `\&`, `\#`) strictly to `.tex` exports (keep `.md` tables and `report_summary.md` clean Markdown), render missing/all-zero segment metrics as `--`, and render all Matplotlib figures via the headless `Agg` backend closing every figure cleanly.

## 5. Testing Standards

- Run tests with `.venv/bin/pytest -v -W error` (zero warnings tolerated).
- Keep unit and integration tests fast and self-contained using synthetic miniature fixtures; never read the 45 MB `data/raw/online_retail_II.xlsx` workbook inside `tests/`.
- Include independent verification in tests: hand-calculated expected values, direct `statsmodels` reference parity, target-mutation invariance proofs, and strict RFC 8259 JSON parsing checks.
