
## 2026-12-31 — Capability: `data-prep`

- **Commit Hash:** `0fdb1c3`
- **Artifacts:** `openspec/specs/data-prep/spec.md`, `openspec/changes/archive/2026-12-31-data-prep/`, `src/data_prep.py`, `tests/test_data_prep.py`
- **Human Review & Intervention (Modify / Accept):**
  - Reviewed `design.md` and `spec.md` prior to implementation: verified `0.70 / 0.15 / 0.15` Monday-aligned chronological split boundaries, `W-SUN` + `W-MON` week-start alignment (Risk #3 mitigation), and per-SKU active-span zero-filling.
  - Added explicit implementation guardrail before approval: nullable string handling for `Invoice` and `StockCode` so genuine missing values are never cast to literal `"nan"`/`"None"` strings before null filtering.
  - Verified independent execution: `.venv/bin/pytest -v` (15/15 passed in 0.43s) and end-to-end CLI run on `data/raw/online_retail_II.xlsx` (1,067,371 raw rows -> 1,003,417 cleaned rows; 34,335 exact duplicates removed; 226,838 missing-`Customer ID` rows retained; 7 quantity anomalies > 10,000 flagged without leakage).
- **Decision:** Accepted and archived (`openspec validate --specs --strict` passed with 0 warnings).

## 2026-12-31 — Capability: `evaluation`

- **Commit Hash:** `5abf001`
- **Artifacts:** `openspec/specs/evaluation/spec.md`, `openspec/changes/archive/2026-12-31-evaluation/`, `src/evaluation.py`, `tests/test_evaluation.py`
- **Human Review & Intervention (Modify / Accept):**
  - Reviewed `design.md` and `spec.md` prior to implementation: verified strict RFC 8259 JSON sanitization (`allow_nan=False`, converting `NaN` metrics to JSON `null`), duplicate `(model_name, stock_code, date)` rejection, nullable string `stock_code` alignment with `data-prep`, and consistent `0-100+` percentage scaling for both `MAPE` and `WAPE`.
  - Synchronized ABC cutoff rule wording in `design.md` with `spec.md` (`cum_share <= threshold` with top-ranked positive SKU guaranteed class `A`) to handle both standard Pareto splits and single-dominant-SKU edge cases consistently.
  - Verified independent execution: `.venv/bin/pytest -v -W error` (42/42 passed in 0.65s: 15 `data-prep` + 27 `evaluation`, 0 warnings) and read-only integration smoke check on `data/processed/weekly_{train,val}.csv` (4,223 train SKUs segmented; 47,954 val rows with 39.89% zero-demand and 240 cold-start `"unseen"` SKUs; 0 `inf` values).
- **Decision:** Accepted and archived (`openspec validate --specs --strict` passed: 2/2 specs, 0 warnings).

## 2027-01-01 — Capability: `baseline-models`

- **Commit Hash:** `efa1646`
- **Artifacts:** `openspec/specs/baseline-models/spec.md`, `openspec/changes/archive/2027-01-01-baseline-models/`, `src/baseline_models.py`, `tests/test_baseline_models.py`, `results/baselines/`
- **Human Review & Intervention (Modify / Accept):**
  - Ran `openspec validate baseline-models --strict` locally (unavailable in agent sandbox) and caught 7 `[WARNING]` violations for requirement paragraphs exceeding 500 characters; instructed agent to tighten all 8 requirements to 265–421 characters before coding.
  - Added explicit implementation guardrail requiring duplicate `(stock_code, date)` rejection and chronological per-SKU sorting on `fit_df` (including `concat([train_df, val_df])` in `train_val` mode).
  - Verified classical modeling decisions: damped additive `holt` / `holt_winters`, weekly `m=4` / daily `m=7` seasonality policy (documenting why `m=52` requires >= 104 weeks vs. 74 available), `use_brute=False` (~65s full suite across 3,207 SKUs), exact calendar step-offset alignment, and deterministic fallback chain.
  - Verified independent execution: `openspec validate --specs --strict` (3/3 specs, 0 warnings), `.venv/bin/pytest -v -W error` (61/61 passed in 2.54s), and end-to-end `weekly` / `val` CLI run (`moving_average` `k=12` ranked #1 with RMSE 79.89, MAE 25.48, WAPE 82.62%, outperforming `ses` 81.28, `holt` 83.20, and `holt_winters` 86.44; zero numerical failures across all 3,207 SKUs).
- **Decision:** Accepted and archived (`openspec validate --specs --strict` passed: 3/3 specs, 0 warnings).

## 2027-01-01 — Capability: `advanced-models`

- **Commit Hash:** `29a839a`
- **Artifacts:** `openspec/specs/advanced-models/spec.md`, `openspec/changes/archive/2027-01-01-advanced-models/`, `src/features.py`, `src/advanced_models.py`, `tests/test_advanced_models.py`, `results/advanced/`
- **Human Review & Intervention (Modify / Accept):**
  - Ran `openspec validate advanced-models --strict` locally (0 errors, 0 warnings on first pass after enforcing the <500-character requirement rule upfront).
  - Verified zero-leakage feature engineering in `design.md` and `spec.md`: structural exclusion of target-period `total_quantity`, `order_count`, `total_revenue`, and `avg_price` (catching the `avg_price.isna() == (total_quantity == 0)` leakage vector), causal `shift(1).expanding()` training features, `fit_cutoff`-frozen Group C inference snapshot, and true recursive multi-step validation tuning (no teacher-forced `eval_set`).
  - Added two implementation guardrails prior to approval: exact feature-column and `CategoricalDtype` parity between `.fit()` and `.predict()` under `lightgbm 4.7.0` / `pytest -W error`, plus explicit duplicate `(stock_code, date)` rejection and per-SKU chronological sorting on `fit_df` (including `train_val`) and `target_df`.
  - Verified independent execution: `openspec validate --specs --strict` (4/4 specs, 0 warnings), `.venv/bin/pytest -v -W error` (73/73 passed in 3.87s), 12/12 strict RFC 8259 JSON files validated, and combined `weekly` / `val` benchmark (`lgbm_tweedie` ranked #1 on RMSE at 78.40 with 0 clipped negatives and -14.07 RMSE gain on `unseen` cold-start SKUs; `lgbm_l1` achieved best MAE 23.34 and WAPE 75.67%; `lgbm_l2` degraded to RMSE 93.52 / intermittent WAPE 232.77%, empirically confirming heavy-tail sensitivity).
- **Decision:** Accepted and archived (`openspec validate --specs --strict` passed: 4/4 specs, 0 warnings).

## 2027-01-02 — Capability: `reporting`

- **Commit Hash:** `4132548`
- **Artifacts:** `openspec/specs/reporting/spec.md`, `openspec/changes/archive/2027-01-02-reporting/`, `src/reporting.py`, `tests/test_reporting.py`, `results/reports/` (`figures/fig1`–`fig5`, `tables/table1`–`table3` in `.csv`/`.md`/`.tex`, `report_summary.md`, `report_manifest.json`), `results/baselines/weekly_test_*`, `results/advanced/weekly_test_*`
- **Human Review & Intervention (Modify / Accept):**
  - Ran `openspec validate reporting --strict` locally (0 errors, 0 warnings on first pass).
  - Verified zero-leakage locked final test protocol: `val`-locked hyperparameters (`moving_average` `k=12`, `lgbm_tweedie` `p=1.7`), `train_val` refit onto `weekly_test.csv` (`45,966` rows, `3,206` SKUs, `25.20%` zeros), zero test-set tuning, and `train`-only `sku_segments`.
  - Added two implementation guardrails prior to approval: LaTeX escaping strictly scoped to `.tex` exports (clean unescaped `.md` tables and `report_summary.md`), and explicit distinction between train-unseen evaluation segment (`505` SKUs) and `train_val` fit-time true cold-start count (`268` SKUs).
  - Visually caught `fig5` right-panel legend overlap (re-rendered and re-verified).
  - Conducted post-test RMSE diagnostic on the `unseen` segment (`6,363` rows, `RMSE = 1029.79`) and isolated a single cold-start outlier row (`2011-12-05`, `stock_code = 23843`, `in_val = False`, `total_quantity = 80,995`, `y_pred = 36.96`, `order_count = 1`) accounting for `97.13%` of `unseen` SSE, documenting why `WAPE` (`lgbm_l1: 73.22%`) and `lgbm_tweedie` (`RMSE: 394.35`, #1 overall) must be interpreted alongside outlier sensitivity in the seminar paper.
  - Verified test & artifact integrity: `.venv/bin/pytest -v -W error` (81/81 passed in 12.83s), 37/37 strict RFC 8259 JSON files, 28/28 SHA-256 input checksums matching `report_manifest.json`, and 107.81s full `--run-test-eval` runtime.
- **Decision:** Accepted and archived (`2027-01-02-reporting`).

### Post-Test Sensitivity Note (`23843` on `2011-12-05` Excluded)
- Full suite re-verified: `.venv/bin/pytest -v -W error` -> `81 passed in 11.45s`.
- Excluding the single cold-start outlier row (`stock_code = 23843`, `2011-12-05`, `80,995` units, `order_count = 1`) keeps `lgbm_tweedie` #1 on RMSE with a wider margin (`113.69` vs. `ses` `118.55`, `moving_average` `119.17`, `lgbm_l1` `119.26`, `lgbm_l2` `120.25`, `holt` `121.73`, `holt_winters` `123.22`, `naive` `130.98`, `seasonal_naive` `136.61`).
- WAPE stays stable (moving only ~0.3–0.9 pp across models), with `lgbm_l1` leading at `72.28%` vs. `moving_average` `77.47%`, `ses` `79.44%`, and `lgbm_tweedie` `81.72%`.
