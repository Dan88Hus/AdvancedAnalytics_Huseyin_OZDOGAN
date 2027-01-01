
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
