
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
