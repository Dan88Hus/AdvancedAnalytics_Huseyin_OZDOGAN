
## 2026-12-31 — Capability: `data-prep`

- **Commit Hash:** `0fdb1c3`
- **Artifacts:** `openspec/specs/data-prep/spec.md`, `openspec/changes/archive/2026-12-31-data-prep/`, `src/data_prep.py`, `tests/test_data_prep.py`
- **Human Review & Intervention (Modify / Accept):**
  - Reviewed `design.md` and `spec.md` prior to implementation: verified `0.70 / 0.15 / 0.15` Monday-aligned chronological split boundaries, `W-SUN` + `W-MON` week-start alignment (Risk #3 mitigation), and per-SKU active-span zero-filling.
  - Added explicit implementation guardrail before approval: nullable string handling for `Invoice` and `StockCode` so genuine missing values are never cast to literal `"nan"`/`"None"` strings before null filtering.
  - Verified independent execution: `.venv/bin/pytest -v` (15/15 passed in 0.43s) and end-to-end CLI run on `data/raw/online_retail_II.xlsx` (1,067,371 raw rows -> 1,003,417 cleaned rows; 34,335 exact duplicates removed; 226,838 missing-`Customer ID` rows retained; 7 quantity anomalies > 10,000 flagged without leakage).
- **Decision:** Accepted and archived (`openspec validate --specs --strict` passed with 0 warnings).
