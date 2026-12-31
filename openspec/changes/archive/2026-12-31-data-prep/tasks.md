# Tasks

## 1. Module Scaffolding, Constants & Ingestion

- [x] 1.1 Create `src/data_prep.py` with schema constants (`REQUIRED_COLUMNS`, `DEFAULT_SHEETS`, `DEFAULT_NON_MERCHANDISE_STOCK_CODES`), `AnomalyConfig` dataclass, and `load_raw_transactions` / `deduplicate_transactions` functions with fast-fail sheet and column validation; verify import succeeds via `.venv/bin/python -c "import src.data_prep"`.
- [x] 1.2 Create `tests/test_data_prep.py` with miniature synthetic multi-sheet/overlap DataFrames and unit tests verifying concatenation, exact duplicate removal (simulating the Dec 2010 overlap), and schema validation errors; verify tests pass with `.venv/bin/pytest tests/test_data_prep.py -k "ingest or dedup"`.

## 2. Transaction Cleaning & Configurable Anomaly Handling

- [x] 2.1 Implement `clean_transactions` in `src/data_prep.py` following the ordered cleaning funnel (stock code normalization, datetime parsing, missing `InvoiceDate`/`StockCode` removal, cancelled `C`/`c` invoice removal, `Quantity <= 0` and `Price <= 0` removal, configurable non-merchandise exclusion, missing `Customer ID` retention, `Revenue = Quantity * Price` computation, and configurable `AnomalyConfig` flag/filter reporting) returning cleaned rows and per-rule counts; verify function behavior via unit tests.
- [x] 2.2 Add hand-calculated synthetic unit tests in `tests/test_data_prep.py` using `pytest.approx` covering every cleaning rule, exact row accounting (`raw - sum(removed) == cleaned`), missing `Customer ID` retention, custom non-merchandise overrides, and both `"flag"` and `"filter"` anomaly modes; verify with `.venv/bin/pytest tests/test_data_prep.py -k "clean or anomaly"`.

## 3. Continuous Daily & Weekly SKU-Level Resampling (Risk #3 Prevention)

- [x] 3.1 Implement `resample_sku_demand(df, freq="D" | "W")` in `src/data_prep.py` producing `(date, stock_code, total_quantity, total_revenue, avg_price, order_count)` with explicit per-SKU `pd.date_range` grid construction, zero-demand filling (`total_quantity=0`, `total_revenue=0.0`, `order_count=0`, `avg_price=NaN`), Monday week-start alignment (`W-MON`), and post-resampling continuity/uniqueness assertions; verify behavior via unit tests.
- [x] 3.2 Add hand-calculated synthetic unit tests in `tests/test_data_prep.py` using `pytest.approx` verifying daily and weekly aggregation math (`total_quantity`, `total_revenue`, weighted `avg_price`, distinct `order_count`), zero-demand day/week gap filling, independent per-SKU `[min_date, max_date]` spans, and absence of Pandas resampling index misalignment; verify with `.venv/bin/pytest tests/test_data_prep.py -k "resampl"`.

## 4. Leak-Free Chronological Splitting & Persistence

- [x] 4.1 Implement `split_chronologically` in `src/data_prep.py` supporting deterministic ratio-derived Monday-aligned cutoffs and explicit `--val-start` / `--test-start` date overrides, enforcing strict `train < val < test` temporal ordering and leak-free weekly boundary assignment, and returning split metadata (`min_date`, `max_date`, `row_count`, `unique_skus`); verify via unit tests.
- [x] 4.2 Add unit tests in `tests/test_data_prep.py` verifying strict temporal separation (`max(train.date) < min(val.date)` and `max(val.date) < min(test.date)`), zero shuffling, full row conservation across splits, and no partial-week future leakage on both Monday and non-Monday cutoffs; verify with `.venv/bin/pytest tests/test_data_prep.py -k "split"`.
- [x] 4.3 Implement `run_pipeline`, `parse_args`, and `main` CLI entry point in `src/data_prep.py` to persist `daily_{train,val,test}.csv`, `weekly_{train,val,test}.csv`, and `cleaning_summary.json` under `data/processed/` (configurable via `--input` and `--output-dir`); add a synthetic end-to-end test using `tmp_path` (creating a tiny multi-sheet `.xlsx` via `openpyxl`, never reading `data/raw/online_retail_II.xlsx`) verifying all output files and JSON schema via `.venv/bin/pytest tests/test_data_prep.py`.

## 5. End-to-End Integration Verification

- [x] 5.1 Run the full unit test suite (`.venv/bin/pytest -v tests/test_data_prep.py`) and verify all tests pass quickly without touching `data/raw/online_retail_II.xlsx`.
- [x] 5.2 Execute `.venv/bin/python -m src.data_prep` against `data/raw/online_retail_II.xlsx` and verify all six CSV split files and `data/processed/cleaning_summary.json` are generated with consistent row counts, valid non-overlapping date boundaries, and zero continuity/leakage violations.
