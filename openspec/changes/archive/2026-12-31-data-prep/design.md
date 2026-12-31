# Design

## Context

See `proposal.md` for motivation and scope. The repository currently contains `data/raw/online_retail_II.xlsx` (45.6 MB, two sheets: `Year 2009-2010` and `Year 2010-2011`), empty `src/` and `tests/` directories, and a `.venv` Python environment with `pandas 3.1.2`, `numpy 2.5.5`, `openpyxl 3.1.5`, and `pytest 9.2.0` (`pyarrow` / `fastparquet` are not installed).

The design must uphold two critical scientific constraints from the seminar paper exposé:
1. **Risk #3 prevention**: Eliminate silent Pandas resampling index misalignment by constructing an explicit, continuous per-SKU period grid (`pd.date_range`) and reindexing each SKU onto it.
2. **Zero future data leakage**: Enforce strict chronological `train` / `val` / `test` separation by date across both daily and weekly granularities, ensuring neither anomaly thresholds nor weekly bucket boundaries leak future observations into earlier splits.

## Goals / Non-Goals

**Goals:**
- Provide clean, pure, composable DataFrame transformation functions in `src/data_prep.py` that unit tests can invoke directly on miniature synthetic DataFrames without touching Excel I/O.
- Guarantee deterministic, auditable row accounting where every removed row is attributed to an explicit ordered cleaning rule in `cleaning_summary.json`.
- Guarantee leak-free daily and weekly SKU-level time series with verified continuous period grids and non-overlapping chronological splits.
- Keep execution compatible with the existing `.venv` (`pandas 3.1.2`, `openpyxl 3.1.5`) without adding new dependencies.

**Non-Goals:**
- Lag/rolling feature engineering, calendar encodings, SKU filtering/top-N selection, or model training (deferred to subsequent feature/modeling capabilities).
- Customer-level RFM aggregation or imputation of missing `Customer ID` values.
- Price imputation on zero-demand periods (downstream feature engineering decides whether to forward-fill `avg_price`).

## Decisions

### 1. Output Storage Format: CSV over Parquet
- **Decision**: Persist processed datasets as UTF-8 CSV files (`daily_train.csv`, `daily_val.csv`, `daily_test.csv`, `weekly_train.csv`, `weekly_val.csv`, `weekly_test.csv`) with ISO-8601 `YYYY-MM-DD` dates, alongside `cleaning_summary.json`.
- **Rationale**: `pyarrow` and `fastparquet` are not installed in `.venv`; CSV requires zero additional dependencies, is directly inspectable for seminar paper verification, and loads cleanly via `pd.read_csv(..., parse_dates=["date"], dtype={"stock_code": str})`.
- **Alternative Considered**: Parquet (smaller and typed) — rejected for now to avoid introducing new binary dependencies into the project environment; can be added later as an optional output format if needed.

### 2. Ordered, Mutually Exclusive Cleaning Funnel for Exact Row Accounting
- **Decision**: Apply cleaning rules sequentially in a fixed, documented order so every dropped row is counted exactly once in `cleaning_summary.json`:
  1. Concatenate sheets (`Year 2009-2010`, `Year 2010-2011`) and validate required columns.
  2. Drop exact duplicate rows (`duplicates_removed`).
  3. Normalize `StockCode` (strip + uppercase; preserve nulls as missing) and parse `InvoiceDate` (`pd.to_datetime(..., errors="coerce")`).
  4. Drop rows with missing `InvoiceDate` (`missing_invoice_date_removed`) and missing/blank `StockCode` (`missing_stock_code_removed`).
  5. Drop cancelled invoices where `Invoice` (converted to stripped string) starts with `C`/`c` (`cancelled_invoices_removed`).
  6. Drop rows with `Quantity <= 0` or null (`non_positive_quantity_removed`) and `Price <= 0` or null (`non_positive_price_removed`).
  7. Drop rows whose normalized `StockCode` is in `NON_MERCHANDISE_STOCK_CODES` (`non_merchandise_removed`).
  8. Retain all remaining rows regardless of whether `Customer ID` is null (log `missing_customer_id_retained` for transparency).
  9. Compute `Revenue = Quantity * Price`.
  10. Evaluate configurable anomaly rule (`inspect`/`flag` vs `filter`).
- **Rationale**: Sequential accounting guarantees `raw_rows - sum(removed_counts) == cleaned_rows`, making the audit trail verifiable in tests and reproducible for the seminar paper.
- **Alternative Considered**: Bitmask counts evaluated independently — rejected as primary drop accounting because overlapping conditions (e.g., cancelled invoices also having negative `Quantity`) would not sum cleanly to total rows dropped.

### 3. Explicit Configurable Non-Merchandise Constant
- **Decision**: Define a module-level `frozenset[str]` constant `DEFAULT_NON_MERCHANDISE_STOCK_CODES` containing:
  `{"POST", "D", "M", "DOT", "BANK CHARGES", "ADJUST", "ADJUST2", "CRUK", "AMAZONFEE", "B", "C2", "PADS", "S", "TEST001", "TEST002"}`
  and allow callers (functions and CLI) to override or extend it.
- **Rationale**: Covers every code called out in the requirements (`POST`, `D`, `M`, `DOT`, `BANK CHARGES`, `ADJUST`, `CRUK`) plus well-known non-merchandise adjustment/fee/test entries documented in UCI Online Retail II literature. Keeping it an explicit constant makes domain exclusions auditable and easy to inspect.

### 4. Leak-Free Configurable Anomaly Handling
- **Decision**: Provide a configurable `AnomalyConfig` (dataclass) with:
  - `action`: `"flag"` (default: inspect and report anomalies without dropping valid wholesale orders) or `"filter"` (drop rows exceeding bounds).
  - `max_quantity`: static upper bound (default `10_000`, capturing known UCI Online Retail II bulk/clerical spikes like 74,215 and 80,995 units).
  - `max_price`: static upper bound (default `10_000.0`, capturing extreme non-merchandise/erroneous unit prices).
  - `iqr_multiplier`: optional diagnostic multiplier (e.g., `3.0` for extreme Tukey fence reporting) computed **only for reporting** or, if explicitly requested for filtering, computed strictly on the training date range before `val_start` so test/validation distributions never leak into cleaning decisions.
- **Rationale**: Static domain thresholds are 100% deterministic and zero-leakage; defaulting to `"flag"` preserves genuine B2B wholesale demand spikes while logging exact anomaly counts and thresholds in `cleaning_summary.json`, and switching to `--anomaly-action filter` enables immediate sensitivity experiments in the seminar paper.
- **Alternative Considered**: Computing global 99.9th percentile across the full 2-year dataset and dropping above it — rejected because full-dataset quantiles leak future validation/test distribution information into the training period.

### 5. Continuous Resampling & Risk #3 Prevention (Daily & Weekly)
- **Decision**:
  - **Daily frequency (`"D"`)**: Floor `InvoiceDate` to midnight (`dt.floor("D")`), aggregate per `(stock_code, date)`:
    - `total_quantity`: sum of `Quantity` (float/int, cast to `float` or numeric with exact `0` on empty days)
    - `total_revenue`: sum of `Revenue` (`float`)
    - `order_count`: count of unique `Invoice` (`nunique`, `int`)
    - `avg_price`: quantity-weighted unit price `total_revenue / total_quantity` when `total_quantity > 0`, else `NaN`
  - **Weekly frequency (`"W-MON"` period starts, i.e., Monday–Sunday ISO weeks labeled by week-start Monday)**: Map each transaction date `d` to its Monday week start `d - pd.to_timedelta(d.weekday(), unit="D")` (equivalently `dt.to_period("W-SUN").dt.start_time`, which is always Monday 00:00:00 and compatible across pandas 2.x/3.x without resample label edge cases).
  - **Explicit per-SKU continuous grid construction**: Instead of relying on `groupby().resample()` (which can silently drop trailing/leading boundaries, misalign group keys, or vary across pandas versions), construct for each `stock_code` its exact period range `pd.date_range(start=min_date, end=max_date, freq=grid_freq)` (`"D"` for daily, `"W-MON"` for weekly — where every `min_date` and `max_date` is already a Monday), reindex the aggregated SKU table onto that MultiIndex `(stock_code, date)`, and explicitly fill missing periods with `total_quantity = 0`, `total_revenue = 0.0`, `order_count = 0`, `avg_price = np.nan`.
  - **Post-resampling invariant check**: Assert that every SKU has `len(sku_dates) == expected_periods`, strictly monotonic step size (`1D` or `7D`), and zero duplicate `(stock_code, date)` pairs.
- **Rationale**: Constructing the explicit MultiIndex grid and verifying step sizes directly neutralizes Risk #3 (silent Pandas resampling misalignment) and ensures identical behavior in Pandas 3.1.2. Using `total_revenue / total_quantity` for `avg_price` gives the true transaction-weighted unit price, while leaving `avg_price` as `NaN` on zero-demand periods avoids injecting artificial `0.0` prices.
- **Alternative Considered**: Using global `[global_min_date, global_max_date]` for every SKU — rejected because ~4,000+ SKUs × 739 days creates ~3M rows with synthetic pre-launch and post-discontinuation zeros, contradicting the requirement to zero-fill "within each series span".

### 6. Leak-Free Chronological Split Alignment (Daily & Weekly)
- **Decision**:
  - Determine split cutoffs strictly from calendar dates (never random row sampling):
    - Support explicit `--val-start` and `--test-start` ISO dates, OR derive them deterministically from configurable `(train_ratio, val_ratio, test_ratio)` (default `(0.70, 0.15, 0.15)`) over the sorted unique daily calendar span `[global_min_day, global_max_day]`.
  - **Daily split**:
    - `train`: `date < val_start`
    - `val`: `val_start <= date < test_start`
    - `test`: `date >= test_start`
  - **Weekly split (preventing boundary straddling leakage)**:
    - A weekly bucket labeled by its Monday start `w` covers calendar days `[w, w + 6 days]`.
    - To guarantee zero partial-week leakage across `val_start` or `test_start`, align the effective weekly cutoffs to week boundaries — specifically, if `val_start` / `test_start` are computed from ratios or passed on non-Monday dates, snap the weekly split cutoff (or snap both daily and weekly cutoffs to Mondays when derived from ratios) OR assign weekly buckets using exact aligned Monday cutoffs `weekly_val_start` and `weekly_test_start` where **both** daily and weekly splits share Monday-aligned cutoffs by default when ratio-derived!
    - Specifically: when deriving cutoffs from ratios, snap `val_start` and `test_start` to the nearest Monday within the calendar span so that:
      - Every `train` week `[w, w+6]` ends on Sunday strictly before `val_start` (Monday).
      - Every `val` week `[w, w+6]` starts on or after `val_start` (Monday) and ends on Sunday strictly before `test_start` (Monday).
      - Every `test` week starts on or after `test_start` (Monday).
    - If a user supplies custom non-Monday `--val-start` / `--test-start` dates explicitly:
      - Daily splits use the exact supplied dates.
      - Weekly buckets are assigned strictly by week-end date (`week_end = week_start + 6 days`): `train` contains weeks with `week_end < val_start`, `val` contains remaining weeks with `week_end < test_start`, and `test` contains all remaining weeks. Assigning any straddling week to the later split guarantees `train` never includes a transaction on or after `val_start` and `val` never includes a transaction on or after `test_start`, while keeping every weekly row accounted for and maintaining `max(train.date) < min(val.date) <= max(val.date) < min(test.date)`.
    - When ratio-derived cutoffs are snapped to Mondays, there are zero straddling weeks and daily/weekly cutoffs match to the exact calendar day.
    - Record exact `train`, `val`, and `test` `min_date`, `max_date`, `row_count`, `unique_skus`, and cutoff dates for both daily and weekly splits in `cleaning_summary.json`.
- **Rationale**: Snapping ratio-derived cutoffs to Mondays gives identical, leak-free date boundaries for daily and weekly series; and assigning any user-supplied non-Monday boundary's straddling week to the later split strictly preserves the zero-future-leakage invariant (`max_tx_date(train) < val_start` and `max_tx_date(val) < test_start`).

### 7. Module Architecture (`src/data_prep.py`)
- **Decision**: Structure `src/data_prep.py` around small, independently testable functions plus a single orchestrator and `argparse` CLI:
  - `load_raw_transactions(excel_path, sheet_names=...) -> tuple[pd.DataFrame, dict]`
  - `deduplicate_transactions(df) -> tuple[pd.DataFrame, int]`
  - `clean_transactions(df, non_merchandise_codes=..., anomaly_config=...) -> tuple[pd.DataFrame, dict]`
  - `resample_sku_demand(df, freq="D") -> pd.DataFrame` (supports `"D"` and `"W"`)
  - `split_chronologically(df, val_start=None, test_start=None, ratios=(0.70, 0.15, 0.15), freq="D") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]`
  - `run_pipeline(...) -> dict`
  - `parse_args(argv=None)` + `main(argv=None)`
- **Rationale**: Pure DataFrame functions allow `tests/test_data_prep.py` to test every rule and invariant with tiny hand-calculated synthetic DataFrames in milliseconds without ever loading `data/raw/online_retail_II.xlsx`.

## Risks / Trade-offs

- **[Memory & runtime of reading 45.6 MB `.xlsx` via `openpyxl`]** → `pd.read_excel` on two large sheets (~1.06M rows total) takes ~60–120 seconds in pure Python `openpyxl`. Mitigation: Keep I/O isolated in `load_raw_transactions` so unit tests never touch Excel; set `dtype={"Invoice": str, "StockCode": str}` on load to avoid mixed-type inference overhead and preserve leading zeros or string codes.
- **[`StockCode` dtype corruption on Excel/CSV round-trip]** → Numeric-looking stock codes like `"85123A"` vs `"22423"` can be read as mixed `int`/`str` by Excel or CSV parsers. Mitigation: Explicitly cast `StockCode` and `Invoice` to string on ingestion before whitespace stripping/uppercasing, and document `dtype={"stock_code": str}` for downstream readers.
- **[Single-observation SKUs spanning only one period]** → A SKU sold on only one day/week has a 1-row continuous span and appears in only one chronological split (e.g., only `train` or only `test`). Mitigation: Document this explicitly as expected behavior of per-SKU span resampling; downstream forecasting/evaluation handles cold-start/filtering decisions separately rather than fabricating zeros outside a SKU's active life.
- **[Pandas 3.1.2 copy-on-write & offset alias strictness]** → Pandas 3.x enforces Copy-on-Write and stricter frequency aliases. Mitigation: Avoid chained assignment, use explicit `.copy()` at function boundaries, and compute week starts explicitly via `dt.to_period("W-SUN").dt.start_time` plus `"W-MON"` for `pd.date_range` (verified against `pandas 3.1.2` in tests).
