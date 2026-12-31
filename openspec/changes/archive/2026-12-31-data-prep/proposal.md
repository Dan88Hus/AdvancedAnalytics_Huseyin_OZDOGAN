# Proposal

## Why

The raw `data/raw/online_retail_II.xlsx` workbook (UCI Online Retail II, two sheets spanning 2009–2011) contains overlapping December 2010 transactions, cancelled invoices, non-positive quantities/prices, non-merchandise service codes, extreme anomalies, and irregular transaction timestamps. Without a deterministic, leak-free preparation pipeline that enforces continuous SKU-level time indices and strict chronological train/validation/test separation, downstream forecasting models risk silent Pandas resampling misalignment (Risk #3) and future data leakage.

## What Changes

- Introduce a modular `data-prep` pipeline (`src/data_prep.py` with a CLI entry point) that ingests `Year 2009-2010` and `Year 2010-2011` from `data/raw/online_retail_II.xlsx` and removes exact duplicate rows across the December 2010 sheet overlap.
- Apply explicit, auditable transaction cleaning rules: drop cancelled invoices (`Invoice` starting with `C`/`c`), drop rows with `Quantity <= 0`, `Price <= 0`, or missing `InvoiceDate`/`StockCode`, exclude configurable non-merchandise `StockCode` entries (e.g., `POST`, `D`, `M`, `DOT`, `BANK CHARGES`, `ADJUST`, `CRUK`), retain missing `Customer ID` rows to avoid underestimating product demand, normalize `StockCode` (strip + uppercase), parse `InvoiceDate` as datetime, compute `Revenue = Quantity * Price`, and apply a transparent, configurable anomaly inspection/filtering rule.
- Resample cleaned transactions into continuous, gap-free daily and weekly SKU-level demand series (`date`, `stock_code`, `total_quantity`, `total_revenue`, `avg_price`, `order_count`), explicitly zero-filling zero-demand periods within each SKU's span to prevent silent Pandas resampling index misalignment.
- Partition both daily and weekly SKU-level series strictly chronologically into `train`, `val`, and `test` splits by date with zero random shuffling and zero future leakage, writing processed datasets and a machine-readable audit report (`data/processed/cleaning_summary.json`) under `data/processed/`.
- Add a non-trivial unit test suite (`tests/test_data_prep.py`) verified against hand-calculated miniature synthetic DataFrames using `pytest.approx` without reading the raw 45 MB Excel file.

## Capabilities

### New Capabilities
- `data-prep`: End-to-end deterministic ingestion, deduplication, cleaning, anomaly reporting/filtering, continuous daily/weekly SKU-level resampling, leak-free chronological train/val/test splitting, and audit summary generation for retail transaction data.

### Modified Capabilities
<!-- None — this is the first capability introduced in the project. -->

## Impact

- **New Source Code**: `src/data_prep.py` (reusable functions + CLI entry point).
- **New Tests**: `tests/test_data_prep.py` (synthetic-fixture unit tests covering all rules and temporal invariants).
- **Generated Data Artifacts** (when executed): `data/processed/` containing daily and weekly `train`, `val`, and `test` datasets plus `data/processed/cleaning_summary.json`.
- **Dependencies**: Uses existing `.venv` packages (`pandas`, `numpy`, `openpyxl`, `pytest`); no new third-party dependencies required.
- **Downstream Consumers**: Establishes the canonical schema, continuous time-index guarantee, and chronological split boundaries consumed by feature engineering, baseline/ML forecasting, and evaluation modules.
