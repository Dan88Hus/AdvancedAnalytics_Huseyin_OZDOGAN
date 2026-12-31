# data-prep Specification

## Purpose

Transforms raw multi-sheet retail transaction workbooks into cleaned, continuously indexed daily and weekly SKU-level demand time series partitioned into leak-free chronological train, validation, and test datasets with a machine-readable cleaning audit summary.

## Requirements

### Requirement: Multi-sheet workbook ingestion and exact deduplication
The system MUST load and concatenate the `Year 2009-2010` and `Year 2010-2011` sheets from the input Excel workbook, validate the presence of all required columns (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`), and drop exact duplicate rows across the concatenated table.

#### Scenario: Overlapping rows across sheets are deduplicated
- **WHEN** the two input sheets contain identical transaction rows from the December 2010 overlap period
- **THEN** the system concatenates both sheets, retains one copy of each exact duplicate row, and records the count of removed duplicate rows in the summary report

#### Scenario: Missing required column or sheet fails fast
- **WHEN** the input workbook is missing an expected sheet or any required column
- **THEN** the system raises a descriptive validation error without writing partial outputs

### Requirement: Cancelled invoice removal
The system MUST remove all transaction rows whose `Invoice` identifier begins with `C` or `c` (ignoring leading whitespace).

#### Scenario: Uppercase and lowercase cancellation invoices are excluded
- **WHEN** input transactions include invoices such as `C536379`, `c536380`, and ` C536381` alongside regular numeric invoices
- **THEN** all cancellation rows are removed, regular invoices are preserved, and the removed cancellation count is recorded in the summary report

### Requirement: Invalid value and missing key filtering
The system MUST remove rows with `Quantity <= 0`, `Price <= 0`, missing or unparseable `InvoiceDate`, or missing/blank `StockCode`.

#### Scenario: Non-positive quantities and prices are removed
- **WHEN** input transactions contain rows with `Quantity <= 0` or `Price <= 0`
- **THEN** those rows are excluded and counted per rule in the summary report

#### Scenario: Missing timestamps or stock codes are removed
- **WHEN** input transactions contain rows with null/unparseable `InvoiceDate` or null/whitespace-only `StockCode`
- **THEN** those rows are excluded and counted per rule in the summary report

### Requirement: Configurable non-merchandise stock code exclusion
The system MUST exclude transactions whose normalized `StockCode` belongs to an explicit, configurable set of non-merchandise/service codes, including at minimum `POST`, `D`, `M`, `DOT`, `BANK CHARGES`, `ADJUST`, and `CRUK`.

#### Scenario: Default non-merchandise service codes are excluded
- **WHEN** input transactions include service rows such as `post`, ` DOT `, `BANK CHARGES`, `ADJUST`, `M`, `D`, or `CRUK` alongside merchandise SKUs
- **THEN** all configured non-merchandise rows are removed, merchandise rows remain, and the count of excluded non-merchandise rows is recorded

#### Scenario: Custom non-merchandise set overrides defaults
- **WHEN** a caller supplies a custom set of excluded stock codes
- **THEN** the system filters transactions against the supplied set rather than the default constant

### Requirement: Missing customer identifier retention
The system MUST retain valid merchandise transactions whose `Customer ID` is missing so total product demand is not underestimated.

#### Scenario: Guest checkout transactions are preserved
- **WHEN** a valid merchandise row has a null `Customer ID`
- **THEN** the row is retained through cleaning and contributes its quantity, revenue, and order count to downstream demand aggregates

### Requirement: Field normalization and revenue derivation
The system MUST normalize `StockCode` by stripping surrounding whitespace and converting to uppercase, parse `InvoiceDate` into datetime values, and compute `Revenue = Quantity * Price` for every retained transaction.

#### Scenario: Mixed-case padded stock codes collapse into one SKU
- **WHEN** transactions contain `StockCode` values `" 85123a "` and `"85123A"` with `Quantity = 3` and `Price = 2.50`
- **THEN** both normalize to `"85123A"`, `InvoiceDate` is stored as a datetime, and `Revenue` equals `7.50`

### Requirement: Configurable anomaly inspection and filtering
The system MUST evaluate cleaned transactions against a transparent, configurable anomaly rule (supporting inspection/flagging without dropping rows as well as optional filtering) and MUST record the anomaly rule parameters and detected/removed anomaly counts in the summary report without using future split statistics.

#### Scenario: Anomaly inspection mode flags without dropping rows
- **WHEN** the anomaly action is configured to inspect/flag and a transaction exceeds the configured anomaly threshold
- **THEN** the transaction is counted in the summary report's anomaly metrics while remaining in the cleaned transaction set

#### Scenario: Anomaly filter mode removes rows exceeding configured bounds
- **WHEN** the anomaly action is configured to filter and a transaction exceeds the configured static upper bound for quantity or price
- **THEN** the anomalous row is removed prior to resampling and the exact removed anomaly count and threshold values are recorded in the summary report

### Requirement: Continuous daily and weekly SKU-level resampling
The system MUST aggregate cleaned transactions into both daily and weekly SKU-level demand tables with schema `date`, `stock_code`, `total_quantity`, `total_revenue`, `avg_price`, and `order_count`, enforcing a gap-free, uniformly aligned period index from each SKU's first active period through its last active period with explicit zero-filling for zero-demand periods.

#### Scenario: Daily resampling zero-fills inactive days within each SKU span
- **WHEN** a SKU has sales on `2010-01-01` and `2010-01-04` and no sales on `2010-01-02` or `2010-01-03`
- **THEN** the daily output contains all four consecutive dates for that SKU with `total_quantity = 0`, `total_revenue = 0.0`, `order_count = 0`, and null `avg_price` on the inactive days

#### Scenario: Weekly resampling aligns to a uniform week grid and aggregates accurately
- **WHEN** a SKU has two invoices in week 1, no sales in week 2, and one invoice in week 3
- **THEN** the weekly output contains three consecutive aligned week timestamps with exact summed `total_quantity`, summed `total_revenue`, weighted `avg_price = total_revenue / total_quantity`, distinct invoice `order_count` on active weeks, and explicit zero demand (`total_quantity = 0`, `total_revenue = 0.0`, `order_count = 0`, null `avg_price`) on week 2

#### Scenario: Independent SKU spans prevent index misalignment across SKUs
- **WHEN** SKU A is active from `2010-01-01` to `2010-01-05` and SKU B is active from `2010-01-03` to `2010-01-07`
- **THEN** each SKU has an exact contiguous sequence of dates spanning only its own `[min_date, max_date]` window with no missing periods or duplicate `(stock_code, date)` pairs

### Requirement: Leak-free chronological train, validation, and test splitting
The system MUST partition both daily and weekly SKU-level tables strictly chronologically by `date` into `train`, `val`, and `test` subsets with zero random shuffling and strict temporal separation (`max(train.date) < min(val.date)` and `max(val.date) < min(test.date)`).

#### Scenario: Daily chronological split maintains strict date ordering
- **WHEN** a continuous daily SKU demand table is split into `train`, `val`, and `test`
- **THEN** every `train` date is strictly earlier than every `val` date, every `val` date is strictly earlier than every `test` date, and the union of the three splits equals the full dataset with zero overlap or dropped rows

#### Scenario: Weekly chronological split prevents partial-week future leakage
- **WHEN** weekly demand buckets are partitioned into `train`, `val`, and `test`
- **THEN** every weekly bucket assigned to `train` contains only transactions occurring strictly before the earliest transaction date covered by `val`, and every bucket in `val` contains only transactions occurring strictly before the earliest transaction date covered by `test`

### Requirement: Processed output persistence and cleaning summary report
The system MUST write the daily and weekly `train`, `val`, and `test` datasets and `cleaning_summary.json` under the configured output directory (default `data/processed/`), where `cleaning_summary.json` reports raw input row counts, rows removed per cleaning rule, anomaly rule settings and counts, retained transaction/SKU counts, and exact `train`/`val`/`test` date boundaries and row counts for both daily and weekly outputs.

#### Scenario: Full pipeline execution produces all split files and summary JSON
- **WHEN** the preparation pipeline runs end-to-end on valid transaction data
- **THEN** the output directory contains `daily_train.csv`, `daily_val.csv`, `daily_test.csv`, `weekly_train.csv`, `weekly_val.csv`, `weekly_test.csv`, and valid JSON at `cleaning_summary.json` containing all required audit fields

### Requirement: CLI execution entry point
The system MUST provide a command-line interface in `src/data_prep.py` that executes the end-to-end preparation pipeline with configurable input file path, output directory, split boundaries or ratios, and anomaly handling options.

#### Scenario: CLI runs with default project paths
- **WHEN** a user invokes the module from the command line without overrides
- **THEN** it reads `data/raw/online_retail_II.xlsx` and writes all processed split files and `cleaning_summary.json` into `data/processed/`
