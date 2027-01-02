# Retail Demand Forecasting

End-to-end, zero-leakage SKU-level retail demand forecasting pipeline developed for the seminar thesis using a spec-driven **OpenSpec** workflow. The repository compares six classical statistical baselines (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`) against three global LightGBM models (`lgbm_tweedie`, `lgbm_l2`, `lgbm_l1`) using true recursive multi-step forecasting, train-only SKU segmentation (`ABC` and `intermittency`), zero-demand-safe evaluation (`RMSE`, `MAE`, `WAPE`, masked `MAPE`), and reproducible publication-ready reporting.

## Dataset Overview

- **Source:** Public UCI Machine Learning Repository **Online Retail II** dataset stored locally at `data/raw/online_retail_II.xlsx` (two worksheets: `Year 2009-2010` with `525,461` rows and `Year 2010-2011` with `541,910` rows).
- **Cleaning Audit (`data/processed/cleaning_summary.json`):**
  - `1,067,371` raw rows -> `1,003,417` cleaned merchandise rows across `4,731` unique SKUs (`63,954` rows removed: `34,335` exact duplicates across the Dec 2010 sheet overlap, `19,104` cancelled invoices, `3,393` non-positive quantities, `2,626` non-positive prices, `4,496` non-merchandise service codes such as `POST`, `DOT`, `M`, `D`, `BANK CHARGES`, `ADJUST`, `CRUK`).
  - `226,838` valid guest-checkout rows with missing `Customer ID` are retained so total product demand is not underestimated.
  - `7` extreme quantity transactions (`> 10,000` units) are flagged (`action = "flag"`) without dropping rows or leaking future split statistics.
- **Chronological 70 / 15 / 15 Monday-Aligned Splits (Zero Shuffling):**
  - **Weekly (`323,834` total rows):** `train` `2009-11-30`..`2011-04-25` (`229,914` rows, `4,223` SKUs); `val` `2011-05-02`..`2011-08-15` (`47,954` rows, `3,207` SKUs); `test` `2011-08-22`..`2011-12-05` (`45,966` rows, `3,206` SKUs).
  - **Daily (`2,241,414` total rows):** `train` `2009-12-01`..`2011-05-01` (`1,595,960` rows); `val` `2011-05-02`..`2011-08-21` (`334,094` rows); `test` `2011-08-22`..`2011-12-09` (`311,360` rows).

## Repository Layout

```text
.
├── AGENTS.md                   # Consolidated project workflow and zero-leakage guardrails
├── README.md                   # Project overview and reproduction instructions
├── requirements.txt            # Pinned direct dependencies (Python 3.14.10)
├── opencode.json               # Intentionally empty placeholder (OpenCode was not used)
├── data/
│   ├── raw/                    # online_retail_II.xlsx
│   └── processed/              # {daily,weekly}_{train,val,test}.csv + cleaning_summary.json
├── src/
│   ├── data_prep.py            # Ingestion, deduplication, cleaning, resampling, splitting
│   ├── evaluation.py           # Zero-demand-safe metrics, train-only segmentation, model comparison
│   ├── baseline_models.py      # 6 classical baselines, fallback cascade, MA validation tuning
│   ├── features.py             # Strictly causal calendar, lag, rolling, intermittency, SKU features
│   ├── advanced_models.py      # Global LightGBM (Tweedie/L2/L1), recursive rollout, val tuning
│   └── reporting.py            # Locked train_val test eval, 9-model alignment, figures/tables/manifest
├── tests/                      # 81 synthetic unit & integration tests (never reads raw 45 MB workbook)
├── results/
│   ├── baselines/              # Classical baseline val & test forecasts, metrics, metadata
│   ├── advanced/               # LightGBM val & test forecasts, combined leaderboards, feature importance
│   └── reports/                # fig1–fig5 (.png), table1–table3 (.csv/.md/.tex), report_summary.md, report_manifest.json
├── openspec/
│   ├── config.yaml             # OpenSpec spec-driven configuration
│   ├── specs/                  # 5 validated specifications (data-prep..reporting)
│   └── changes/archive/        # 5 archived change proposals, designs, delta specs, and task lists
└── docs/
    ├── control-log.md          # Human review, verification, and intervention log (CL-01..CL-12)
    ├── traceability.md         # Requirement- and scenario-level spec-to-test matrix
    ├── ai-declaration.md       # AI-assistance disclosure, data protection, and session archive note
    └── sessions/               # Folder for exported agent session logs (currently empty; see ai-declaration.md)
```

## Environment Setup & Verification

Tested with **Python 3.14.10** on Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Run the full test suite (strict warning-as-error mode) and OpenSpec specification validator:

```bash
.venv/bin/pytest -q
.venv/bin/pytest -v -W error
openspec validate --all --strict
```

## Reproducing the Five Capabilities

1. **Data Preparation (`data-prep`)** — builds `data/processed/{daily,weekly}_{train,val,test}.csv` and `cleaning_summary.json`:
   ```bash
   .venv/bin/python -m src.data_prep \
     --input data/raw/online_retail_II.xlsx \
     --output-dir data/processed \
     --anomaly-action flag
   ```
2. **Evaluation Library (`evaluation`)** — pure Python library (`src/evaluation.py`, no standalone CLI entry point) imported by `src.baseline_models`, `src.advanced_models`, and `src.reporting`; verified directly via:
   ```bash
   .venv/bin/pytest tests/test_evaluation.py -v -W error
   ```
3. **Classical Baselines (`baseline-models`)** — tunes `moving_average` window strictly on `train -> val` and exports validation forecasts, metrics, and RFC 8259 metadata:
   ```bash
   .venv/bin/python -m src.baseline_models \
     --data-dir data/processed \
     --output-dir results/baselines \
     --granularity weekly \
     --eval-split val
   ```
4. **Global LightGBM Models (`advanced-models`)** — builds strictly causal features (`src/features.py`), tunes `lgbm_tweedie`, `lgbm_l2`, and `lgbm_l1` via recursive rollout on `train -> val`, and exports combined baseline + ML validation comparisons:
   ```bash
   .venv/bin/python -m src.advanced_models \
     --data-dir data/processed \
     --output-dir results/advanced \
     --baselines-dir results/baselines \
     --granularity weekly \
     --eval-split val \
     --seed 42
   ```
5. **Locked Test Evaluation & Reporting (`reporting`)** — extracts `val`-locked hyperparameters, refits all 9 models on `train + val` (`test_fit_mode=train_val`) with zero test tuning, verifies 9-model alignment, and generates all 5 PNG figures (`300` DPI), 3 tables (`.csv`/`.md`/`.tex`), `report_summary.md`, and SHA-256 `report_manifest.json`:
   ```bash
   .venv/bin/python -m src.reporting \
     --data-dir data/processed \
     --baselines-dir results/baselines \
     --advanced-dir results/advanced \
     --output-dir results/reports \
     --granularity weekly \
     --run-test-eval \
     --dpi 300
   ```
   *(Omit `--run-test-eval` to regenerate figures, tables, summary, and manifest from existing persisted `test` artifacts.)*

## Coding Agent Note

This repository was developed using **Google Antigravity** as the coding agent alongside **OpenSpec** (`openspec/config.yaml`) and external chat-based design/review sessions—not OpenCode. Accordingly, the initial empty placeholder `opencode.json` was never used and is intentionally left untouched (0 bytes); see [docs/ai-declaration.md](docs/ai-declaration.md) for full tool disclosure.
