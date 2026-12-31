"""Unit tests for src.data_prep using miniature synthetic DataFrames.

These tests verify ingestion, deduplication, cleaning rules, anomaly handling,
continuous daily/weekly resampling alignment, and leak-free chronological
splitting without ever reading data/raw/online_retail_II.xlsx.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (
    DEFAULT_SHEETS,
    OUTPUT_COLUMNS,
    REQUIRED_COLUMNS,
    AnomalyConfig,
    clean_transactions,
    deduplicate_transactions,
    load_raw_transactions,
    main,
    resample_sku_demand,
    run_pipeline,
    split_chronologically,
)


def _make_tx_row(**overrides: object) -> dict[str, object]:
    """Build a single valid raw transaction row with optional field overrides."""
    row: dict[str, object] = {
        "Invoice": "536365",
        "StockCode": "85123A",
        "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
        "Quantity": 6,
        "InvoiceDate": pd.Timestamp("2010-12-01 08:26:00"),
        "Price": 2.55,
        "Customer ID": 17850.0,
        "Country": "United Kingdom",
    }
    row.update(overrides)
    return row


def _write_synthetic_workbook(
    path: Path,
    sheets: dict[str, pd.DataFrame],
) -> Path:
    """Write a tiny synthetic multi-sheet workbook using openpyxl."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return path


def test_ingest_and_dedup_concatenates_sheets_and_handles_dec_2010_overlap(
    tmp_path: Path,
) -> None:
    overlap_row = _make_tx_row(
        Invoice="536365",
        StockCode="85123A",
        Quantity=6,
        InvoiceDate=pd.Timestamp("2010-12-01 08:26:00"),
        Price=2.55,
    )
    sheet1_df = pd.DataFrame(
        [
            _make_tx_row(
                Invoice="489434",
                StockCode="85048",
                Quantity=12,
                InvoiceDate=pd.Timestamp("2009-12-01 07:45:00"),
                Price=6.95,
            ),
            overlap_row,
            # Genuine missing values must survive Excel read as <NA>, never "nan".
            _make_tx_row(
                Invoice=None,
                StockCode=None,
                Quantity=2,
                InvoiceDate=pd.Timestamp("2010-05-01 10:00:00"),
                Price=1.50,
            ),
        ]
    )
    sheet2_df = pd.DataFrame(
        [
            overlap_row,
            _make_tx_row(
                Invoice="540000",
                StockCode="22423",
                Quantity=4,
                InvoiceDate=pd.Timestamp("2011-01-04 10:00:00"),
                Price=12.75,
            ),
        ]
    )

    wb_path = _write_synthetic_workbook(
        tmp_path / "synthetic_retail.xlsx",
        {
            DEFAULT_SHEETS[0]: sheet1_df,
            DEFAULT_SHEETS[1]: sheet2_df,
        },
    )

    raw_df, stats = load_raw_transactions(wb_path)
    assert stats["raw_rows"] == 5
    assert stats["sheet_row_counts"] == {
        "Year 2009-2010": 3,
        "Year 2010-2011": 2,
    }
    assert list(raw_df.columns) == list(REQUIRED_COLUMNS)
    # Missing Invoice/StockCode must remain genuine NA, never stringified.
    assert pd.isna(raw_df.loc[2, "Invoice"])
    assert pd.isna(raw_df.loc[2, "StockCode"])

    deduped_df, removed = deduplicate_transactions(raw_df)
    assert removed == 1
    assert len(deduped_df) == 4


def test_ingest_missing_sheet_fails_fast(tmp_path: Path) -> None:
    only_one_sheet = pd.DataFrame([_make_tx_row()])
    wb_path = _write_synthetic_workbook(
        tmp_path / "missing_sheet.xlsx",
        {"Year 2009-2010": only_one_sheet},
    )

    with pytest.raises(ValueError, match="Missing required sheet"):
        load_raw_transactions(wb_path)


def test_ingest_missing_required_column_fails_fast(tmp_path: Path) -> None:
    bad_df = pd.DataFrame([_make_tx_row()]).drop(columns=["Price"])
    good_df = pd.DataFrame([_make_tx_row()])
    wb_path = _write_synthetic_workbook(
        tmp_path / "missing_col.xlsx",
        {
            DEFAULT_SHEETS[0]: bad_df,
            DEFAULT_SHEETS[1]: good_df,
        },
    )

    with pytest.raises(ValueError, match="Missing required column"):
        load_raw_transactions(wb_path)


def test_dedup_exact_duplicates_keeps_distinct_rows() -> None:
    row_a = _make_tx_row(Invoice="500001", StockCode="10001", Quantity=5, Price=2.0)
    row_b = _make_tx_row(Invoice="500001", StockCode="10001", Quantity=6, Price=2.0)
    df = pd.DataFrame([row_a, row_a, row_b])

    deduped, removed = deduplicate_transactions(df)
    assert removed == 1
    assert len(deduped) == 2
    assert deduped["Quantity"].tolist() == [5, 6]


def test_anomaly_config_validation() -> None:
    cfg = AnomalyConfig()
    assert cfg.action == "flag"
    with pytest.raises(ValueError, match="Invalid anomaly action"):
        AnomalyConfig(action="drop")
    with pytest.raises(ValueError, match="max_quantity"):
        AnomalyConfig(max_quantity=0)
    with pytest.raises(ValueError, match="max_price"):
        AnomalyConfig(max_price=-1.0)


def test_clean_transactions_applies_all_rules_and_preserves_null_safety() -> None:
    rows = [
        # Valid row with padded lowercase stock code
        _make_tx_row(
            Invoice="500001",
            StockCode=" 85123a ",
            Quantity=3,
            Price=2.50,
            InvoiceDate="2010-01-04 09:00:00",
            **{"Customer ID": 12345.0},
        ),
        # Valid row with missing Customer ID (MUST be retained)
        _make_tx_row(
            Invoice="500002",
            StockCode="85123A",
            Quantity=4,
            Price=2.50,
            InvoiceDate="2010-01-04 11:00:00",
            **{"Customer ID": np.nan},
        ),
        # Cancelled invoices: uppercase, lowercase, leading whitespace
        _make_tx_row(Invoice="C500003", StockCode="85123A", Quantity=-2, Price=2.50),
        _make_tx_row(Invoice="c500004", StockCode="85123A", Quantity=2, Price=2.50),
        _make_tx_row(Invoice=" C500005", StockCode="85123A", Quantity=1, Price=2.50),
        # Non-positive Quantity (0 and negative on non-cancelled invoice)
        _make_tx_row(Invoice="500006", StockCode="85123A", Quantity=0, Price=2.50),
        _make_tx_row(Invoice="500007", StockCode="85123A", Quantity=-5, Price=2.50),
        # Non-positive Price (0 and negative)
        _make_tx_row(Invoice="500008", StockCode="85123A", Quantity=2, Price=0.0),
        _make_tx_row(Invoice="500009", StockCode="85123A", Quantity=2, Price=-1.25),
        # Missing / unparseable InvoiceDate
        _make_tx_row(Invoice="500010", StockCode="85123A", InvoiceDate=None),
        _make_tx_row(Invoice="500011", StockCode="85123A", InvoiceDate="not-a-date"),
        # Missing / blank StockCode (None, np.nan, whitespace) — must never become "NAN"/"NONE"
        _make_tx_row(Invoice="500012", StockCode=None),
        _make_tx_row(Invoice="500013", StockCode=np.nan),
        _make_tx_row(Invoice="500014", StockCode="   "),
        # Non-merchandise service codes (mixed case + whitespace)
        _make_tx_row(Invoice="500015", StockCode=" post "),
        _make_tx_row(Invoice="500016", StockCode="DOT"),
        _make_tx_row(Invoice="500017", StockCode="bank charges"),
        _make_tx_row(Invoice="500018", StockCode="ADJUST"),
        _make_tx_row(Invoice="500019", StockCode="M"),
        _make_tx_row(Invoice="500020", StockCode="D"),
        _make_tx_row(Invoice="500021", StockCode="CRUK"),
        # Missing Invoice on otherwise valid merchandise row must remain <NA>, not "nan"/"None"
        _make_tx_row(
            Invoice=None,
            StockCode="22423",
            Quantity=2,
            Price=10.00,
            InvoiceDate="2010-01-05 14:00:00",
        ),
    ]
    raw = pd.DataFrame(rows)

    cleaned, stats = clean_transactions(raw)
    removed = stats["rows_removed_by_rule"]

    assert stats["input_rows_after_dedup"] == 22
    assert removed["missing_invoice_date_removed"] == 2
    assert removed["missing_stock_code_removed"] == 3
    assert removed["cancelled_invoices_removed"] == 3
    assert removed["non_positive_quantity_removed"] == 2
    assert removed["non_positive_price_removed"] == 2
    assert removed["non_merchandise_removed"] == 7
    assert removed["anomalies_removed"] == 0
    assert stats["cleaned_rows"] == 3
    assert stats["input_rows_after_dedup"] - sum(removed.values()) == stats["cleaned_rows"]
    assert stats["missing_customer_id_retained"] == 1

    # Check normalization, datetime parsing, Revenue calculation, and null safety
    assert cleaned["StockCode"].tolist() == ["85123A", "85123A", "22423"]
    assert not cleaned["StockCode"].isin(["NAN", "NONE"]).any()
    assert pd.isna(cleaned.loc[2, "Invoice"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["InvoiceDate"])
    assert cleaned["Revenue"].tolist() == pytest.approx([7.50, 10.00, 20.00])


def test_clean_transactions_custom_non_merchandise_override() -> None:
    df = pd.DataFrame(
        [
            _make_tx_row(Invoice="500100", StockCode="POST", Quantity=1, Price=5.0),
            _make_tx_row(Invoice="500101", StockCode="custom_fee", Quantity=1, Price=5.0),
            _make_tx_row(Invoice="500102", StockCode="85123A", Quantity=2, Price=3.0),
        ]
    )

    cleaned, stats = clean_transactions(df, non_merchandise_codes={"CUSTOM_FEE"})
    assert stats["rows_removed_by_rule"]["non_merchandise_removed"] == 1
    assert cleaned["StockCode"].tolist() == ["POST", "85123A"]


def test_clean_transactions_anomaly_flag_vs_filter() -> None:
    df = pd.DataFrame(
        [
            _make_tx_row(Invoice="500200", StockCode="85123A", Quantity=10, Price=2.0),
            _make_tx_row(Invoice="500201", StockCode="85123A", Quantity=500, Price=2.0),
            _make_tx_row(Invoice="500202", StockCode="85123A", Quantity=2, Price=250.0),
        ]
    )

    flag_cfg = AnomalyConfig(action="flag", max_quantity=100.0, max_price=100.0)
    flagged, flag_stats = clean_transactions(df, anomaly_config=flag_cfg)
    assert len(flagged) == 3
    assert flag_stats["anomaly_report"]["detected_total"] == 2
    assert flag_stats["anomaly_report"]["detected_quantity"] == 1
    assert flag_stats["anomaly_report"]["detected_price"] == 1
    assert flag_stats["anomaly_report"]["removed"] == 0
    assert flag_stats["rows_removed_by_rule"]["anomalies_removed"] == 0

    filter_cfg = AnomalyConfig(action="filter", max_quantity=100.0, max_price=100.0)
    filtered, filter_stats = clean_transactions(df, anomaly_config=filter_cfg)
    assert len(filtered) == 1
    assert filtered["Invoice"].tolist() == ["500200"]
    assert filter_stats["anomaly_report"]["detected_total"] == 2
    assert filter_stats["anomaly_report"]["removed"] == 2
    assert filter_stats["rows_removed_by_rule"]["anomalies_removed"] == 2


def test_resample_daily_zero_fills_gaps_and_respects_independent_sku_spans() -> None:
    # SKU_A active Jan 1 (2 invoices) and Jan 4 (1 invoice) -> 4 contiguous days
    # SKU_B active Jan 3 and Jan 5 -> 3 contiguous days (independent span)
    raw = pd.DataFrame(
        [
            _make_tx_row(
                Invoice="600001",
                StockCode="SKU_A",
                Quantity=2,
                Price=10.0,
                InvoiceDate="2010-01-01 09:00:00",
            ),
            _make_tx_row(
                Invoice="600002",
                StockCode="SKU_A",
                Quantity=3,
                Price=20.0,
                InvoiceDate="2010-01-01 15:30:00",
            ),
            # Same invoice 600002 on same day -> order_count stays 2, not 3
            _make_tx_row(
                Invoice="600002",
                StockCode="SKU_A",
                Quantity=5,
                Price=20.0,
                InvoiceDate="2010-01-01 15:31:00",
            ),
            _make_tx_row(
                Invoice="600003",
                StockCode="SKU_A",
                Quantity=4,
                Price=5.0,
                InvoiceDate="2010-01-04 10:00:00",
            ),
            _make_tx_row(
                Invoice="600004",
                StockCode="SKU_B",
                Quantity=1,
                Price=12.5,
                InvoiceDate="2010-01-03 11:00:00",
            ),
            _make_tx_row(
                Invoice="600005",
                StockCode="SKU_B",
                Quantity=3,
                Price=12.5,
                InvoiceDate="2010-01-05 16:00:00",
            ),
        ]
    )
    cleaned, _ = clean_transactions(raw)
    daily = resample_sku_demand(cleaned, freq="D")

    assert list(daily.columns) == list(OUTPUT_COLUMNS)
    assert len(daily) == 7  # 4 days for SKU_A + 3 days for SKU_B

    sku_a = daily[daily["stock_code"] == "SKU_A"].reset_index(drop=True)
    assert sku_a["date"].tolist() == list(pd.date_range("2010-01-01", "2010-01-04", freq="D"))
    # Jan 1: qty = 2 + 3 + 5 = 10, rev = 20 + 60 + 100 = 180, weighted avg_price = 18.0, orders = 2
    assert sku_a["total_quantity"].tolist() == pytest.approx([10.0, 0.0, 0.0, 4.0])
    assert sku_a["total_revenue"].tolist() == pytest.approx([180.0, 0.0, 0.0, 20.0])
    assert sku_a["order_count"].tolist() == [2, 0, 0, 1]
    assert sku_a.loc[0, "avg_price"] == pytest.approx(18.0)
    assert pd.isna(sku_a.loc[1, "avg_price"])
    assert pd.isna(sku_a.loc[2, "avg_price"])
    assert sku_a.loc[3, "avg_price"] == pytest.approx(5.0)

    sku_b = daily[daily["stock_code"] == "SKU_B"].reset_index(drop=True)
    assert sku_b["date"].tolist() == list(pd.date_range("2010-01-03", "2010-01-05", freq="D"))
    assert sku_b["total_quantity"].tolist() == pytest.approx([1.0, 0.0, 3.0])
    assert sku_b["total_revenue"].tolist() == pytest.approx([12.5, 0.0, 37.5])
    assert sku_b["order_count"].tolist() == [1, 0, 1]
    assert pd.isna(sku_b.loc[1, "avg_price"])


def test_resample_weekly_aligns_to_mondays_and_zero_fills_empty_weeks() -> None:
    # Week 1 (Mon 2010-01-04 .. Sun 2010-01-10): two invoices (Wed Jan 6 & Sun Jan 10)
    # Week 2 (Mon 2010-01-11 .. Sun 2010-01-17): zero demand
    # Week 3 (Mon 2010-01-18 .. Sun 2010-01-24): one invoice (Tue Jan 19)
    raw = pd.DataFrame(
        [
            _make_tx_row(
                Invoice="700001",
                StockCode="SKU_W",
                Quantity=2,
                Price=10.0,
                InvoiceDate="2010-01-06 10:00:00",  # Wednesday
            ),
            _make_tx_row(
                Invoice="700002",
                StockCode="SKU_W",
                Quantity=6,
                Price=14.0,
                InvoiceDate="2010-01-10 18:00:00",  # Sunday -> still Week 1 (Mon 2010-01-04)
            ),
            _make_tx_row(
                Invoice="700003",
                StockCode="SKU_W",
                Quantity=5,
                Price=8.0,
                InvoiceDate="2010-01-19 08:00:00",  # Tuesday -> Week 3 (Mon 2010-01-18)
            ),
        ]
    )
    cleaned, _ = clean_transactions(raw)
    weekly = resample_sku_demand(cleaned, freq="W")

    expected_mondays = [
        pd.Timestamp("2010-01-04"),
        pd.Timestamp("2010-01-11"),
        pd.Timestamp("2010-01-18"),
    ]
    assert weekly["date"].tolist() == expected_mondays
    assert all(ts.day_of_week == 0 for ts in weekly["date"])
    # Week 1: qty = 8, rev = 20 + 84 = 104, avg_price = 104 / 8 = 13.0, orders = 2
    assert weekly["total_quantity"].tolist() == pytest.approx([8.0, 0.0, 5.0])
    assert weekly["total_revenue"].tolist() == pytest.approx([104.0, 0.0, 40.0])
    assert weekly["order_count"].tolist() == [2, 0, 1]
    assert weekly.loc[0, "avg_price"] == pytest.approx(13.0)
    assert pd.isna(weekly.loc[1, "avg_price"])
    assert weekly.loc[2, "avg_price"] == pytest.approx(8.0)


def test_resample_invalid_freq_raises() -> None:
    raw = pd.DataFrame([_make_tx_row()])
    cleaned, _ = clean_transactions(raw)
    with pytest.raises(ValueError, match="Unsupported freq"):
        resample_sku_demand(cleaned, freq="M")


def test_split_chronologically_daily_strict_ordering_and_row_conservation() -> None:
    dates = pd.date_range("2010-01-04", periods=28, freq="D")  # 4 full Mon-Sun weeks
    daily = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "stock_code": ["SKU_1"] * len(dates) + ["SKU_2"] * len(dates),
            "total_quantity": [1.0] * (2 * len(dates)),
            "total_revenue": [5.0] * (2 * len(dates)),
            "avg_price": [5.0] * (2 * len(dates)),
            "order_count": [1] * (2 * len(dates)),
        }
    )

    train, val, test, meta = split_chronologically(
        daily,
        val_start="2010-01-18",
        test_start="2010-01-25",
        freq="D",
    )

    assert len(train) + len(val) + len(test) == len(daily)
    assert train["date"].max() == pd.Timestamp("2010-01-17")
    assert val["date"].min() == pd.Timestamp("2010-01-18")
    assert val["date"].max() == pd.Timestamp("2010-01-24")
    assert test["date"].min() == pd.Timestamp("2010-01-25")
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
    assert meta["train"]["row_count"] == 28  # 14 days * 2 SKUs
    assert meta["val"]["row_count"] == 14  # 7 days * 2 SKUs
    assert meta["test"]["row_count"] == 14  # 7 days * 2 SKUs


def test_split_chronologically_weekly_prevents_partial_week_future_leakage() -> None:
    # 6 consecutive Monday-start weeks:
    # W0: Jan 04..Jan 10, W1: Jan 11..Jan 17, W2: Jan 18..Jan 24,
    # W3: Jan 25..Jan 31, W4: Feb 01..Feb 07, W5: Feb 08..Feb 14
    mondays = pd.date_range("2010-01-04", periods=6, freq="W-MON")
    weekly = pd.DataFrame(
        {
            "date": mondays,
            "stock_code": ["SKU_W"] * len(mondays),
            "total_quantity": [10.0] * len(mondays),
            "total_revenue": [50.0] * len(mondays),
            "avg_price": [5.0] * len(mondays),
            "order_count": [2] * len(mondays),
        }
    )

    # Non-Monday cutoffs: Wed Jan 20 (inside W2: Jan 18..24) and Thu Feb 04 (inside W4: Feb 01..07)
    train, val, test, _ = split_chronologically(
        weekly,
        val_start="2010-01-20",
        test_start="2010-02-04",
        freq="W",
    )

    # W2 ends Jan 24 >= Jan 20, so it MUST NOT leak into train (goes to val).
    # W4 ends Feb 07 >= Feb 04, so it MUST NOT leak into val (goes to test).
    assert train["date"].tolist() == [pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-11")]
    assert val["date"].tolist() == [pd.Timestamp("2010-01-18"), pd.Timestamp("2010-01-25")]
    assert test["date"].tolist() == [pd.Timestamp("2010-02-01"), pd.Timestamp("2010-02-08")]
    assert (train["date"].max() + pd.Timedelta(days=6)) < pd.Timestamp("2010-01-20")
    assert (val["date"].max() + pd.Timedelta(days=6)) < pd.Timestamp("2010-02-04")
    assert len(train) + len(val) + len(test) == len(weekly)


def test_split_chronologically_ratio_derived_monday_alignment() -> None:
    # 10 full weeks (70 days) -> ratio split snaps both cutoffs cleanly to Mondays
    dates = pd.date_range("2010-01-04", periods=70, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "stock_code": ["SKU_R"] * len(dates),
            "total_quantity": [2.0] * len(dates),
            "total_revenue": [6.0] * len(dates),
            "avg_price": [3.0] * len(dates),
            "order_count": [1] * len(dates),
        }
    )

    train, val, test, meta = split_chronologically(daily, ratios=(0.70, 0.15, 0.15), freq="D")
    val_cutoff = pd.Timestamp(meta["val_start_cutoff"])
    test_cutoff = pd.Timestamp(meta["test_start_cutoff"])

    assert val_cutoff.day_of_week == 0
    assert test_cutoff.day_of_week == 0
    assert not train.empty and not val.empty and not test.empty
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
    assert len(train) + len(val) + len(test) == len(daily)


def test_end_to_end_pipeline_and_cli_on_synthetic_workbook(tmp_path: Path) -> None:
    overlap_row = _make_tx_row(
        Invoice="800003",
        StockCode=" 85123a ",
        Quantity=4,
        Price=5.0,
        InvoiceDate=pd.Timestamp("2010-02-15 10:00:00"),
        **{"Customer ID": np.nan},
    )
    sheet1 = pd.DataFrame(
        [
            _make_tx_row(
                Invoice="800001",
                StockCode="85123A",
                Quantity=2,
                Price=5.0,
                InvoiceDate=pd.Timestamp("2010-01-04 09:00:00"),
            ),
            _make_tx_row(
                Invoice="C800002",
                StockCode="85123A",
                Quantity=-2,
                Price=5.0,
                InvoiceDate=pd.Timestamp("2010-01-05 09:00:00"),
            ),
            _make_tx_row(
                Invoice="800099",
                StockCode="POST",
                Quantity=1,
                Price=18.0,
                InvoiceDate=pd.Timestamp("2010-01-11 09:00:00"),
            ),
            overlap_row,
        ]
    )
    sheet2 = pd.DataFrame(
        [
            overlap_row,
            _make_tx_row(
                Invoice="800004",
                StockCode="85123A",
                Quantity=5,
                Price=6.0,
                InvoiceDate=pd.Timestamp("2010-03-01 12:00:00"),
            ),
            _make_tx_row(
                Invoice="800005",
                StockCode="85123A",
                Quantity=15000,
                Price=2.0,
                InvoiceDate=pd.Timestamp("2010-03-15 14:00:00"),
            ),
        ]
    )

    wb_path = _write_synthetic_workbook(
        tmp_path / "mini_retail.xlsx",
        {DEFAULT_SHEETS[0]: sheet1, DEFAULT_SHEETS[1]: sheet2},
    )
    out_dir = tmp_path / "processed"

    exit_code = main(
        [
            "--input",
            str(wb_path),
            "--output-dir",
            str(out_dir),
            "--val-start",
            "2010-02-15",
            "--test-start",
            "2010-03-01",
            "--anomaly-action",
            "flag",
        ]
    )
    assert exit_code == 0

    expected_files = [
        "daily_train.csv",
        "daily_val.csv",
        "daily_test.csv",
        "weekly_train.csv",
        "weekly_val.csv",
        "weekly_test.csv",
        "cleaning_summary.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).exists(), f"Missing expected output file: {fname}"

    summary = json.loads((out_dir / "cleaning_summary.json").read_text(encoding="utf-8"))
    assert summary["raw_rows"] == 7
    assert summary["rows_removed_by_rule"]["exact_duplicates_removed"] == 1
    assert summary["rows_removed_by_rule"]["cancelled_invoices_removed"] == 1
    assert summary["rows_removed_by_rule"]["non_merchandise_removed"] == 1
    assert summary["cleaned_rows"] == 4
    assert summary["missing_customer_id_retained"] == 1
    assert summary["anomaly_report"]["detected_total"] == 1
    assert summary["anomaly_report"]["removed"] == 0
    assert summary["splits"]["daily"]["val_start_cutoff"] == "2010-02-15"
    assert summary["splits"]["daily"]["test_start_cutoff"] == "2010-03-01"
    assert summary["splits"]["weekly"]["val_start_cutoff"] == "2010-02-15"
    assert summary["splits"]["weekly"]["test_start_cutoff"] == "2010-03-01"

    # Verify saved CSV schema and hand-calculated aggregates
    daily_val = pd.read_csv(
        out_dir / "daily_val.csv", parse_dates=["date"], dtype={"stock_code": str}
    )
    assert list(daily_val.columns) == list(OUTPUT_COLUMNS)
    feb15 = daily_val[daily_val["date"] == pd.Timestamp("2010-02-15")].iloc[0]
    assert feb15["stock_code"] == "85123A"
    assert feb15["total_quantity"] == pytest.approx(4.0)
    assert feb15["total_revenue"] == pytest.approx(20.0)
    assert feb15["avg_price"] == pytest.approx(5.0)
    assert feb15["order_count"] == 1

    # Also verify run_pipeline direct invocation with anomaly filter mode
    filtered_out = tmp_path / "processed_filtered"
    filtered_summary = run_pipeline(
        input_path=wb_path,
        output_dir=filtered_out,
        anomaly_config=AnomalyConfig(action="filter", max_quantity=10_000.0),
        val_start="2010-02-15",
        test_start="2010-03-01",
    )
    assert filtered_summary["cleaned_rows"] == 3
    assert filtered_summary["anomaly_report"]["removed"] == 1
