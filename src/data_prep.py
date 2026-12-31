"""Retail demand forecasting data preparation pipeline.

Ingests the multi-sheet UCI Online Retail II workbook, deduplicates overlapping
transactions, applies an ordered auditable cleaning funnel, evaluates a
leak-free configurable anomaly rule, resamples into continuous daily and weekly
SKU-level demand series, and partitions strictly chronologically into train,
validation, and test splits.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Sequence

import numpy as np
import pandas as pd

DEFAULT_INPUT_PATH = Path("data/raw/online_retail_II.xlsx")
DEFAULT_OUTPUT_DIR = Path("data/processed")

DEFAULT_SHEETS: tuple[str, str] = (
    "Year 2009-2010",
    "Year 2010-2011",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
)

DEFAULT_NON_MERCHANDISE_STOCK_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "D",
        "M",
        "DOT",
        "BANK CHARGES",
        "ADJUST",
        "ADJUST2",
        "CRUK",
        "AMAZONFEE",
        "B",
        "C2",
        "PADS",
        "S",
        "TEST001",
        "TEST002",
    }
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "date",
    "stock_code",
    "total_quantity",
    "total_revenue",
    "avg_price",
    "order_count",
)


@dataclass(frozen=True)
class AnomalyConfig:
    """Configuration for deterministic, leak-free anomaly inspection/filtering."""

    action: str = "flag"
    max_quantity: float = 10_000.0
    max_price: float = 10_000.0
    iqr_multiplier: float | None = 3.0

    def __post_init__(self) -> None:
        if self.action not in {"flag", "filter"}:
            raise ValueError(
                f"Invalid anomaly action '{self.action}'. Must be 'flag' or 'filter'."
            )
        if self.max_quantity <= 0:
            raise ValueError("max_quantity must be strictly positive.")
        if self.max_price <= 0:
            raise ValueError("max_price must be strictly positive.")
        if self.iqr_multiplier is not None and self.iqr_multiplier <= 0:
            raise ValueError("iqr_multiplier must be strictly positive when provided.")


def _to_nullable_string_series(series: pd.Series) -> pd.Series:
    """Convert a Series to nullable pandas StringDtype without stringifying nulls.

    Genuine missing values (None, np.nan, pd.NA) remain <NA> and are never
    turned into literal strings such as 'nan' or 'None'.
    """
    is_missing = series.isna()
    # Replace missing sentinels explicitly with pd.NA before conversion so
    # object-dtype columns holding None or np.nan stay nullable <NA>.
    cleaned = series.mask(is_missing, pd.NA)
    if pd.api.types.is_float_dtype(series.dtype):
        # Preserve integer-like float codes cleanly (e.g. 85123.0 -> "85123")
        # while keeping genuine decimals intact and nulls as <NA>.
        def _fmt_float(val: Any) -> Any:
            if pd.isna(val):
                return pd.NA
            if float(val).is_integer():
                return str(int(val))
            return str(val)

        return pd.Series(
            [_fmt_float(v) for v in cleaned],
            index=series.index,
            dtype="string",
        )
    return cleaned.astype("string")


def _validate_required_columns(df: pd.DataFrame, source_label: str) -> None:
    """Ensure all required schema columns are present in a DataFrame."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in {source_label}: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def load_raw_transactions(
    excel_path: str | Path,
    sheet_names: Sequence[str] = DEFAULT_SHEETS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and concatenate specified sheets from an Excel workbook.

    Fails fast if the file, any requested sheet, or any required column is
    missing. Reads ``Invoice`` and ``StockCode`` using pandas nullable string
    dtype so missing values remain ``<NA>`` instead of literal ``'nan'``.
    """
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Input workbook not found: {path}")

    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        available_sheets = list(workbook.sheet_names)
        missing_sheets = [s for s in sheet_names if s not in available_sheets]
        if missing_sheets:
            raise ValueError(
                f"Missing required sheet(s) in '{path}': {missing_sheets}. "
                f"Available sheets: {available_sheets}"
            )

        frames: list[pd.DataFrame] = []
        sheet_row_counts: dict[str, int] = {}
        for sheet in sheet_names:
            sheet_df = pd.read_excel(
                workbook,
                sheet_name=sheet,
                dtype={"Invoice": "string", "StockCode": "string"},
            )
            _validate_required_columns(sheet_df, f"sheet '{sheet}'")
            sheet_df = sheet_df.loc[:, list(REQUIRED_COLUMNS)].copy()
            sheet_row_counts[sheet] = int(len(sheet_df))
            frames.append(sheet_df)

    combined = pd.concat(frames, ignore_index=True)
    # Ensure nullable string dtypes remain intact after concatenation.
    combined["Invoice"] = _to_nullable_string_series(combined["Invoice"])
    combined["StockCode"] = _to_nullable_string_series(combined["StockCode"])

    stats: dict[str, Any] = {
        "input_path": str(path),
        "sheet_row_counts": sheet_row_counts,
        "raw_rows": int(len(combined)),
    }
    return combined, stats


def deduplicate_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows across concatenated transaction sheets."""
    _validate_required_columns(df, "input DataFrame")
    before = len(df)
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    removed = int(before - len(deduped))
    return deduped, removed


def clean_transactions(
    df: pd.DataFrame,
    non_merchandise_codes: Collection[str] = DEFAULT_NON_MERCHANDISE_STOCK_CODES,
    anomaly_config: AnomalyConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw transactions using an ordered, mutually exclusive funnel.

    Cleaning order (each dropped row is counted under exactly one rule):
    1. Parse ``InvoiceDate`` as datetime and drop missing/unparseable dates.
    2. Normalize ``StockCode`` (strip + uppercase, keeping nulls as ``<NA>``)
       and drop missing or whitespace-only stock codes.
    3. Normalize ``Invoice`` (strip, keeping nulls as ``<NA>``) and drop
       cancelled invoices starting with ``C`` or ``c``.
    4. Drop rows with null or non-positive ``Quantity`` (``<= 0``).
    5. Drop rows with null or non-positive ``Price`` (``<= 0``).
    6. Exclude rows whose normalized ``StockCode`` is in ``non_merchandise_codes``.
    7. Retain rows with missing ``Customer ID`` and compute ``Revenue = Quantity * Price``.
    8. Apply ``anomaly_config`` (``'flag'`` counts anomalies without dropping;
       ``'filter'`` removes rows exceeding static ``max_quantity`` / ``max_price``).
    """
    _validate_required_columns(df, "input DataFrame")
    cfg = anomaly_config if anomaly_config is not None else AnomalyConfig()
    excluded_codes = frozenset(str(code).strip().upper() for code in non_merchandise_codes)

    out = df.copy()
    input_rows = int(len(out))

    # Preserve genuine missing values as <NA> (never literal "nan" or "None").
    out["Invoice"] = _to_nullable_string_series(out["Invoice"]).str.strip()
    out["StockCode"] = (
        _to_nullable_string_series(out["StockCode"]).str.strip().str.upper()
    )
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["Price"] = pd.to_numeric(out["Price"], errors="coerce")

    # 1. Missing / unparseable InvoiceDate
    missing_date_mask = out["InvoiceDate"].isna()
    missing_invoice_date_removed = int(missing_date_mask.sum())
    out = out.loc[~missing_date_mask].copy()

    # 2. Missing / blank StockCode
    missing_stock_mask = out["StockCode"].isna() | (out["StockCode"] == "")
    missing_stock_code_removed = int(missing_stock_mask.sum())
    out = out.loc[~missing_stock_mask].copy()

    # 3. Cancelled invoices (Invoice starting with C or c; missing Invoice is not cancelled)
    cancelled_mask = (
        out["Invoice"].str.upper().str.startswith("C").fillna(False)
    )
    cancelled_invoices_removed = int(cancelled_mask.sum())
    out = out.loc[~cancelled_mask].copy()

    # 4. Non-positive or missing Quantity
    bad_qty_mask = out["Quantity"].isna() | (out["Quantity"] <= 0)
    non_positive_quantity_removed = int(bad_qty_mask.sum())
    out = out.loc[~bad_qty_mask].copy()

    # 5. Non-positive or missing Price
    bad_price_mask = out["Price"].isna() | (out["Price"] <= 0)
    non_positive_price_removed = int(bad_price_mask.sum())
    out = out.loc[~bad_price_mask].copy()

    # 6. Configurable non-merchandise StockCode exclusion
    non_merch_mask = out["StockCode"].isin(excluded_codes)
    non_merchandise_removed = int(non_merch_mask.sum())
    out = out.loc[~non_merch_mask].copy()

    # 7. Compute Revenue = Quantity * Price (Customer ID nulls intentionally retained)
    out["Revenue"] = out["Quantity"].astype(float) * out["Price"].astype(float)

    # 8. Deterministic, static-bound anomaly evaluation (zero future leakage)
    qty_anomaly_mask = out["Quantity"] > cfg.max_quantity
    price_anomaly_mask = out["Price"] > cfg.max_price
    anomaly_mask = qty_anomaly_mask | price_anomaly_mask

    anomalies_detected_total = int(anomaly_mask.sum())
    anomalies_detected_quantity = int(qty_anomaly_mask.sum())
    anomalies_detected_price = int(price_anomaly_mask.sum())

    if cfg.action == "filter":
        anomalies_removed = anomalies_detected_total
        out = out.loc[~anomaly_mask].copy()
    else:
        anomalies_removed = 0

    out = out.reset_index(drop=True)
    missing_customer_id_retained = int(out["Customer ID"].isna().sum())

    removed_counts = {
        "missing_invoice_date_removed": missing_invoice_date_removed,
        "missing_stock_code_removed": missing_stock_code_removed,
        "cancelled_invoices_removed": cancelled_invoices_removed,
        "non_positive_quantity_removed": non_positive_quantity_removed,
        "non_positive_price_removed": non_positive_price_removed,
        "non_merchandise_removed": non_merchandise_removed,
        "anomalies_removed": anomalies_removed,
    }
    total_removed = sum(removed_counts.values())
    assert input_rows - total_removed == len(out), (
        f"Cleaning row accounting mismatch: {input_rows} - {total_removed} != {len(out)}"
    )

    stats: dict[str, Any] = {
        "input_rows_after_dedup": input_rows,
        "rows_removed_by_rule": removed_counts,
        "cleaned_rows": int(len(out)),
        "missing_customer_id_retained": missing_customer_id_retained,
        "unique_skus": int(out["StockCode"].nunique()),
        "anomaly_report": {
            "action": cfg.action,
            "max_quantity": cfg.max_quantity,
            "max_price": cfg.max_price,
            "iqr_multiplier": cfg.iqr_multiplier,
            "detected_total": anomalies_detected_total,
            "detected_quantity": anomalies_detected_quantity,
            "detected_price": anomalies_detected_price,
            "removed": anomalies_removed,
        },
        "excluded_non_merchandise_codes": sorted(excluded_codes),
    }
    return out, stats


def _verify_resampled_continuity(
    resampled: pd.DataFrame,
    expected_step: pd.Timedelta,
    freq: str,
) -> None:
    """Verify Risk #3 invariants: continuous, aligned, duplicate-free per-SKU dates."""
    if resampled.empty:
        return

    if resampled.duplicated(subset=["stock_code", "date"]).any():
        raise AssertionError("Resampled output contains duplicate (stock_code, date) rows.")

    if freq == "W" and not (resampled["date"].dt.day_of_week == 0).all():
        raise AssertionError("Weekly resampled dates must all be Monday week starts.")

    diffs = resampled.groupby("stock_code", sort=False)["date"].diff().dropna()
    if not diffs.empty and not (diffs == expected_step).all():
        raise AssertionError(
            f"Detected non-contiguous period step in '{freq}' resampled output."
        )

    bounds = resampled.groupby("stock_code", sort=False)["date"].agg(["min", "max", "count"])
    expected_counts = ((bounds["max"] - bounds["min"]) // expected_step) + 1
    if not (bounds["count"] == expected_counts).all():
        raise AssertionError(
            f"Per-SKU period count mismatch detected in '{freq}' resampled output."
        )


def resample_sku_demand(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Aggregate cleaned transactions into continuous daily or weekly SKU series.

    Parameters
    ----------
    df:
        Cleaned transaction DataFrame containing ``InvoiceDate``, ``StockCode``,
        ``Invoice``, ``Quantity``, and ``Revenue`` (or ``Price``).
    freq:
        ``"D"`` for daily or ``"W"`` for ISO Monday-start weekly (``W-MON``).

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``stock_code``, ``total_quantity``, ``total_revenue``,
        ``avg_price``, ``order_count``. Each SKU has a contiguous, gap-free date
        grid spanning its own ``[min_date, max_date]`` with zero-demand periods
        explicitly zero-filled (and ``avg_price = NaN``).
    """
    freq_norm = freq.upper()
    if freq_norm == "D":
        grid_freq = "D"
        expected_step = pd.Timedelta(days=1)
    elif freq_norm == "W":
        grid_freq = "W-MON"
        expected_step = pd.Timedelta(days=7)
    else:
        raise ValueError(f"Unsupported freq '{freq}'. Expected 'D' or 'W'.")

    if df.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "stock_code": pd.Series(dtype="string"),
                "total_quantity": pd.Series(dtype="float64"),
                "total_revenue": pd.Series(dtype="float64"),
                "avg_price": pd.Series(dtype="float64"),
                "order_count": pd.Series(dtype="int64"),
            }
        )

    work = df.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="raise")
    work["StockCode"] = _to_nullable_string_series(work["StockCode"]).str.strip().str.upper()
    if "Revenue" not in work.columns:
        work["Revenue"] = work["Quantity"].astype(float) * work["Price"].astype(float)

    floored_day = work["InvoiceDate"].dt.floor("D")
    if freq_norm == "D":
        work["date"] = floored_day
    else:
        # Monday 00:00:00 start of the Monday-Sunday ISO week
        work["date"] = floored_day - pd.to_timedelta(
            floored_day.dt.day_of_week, unit="D"
        )

    grouped = (
        work.groupby(["StockCode", "date"], sort=True, observed=True)
        .agg(
            total_quantity=("Quantity", "sum"),
            total_revenue=("Revenue", "sum"),
            order_count=("Invoice", "nunique"),
        )
        .rename_axis(index={"StockCode": "stock_code", "date": "date"})
    )
    grouped["total_quantity"] = grouped["total_quantity"].astype(float)
    grouped["total_revenue"] = grouped["total_revenue"].astype(float)
    grouped["avg_price"] = np.where(
        grouped["total_quantity"] > 0,
        grouped["total_revenue"] / grouped["total_quantity"],
        np.nan,
    )

    # Explicitly construct a continuous per-SKU date grid (Risk #3 prevention).
    date_level = grouped.index.get_level_values("date")
    sku_level = grouped.index.get_level_values("stock_code")
    span_df = (
        pd.DataFrame({"stock_code": sku_level, "date": date_level})
        .groupby("stock_code", sort=True)["date"]
        .agg(["min", "max"])
    )

    grid_skus: list[np.ndarray] = []
    grid_dates: list[np.ndarray] = []
    for sku, row in span_df.iterrows():
        sku_dates = pd.date_range(start=row["min"], end=row["max"], freq=grid_freq)
        grid_skus.append(np.repeat(sku, len(sku_dates)))
        grid_dates.append(sku_dates.to_numpy())

    full_index = pd.MultiIndex.from_arrays(
        [
            pd.Series(np.concatenate(grid_skus), dtype="string"),
            pd.DatetimeIndex(np.concatenate(grid_dates)),
        ],
        names=["stock_code", "date"],
    )

    reindexed = grouped.reindex(full_index)
    reindexed["total_quantity"] = reindexed["total_quantity"].fillna(0.0).astype(float)
    reindexed["total_revenue"] = reindexed["total_revenue"].fillna(0.0).astype(float)
    reindexed["order_count"] = reindexed["order_count"].fillna(0).astype("int64")
    # Keep avg_price as NaN on zero-demand periods.
    reindexed["avg_price"] = reindexed["avg_price"].astype(float)

    result = (
        reindexed.reset_index()
        .loc[:, list(OUTPUT_COLUMNS)]
        .sort_values(["stock_code", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    result["stock_code"] = result["stock_code"].astype("string")

    _verify_resampled_continuity(result, expected_step=expected_step, freq=freq_norm)
    return result


def compute_chronological_cutoffs(
    min_date: pd.Timestamp | str,
    max_date: pd.Timestamp | str,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    snap_to_monday: bool = True,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute deterministic chronological (val_start, test_start) cutoff dates.

    When ``snap_to_monday=True``, cutoffs are snapped to the nearest Monday so
    that daily and Monday-start weekly splits align identically with zero
    partial-week straddling across split boundaries.
    """
    train_r, val_r, test_r = ratios
    if min(train_r, val_r, test_r) <= 0:
        raise ValueError(f"All split ratios must be positive, got {ratios}.")
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    start_ts = pd.Timestamp(min_date).floor("D")
    end_ts = pd.Timestamp(max_date).floor("D")
    if start_ts >= end_ts:
        raise ValueError(
            f"Need a multi-period span to compute split cutoffs: min={start_ts}, max={end_ts}."
        )

    calendar = pd.date_range(start=start_ts, end=end_ts, freq="D")
    n_days = len(calendar)
    if n_days < 3:
        raise ValueError(
            f"At least 3 calendar days are required for train/val/test split, got {n_days}."
        )

    val_idx = max(1, min(n_days - 2, int(round(n_days * train_r))))
    test_idx = max(val_idx + 1, min(n_days - 1, int(round(n_days * (train_r + val_r)))))
    val_ts = calendar[val_idx]
    test_ts = calendar[test_idx]

    if snap_to_monday:
        # Candidate Mondays strictly inside (first_monday, last_monday] where
        # train has at least one complete week ending before val_start and val
        # has at least one complete week ending before test_start.
        first_week_monday = start_ts - pd.Timedelta(days=start_ts.day_of_week)
        last_week_monday = end_ts - pd.Timedelta(days=end_ts.day_of_week)
        mondays = pd.date_range(
            start=first_week_monday + pd.Timedelta(days=7),
            end=last_week_monday,
            freq="W-MON",
        )
        if len(mondays) >= 2:
            # Nearest Monday to raw ratio cutoff, clamped to preserve valid ordering.
            val_pos = int(np.argmin(np.abs((mondays - val_ts).days)))
            test_pos = int(np.argmin(np.abs((mondays - test_ts).days)))
            val_pos = max(0, min(len(mondays) - 2, val_pos))
            test_pos = max(val_pos + 1, min(len(mondays) - 1, test_pos))
            val_ts = mondays[val_pos]
            test_ts = mondays[test_pos]

    return pd.Timestamp(val_ts), pd.Timestamp(test_ts)


def _summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize date bounds, row count, and SKU count for a single split."""
    if df.empty:
        return {
            "min_date": None,
            "max_date": None,
            "row_count": 0,
            "unique_skus": 0,
        }
    return {
        "min_date": pd.Timestamp(df["date"].min()).strftime("%Y-%m-%d"),
        "max_date": pd.Timestamp(df["date"].max()).strftime("%Y-%m-%d"),
        "row_count": int(len(df)),
        "unique_skus": int(df["stock_code"].nunique()),
    }


def split_chronologically(
    df: pd.DataFrame,
    val_start: pd.Timestamp | str | None = None,
    test_start: pd.Timestamp | str | None = None,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    freq: str = "D",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split a continuous daily or weekly SKU table strictly chronologically.

    No random shuffling is ever performed. For weekly data (Monday week starts),
    any week bucket covering ``[week_start, week_start + 6d]`` is assigned using
    its ``week_end`` date so that ``train`` never contains transactions on or
    after ``val_start`` and ``val`` never contains transactions on or after
    ``test_start``.
    """
    freq_norm = freq.upper()
    if freq_norm not in {"D", "W"}:
        raise ValueError(f"Unsupported freq '{freq}'. Expected 'D' or 'W'.")

    if (val_start is None) != (test_start is None):
        raise ValueError("Provide both val_start and test_start, or neither.")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")
    work = work.sort_values(["stock_code", "date"], kind="mergesort").reset_index(drop=True)

    if work.empty:
        empty = work.copy()
        summary = {
            "freq": freq_norm,
            "val_start_cutoff": str(val_start) if val_start is not None else None,
            "test_start_cutoff": str(test_start) if test_start is not None else None,
            "train": _summarize_split(empty),
            "val": _summarize_split(empty),
            "test": _summarize_split(empty),
        }
        return empty, empty.copy(), empty.copy(), summary

    if val_start is not None and test_start is not None:
        val_ts = pd.Timestamp(val_start).floor("D")
        test_ts = pd.Timestamp(test_start).floor("D")
    else:
        val_ts, test_ts = compute_chronological_cutoffs(
            work["date"].min(),
            work["date"].max(),
            ratios=ratios,
            snap_to_monday=True,
        )

    if val_ts >= test_ts:
        raise ValueError(
            f"val_start ({val_ts.date()}) must be strictly earlier than test_start ({test_ts.date()})."
        )

    if freq_norm == "D":
        train_mask = work["date"] < val_ts
        val_mask = (work["date"] >= val_ts) & (work["date"] < test_ts)
        test_mask = work["date"] >= test_ts
    else:
        # Weekly buckets cover [week_start, week_start + 6 days]. Assigning by
        # week_end < cutoff prevents partial-week future leakage into earlier splits.
        week_end = work["date"] + pd.Timedelta(days=6)
        train_mask = week_end < val_ts
        val_mask = (~train_mask) & (week_end < test_ts)
        test_mask = (~train_mask) & (~val_mask)

    train_df = work.loc[train_mask].reset_index(drop=True)
    val_df = work.loc[val_mask].reset_index(drop=True)
    test_df = work.loc[test_mask].reset_index(drop=True)

    # Enforce strict row conservation and temporal separation invariants.
    assert len(train_df) + len(val_df) + len(test_df) == len(work), (
        "Chronological split failed row conservation."
    )
    if not train_df.empty and not val_df.empty:
        assert train_df["date"].max() < val_df["date"].min(), (
            "Temporal leakage detected between train and val."
        )
    if not val_df.empty and not test_df.empty:
        assert val_df["date"].max() < test_df["date"].min(), (
            "Temporal leakage detected between val and test."
        )
    if not train_df.empty and not test_df.empty:
        assert train_df["date"].max() < test_df["date"].min(), (
            "Temporal leakage detected between train and test."
        )
    if freq_norm == "W":
        if not train_df.empty:
            assert (train_df["date"].max() + pd.Timedelta(days=6)) < val_ts, (
                "Weekly train bucket extends into validation period."
            )
        if not val_df.empty:
            assert (val_df["date"].max() + pd.Timedelta(days=6)) < test_ts, (
                "Weekly val bucket extends into test period."
            )

    summary: dict[str, Any] = {
        "freq": freq_norm,
        "val_start_cutoff": val_ts.strftime("%Y-%m-%d"),
        "test_start_cutoff": test_ts.strftime("%Y-%m-%d"),
        "train": _summarize_split(train_df),
        "val": _summarize_split(val_df),
        "test": _summarize_split(test_df),
    }
    return train_df, val_df, test_df, summary


def _compute_train_only_iqr_diagnostics(
    cleaned_df: pd.DataFrame,
    val_start: pd.Timestamp,
    iqr_multiplier: float | None,
) -> dict[str, Any] | None:
    """Compute leak-free Tukey IQR diagnostics strictly on training transactions."""
    if iqr_multiplier is None or cleaned_df.empty:
        return None
    train_tx = cleaned_df.loc[cleaned_df["InvoiceDate"] < val_start]
    if train_tx.empty:
        return None

    def _upper_fence(series: pd.Series) -> tuple[float, int]:
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        upper = q3 + iqr_multiplier * (q3 - q1)
        count = int((series > upper).sum())
        return upper, count

    qty_fence, qty_above = _upper_fence(train_tx["Quantity"].astype(float))
    price_fence, price_above = _upper_fence(train_tx["Price"].astype(float))
    return {
        "diagnostic_only": True,
        "scope": "train_transactions_only",
        "train_cutoff_exclusive": val_start.strftime("%Y-%m-%d"),
        "iqr_multiplier": iqr_multiplier,
        "quantity_upper_fence": round(qty_fence, 4),
        "train_rows_above_quantity_fence": qty_above,
        "price_upper_fence": round(price_fence, 4),
        "train_rows_above_price_fence": price_above,
    }


def run_pipeline(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    sheet_names: Sequence[str] = DEFAULT_SHEETS,
    non_merchandise_codes: Collection[str] = DEFAULT_NON_MERCHANDISE_STOCK_CODES,
    anomaly_config: AnomalyConfig | None = None,
    val_start: pd.Timestamp | str | None = None,
    test_start: pd.Timestamp | str | None = None,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, Any]:
    """Execute the full data preparation pipeline and persist outputs + summary."""
    cfg = anomaly_config if anomaly_config is not None else AnomalyConfig()
    out_dir = Path(output_dir)

    raw_df, load_stats = load_raw_transactions(input_path, sheet_names=sheet_names)
    deduped_df, duplicates_removed = deduplicate_transactions(raw_df)
    cleaned_df, clean_stats = clean_transactions(
        deduped_df,
        non_merchandise_codes=non_merchandise_codes,
        anomaly_config=cfg,
    )

    daily_df = resample_sku_demand(cleaned_df, freq="D")
    weekly_df = resample_sku_demand(cleaned_df, freq="W")

    if (val_start is None) != (test_start is None):
        raise ValueError("Provide both val_start and test_start, or neither.")

    if val_start is not None and test_start is not None:
        shared_val_start = pd.Timestamp(val_start).floor("D")
        shared_test_start = pd.Timestamp(test_start).floor("D")
    else:
        shared_val_start, shared_test_start = compute_chronological_cutoffs(
            daily_df["date"].min(),
            daily_df["date"].max(),
            ratios=ratios,
            snap_to_monday=True,
        )

    daily_train, daily_val, daily_test, daily_split_summary = split_chronologically(
        daily_df,
        val_start=shared_val_start,
        test_start=shared_test_start,
        ratios=ratios,
        freq="D",
    )
    weekly_train, weekly_val, weekly_test, weekly_split_summary = split_chronologically(
        weekly_df,
        val_start=shared_val_start,
        test_start=shared_test_start,
        ratios=ratios,
        freq="W",
    )

    iqr_diag = _compute_train_only_iqr_diagnostics(
        cleaned_df,
        val_start=shared_val_start,
        iqr_multiplier=cfg.iqr_multiplier,
    )
    anomaly_report = dict(clean_stats["anomaly_report"])
    if iqr_diag is not None:
        anomaly_report["train_only_iqr_diagnostic"] = iqr_diag

    out_dir.mkdir(parents=True, exist_ok=True)
    output_frames = {
        "daily_train.csv": daily_train,
        "daily_val.csv": daily_val,
        "daily_test.csv": daily_test,
        "weekly_train.csv": weekly_train,
        "weekly_val.csv": weekly_val,
        "weekly_test.csv": weekly_test,
    }
    output_files: dict[str, str] = {}
    for filename, frame in output_frames.items():
        dest = out_dir / filename
        frame.to_csv(dest, index=False, date_format="%Y-%m-%d")
        output_files[filename] = str(dest)

    rows_removed_by_rule = {
        "exact_duplicates_removed": duplicates_removed,
        **clean_stats["rows_removed_by_rule"],
    }
    total_removed = sum(rows_removed_by_rule.values())
    assert load_stats["raw_rows"] - total_removed == clean_stats["cleaned_rows"], (
        "End-to-end row accounting mismatch."
    )

    summary: dict[str, Any] = {
        "input_path": load_stats["input_path"],
        "output_dir": str(out_dir),
        "sheet_row_counts": load_stats["sheet_row_counts"],
        "raw_rows": load_stats["raw_rows"],
        "rows_removed_by_rule": rows_removed_by_rule,
        "total_rows_removed": int(total_removed),
        "cleaned_rows": clean_stats["cleaned_rows"],
        "missing_customer_id_retained": clean_stats["missing_customer_id_retained"],
        "unique_skus": clean_stats["unique_skus"],
        "excluded_non_merchandise_codes": clean_stats["excluded_non_merchandise_codes"],
        "anomaly_report": anomaly_report,
        "resampled_totals": {
            "daily_rows": int(len(daily_df)),
            "weekly_rows": int(len(weekly_df)),
        },
        "splits": {
            "ratios_requested": list(ratios) if val_start is None else None,
            "daily": daily_split_summary,
            "weekly": weekly_split_summary,
        },
        "output_files": output_files,
    }

    summary_path = out_dir / "cleaning_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["output_files"]["cleaning_summary.json"] = str(summary_path)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the data preparation pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare UCI Online Retail II transactions into continuous daily and "
            "weekly SKU-level demand train/val/test datasets."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to input Excel workbook (default: data/raw/online_retail_II.xlsx).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for processed CSV splits and cleaning_summary.json.",
    )
    parser.add_argument(
        "--val-start",
        type=str,
        default=None,
        help="Optional explicit validation split start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--test-start",
        type=str,
        default=None,
        help="Optional explicit test split start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Chronological train span ratio when explicit dates are omitted (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Chronological validation span ratio when explicit dates are omitted (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Chronological test span ratio when explicit dates are omitted (default: 0.15).",
    )
    parser.add_argument(
        "--anomaly-action",
        choices=("flag", "filter"),
        default="flag",
        help="Whether to only report anomalies ('flag') or drop them ('filter').",
    )
    parser.add_argument(
        "--max-quantity",
        type=float,
        default=10_000.0,
        help="Static upper quantity bound for anomaly reporting/filtering (default: 10000).",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=10_000.0,
        help="Static upper unit price bound for anomaly reporting/filtering (default: 10000).",
    )
    parser.add_argument(
        "--iqr-multiplier",
        type=float,
        default=3.0,
        help="Tukey IQR multiplier for train-only diagnostic reporting (default: 3.0).",
    )
    parser.add_argument(
        "--non-merchandise-codes",
        type=str,
        default=None,
        help="Optional comma-separated StockCode exclusions overriding defaults.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for end-to-end data preparation."""
    args = parse_args(argv)
    non_merch = (
        frozenset(
            code.strip().upper()
            for code in args.non_merchandise_codes.split(",")
            if code.strip()
        )
        if args.non_merchandise_codes is not None
        else DEFAULT_NON_MERCHANDISE_STOCK_CODES
    )
    anomaly_cfg = AnomalyConfig(
        action=args.anomaly_action,
        max_quantity=args.max_quantity,
        max_price=args.max_price,
        iqr_multiplier=args.iqr_multiplier,
    )
    summary = run_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        non_merchandise_codes=non_merch,
        anomaly_config=anomaly_cfg,
        val_start=args.val_start,
        test_start=args.test_start,
        ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
    )
    print(
        f"Data preparation complete: {summary['raw_rows']} raw -> "
        f"{summary['cleaned_rows']} cleaned rows ({summary['unique_skus']} SKUs). "
        f"Summary saved to {summary['output_files']['cleaning_summary.json']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
