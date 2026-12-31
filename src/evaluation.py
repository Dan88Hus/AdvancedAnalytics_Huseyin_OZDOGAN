"""Forecast evaluation, zero-demand-safe metrics, and train-only SKU segmentation.

Provides validated, pure accuracy metric functions (MAE, RMSE, zero-demand-safe
masked MAPE, and companion WAPE), leak-free train-only SKU segmentation (ABC
volume/revenue tiers and demand-intermittency tiers with explicit cold-start
handling), standardized multi-model evaluation and comparison tables, and
deterministic CSV/RFC 8259 JSON export helpers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_FORECAST_COLUMNS: tuple[str, ...] = (
    "date",
    "stock_code",
    "y_true",
    "y_pred",
    "model_name",
)

METRIC_SUMMARY_COLUMNS: tuple[str, ...] = (
    "mae",
    "rmse",
    "mape",
    "wape",
    "n_obs",
    "zero_demand_count",
    "zero_demand_rate",
    "mape_n_obs",
    "total_actual_demand",
)

RANKABLE_METRICS: frozenset[str] = frozenset({"mae", "rmse", "mape", "wape"})

UNSEEN_SEGMENT_LABEL: str = "unseen"

VALID_ZERO_HANDLING: frozenset[str] = frozenset({"masked"})

DEFAULT_ABC_THRESHOLDS: tuple[float, float] = (0.80, 0.95)
DEFAULT_INTERMITTENCY_THRESHOLDS: tuple[float, float] = (0.20, 0.50)

_ALIGNMENT_ATOL: float = 1e-12
_ABC_EPS: float = 1e-12


@dataclass(frozen=True)
class EvaluationResult:
    """Container for standardized overall, per-segment, and per-SKU evaluations."""

    overall: pd.DataFrame
    by_segment: dict[str, pd.DataFrame]
    by_sku: pd.DataFrame
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Input validation & pure scalar metrics
# ---------------------------------------------------------------------------


def _coerce_1d_numeric_array(values: Any, name: str) -> np.ndarray:
    """Validate and convert a 1D numeric input into a finite float64 NumPy array."""
    if values is None or isinstance(values, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 1D numeric sequence, array, or Series.")

    if isinstance(values, pd.Series):
        if pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError(f"{name} must contain numeric values, not booleans.")
        raw = values.to_numpy()
    elif isinstance(values, pd.DataFrame):
        raise ValueError(f"{name} must be 1-dimensional, got 2D DataFrame.")
    else:
        raw = np.asarray(values)

    if raw.ndim != 1:
        raise ValueError(
            f"{name} must be 1-dimensional, got shape {raw.shape} ({raw.ndim}D)."
        )
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must contain numeric values, not booleans.")

    if raw.dtype == object:
        for item in raw:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(f"{name} must contain numeric values, not booleans.")

    try:
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or inf).")

    return arr


def _validate_and_align_arrays(
    y_true: Any,
    y_pred: Any,
    *,
    allow_negative_actuals: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate input arrays/Series, enforce exact Pandas index equality, and align."""
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            raise ValueError(
                "Index mismatch between y_true and y_pred Series: "
                "indices must have identical labels in the exact same order."
            )

    true_arr = _coerce_1d_numeric_array(y_true, "y_true")
    pred_arr = _coerce_1d_numeric_array(y_pred, "y_pred")

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}."
        )

    if not allow_negative_actuals and np.any(true_arr < 0.0):
        raise ValueError(
            "y_true contains negative values; demand actuals must be non-negative "
            "for percentage-error metrics (MAPE/WAPE)."
        )

    return true_arr, pred_arr


def _validate_zero_handling(zero_handling: str) -> None:
    if zero_handling not in VALID_ZERO_HANDLING:
        raise ValueError(
            f"Invalid zero_handling policy '{zero_handling}'. "
            f"Supported policies: {sorted(VALID_ZERO_HANDLING)}."
        )


def mae(y_true: Any, y_pred: Any) -> float:
    """Compute Mean Absolute Error (MAE): mean(|y_true - y_pred|)."""
    true_arr, pred_arr = _validate_and_align_arrays(
        y_true, y_pred, allow_negative_actuals=True
    )
    return float(np.mean(np.abs(true_arr - pred_arr)))


def rmse(y_true: Any, y_pred: Any) -> float:
    """Compute Root Mean Squared Error (RMSE): sqrt(mean((y_true - y_pred)^2))."""
    true_arr, pred_arr = _validate_and_align_arrays(
        y_true, y_pred, allow_negative_actuals=True
    )
    return float(np.sqrt(np.mean((true_arr - pred_arr) ** 2)))


def mape(
    y_true: Any,
    y_pred: Any,
    *,
    zero_handling: str = "masked",
) -> float:
    """Compute zero-demand-safe Mean Absolute Percentage Error (MAPE) on a 0-100+ scale.

    Under the default ``"masked"`` policy, MAPE is computed strictly over
    observations where ``y_true > 0``:

        100 * mean(|y_true - y_pred| / y_true)   for y_true > 0

    Returns ``NaN`` if no positive-demand observations exist, never raising
    ``ZeroDivisionError`` or returning ``inf``. Rejects negative ``y_true``.
    """
    _validate_zero_handling(zero_handling)
    true_arr, pred_arr = _validate_and_align_arrays(
        y_true, y_pred, allow_negative_actuals=False
    )
    positive_mask = true_arr > 0.0
    if not np.any(positive_mask):
        return float("nan")
    pos_true = true_arr[positive_mask]
    pos_pred = pred_arr[positive_mask]
    return float(100.0 * np.mean(np.abs(pos_true - pos_pred) / pos_true))


def wape(y_true: Any, y_pred: Any) -> float:
    """Compute Weighted Absolute Percentage Error (WAPE) on a 0-100+ scale.

    Computes ``100 * sum(|y_true - y_pred|) / sum(y_true)`` across all
    observations (including zero-demand periods in the numerator). Returns
    ``NaN`` if ``sum(y_true) == 0``. Rejects negative ``y_true``.
    """
    true_arr, pred_arr = _validate_and_align_arrays(
        y_true, y_pred, allow_negative_actuals=False
    )
    total_actual = float(np.sum(true_arr))
    if total_actual == 0.0:
        return float("nan")
    return float(100.0 * np.sum(np.abs(true_arr - pred_arr)) / total_actual)


def compute_metric_summary(
    y_true: Any,
    y_pred: Any,
    *,
    zero_handling: str = "masked",
) -> dict[str, float | int]:
    """Compute all core metrics and zero-demand transparency diagnostics."""
    _validate_zero_handling(zero_handling)
    true_arr, pred_arr = _validate_and_align_arrays(
        y_true, y_pred, allow_negative_actuals=False
    )
    errors = true_arr - pred_arr
    abs_errors = np.abs(errors)
    n_obs = int(true_arr.size)
    positive_mask = true_arr > 0.0
    mape_n_obs = int(np.sum(positive_mask))
    zero_demand_count = n_obs - mape_n_obs
    zero_demand_rate = float(zero_demand_count / n_obs)
    total_actual_demand = float(np.sum(true_arr))

    if mape_n_obs > 0:
        pos_true = true_arr[positive_mask]
        pos_abs = abs_errors[positive_mask]
        mape_val = float(100.0 * np.mean(pos_abs / pos_true))
    else:
        mape_val = float("nan")

    if total_actual_demand > 0.0:
        wape_val = float(100.0 * np.sum(abs_errors) / total_actual_demand)
    else:
        wape_val = float("nan")

    return {
        "mae": float(np.mean(abs_errors)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape": mape_val,
        "wape": wape_val,
        "n_obs": n_obs,
        "zero_demand_count": zero_demand_count,
        "zero_demand_rate": zero_demand_rate,
        "mape_n_obs": mape_n_obs,
        "total_actual_demand": total_actual_demand,
    }


# ---------------------------------------------------------------------------
# Nullable string normalization & train-only SKU segmentation
# ---------------------------------------------------------------------------


def _normalize_nullable_string_series(
    series: pd.Series,
    *,
    uppercase: bool = False,
) -> pd.Series:
    """Normalize string identifiers safely without stringifying missing values.

    Genuine nulls (None, np.nan, pd.NA) and whitespace-only values become
    ``pd.NA`` instead of literal strings such as ``"nan"`` or ``"None"``.
    """
    is_missing = series.isna()
    cleaned = series.mask(is_missing, pd.NA)

    if pd.api.types.is_float_dtype(series.dtype):
        def _fmt_float(val: Any) -> Any:
            if pd.isna(val):
                return pd.NA
            if float(val).is_integer():
                return str(int(val))
            return str(val)

        as_str = pd.Series(
            [_fmt_float(v) for v in cleaned],
            index=series.index,
            dtype="string",
        )
    else:
        as_str = cleaned.astype("string")

    as_str = as_str.str.strip()
    if uppercase:
        as_str = as_str.str.upper()
    as_str = as_str.mask(as_str == "", pd.NA)
    return as_str


def _validate_thresholds(
    thresholds: Sequence[float],
    name: str,
) -> tuple[float, float]:
    if len(thresholds) != 2:
        raise ValueError(f"{name} must contain exactly two cutoff values.")
    t1, t2 = float(thresholds[0]), float(thresholds[1])
    if not (math.isfinite(t1) and math.isfinite(t2)):
        raise ValueError(f"{name} values must be finite.")
    if not (0.0 < t1 < t2 < 1.0):
        raise ValueError(
            f"{name} must satisfy 0 < first < second < 1, got ({t1}, {t2})."
        )
    return (t1, t2)


def _validate_train_frame(
    train_df: pd.DataFrame,
    required_cols: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(train_df, pd.DataFrame):
        raise ValueError("train_df must be a pandas DataFrame.")
    if train_df.empty:
        raise ValueError("train_df must not be empty.")
    missing = [col for col in required_cols if col not in train_df.columns]
    if missing:
        raise ValueError(f"train_df is missing required columns: {missing}.")
    return train_df.copy()


def assign_abc_segments(
    train_df: pd.DataFrame,
    *,
    value_col: str = "total_quantity",
    stock_code_col: str = "stock_code",
    thresholds: tuple[float, float] = DEFAULT_ABC_THRESHOLDS,
    segment_col: str = "abc_segment",
) -> pd.DataFrame:
    """Assign ABC volume/revenue tiers strictly from training split totals.

    SKUs are ranked deterministically by descending training total (tie-breaking
    by ``stock_code`` ascending). Positive-demand SKUs whose cumulative share is
    ``<= thresholds[0]`` (plus the top-ranked positive SKU so single-SKU
    dominance never yields an empty class A) are assigned ``"A"``; remaining
    positive-demand SKUs with cumulative share ``<= thresholds[1]`` are assigned
    ``"B"``; all other SKUs (including zero-total SKUs) are assigned ``"C"``.
    """
    t_a, t_b = _validate_thresholds(thresholds, "ABC thresholds")
    df = _validate_train_frame(train_df, [stock_code_col, value_col])

    normalized_codes = _normalize_nullable_string_series(
        df[stock_code_col], uppercase=True
    )
    if normalized_codes.isna().any():
        raise ValueError(
            f"train_df contains missing or blank '{stock_code_col}' values."
        )

    values = _coerce_1d_numeric_array(df[value_col], value_col)
    if np.any(values < 0.0):
        raise ValueError(
            f"train_df '{value_col}' contains negative values; ABC totals must be non-negative."
        )

    work = pd.DataFrame(
        {
            "stock_code": normalized_codes.to_numpy(),
            "_value": values,
        }
    )
    grouped = (
        work.groupby("stock_code", sort=True, as_index=False)["_value"]
        .sum()
        .rename(columns={"_value": "train_total"})
    )
    grouped = grouped.sort_values(
        by=["train_total", "stock_code"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    grand_total = float(grouped["train_total"].sum())
    if grand_total == 0.0:
        grouped["train_share"] = 0.0
        grouped["train_cum_share"] = 0.0
        grouped[segment_col] = "C"
    else:
        grouped["train_share"] = grouped["train_total"] / grand_total
        grouped["train_cum_share"] = grouped["train_share"].cumsum()
        is_positive = grouped["train_total"] > 0.0
        is_top = np.arange(len(grouped)) == 0
        is_a = is_positive & (
            (grouped["train_cum_share"] <= t_a + _ABC_EPS) | is_top
        )
        is_b = (~is_a) & is_positive & (grouped["train_cum_share"] <= t_b + _ABC_EPS)
        grouped[segment_col] = np.where(is_a, "A", np.where(is_b, "B", "C"))

    grouped["stock_code"] = grouped["stock_code"].astype("string")
    grouped[segment_col] = grouped[segment_col].astype("string")
    return grouped[
        ["stock_code", segment_col, "train_total", "train_share", "train_cum_share"]
    ]


def assign_intermittency_segments(
    train_df: pd.DataFrame,
    *,
    quantity_col: str = "total_quantity",
    stock_code_col: str = "stock_code",
    thresholds: tuple[float, float] = DEFAULT_INTERMITTENCY_THRESHOLDS,
    segment_col: str = "intermittency_segment",
) -> pd.DataFrame:
    """Assign demand-intermittency tiers strictly from training zero-demand share.

    For each SKU in ``train_df``, computes ``train_zero_rate = mean(quantity == 0)``
    and classifies:
    - ``"smooth"``: ``train_zero_rate < thresholds[0]``
    - ``"moderate"``: ``thresholds[0] <= train_zero_rate < thresholds[1]``
    - ``"intermittent"``: ``train_zero_rate >= thresholds[1]``
    """
    t_smooth, t_moderate = _validate_thresholds(
        thresholds, "Intermittency thresholds"
    )
    df = _validate_train_frame(train_df, [stock_code_col, quantity_col])

    normalized_codes = _normalize_nullable_string_series(
        df[stock_code_col], uppercase=True
    )
    if normalized_codes.isna().any():
        raise ValueError(
            f"train_df contains missing or blank '{stock_code_col}' values."
        )

    qty = _coerce_1d_numeric_array(df[quantity_col], quantity_col)
    if np.any(qty < 0.0):
        raise ValueError(
            f"train_df '{quantity_col}' contains negative values; demand must be non-negative."
        )

    work = pd.DataFrame(
        {
            "stock_code": normalized_codes.to_numpy(),
            "_qty": qty,
            "_is_zero": (qty == 0.0).astype(np.int64),
        }
    )
    grouped = work.groupby("stock_code", sort=True, as_index=False).agg(
        train_n_obs=("_qty", "size"),
        train_zero_count=("_is_zero", "sum"),
        train_mean_demand=("_qty", "mean"),
    )
    grouped["train_n_obs"] = grouped["train_n_obs"].astype(np.int64)
    grouped["train_zero_count"] = grouped["train_zero_count"].astype(np.int64)
    grouped["train_zero_rate"] = grouped["train_zero_count"] / grouped["train_n_obs"]
    grouped[segment_col] = np.where(
        grouped["train_zero_rate"] < t_smooth,
        "smooth",
        np.where(
            grouped["train_zero_rate"] < t_moderate,
            "moderate",
            "intermittent",
        ),
    )

    grouped["stock_code"] = grouped["stock_code"].astype("string")
    grouped[segment_col] = grouped[segment_col].astype("string")
    return grouped[
        [
            "stock_code",
            segment_col,
            "train_n_obs",
            "train_zero_count",
            "train_zero_rate",
            "train_mean_demand",
        ]
    ]


def build_sku_segments(
    train_df: pd.DataFrame,
    *,
    abc_value_col: str = "total_quantity",
    quantity_col: str = "total_quantity",
    stock_code_col: str = "stock_code",
    abc_thresholds: tuple[float, float] = DEFAULT_ABC_THRESHOLDS,
    intermittency_thresholds: tuple[float, float] = DEFAULT_INTERMITTENCY_THRESHOLDS,
) -> pd.DataFrame:
    """Build combined train-only ABC and intermittency SKU segment table."""
    abc_df = assign_abc_segments(
        train_df,
        value_col=abc_value_col,
        stock_code_col=stock_code_col,
        thresholds=abc_thresholds,
    )
    interm_df = assign_intermittency_segments(
        train_df,
        quantity_col=quantity_col,
        stock_code_col=stock_code_col,
        thresholds=intermittency_thresholds,
    )
    merged = abc_df.merge(interm_df, on="stock_code", how="inner", validate="one_to_one")
    return merged.sort_values("stock_code", kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Forecast validation, evaluation & multi-model comparison
# ---------------------------------------------------------------------------


def validate_forecasts_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a canonical forecast DataFrame.

    Required columns: ``date``, ``stock_code``, ``y_true``, ``y_pred``,
    ``model_name``. Enforces non-empty input, valid dates, non-null normalized
    identifiers, finite numeric ``y_true``/``y_pred``, non-negative ``y_true``,
    and unique ``(model_name, stock_code, date)`` keys.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("forecasts_df must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("forecasts_df must not be empty.")

    missing = [col for col in REQUIRED_FORECAST_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"forecasts_df is missing required columns: {missing}. "
            f"Expected at least {list(REQUIRED_FORECAST_COLUMNS)}."
        )

    out = df.copy()

    if pd.api.types.is_datetime64_any_dtype(out["date"]):
        parsed_dates = out["date"]
    else:
        parsed_dates = pd.to_datetime(out["date"], format="mixed", errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("forecasts_df contains missing or unparseable 'date' values.")
    out["date"] = parsed_dates

    normalized_codes = _normalize_nullable_string_series(
        out["stock_code"], uppercase=True
    )
    if normalized_codes.isna().any():
        raise ValueError("forecasts_df contains missing or blank 'stock_code' values.")
    out["stock_code"] = normalized_codes

    normalized_models = _normalize_nullable_string_series(
        out["model_name"], uppercase=False
    )
    if normalized_models.isna().any():
        raise ValueError("forecasts_df contains missing or blank 'model_name' values.")
    out["model_name"] = normalized_models

    true_arr, pred_arr = _validate_and_align_arrays(
        out["y_true"], out["y_pred"], allow_negative_actuals=False
    )
    out["y_true"] = true_arr
    out["y_pred"] = pred_arr

    dup_mask = out.duplicated(subset=["model_name", "stock_code", "date"], keep=False)
    if dup_mask.any():
        dup_count = int(dup_mask.sum())
        raise ValueError(
            f"forecasts_df contains duplicate (model_name, stock_code, date) keys "
            f"({dup_count} conflicting rows)."
        )

    return out


def _attach_segments(
    forecasts_df: pd.DataFrame,
    sku_segments: pd.DataFrame | None,
    segment_cols: Sequence[str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach train-derived SKU segments and map cold-start SKUs to 'unseen'."""
    work = forecasts_df.copy()

    if sku_segments is None:
        if segment_cols is None:
            return work, []
        resolved_cols = list(segment_cols)
        if not resolved_cols:
            return work, []
        missing = [col for col in resolved_cols if col not in work.columns]
        if missing:
            raise ValueError(
                f"segment_cols {missing} not found in forecasts_df and sku_segments is None."
            )
        for col in resolved_cols:
            norm = _normalize_nullable_string_series(work[col], uppercase=False)
            work[col] = norm.fillna(UNSEEN_SEGMENT_LABEL)
        return work, resolved_cols

    if not isinstance(sku_segments, pd.DataFrame):
        raise ValueError("sku_segments must be a pandas DataFrame.")
    if "stock_code" not in sku_segments.columns:
        raise ValueError("sku_segments must contain a 'stock_code' column.")

    seg_table = sku_segments.copy()
    seg_table["stock_code"] = _normalize_nullable_string_series(
        seg_table["stock_code"], uppercase=True
    )
    if seg_table["stock_code"].isna().any():
        raise ValueError("sku_segments contains missing or blank 'stock_code' values.")
    if seg_table["stock_code"].duplicated().any():
        raise ValueError("sku_segments contains duplicate 'stock_code' entries.")

    if segment_cols is not None:
        resolved_cols = list(segment_cols)
        if not resolved_cols:
            raise ValueError("segment_cols must not be empty when explicitly provided.")
        missing = [col for col in resolved_cols if col not in seg_table.columns]
        if missing:
            raise ValueError(
                f"Requested segment_cols {missing} not found in sku_segments."
            )
    else:
        resolved_cols = [
            col
            for col in seg_table.columns
            if col != "stock_code" and (col == "segment" or col.endswith("_segment"))
        ]
        if not resolved_cols:
            raise ValueError(
                "Could not infer segment columns from sku_segments. "
                "Provide segment_cols explicitly or name columns ending with '_segment'."
            )

    # Drop any pre-existing copies of resolved_cols on work before merging cleanly
    drop_existing = [col for col in resolved_cols if col in work.columns]
    if drop_existing:
        work = work.drop(columns=drop_existing)

    join_subset = seg_table[["stock_code", *resolved_cols]].copy()
    for col in resolved_cols:
        join_subset[col] = _normalize_nullable_string_series(
            join_subset[col], uppercase=False
        )

    work = work.merge(join_subset, on="stock_code", how="left", validate="many_to_one")
    for col in resolved_cols:
        work[col] = work[col].fillna(UNSEEN_SEGMENT_LABEL)

    return work, resolved_cols


def _aggregate_group_metrics(
    df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Vectorized pooled metric aggregation across arbitrary group columns."""
    grouped = df.groupby(list(group_cols), sort=True, dropna=False, as_index=False).agg(
        n_obs=("y_true", "size"),
        zero_demand_count=("_is_zero", "sum"),
        mape_n_obs=("_is_pos", "sum"),
        total_actual_demand=("y_true", "sum"),
        _sum_abs_err=("_abs_err", "sum"),
        _sum_sq_err=("_sq_err", "sum"),
        _sum_ape=("_ape", "sum"),
    )

    n_obs = grouped["n_obs"].to_numpy(dtype=np.float64)
    mape_n = grouped["mape_n_obs"].to_numpy(dtype=np.float64)
    total_actual = grouped["total_actual_demand"].to_numpy(dtype=np.float64)
    sum_abs = grouped["_sum_abs_err"].to_numpy(dtype=np.float64)
    sum_sq = grouped["_sum_sq_err"].to_numpy(dtype=np.float64)
    sum_ape = grouped["_sum_ape"].to_numpy(dtype=np.float64)

    grouped["mae"] = sum_abs / n_obs
    grouped["rmse"] = np.sqrt(sum_sq / n_obs)
    grouped["mape"] = np.where(
        mape_n > 0.0,
        sum_ape / np.where(mape_n > 0.0, mape_n, 1.0),
        np.nan,
    )
    grouped["wape"] = np.where(
        total_actual > 0.0,
        100.0 * sum_abs / np.where(total_actual > 0.0, total_actual, 1.0),
        np.nan,
    )
    grouped["n_obs"] = grouped["n_obs"].astype(np.int64)
    grouped["zero_demand_count"] = grouped["zero_demand_count"].astype(np.int64)
    grouped["zero_demand_rate"] = grouped["zero_demand_count"] / n_obs
    grouped["mape_n_obs"] = grouped["mape_n_obs"].astype(np.int64)
    grouped["total_actual_demand"] = grouped["total_actual_demand"].astype(np.float64)

    return grouped[[*group_cols, *METRIC_SUMMARY_COLUMNS]]


def evaluate_forecasts(
    forecasts_df: pd.DataFrame,
    *,
    sku_segments: pd.DataFrame | None = None,
    segment_cols: Sequence[str] | None = None,
    zero_handling: str = "masked",
) -> EvaluationResult:
    """Evaluate standardized forecast DataFrame across overall, segment, and SKU views."""
    _validate_zero_handling(zero_handling)
    validated = validate_forecasts_df(forecasts_df)
    enriched, resolved_segment_cols = _attach_segments(
        validated, sku_segments=sku_segments, segment_cols=segment_cols
    )

    y_true = enriched["y_true"].to_numpy(dtype=np.float64)
    y_pred = enriched["y_pred"].to_numpy(dtype=np.float64)
    abs_err = np.abs(y_true - y_pred)
    is_pos = y_true > 0.0
    safe_denom = np.where(is_pos, y_true, 1.0)

    enriched["_abs_err"] = abs_err
    enriched["_sq_err"] = (y_true - y_pred) ** 2
    enriched["_is_zero"] = (~is_pos).astype(np.int64)
    enriched["_is_pos"] = is_pos.astype(np.int64)
    enriched["_ape"] = np.where(is_pos, 100.0 * abs_err / safe_denom, 0.0)

    overall = (
        _aggregate_group_metrics(enriched, ["model_name"])
        .sort_values("model_name", kind="mergesort")
        .reset_index(drop=True)
    )

    by_segment: dict[str, pd.DataFrame] = {}
    for seg_col in resolved_segment_cols:
        seg_summary = (
            _aggregate_group_metrics(enriched, [seg_col, "model_name"])
            .sort_values([seg_col, "model_name"], kind="mergesort")
            .reset_index(drop=True)
        )
        by_segment[seg_col] = seg_summary

    sku_group_cols = ["model_name", "stock_code", *resolved_segment_cols]
    by_sku = (
        _aggregate_group_metrics(enriched, sku_group_cols)
        .sort_values(["model_name", "stock_code"], kind="mergesort")
        .reset_index(drop=True)
    )

    models = sorted(overall["model_name"].astype(str).tolist())
    metadata: dict[str, Any] = {
        "zero_handling": zero_handling,
        "models": models,
        "segment_columns": resolved_segment_cols,
        "n_rows": int(len(validated)),
        "n_skus": int(validated["stock_code"].nunique()),
    }

    return EvaluationResult(
        overall=overall,
        by_segment=by_segment,
        by_sku=by_sku,
        metadata=metadata,
    )


def _normalize_forecasts_input(
    forecasts: pd.DataFrame | Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Normalize a single DataFrame, sequence, or mapping of model DataFrames."""
    if isinstance(forecasts, pd.DataFrame):
        return forecasts

    if isinstance(forecasts, Mapping):
        if not forecasts:
            raise ValueError("forecasts mapping must not be empty.")
        frames: list[pd.DataFrame] = []
        for model_key, frame in forecasts.items():
            if not isinstance(frame, pd.DataFrame):
                raise ValueError(
                    f"Forecast entry for model '{model_key}' must be a pandas DataFrame."
                )
            copy_df = frame.copy()
            key_str = str(model_key).strip()
            if not key_str:
                raise ValueError("Model key in forecasts mapping must not be blank.")
            if "model_name" not in copy_df.columns:
                copy_df["model_name"] = key_str
            else:
                norm_names = _normalize_nullable_string_series(
                    copy_df["model_name"], uppercase=False
                )
                if norm_names.isna().any():
                    raise ValueError(
                        f"Forecast DataFrame for '{key_str}' has missing 'model_name' values."
                    )
                unique_names = set(norm_names.astype(str).unique())
                if unique_names != {key_str}:
                    raise ValueError(
                        f"Conflicting model_name values {sorted(unique_names)} "
                        f"in forecasts mapping entry '{key_str}'."
                    )
            frames.append(copy_df)
        return pd.concat(frames, ignore_index=True)

    if isinstance(forecasts, Sequence) and not isinstance(forecasts, (str, bytes)):
        if not forecasts:
            raise ValueError("forecasts sequence must not be empty.")
        frames = []
        for idx, frame in enumerate(forecasts):
            if not isinstance(frame, pd.DataFrame):
                raise ValueError(
                    f"forecasts[{idx}] must be a pandas DataFrame."
                )
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    raise ValueError(
        "forecasts must be a DataFrame, a sequence of DataFrames, "
        "or a mapping of model_name -> DataFrame."
    )


def _verify_cross_model_alignment(validated: pd.DataFrame) -> None:
    """Verify every model covers identical (stock_code, date) keys and y_true values."""
    model_names = sorted(validated["model_name"].astype(str).unique().tolist())
    if len(model_names) <= 1:
        return

    ref_model = model_names[0]
    ref_df = (
        validated.loc[validated["model_name"] == ref_model, ["stock_code", "date", "y_true"]]
        .sort_values(["stock_code", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    ref_codes = ref_df["stock_code"].to_numpy()
    ref_dates = ref_df["date"].to_numpy()
    ref_actuals = ref_df["y_true"].to_numpy(dtype=np.float64)

    for model_name in model_names[1:]:
        cur_df = (
            validated.loc[
                validated["model_name"] == model_name, ["stock_code", "date", "y_true"]
            ]
            .sort_values(["stock_code", "date"], kind="mergesort")
            .reset_index(drop=True)
        )
        if len(cur_df) != len(ref_df):
            raise ValueError(
                f"Model evaluation key mismatch: '{model_name}' has {len(cur_df)} rows "
                f"while reference model '{ref_model}' has {len(ref_df)} rows."
            )
        same_codes = bool(np.array_equal(cur_df["stock_code"].to_numpy(), ref_codes))
        same_dates = bool(np.array_equal(cur_df["date"].to_numpy(), ref_dates))
        if not (same_codes and same_dates):
            raise ValueError(
                f"Model evaluation key mismatch: '{model_name}' and '{ref_model}' "
                f"do not cover the exact same (stock_code, date) pairs."
            )
        cur_actuals = cur_df["y_true"].to_numpy(dtype=np.float64)
        if not np.allclose(cur_actuals, ref_actuals, rtol=0.0, atol=_ALIGNMENT_ATOL):
            raise ValueError(
                f"Target y_true mismatch between '{model_name}' and '{ref_model}' "
                f"for identical (stock_code, date) keys."
            )


def compare_models(
    forecasts: pd.DataFrame | Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame],
    *,
    sku_segments: pd.DataFrame | None = None,
    segment_cols: Sequence[str] | None = None,
    rank_by: str = "rmse",
    require_aligned_keys: bool = True,
    zero_handling: str = "masked",
) -> EvaluationResult:
    """Compare multiple forecasting models with deterministic ranking and key checks."""
    if rank_by not in RANKABLE_METRICS:
        raise ValueError(
            f"Invalid rank_by metric '{rank_by}'. "
            f"Must be one of {sorted(RANKABLE_METRICS)}."
        )
    _validate_zero_handling(zero_handling)

    combined = _normalize_forecasts_input(forecasts)
    validated = validate_forecasts_df(combined)
    if require_aligned_keys:
        _verify_cross_model_alignment(validated)

    base = evaluate_forecasts(
        validated,
        sku_segments=sku_segments,
        segment_cols=segment_cols,
        zero_handling=zero_handling,
    )

    overall = (
        base.overall.sort_values(
            by=[rank_by, "model_name"],
            ascending=[True, True],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    overall.insert(0, "rank", np.arange(1, len(overall) + 1, dtype=np.int64))

    ranked_by_segment: dict[str, pd.DataFrame] = {}
    for seg_col, seg_df in base.by_segment.items():
        sorted_seg = (
            seg_df.sort_values(
                by=[seg_col, rank_by, "model_name"],
                ascending=[True, True, True],
                na_position="last",
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
        ranks = (sorted_seg.groupby(seg_col, sort=False).cumcount() + 1).astype(np.int64)
        sorted_seg.insert(1, "rank", ranks)
        ranked_by_segment[seg_col] = sorted_seg

    by_sku = (
        base.by_sku.sort_values(
            by=["stock_code", rank_by, "model_name"],
            ascending=[True, True, True],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    metadata = {
        **base.metadata,
        "rank_by": rank_by,
        "require_aligned_keys": require_aligned_keys,
    }

    return EvaluationResult(
        overall=overall,
        by_segment=ranked_by_segment,
        by_sku=by_sku,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Deterministic CSV & strict RFC 8259 JSON export
# ---------------------------------------------------------------------------


def _sanitize_for_json(value: Any) -> Any:
    """Recursively sanitize Python/NumPy/Pandas objects for strict RFC 8259 JSON.

    Converts ``NaN`` / ``pd.NA`` to JSON ``null`` (``None``) and rejects
    infinite floats so exported JSON never emits non-standard ``NaN`` or
    ``Infinity`` tokens.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return None
        if math.isinf(fval):
            raise ValueError(
                "Cannot serialize non-finite infinity value to strict JSON."
            )
        return fval
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    if pd.isna(value):
        return None
    return value


def _df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    return [_sanitize_for_json(rec) for rec in records]


def _write_strict_json(path: Path, payload: Any) -> None:
    sanitized = _sanitize_for_json(payload)
    serialized = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    path.write_text(serialized, encoding="utf-8")


def export_evaluation_results(
    result: EvaluationResult,
    output_dir: Path | str,
    *,
    prefix: str = "",
) -> dict[str, Path]:
    """Export overall, per-segment, and per-SKU summary tables to CSV and strict JSON."""
    if not isinstance(result, EvaluationResult):
        raise ValueError("result must be an EvaluationResult instance.")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    overall_csv = target_dir / f"{prefix}overall.csv"
    overall_json = target_dir / f"{prefix}overall.json"
    result.overall.to_csv(overall_csv, index=False)
    _write_strict_json(overall_json, _df_to_json_records(result.overall))
    written["overall_csv"] = overall_csv
    written["overall_json"] = overall_json

    by_segment_payload: dict[str, list[dict[str, Any]]] = {}
    for seg_col, seg_df in result.by_segment.items():
        seg_csv = target_dir / f"{prefix}by_{seg_col}.csv"
        seg_json = target_dir / f"{prefix}by_{seg_col}.json"
        seg_df.to_csv(seg_csv, index=False)
        seg_records = _df_to_json_records(seg_df)
        _write_strict_json(seg_json, seg_records)
        written[f"by_{seg_col}_csv"] = seg_csv
        written[f"by_{seg_col}_json"] = seg_json
        by_segment_payload[seg_col] = seg_records

    by_sku_csv = target_dir / f"{prefix}by_sku.csv"
    by_sku_json = target_dir / f"{prefix}by_sku.json"
    result.by_sku.to_csv(by_sku_csv, index=False)
    _write_strict_json(by_sku_json, _df_to_json_records(result.by_sku))
    written["by_sku_csv"] = by_sku_csv
    written["by_sku_json"] = by_sku_json

    summary_json = target_dir / f"{prefix}summary.json"
    summary_payload = {
        "metadata": result.metadata,
        "overall": _df_to_json_records(result.overall),
        "by_segment": by_segment_payload,
        "by_sku_row_count": int(len(result.by_sku)),
    }
    _write_strict_json(summary_json, summary_payload)
    written["summary_json"] = summary_json

    return written
