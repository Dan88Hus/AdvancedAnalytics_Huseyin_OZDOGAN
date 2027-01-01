"""Strict zero-leakage feature engineering for global retail demand forecasting.

Provides deterministic, causal feature extraction and vectorized recursive
multi-step feature state for ``src/advanced_models.py``:

- **Group A (Calendar & Annual Seasonality)**: Derived exclusively from
  ``date`` (week/month/quarter indices, cyclical ``sin``/``cos`` encodings,
  Q4/Nov-Dec peak flags, plus day-of-week/day-of-year features for ``daily``).
  Raw unbounded ``time_idx`` is deliberately omitted so tree models do not
  extrapolate terminal training levels onto future Q4 peaks.
- **Group B (Dynamic Demand Lags & Rolling Stats)**: Strictly past demand lags
  by exact calendar offset (including year-over-year ``lag_52`` weekly /
  ``lag_364`` daily and ``yoy_rolling_mean``), trailing rolling mean/std/max,
  and exponentially weighted moving averages (``ewma``). Updated recursively
  during multi-step rollout from prior clipped predictions while reading
  year-over-year lags directly from observed ``fit_df`` history.
- **Group C (Causal Intermittency & Historical Price/Order/SKU Summaries)**:
  Computed strictly from ``date < t`` actuals during training (``shift(1)``
  causal expanding/rolling statistics) and frozen at ``date <= fit_cutoff``
  during multi-step inference. Target-period ``total_quantity``,
  ``total_revenue``, ``order_count``, and ``avg_price`` are structurally
  excluded before target feature generation.
- **Group D (Cross-SKU Categorical Encoding)**: Fit-only ``stock_code_cat``
  ``CategoricalDtype`` with an explicit ``"__UNSEEN__"`` bucket for cold-start
  SKUs, preserving identical column order and category dtypes across
  ``.fit()`` and ``.predict()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

GRANULARITY_STEP_DAYS: dict[str, int] = {
    "weekly": 7,
    "daily": 1,
}

DEFAULT_DEMAND_LAGS: dict[str, tuple[int, ...]] = {
    "weekly": (1, 2, 3, 4, 8, 12, 26, 52),
    "daily": (1, 2, 3, 7, 14, 28, 364),
}

DEFAULT_ROLLING_WINDOWS: dict[str, tuple[int, ...]] = {
    "weekly": (4, 8, 12),
    "daily": (7, 14, 28),
}

DEFAULT_ZERO_RATE_WINDOWS: dict[str, tuple[int, ...]] = {
    "weekly": (4, 12),
    "daily": (7, 28),
}

DEFAULT_EWMA_SPANS: dict[str, tuple[int, ...]] = {
    "weekly": (4, 12),
    "daily": (7, 28),
}

DEFAULT_YOY_ANCHOR_LAGS: dict[str, tuple[str, tuple[int, ...]]] = {
    "weekly": ("yoy_rolling_mean_4", (50, 51, 52, 53)),
    "daily": ("yoy_rolling_mean_7", (361, 362, 363, 364, 365, 366, 367)),
}

UNSEEN_SKU_CATEGORY: str = "__UNSEEN__"

REQUIRED_FIT_COLUMNS: tuple[str, ...] = ("date", "stock_code", "total_quantity")
REQUIRED_TARGET_KEY_COLUMNS: tuple[str, ...] = ("date", "stock_code")
FORBIDDEN_TARGET_FEATURE_COLUMNS: tuple[str, ...] = (
    "total_quantity",
    "total_revenue",
    "avg_price",
    "order_count",
)
OPTIONAL_FIT_AUX_COLUMNS: tuple[str, ...] = ("avg_price", "order_count", "total_revenue")


# ---------------------------------------------------------------------------
# Configuration & structured feature containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for zero-leakage feature engineering."""

    granularity: str = "weekly"
    lags: tuple[int, ...] | None = None
    rolling_windows: tuple[int, ...] | None = None
    zero_rate_windows: tuple[int, ...] | None = None
    ewma_spans: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.granularity not in GRANULARITY_STEP_DAYS:
            raise ValueError(
                f"Invalid granularity '{self.granularity}'. "
                f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
            )
        for field_name, values in (
            ("lags", self.lags),
            ("rolling_windows", self.rolling_windows),
            ("zero_rate_windows", self.zero_rate_windows),
            ("ewma_spans", self.ewma_spans),
        ):
            if values is not None:
                if len(values) == 0:
                    raise ValueError(f"{field_name} must not be empty.")
                for v in values:
                    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                        raise ValueError(
                            f"All {field_name} entries must be integers >= 1, got {v!r}."
                        )

    @property
    def step_days(self) -> int:
        return GRANULARITY_STEP_DAYS[self.granularity]

    @property
    def resolved_lags(self) -> tuple[int, ...]:
        if self.lags is not None:
            return tuple(sorted(set(self.lags)))
        return DEFAULT_DEMAND_LAGS[self.granularity]

    @property
    def resolved_rolling_windows(self) -> tuple[int, ...]:
        if self.rolling_windows is not None:
            return tuple(sorted(set(self.rolling_windows)))
        return DEFAULT_ROLLING_WINDOWS[self.granularity]

    @property
    def resolved_zero_rate_windows(self) -> tuple[int, ...]:
        if self.zero_rate_windows is not None:
            return tuple(sorted(set(self.zero_rate_windows)))
        return DEFAULT_ZERO_RATE_WINDOWS[self.granularity]

    @property
    def resolved_ewma_spans(self) -> tuple[int, ...]:
        if self.ewma_spans is not None:
            return tuple(sorted(set(self.ewma_spans)))
        return DEFAULT_EWMA_SPANS[self.granularity]

    @property
    def yoy_anchor(self) -> tuple[str, tuple[int, ...]]:
        return DEFAULT_YOY_ANCHOR_LAGS[self.granularity]

    def feature_columns(self) -> tuple[str, ...]:
        """Return the exact deterministic feature column order for fit and predict."""
        cols: list[str] = list(calendar_feature_names(self.granularity))
        for lag in self.resolved_lags:
            cols.append(f"lag_{lag}")
        for w in self.resolved_rolling_windows:
            cols.extend(
                (f"rolling_mean_{w}", f"rolling_std_{w}", f"rolling_max_{w}")
            )
        for span in self.resolved_ewma_spans:
            cols.append(f"ewma_{span}")
        cols.append(self.yoy_anchor[0])
        cols.extend(
            (
                "sku_history_length",
                "sku_is_cold_start",
                "sku_expanding_mean",
                "sku_expanding_std",
                "sku_expanding_zero_rate",
            )
        )
        for w in self.resolved_zero_rate_windows:
            cols.append(f"rolling_zero_rate_{w}")
        cols.extend(
            (
                "periods_since_last_sale",
                "sku_last_known_price",
                "sku_expanding_mean_price",
                "sku_expanding_mean_orders",
                "sku_expanding_mean_revenue",
                "stock_code_cat",
            )
        )
        return tuple(cols)

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "step_days": self.step_days,
            "lags": list(self.resolved_lags),
            "rolling_windows": list(self.resolved_rolling_windows),
            "zero_rate_windows": list(self.resolved_zero_rate_windows),
            "ewma_spans": list(self.resolved_ewma_spans),
            "yoy_anchor_name": self.yoy_anchor[0],
            "yoy_anchor_lags": list(self.yoy_anchor[1]),
        }


@dataclass(frozen=True)
class TrainingFeaturesResult:
    """Strictly causal training matrix, target vector, and fit-only schema metadata."""

    X: pd.DataFrame
    y: np.ndarray
    keys: pd.DataFrame
    feature_columns: tuple[str, ...]
    stock_code_dtype: pd.CategoricalDtype
    origin_date: pd.Timestamp
    fit_cutoff: pd.Timestamp
    config: FeatureConfig


@dataclass
class RecursiveForecastState:
    """Mutable rollout buffer strictly initialized from ``fit_df`` (zero target leakage)."""

    config: FeatureConfig
    feature_columns: tuple[str, ...]
    stock_code_dtype: pd.CategoricalDtype
    origin_date: pd.Timestamp
    fit_cutoff: pd.Timestamp
    fit_cutoff_step: int
    max_target_step: int
    target_skus: tuple[str, ...]
    sku_to_idx: dict[str, int]
    is_seen_sku: np.ndarray
    sku_min_target_step: np.ndarray
    sku_max_target_step: np.ndarray
    y_buffer: np.ndarray  # shape: (n_target_skus, max_target_step + 1)
    ewma_state: dict[int, np.ndarray]  # span -> shape (n_target_skus,)
    frozen_features: dict[str, np.ndarray]  # Group C cutoff-frozen arrays
    stock_code_cat_codes: pd.Categorical  # aligned to target_skus with exact dtype
    seen_sku_count: int
    cold_start_sku_count: int


# ---------------------------------------------------------------------------
# Input validation, normalization & temporal alignment helpers
# ---------------------------------------------------------------------------


def _normalize_stock_code_series(series: pd.Series, df_name: str) -> pd.Series:
    """Normalize stock_code using nullable StringDtype without casting nulls to 'nan'."""
    if series.isna().any():
        raise ValueError(f"{df_name} contains missing stock_code values.")
    normalized = series.astype("string").str.strip().str.upper()
    if (normalized == "").any():
        raise ValueError(f"{df_name} contains blank stock_code values.")
    return normalized


def _validate_numeric_column(
    series: pd.Series,
    col_name: str,
    df_name: str,
    *,
    allow_nan: bool = False,
    require_non_negative: bool = False,
) -> pd.Series:
    """Validate that a column is numeric (not boolean) with finite non-null values."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{df_name}['{col_name}'] must be numeric, not boolean.")
    if series.dtype == object:
        for val in series.dropna().iloc[:1000]:
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"{df_name}['{col_name}'] must be numeric, not boolean."
                )
    numeric = pd.to_numeric(series, errors="coerce").astype(np.float64)
    if not allow_nan and numeric.isna().any():
        raise ValueError(
            f"{df_name}['{col_name}'] contains missing or non-numeric values."
        )
    non_null = numeric.dropna().to_numpy(dtype=np.float64)
    if non_null.size > 0 and not np.all(np.isfinite(non_null)):
        raise ValueError(f"{df_name}['{col_name}'] contains non-finite values.")
    if require_non_negative and non_null.size > 0 and np.any(non_null < 0.0):
        raise ValueError(f"{df_name}['{col_name}'] contains negative values.")
    return numeric


def validate_and_prepare_demand_df(
    df: pd.DataFrame,
    name: str,
    *,
    granularity: str = "weekly",
    require_target_quantity: bool = True,
    forbid_unseen_sentinel: bool = False,
) -> pd.DataFrame:
    """Validate schema, normalize stock_code, reject duplicates, and sort per SKU."""
    if granularity not in GRANULARITY_STEP_DAYS:
        raise ValueError(
            f"Invalid granularity '{granularity}'. "
            f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
        )
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"{name} must not be empty.")

    req_cols = (
        REQUIRED_FIT_COLUMNS if require_target_quantity else REQUIRED_TARGET_KEY_COLUMNS
    )
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}.")

    out = df.copy()
    out["stock_code"] = _normalize_stock_code_series(out["stock_code"], name)
    if forbid_unseen_sentinel and (out["stock_code"] == UNSEEN_SKU_CATEGORY).any():
        raise ValueError(
            f"{name} contains reserved sentinel stock_code '{UNSEEN_SKU_CATEGORY}'."
        )

    try:
        parsed_dates = pd.to_datetime(out["date"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}['date'] contains unparseable datetime values.") from exc
    if parsed_dates.isna().any():
        raise ValueError(f"{name}['date'] contains missing (NaT) values.")
    if getattr(parsed_dates.dt, "tz", None) is not None:
        parsed_dates = parsed_dates.dt.tz_localize(None)
    out["date"] = parsed_dates

    if require_target_quantity:
        out["total_quantity"] = _validate_numeric_column(
            out["total_quantity"],
            "total_quantity",
            name,
            allow_nan=False,
            require_non_negative=True,
        )
        for aux_col in OPTIONAL_FIT_AUX_COLUMNS:
            if aux_col in out.columns:
                out[aux_col] = _validate_numeric_column(
                    out[aux_col],
                    aux_col,
                    name,
                    allow_nan=True,
                    require_non_negative=False,
                )

    dup_mask = out.duplicated(subset=["stock_code", "date"], keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        raise ValueError(
            f"{name} contains {n_dups} duplicate (stock_code, date) rows; "
            "keys must be unique."
        )

    out = out.sort_values(["stock_code", "date"], kind="mergesort").reset_index(
        drop=True
    )
    return out


def assert_chronological_separation(
    earlier_df: pd.DataFrame,
    later_df: pd.DataFrame,
    *,
    earlier_name: str = "fit_df",
    later_name: str = "target_df",
) -> None:
    """Enforce strict temporal ordering max(earlier.date) < min(later.date)."""
    earlier_max = pd.Timestamp(earlier_df["date"].max())
    later_min = pd.Timestamp(later_df["date"].min())
    if earlier_max >= later_min:
        raise ValueError(
            f"Temporal overlap or inversion detected: "
            f"max({earlier_name}.date)={earlier_max.date()} >= "
            f"min({later_name}.date)={later_min.date()}."
        )


def _dates_to_steps(
    dates: pd.Series | pd.DatetimeIndex,
    origin_date: pd.Timestamp,
    step_days: int,
    df_name: str,
) -> np.ndarray:
    """Convert dates to integer calendar step offsets relative to origin_date."""
    if isinstance(dates, pd.DatetimeIndex):
        delta_days = (dates - origin_date).days.to_numpy(dtype=np.int64)
    else:
        delta_days = (dates - origin_date).dt.days.to_numpy(dtype=np.int64)
    if np.any(delta_days < 0):
        raise ValueError(
            f"{df_name} contains dates earlier than origin_date {origin_date.date()}."
        )
    if np.any((delta_days % step_days) != 0):
        raise ValueError(
            f"{df_name} contains dates misaligned with granularity step_days={step_days} "
            f"relative to origin_date={origin_date.date()}."
        )
    return delta_days // step_days


# ---------------------------------------------------------------------------
# Group A: Deterministic Calendar & Annual Seasonality Features
# ---------------------------------------------------------------------------


def calendar_feature_names(granularity: str) -> tuple[str, ...]:
    """Return deterministic calendar feature names for the specified granularity."""
    if granularity == "weekly":
        return (
            "iso_week",
            "month",
            "quarter",
            "week_of_month",
            "week_sin",
            "week_cos",
            "month_sin",
            "month_cos",
            "is_year_end_q4",
            "is_peak_nov_dec",
        )
    if granularity == "daily":
        return (
            "month",
            "quarter",
            "month_sin",
            "month_cos",
            "is_year_end_q4",
            "is_peak_nov_dec",
            "day_of_week",
            "dow_sin",
            "dow_cos",
            "is_weekend",
            "day_of_year",
            "doy_sin",
            "doy_cos",
        )
    raise ValueError(
        f"Invalid granularity '{granularity}'. "
        f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
    )


def compute_calendar_feature_dict(
    dates: pd.Series | pd.DatetimeIndex,
    granularity: str,
) -> dict[str, np.ndarray]:
    """Compute deterministic Group A calendar features strictly from dates."""
    if granularity not in GRANULARITY_STEP_DAYS:
        raise ValueError(
            f"Invalid granularity '{granularity}'. "
            f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
        )
    dt_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    month = dt_idx.month.to_numpy(dtype=np.float64)
    quarter = dt_idx.quarter.to_numpy(dtype=np.float64)
    month_angle = 2.0 * np.pi * month / 12.0
    month_sin = np.sin(month_angle)
    month_cos = np.cos(month_angle)
    is_year_end_q4 = (month >= 10.0).astype(np.float64)
    is_peak_nov_dec = (month >= 11.0).astype(np.float64)

    if granularity == "weekly":
        iso_week = dt_idx.isocalendar().week.to_numpy(dtype=np.float64)
        week_of_month = (((dt_idx.day.to_numpy(dtype=np.int64) - 1) // 7) + 1).astype(
            np.float64
        )
        week_angle = 2.0 * np.pi * iso_week / 52.0
        return {
            "iso_week": iso_week,
            "month": month,
            "quarter": quarter,
            "week_of_month": week_of_month,
            "week_sin": np.sin(week_angle),
            "week_cos": np.cos(week_angle),
            "month_sin": month_sin,
            "month_cos": month_cos,
            "is_year_end_q4": is_year_end_q4,
            "is_peak_nov_dec": is_peak_nov_dec,
        }

    day_of_week = dt_idx.day_of_week.to_numpy(dtype=np.float64)
    dow_angle = 2.0 * np.pi * day_of_week / 7.0
    is_weekend = (day_of_week >= 5.0).astype(np.float64)
    day_of_year = dt_idx.day_of_year.to_numpy(dtype=np.float64)
    doy_angle = 2.0 * np.pi * day_of_year / 365.25
    return {
        "month": month,
        "quarter": quarter,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "is_year_end_q4": is_year_end_q4,
        "is_peak_nov_dec": is_peak_nov_dec,
        "day_of_week": day_of_week,
        "dow_sin": np.sin(dow_angle),
        "dow_cos": np.cos(dow_angle),
        "is_weekend": is_weekend,
        "day_of_year": day_of_year,
        "doy_sin": np.sin(doy_angle),
        "doy_cos": np.cos(doy_angle),
    }


def add_calendar_features(
    df: pd.DataFrame,
    granularity: str = "weekly",
) -> pd.DataFrame:
    """Return a copy of df augmented with deterministic calendar features from ``date``."""
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain a 'date' column.")
    out = df.copy()
    cal = compute_calendar_feature_dict(out["date"], granularity)
    for col, arr in cal.items():
        out[col] = arr
    return out


# ---------------------------------------------------------------------------
# Vectorized NaN-safe rolling helpers (zero RuntimeWarnings under -W error)
# ---------------------------------------------------------------------------


def _window_stats_no_warn(
    window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute row-wise mean (min_periods=1), std (ddof=1, min_periods=2), and max."""
    n_rows = window.shape[0]
    if window.shape[1] == 0:
        nan_vec = np.full(n_rows, np.nan, dtype=np.float64)
        return nan_vec, nan_vec.copy(), nan_vec.copy()

    valid = ~np.isnan(window)
    count = np.sum(valid, axis=1)
    safe_vals = np.where(valid, window, 0.0)
    total = np.sum(safe_vals, axis=1)
    mean = np.where(count >= 1, total / np.maximum(count, 1), np.nan)

    centered = np.where(valid, window - np.where(count >= 1, mean, 0.0)[:, None], 0.0)
    ss = np.sum(centered * centered, axis=1)
    var = ss / np.maximum(count - 1, 1)
    std = np.where(count >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan)

    masked_for_max = np.where(valid, window, -np.inf)
    max_val = np.where(count >= 1, np.max(masked_for_max, axis=1), np.nan)
    return mean, std, max_val


def _window_zero_rate_no_warn(window: np.ndarray) -> np.ndarray:
    """Compute row-wise fraction of exact 0.0 among non-NaN entries (min_periods=1)."""
    n_rows = window.shape[0]
    if window.shape[1] == 0:
        return np.full(n_rows, np.nan, dtype=np.float64)
    valid = ~np.isnan(window)
    count = np.sum(valid, axis=1)
    zeros = np.sum(valid & (window == 0.0), axis=1)
    return np.where(count >= 1, zeros / np.maximum(count, 1), np.nan)


def _yoy_anchor_mean_no_warn(
    y_mat: np.ndarray,
    sku_indices: np.ndarray,
    step: int,
    anchor_lags: Sequence[int],
) -> np.ndarray:
    """Compute nanmean of y_mat[sku_indices, step - lag] across anchor_lags."""
    n_rows = sku_indices.shape[0]
    total = np.zeros(n_rows, dtype=np.float64)
    count = np.zeros(n_rows, dtype=np.int64)
    for lag in anchor_lags:
        src_step = step - lag
        if src_step >= 0:
            vals = y_mat[sku_indices, src_step]
            valid = ~np.isnan(vals)
            total = np.where(valid, total + vals, total)
            count = count + valid.astype(np.int64)
    return np.where(count >= 1, total / np.maximum(count, 1), np.nan)


# ---------------------------------------------------------------------------
# Internal dense causal simulation over fit_df
# ---------------------------------------------------------------------------


@dataclass
class _FitCausalSimulation:
    """Internal result of stepping causally through ``fit_df``."""

    fit_clean: pd.DataFrame
    origin_date: pd.Timestamp
    fit_cutoff: pd.Timestamp
    fit_cutoff_step: int
    fit_skus: tuple[str, ...]
    fit_sku_to_idx: dict[str, int]
    stock_code_dtype: pd.CategoricalDtype
    y_fit_mat: np.ndarray  # shape: (n_fit_skus, fit_cutoff_step + 1)
    ewma_end_state: dict[int, np.ndarray]  # span -> shape (n_fit_skus,)
    frozen_end_state: dict[str, np.ndarray]  # Group C snapshot after fit_cutoff
    train_feature_arrays: dict[str, np.ndarray] | None


def _run_fit_causal_pass(
    fit_df: pd.DataFrame,
    config: FeatureConfig,
    *,
    collect_training_rows: bool,
) -> _FitCausalSimulation:
    """Run a single vectorized causal pass over ``fit_df`` (strictly ``date < t``)."""
    fit_clean = validate_and_prepare_demand_df(
        fit_df,
        "fit_df",
        granularity=config.granularity,
        require_target_quantity=True,
        forbid_unseen_sentinel=True,
    )
    origin_date = pd.Timestamp(fit_clean["date"].min())
    fit_cutoff = pd.Timestamp(fit_clean["date"].max())
    steps = _dates_to_steps(fit_clean["date"], origin_date, config.step_days, "fit_df")
    fit_cutoff_step = int(steps.max())
    n_steps = fit_cutoff_step + 1

    fit_skus = tuple(sorted(fit_clean["stock_code"].astype(str).unique().tolist()))
    fit_sku_to_idx = {sku: i for i, sku in enumerate(fit_skus)}
    n_skus = len(fit_skus)

    categories = list(fit_skus) + [UNSEEN_SKU_CATEGORY]
    stock_code_dtype = pd.CategoricalDtype(categories=categories, ordered=False)

    row_sku_idx = (
        fit_clean["stock_code"].astype(str).map(fit_sku_to_idx).to_numpy(dtype=np.int64)
    )
    y_vals = fit_clean["total_quantity"].to_numpy(dtype=np.float64)

    y_mat = np.full((n_skus, n_steps), np.nan, dtype=np.float64)
    y_mat[row_sku_idx, steps] = y_vals

    has_price = "avg_price" in fit_clean.columns
    has_orders = "order_count" in fit_clean.columns
    has_revenue = "total_revenue" in fit_clean.columns

    price_mat = np.full((n_skus, n_steps), np.nan, dtype=np.float64)
    orders_mat = np.full((n_skus, n_steps), np.nan, dtype=np.float64)
    revenue_mat = np.full((n_skus, n_steps), np.nan, dtype=np.float64)
    if has_price:
        price_mat[row_sku_idx, steps] = fit_clean["avg_price"].to_numpy(dtype=np.float64)
    if has_orders:
        orders_mat[row_sku_idx, steps] = fit_clean["order_count"].to_numpy(
            dtype=np.float64
        )
    if has_revenue:
        revenue_mat[row_sku_idx, steps] = fit_clean["total_revenue"].to_numpy(
            dtype=np.float64
        )

    lags = config.resolved_lags
    roll_windows = config.resolved_rolling_windows
    zero_windows = config.resolved_zero_rate_windows
    ewma_spans = config.resolved_ewma_spans
    yoy_name, yoy_lags = config.yoy_anchor

    # Prepare output arrays for training rows if requested
    n_rows = len(fit_clean)
    train_arrays: dict[str, np.ndarray] | None = None
    step_row_groups: list[np.ndarray] | None = None
    if collect_training_rows:
        train_arrays = {}
        for lag in lags:
            train_arrays[f"lag_{lag}"] = np.full(n_rows, np.nan, dtype=np.float64)
        for w in roll_windows:
            train_arrays[f"rolling_mean_{w}"] = np.full(n_rows, np.nan, dtype=np.float64)
            train_arrays[f"rolling_std_{w}"] = np.full(n_rows, np.nan, dtype=np.float64)
            train_arrays[f"rolling_max_{w}"] = np.full(n_rows, np.nan, dtype=np.float64)
        for span in ewma_spans:
            train_arrays[f"ewma_{span}"] = np.full(n_rows, np.nan, dtype=np.float64)
        train_arrays[yoy_name] = np.full(n_rows, np.nan, dtype=np.float64)
        for col in (
            "sku_history_length",
            "sku_is_cold_start",
            "sku_expanding_mean",
            "sku_expanding_std",
            "sku_expanding_zero_rate",
            "periods_since_last_sale",
            "sku_last_known_price",
            "sku_expanding_mean_price",
            "sku_expanding_mean_orders",
            "sku_expanding_mean_revenue",
        ):
            train_arrays[col] = np.full(n_rows, np.nan, dtype=np.float64)
        for w in zero_windows:
            train_arrays[f"rolling_zero_rate_{w}"] = np.full(
                n_rows, np.nan, dtype=np.float64
            )

        # Group row indices by calendar step in O(n_rows)
        order = np.argsort(steps, kind="mergesort")
        sorted_steps = steps[order]
        split_pts = np.searchsorted(sorted_steps, np.arange(n_steps + 1))
        step_row_groups = [order[split_pts[t] : split_pts[t + 1]] for t in range(n_steps)]

    # Running causal states (strictly < t)
    obs_count = np.zeros(n_skus, dtype=np.int64)
    welford_mean = np.zeros(n_skus, dtype=np.float64)
    welford_m2 = np.zeros(n_skus, dtype=np.float64)
    zero_count = np.zeros(n_skus, dtype=np.int64)
    last_sale_step = np.full(n_skus, -1, dtype=np.int64)

    last_known_price = np.full(n_skus, np.nan, dtype=np.float64)
    price_sum = np.zeros(n_skus, dtype=np.float64)
    price_count = np.zeros(n_skus, dtype=np.int64)
    orders_sum = np.zeros(n_skus, dtype=np.float64)
    orders_count = np.zeros(n_skus, dtype=np.int64)
    revenue_sum = np.zeros(n_skus, dtype=np.float64)
    revenue_count = np.zeros(n_skus, dtype=np.int64)

    ewma_state: dict[int, np.ndarray] = {
        span: np.full(n_skus, np.nan, dtype=np.float64) for span in ewma_spans
    }
    ewma_alphas: dict[int, float] = {span: 2.0 / (span + 1.0) for span in ewma_spans}

    for t in range(n_steps):
        # 1) Record strictly causal features for all rows at step t BEFORE observing t
        if collect_training_rows and train_arrays is not None and step_row_groups is not None:
            rows_t = step_row_groups[t]
            if rows_t.size > 0:
                skus_t = row_sku_idx[rows_t]
                for lag in lags:
                    src = t - lag
                    if src >= 0:
                        train_arrays[f"lag_{lag}"][rows_t] = y_mat[skus_t, src]

                for w in roll_windows:
                    start = max(0, t - w)
                    win = y_mat[skus_t, start:t]
                    r_mean, r_std, r_max = _window_stats_no_warn(win)
                    train_arrays[f"rolling_mean_{w}"][rows_t] = r_mean
                    train_arrays[f"rolling_std_{w}"][rows_t] = r_std
                    train_arrays[f"rolling_max_{w}"][rows_t] = r_max

                for span in ewma_spans:
                    train_arrays[f"ewma_{span}"][rows_t] = ewma_state[span][skus_t]

                train_arrays[yoy_name][rows_t] = _yoy_anchor_mean_no_warn(
                    y_mat, skus_t, t, yoy_lags
                )

                cnt_t = obs_count[skus_t]
                train_arrays["sku_history_length"][rows_t] = cnt_t.astype(np.float64)
                train_arrays["sku_is_cold_start"][rows_t] = (cnt_t == 0).astype(
                    np.float64
                )
                train_arrays["sku_expanding_mean"][rows_t] = np.where(
                    cnt_t >= 1, welford_mean[skus_t], np.nan
                )
                train_arrays["sku_expanding_std"][rows_t] = np.where(
                    cnt_t >= 2,
                    np.sqrt(np.maximum(welford_m2[skus_t] / np.maximum(cnt_t - 1, 1), 0.0)),
                    np.nan,
                )
                train_arrays["sku_expanding_zero_rate"][rows_t] = np.where(
                    cnt_t >= 1,
                    zero_count[skus_t] / np.maximum(cnt_t, 1),
                    np.nan,
                )

                for w in zero_windows:
                    start = max(0, t - w)
                    win = y_mat[skus_t, start:t]
                    train_arrays[f"rolling_zero_rate_{w}"][rows_t] = (
                        _window_zero_rate_no_warn(win)
                    )

                lss_t = last_sale_step[skus_t]
                train_arrays["periods_since_last_sale"][rows_t] = np.where(
                    lss_t >= 0, (t - lss_t).astype(np.float64), np.nan
                )

                train_arrays["sku_last_known_price"][rows_t] = last_known_price[skus_t]
                p_cnt = price_count[skus_t]
                train_arrays["sku_expanding_mean_price"][rows_t] = np.where(
                    p_cnt >= 1, price_sum[skus_t] / np.maximum(p_cnt, 1), np.nan
                )
                o_cnt = orders_count[skus_t]
                train_arrays["sku_expanding_mean_orders"][rows_t] = np.where(
                    o_cnt >= 1, orders_sum[skus_t] / np.maximum(o_cnt, 1), np.nan
                )
                r_cnt = revenue_count[skus_t]
                train_arrays["sku_expanding_mean_revenue"][rows_t] = np.where(
                    r_cnt >= 1, revenue_sum[skus_t] / np.maximum(r_cnt, 1), np.nan
                )

        # 2) Update causal states with observations at step t
        y_t = y_mat[:, t]
        obs_mask = ~np.isnan(y_t)
        if np.any(obs_mask):
            idx = np.flatnonzero(obs_mask)
            yv = y_t[idx]

            # Welford online mean & M2 update
            new_cnt = obs_count[idx] + 1
            delta = yv - welford_mean[idx]
            new_mean = welford_mean[idx] + delta / new_cnt
            delta2 = yv - new_mean
            welford_m2[idx] = np.where(
                new_cnt == 1, 0.0, welford_m2[idx] + delta * delta2
            )
            welford_mean[idx] = new_mean
            obs_count[idx] = new_cnt

            zero_count[idx] += (yv == 0.0).astype(np.int64)
            pos_idx = idx[yv > 0.0]
            if pos_idx.size > 0:
                last_sale_step[pos_idx] = t

            for span, alpha in ewma_alphas.items():
                prev = ewma_state[span][idx]
                ewma_state[span][idx] = np.where(
                    np.isnan(prev), yv, alpha * yv + (1.0 - alpha) * prev
                )

        if has_price:
            p_t = price_mat[:, t]
            p_mask = ~np.isnan(p_t)
            if np.any(p_mask):
                p_idx = np.flatnonzero(p_mask)
                pv = p_t[p_idx]
                last_known_price[p_idx] = pv
                price_sum[p_idx] += pv
                price_count[p_idx] += 1

        if has_orders:
            o_t = orders_mat[:, t]
            o_mask = ~np.isnan(o_t)
            if np.any(o_mask):
                o_idx = np.flatnonzero(o_mask)
                orders_sum[o_idx] += o_t[o_idx]
                orders_count[o_idx] += 1

        if has_revenue:
            r_t = revenue_mat[:, t]
            r_mask = ~np.isnan(r_t)
            if np.any(r_mask):
                r_idx = np.flatnonzero(r_mask)
                revenue_sum[r_idx] += r_t[r_idx]
                revenue_count[r_idx] += 1

    # Snapshot Group C cutoff-frozen state immediately after observing fit_cutoff_step
    post_cutoff_step = fit_cutoff_step + 1
    frozen_end_state: dict[str, np.ndarray] = {
        "sku_history_length": obs_count.astype(np.float64),
        "sku_is_cold_start": (obs_count == 0).astype(np.float64),
        "sku_expanding_mean": np.where(obs_count >= 1, welford_mean, np.nan),
        "sku_expanding_std": np.where(
            obs_count >= 2,
            np.sqrt(np.maximum(welford_m2 / np.maximum(obs_count - 1, 1), 0.0)),
            np.nan,
        ),
        "sku_expanding_zero_rate": np.where(
            obs_count >= 1, zero_count / np.maximum(obs_count, 1), np.nan
        ),
        "periods_since_last_sale": np.where(
            last_sale_step >= 0,
            (post_cutoff_step - last_sale_step).astype(np.float64),
            np.nan,
        ),
        "sku_last_known_price": last_known_price.copy(),
        "sku_expanding_mean_price": np.where(
            price_count >= 1, price_sum / np.maximum(price_count, 1), np.nan
        ),
        "sku_expanding_mean_orders": np.where(
            orders_count >= 1, orders_sum / np.maximum(orders_count, 1), np.nan
        ),
        "sku_expanding_mean_revenue": np.where(
            revenue_count >= 1, revenue_sum / np.maximum(revenue_count, 1), np.nan
        ),
    }
    for w in zero_windows:
        start = max(0, post_cutoff_step - w)
        win = y_mat[:, start:post_cutoff_step]
        frozen_end_state[f"rolling_zero_rate_{w}"] = _window_zero_rate_no_warn(win)

    return _FitCausalSimulation(
        fit_clean=fit_clean,
        origin_date=origin_date,
        fit_cutoff=fit_cutoff,
        fit_cutoff_step=fit_cutoff_step,
        fit_skus=fit_skus,
        fit_sku_to_idx=fit_sku_to_idx,
        stock_code_dtype=stock_code_dtype,
        y_fit_mat=y_mat,
        ewma_end_state=ewma_state,
        frozen_end_state=frozen_end_state,
        train_feature_arrays=train_arrays,
    )


# ---------------------------------------------------------------------------
# Public API: Training Feature Builder & Recursive Forecast State
# ---------------------------------------------------------------------------


def build_training_features(
    fit_df: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> TrainingFeaturesResult:
    """Build strictly causal training features ``X`` and target ``y`` from ``fit_df``.

    Every lag, rolling, intermittency, price, order, revenue, and SKU summary
    feature at row ``(s, t)`` uses strictly observations with ``date < t``.
    """
    cfg = config if config is not None else FeatureConfig()
    sim = _run_fit_causal_pass(fit_df, cfg, collect_training_rows=True)
    assert sim.train_feature_arrays is not None

    cal_dict = compute_calendar_feature_dict(sim.fit_clean["date"], cfg.granularity)
    feature_cols = cfg.feature_columns()

    data: dict[str, Any] = {}
    for col in feature_cols:
        if col in cal_dict:
            data[col] = cal_dict[col]
        elif col == "stock_code_cat":
            data[col] = pd.Categorical(
                sim.fit_clean["stock_code"].astype(str),
                dtype=sim.stock_code_dtype,
            )
        else:
            data[col] = sim.train_feature_arrays[col]

    X = pd.DataFrame(data, columns=list(feature_cols))
    y = sim.fit_clean["total_quantity"].to_numpy(dtype=np.float64, copy=True)
    keys = sim.fit_clean[["date", "stock_code"]].copy()

    return TrainingFeaturesResult(
        X=X,
        y=y,
        keys=keys,
        feature_columns=feature_cols,
        stock_code_dtype=sim.stock_code_dtype,
        origin_date=sim.origin_date,
        fit_cutoff=sim.fit_cutoff,
        config=cfg,
    )


def init_recursive_state(
    fit_df: pd.DataFrame,
    target_df: pd.DataFrame,
    config: FeatureConfig | None = None,
    *,
    expected_feature_columns: Sequence[str] | None = None,
    expected_stock_code_dtype: pd.CategoricalDtype | None = None,
) -> RecursiveForecastState:
    """Initialize leak-free recursive forecast state strictly from ``fit_df``.

    Structurally drops all target-period demand and auxiliary columns
    (``total_quantity``, ``total_revenue``, ``avg_price``, ``order_count``)
    from ``target_df`` before constructing any forecast state.
    """
    cfg = config if config is not None else FeatureConfig()
    sim = _run_fit_causal_pass(fit_df, cfg, collect_training_rows=False)

    # Structurally isolate ONLY (date, stock_code) from target_df — zero target leakage
    missing_keys = [c for c in REQUIRED_TARGET_KEY_COLUMNS if c not in target_df.columns]
    if missing_keys:
        raise ValueError(f"target_df is missing required columns: {missing_keys}.")
    target_keys_only = validate_and_prepare_demand_df(
        target_df[list(REQUIRED_TARGET_KEY_COLUMNS)].copy(),
        "target_df",
        granularity=cfg.granularity,
        require_target_quantity=False,
        forbid_unseen_sentinel=False,
    )
    assert_chronological_separation(
        sim.fit_clean, target_keys_only, earlier_name="fit_df", later_name="target_df"
    )

    target_steps = _dates_to_steps(
        target_keys_only["date"], sim.origin_date, cfg.step_days, "target_df"
    )
    max_target_step = int(target_steps.max())

    feature_cols = cfg.feature_columns()
    if expected_feature_columns is not None and tuple(expected_feature_columns) != feature_cols:
        raise ValueError(
            "Feature column mismatch between fitted model and recursive forecast state."
        )
    stock_code_dtype = (
        expected_stock_code_dtype
        if expected_stock_code_dtype is not None
        else sim.stock_code_dtype
    )

    target_skus = tuple(
        sorted(target_keys_only["stock_code"].astype(str).unique().tolist())
    )
    sku_to_idx = {sku: i for i, sku in enumerate(target_skus)}
    n_target_skus = len(target_skus)

    # Per-SKU min and max requested target step
    target_sku_arr = (
        target_keys_only["stock_code"].astype(str).map(sku_to_idx).to_numpy(dtype=np.int64)
    )
    sku_min_step = np.full(n_target_skus, max_target_step + 1, dtype=np.int64)
    sku_max_step = np.full(n_target_skus, -1, dtype=np.int64)
    np.minimum.at(sku_min_step, target_sku_arr, target_steps)
    np.maximum.at(sku_max_step, target_sku_arr, target_steps)

    # Allocate rollout demand buffer and copy strictly observed fit_df history
    y_buffer = np.full((n_target_skus, max_target_step + 1), np.nan, dtype=np.float64)
    ewma_state: dict[int, np.ndarray] = {
        span: np.full(n_target_skus, np.nan, dtype=np.float64)
        for span in cfg.resolved_ewma_spans
    }

    frozen_features: dict[str, np.ndarray] = {
        col: np.full(n_target_skus, np.nan, dtype=np.float64)
        for col in sim.frozen_end_state
    }
    frozen_features["sku_history_length"] = np.zeros(n_target_skus, dtype=np.float64)
    frozen_features["sku_is_cold_start"] = np.ones(n_target_skus, dtype=np.float64)

    is_seen_sku = np.zeros(n_target_skus, dtype=bool)
    cat_labels: list[str] = []
    fit_cols_len = sim.fit_cutoff_step + 1

    valid_cat_set = set(stock_code_dtype.categories.tolist())
    for t_idx, sku in enumerate(target_skus):
        fit_idx = sim.fit_sku_to_idx.get(sku)
        if fit_idx is not None:
            is_seen_sku[t_idx] = True
            y_buffer[t_idx, :fit_cols_len] = sim.y_fit_mat[fit_idx, :fit_cols_len]
            for span in cfg.resolved_ewma_spans:
                ewma_state[span][t_idx] = sim.ewma_end_state[span][fit_idx]
            for col, arr in sim.frozen_end_state.items():
                frozen_features[col][t_idx] = arr[fit_idx]
            cat_labels.append(sku if sku in valid_cat_set else UNSEEN_SKU_CATEGORY)
        else:
            cat_labels.append(UNSEEN_SKU_CATEGORY)

    stock_code_cat_codes = pd.Categorical(cat_labels, dtype=stock_code_dtype)
    seen_sku_count = int(np.sum(is_seen_sku))
    cold_start_sku_count = int(n_target_skus - seen_sku_count)

    return RecursiveForecastState(
        config=cfg,
        feature_columns=feature_cols,
        stock_code_dtype=stock_code_dtype,
        origin_date=sim.origin_date,
        fit_cutoff=sim.fit_cutoff,
        fit_cutoff_step=sim.fit_cutoff_step,
        max_target_step=max_target_step,
        target_skus=target_skus,
        sku_to_idx=sku_to_idx,
        is_seen_sku=is_seen_sku,
        sku_min_target_step=sku_min_step,
        sku_max_target_step=sku_max_step,
        y_buffer=y_buffer,
        ewma_state=ewma_state,
        frozen_features=frozen_features,
        stock_code_cat_codes=stock_code_cat_codes,
        seen_sku_count=seen_sku_count,
        cold_start_sku_count=cold_start_sku_count,
    )


def get_active_sku_indices_for_step(
    state: RecursiveForecastState,
    step: int,
) -> np.ndarray:
    """Return indices of target SKUs active for recursive prediction at ``step``."""
    active_seen = state.is_seen_sku & (step <= state.sku_max_target_step)
    active_unseen = (
        (~state.is_seen_sku)
        & (step >= state.sku_min_target_step)
        & (step <= state.sku_max_target_step)
    )
    return np.flatnonzero(active_seen | active_unseen)


def build_step_features(
    state: RecursiveForecastState,
    step: int,
    active_sku_indices: np.ndarray,
) -> pd.DataFrame:
    """Build exact-schema feature DataFrame for ``active_sku_indices`` at ``step``.

    Guarantees identical feature column ordering and ``stock_code_cat``
    ``CategoricalDtype`` to ``build_training_features``.
    """
    cfg = state.config
    step_date = state.origin_date + pd.Timedelta(days=int(step * cfg.step_days))
    n_active = active_sku_indices.shape[0]
    cal_single = compute_calendar_feature_dict(pd.DatetimeIndex([step_date]), cfg.granularity)

    data: dict[str, Any] = {}
    for col, arr in cal_single.items():
        data[col] = np.full(n_active, float(arr[0]), dtype=np.float64)

    for lag in cfg.resolved_lags:
        src = step - lag
        if src >= 0:
            data[f"lag_{lag}"] = state.y_buffer[active_sku_indices, src].copy()
        else:
            data[f"lag_{lag}"] = np.full(n_active, np.nan, dtype=np.float64)

    for w in cfg.resolved_rolling_windows:
        start = max(0, step - w)
        win = state.y_buffer[active_sku_indices, start:step]
        r_mean, r_std, r_max = _window_stats_no_warn(win)
        data[f"rolling_mean_{w}"] = r_mean
        data[f"rolling_std_{w}"] = r_std
        data[f"rolling_max_{w}"] = r_max

    for span in cfg.resolved_ewma_spans:
        data[f"ewma_{span}"] = state.ewma_state[span][active_sku_indices].copy()

    yoy_name, yoy_lags = cfg.yoy_anchor
    data[yoy_name] = _yoy_anchor_mean_no_warn(
        state.y_buffer, active_sku_indices, step, yoy_lags
    )

    for col, arr in state.frozen_features.items():
        data[col] = arr[active_sku_indices].copy()

    data["stock_code_cat"] = state.stock_code_cat_codes[active_sku_indices]

    return pd.DataFrame(data, columns=list(state.feature_columns))


def update_recursive_state(
    state: RecursiveForecastState,
    step: int,
    active_sku_indices: np.ndarray,
    y_pred_clipped: np.ndarray,
) -> None:
    """Append clipped predictions at ``step`` into the recursive buffer and EWMA state."""
    state.y_buffer[active_sku_indices, step] = y_pred_clipped
    for span in state.config.resolved_ewma_spans:
        alpha = 2.0 / (span + 1.0)
        prev = state.ewma_state[span][active_sku_indices]
        state.ewma_state[span][active_sku_indices] = np.where(
            np.isnan(prev), y_pred_clipped, alpha * y_pred_clipped + (1.0 - alpha) * prev
        )
