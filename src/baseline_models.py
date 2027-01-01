"""Classical statistical demand forecasting baselines and evaluation runner.

Implements leak-free, multi-step SKU-level classical baseline forecasters
aligned with the seminar paper exposé and integrated with ``src/data_prep.py``
and ``src/evaluation.py``:

- ``naive``: last-observed-value persistence anchor
- ``seasonal_naive``: seasonal-cycle repetition anchor
- ``moving_average``: configurable trailing window ``k`` (tunable strictly on
  ``train -> val``, never ``test``)
- ``ses``: Simple Exponential Smoothing (``statsmodels``)
- ``holt``: Holt's Linear Trend (``statsmodels``, damped trend by default)
- ``holt_winters``: Holt-Winters Additive Seasonal (``statsmodels``, additive
  seasonality + damped trend by default)

Enforces strict chronological separation, duplicate ``(stock_code, date)`` key
rejection, chronological per-SKU sorting, exact calendar step-offset horizon
alignment, deterministic short-history / constant-series / cold-start fallback
chains with complete run metadata, and non-negative finite demand forecasts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import (
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.evaluation import (
    RANKABLE_METRICS,
    REQUIRED_FORECAST_COLUMNS,
    EvaluationResult,
    build_sku_segments,
    compare_models,
    export_evaluation_results,
    validate_forecasts_df,
)

SUPPORTED_BASELINE_MODELS: tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "moving_average",
    "ses",
    "holt",
    "holt_winters",
)

GRANULARITY_STEP_DAYS: dict[str, int] = {
    "weekly": 7,
    "daily": 1,
}

DEFAULT_SEASONAL_PERIODS: dict[str, int] = {
    "weekly": 4,
    "daily": 7,
}

DEFAULT_MA_WINDOW: dict[str, int] = {
    "weekly": 4,
    "daily": 7,
}

DEFAULT_MA_CANDIDATE_WINDOWS: dict[str, tuple[int, ...]] = {
    "weekly": (2, 4, 8, 12),
    "daily": (3, 7, 14, 28),
}

VALID_TEST_FIT_MODES: frozenset[str] = frozenset({"train_val", "train_only"})
VALID_EVAL_SPLITS: frozenset[str] = frozenset({"val", "test", "both"})
VALID_INIT_METHODS: frozenset[str] = frozenset({"estimated", "heuristic"})

MIN_OBS_SES: int = 2
MIN_OBS_HOLT: int = 4

REQUIRED_DEMAND_COLUMNS: tuple[str, ...] = ("date", "stock_code", "total_quantity")


# ---------------------------------------------------------------------------
# Configuration & structured result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for classical baseline forecasting and evaluation."""

    granularity: str = "weekly"
    ma_window: int | None = None
    ma_candidate_windows: tuple[int, ...] | None = None
    seasonal_periods: int | None = None
    damped_trend: bool = True
    initialization_method: str = "estimated"
    use_brute: bool = False
    rank_by: str = "rmse"
    test_fit_mode: str = "train_val"

    def __post_init__(self) -> None:
        if self.granularity not in GRANULARITY_STEP_DAYS:
            raise ValueError(
                f"Invalid granularity '{self.granularity}'. "
                f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
            )
        if self.ma_window is not None:
            if isinstance(self.ma_window, bool) or not isinstance(self.ma_window, int):
                raise ValueError("ma_window must be a positive integer.")
            if self.ma_window < 1:
                raise ValueError(f"ma_window must be >= 1, got {self.ma_window}.")
        if self.ma_candidate_windows is not None:
            if len(self.ma_candidate_windows) == 0:
                raise ValueError("ma_candidate_windows must not be empty.")
            for k in self.ma_candidate_windows:
                if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                    raise ValueError(
                        f"All ma_candidate_windows entries must be integers >= 1, got {k!r}."
                    )
        if self.seasonal_periods is not None:
            if isinstance(self.seasonal_periods, bool) or not isinstance(
                self.seasonal_periods, int
            ):
                raise ValueError("seasonal_periods must be an integer >= 2.")
            if self.seasonal_periods < 2:
                raise ValueError(
                    f"seasonal_periods must be >= 2, got {self.seasonal_periods}."
                )
        if self.initialization_method not in VALID_INIT_METHODS:
            raise ValueError(
                f"Invalid initialization_method '{self.initialization_method}'. "
                f"Supported values: {sorted(VALID_INIT_METHODS)}."
            )
        if self.rank_by not in RANKABLE_METRICS:
            raise ValueError(
                f"Invalid rank_by metric '{self.rank_by}'. "
                f"Supported values: {sorted(RANKABLE_METRICS)}."
            )
        if self.test_fit_mode not in VALID_TEST_FIT_MODES:
            raise ValueError(
                f"Invalid test_fit_mode '{self.test_fit_mode}'. "
                f"Supported values: {sorted(VALID_TEST_FIT_MODES)}."
            )

    @property
    def step_days(self) -> int:
        return GRANULARITY_STEP_DAYS[self.granularity]

    @property
    def resolved_seasonal_periods(self) -> int:
        if self.seasonal_periods is not None:
            return self.seasonal_periods
        return DEFAULT_SEASONAL_PERIODS[self.granularity]

    @property
    def resolved_ma_window(self) -> int:
        if self.ma_window is not None:
            return self.ma_window
        return DEFAULT_MA_WINDOW[self.granularity]

    @property
    def resolved_ma_candidate_windows(self) -> tuple[int, ...]:
        if self.ma_candidate_windows is not None:
            return tuple(sorted(set(self.ma_candidate_windows)))
        return DEFAULT_MA_CANDIDATE_WINDOWS[self.granularity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "step_days": self.step_days,
            "ma_window": self.resolved_ma_window,
            "ma_window_explicit": self.ma_window,
            "ma_candidate_windows": list(self.resolved_ma_candidate_windows),
            "seasonal_periods": self.resolved_seasonal_periods,
            "damped_trend": self.damped_trend,
            "initialization_method": self.initialization_method,
            "use_brute": self.use_brute,
            "rank_by": self.rank_by,
            "test_fit_mode": self.test_fit_mode,
        }


@dataclass(frozen=True)
class ModelRunMetadata:
    """Structured execution, fallback, clipping, and warning audit per model."""

    model_name: str
    granularity: str
    fit_split: str
    target_split: str
    hyperparameters: dict[str, Any]
    n_target_skus: int
    n_target_rows: int
    runtime_seconds: float
    resolution_counts: dict[str, int]
    native_sku_count: int
    constant_series_sku_count: int
    cold_start_sku_count: int
    fallback_sku_count: int
    clipped_negative_prediction_count: int
    clipped_negative_sku_count: int
    convergence_warning_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "granularity": self.granularity,
            "fit_split": self.fit_split,
            "target_split": self.target_split,
            "hyperparameters": self.hyperparameters,
            "n_target_skus": self.n_target_skus,
            "n_target_rows": self.n_target_rows,
            "runtime_seconds": round(self.runtime_seconds, 4),
            "resolution_counts": dict(sorted(self.resolution_counts.items())),
            "native_sku_count": self.native_sku_count,
            "constant_series_sku_count": self.constant_series_sku_count,
            "cold_start_sku_count": self.cold_start_sku_count,
            "fallback_sku_count": self.fallback_sku_count,
            "clipped_negative_prediction_count": self.clipped_negative_prediction_count,
            "clipped_negative_sku_count": self.clipped_negative_sku_count,
            "convergence_warning_count": self.convergence_warning_count,
        }


@dataclass(frozen=True)
class BaselineForecastOutput:
    """Standardized forecast DataFrame and run metadata for a single model."""

    forecasts: pd.DataFrame
    metadata: ModelRunMetadata


@dataclass(frozen=True)
class MovingAverageTuningResult:
    """Result of leak-free Moving Average window selection on train -> val."""

    best_window: int
    rank_by: str
    candidates: tuple[int, ...]
    comparison: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        records = self.comparison.to_dict(orient="records")
        return {
            "best_window": self.best_window,
            "rank_by": self.rank_by,
            "candidates": list(self.candidates),
            "tuning_scope": "train_to_val_only",
            "results": _sanitize_for_json(records),
        }


@dataclass(frozen=True)
class BaselineSuiteResult:
    """Aggregated forecasts, metadata, tuning diagnostics, and evaluation tables."""

    granularity: str
    eval_split: str
    fit_split: str
    test_fit_mode: str | None
    segment_fit_split: str
    forecasts: dict[str, pd.DataFrame]
    model_metadata: dict[str, ModelRunMetadata]
    evaluation: EvaluationResult
    ma_tuning: MovingAverageTuningResult | None
    total_runtime_seconds: float
    config: dict[str, Any]


@dataclass(frozen=True)
class _SingleSkuOutcome:
    """Internal outcome of forecasting one SKU."""

    preds: np.ndarray
    resolution: str
    clipped_count: int
    convergence_warnings: int


# ---------------------------------------------------------------------------
# Nullable string normalization, JSON sanitization & input validation
# ---------------------------------------------------------------------------


def _normalize_nullable_string_series(
    series: pd.Series,
    *,
    uppercase: bool = False,
) -> pd.Series:
    """Normalize string identifiers safely without stringifying genuine nulls."""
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


def _sanitize_for_json(value: Any) -> Any:
    """Recursively sanitize objects for strict RFC 8259 JSON (allow_nan=False)."""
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


def _write_strict_json(path: Path, payload: Any) -> None:
    sanitized = _sanitize_for_json(payload)
    serialized = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    path.write_text(serialized, encoding="utf-8")


def _validate_and_prepare_demand_df(
    df: pd.DataFrame,
    name: str,
    *,
    quantity_col: str = "total_quantity",
) -> pd.DataFrame:
    """Validate demand split schema, reject duplicate keys, and sort chronologically."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"{name} must not be empty.")

    required = ("date", "stock_code", quantity_col)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}. "
            f"Expected at least {list(required)}."
        )

    out = pd.DataFrame(index=df.index)

    if pd.api.types.is_datetime64_any_dtype(df["date"]):
        parsed_dates = df["date"]
    else:
        parsed_dates = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError(f"{name} contains missing or unparseable 'date' values.")
    out["date"] = parsed_dates

    norm_codes = _normalize_nullable_string_series(df["stock_code"], uppercase=True)
    if norm_codes.isna().any():
        raise ValueError(f"{name} contains missing or blank 'stock_code' values.")
    out["stock_code"] = norm_codes

    qty_series = df[quantity_col]
    if pd.api.types.is_bool_dtype(qty_series.dtype):
        raise ValueError(
            f"{name} '{quantity_col}' must contain numeric values, not booleans."
        )
    raw_qty = qty_series.to_numpy()
    if raw_qty.dtype == object:
        for item in raw_qty:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError(
                    f"{name} '{quantity_col}' must contain numeric values, not booleans."
                )
    try:
        qty_arr = raw_qty.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} '{quantity_col}' must contain numeric values."
        ) from exc

    if not np.all(np.isfinite(qty_arr)):
        raise ValueError(
            f"{name} '{quantity_col}' contains non-finite values (NaN or inf)."
        )
    if np.any(qty_arr < 0.0):
        raise ValueError(
            f"{name} '{quantity_col}' contains negative values; demand must be non-negative."
        )
    out[quantity_col] = qty_arr

    dup_mask = out.duplicated(subset=["stock_code", "date"], keep=False)
    if dup_mask.any():
        dup_count = int(dup_mask.sum())
        raise ValueError(
            f"{name} contains duplicate (stock_code, date) keys "
            f"({dup_count} conflicting rows)."
        )

    out = out.sort_values(
        by=["stock_code", "date"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return out


def _assert_chronological_separation(
    earlier_df: pd.DataFrame,
    later_df: pd.DataFrame,
    *,
    earlier_name: str = "fit_df",
    later_name: str = "target_df",
) -> None:
    """Enforce strict temporal separation: max(earlier.date) < min(later.date)."""
    max_earlier = earlier_df["date"].max()
    min_later = later_df["date"].min()
    if max_earlier >= min_later:
        raise ValueError(
            f"Temporal leakage / overlap detected: max({earlier_name}.date) "
            f"({max_earlier.date()}) must be strictly earlier than "
            f"min({later_name}.date) ({min_later.date()})."
        )


def _compute_calendar_steps(
    last_fit_date: pd.Timestamp,
    target_dates: pd.Series | np.ndarray,
    step_days: int,
    stock_code: str,
) -> np.ndarray:
    """Compute 1-indexed integer period offsets h = (target_date - last_fit_date) / step_days."""
    target_index = pd.DatetimeIndex(target_dates)
    deltas = target_index - pd.Timestamp(last_fit_date)
    step = pd.Timedelta(days=step_days)
    zero = pd.Timedelta(0)

    if bool((deltas <= zero).any()):
        raise ValueError(
            f"Target dates for SKU '{stock_code}' are not strictly after "
            f"last_fit_date ({pd.Timestamp(last_fit_date).date()})."
        )
    if bool((deltas % step != zero).any()):
        raise ValueError(
            f"Target dates for SKU '{stock_code}' are not aligned to "
            f"{step_days}-day granularity relative to last_fit_date "
            f"({pd.Timestamp(last_fit_date).date()})."
        )
    return (deltas // step).to_numpy(dtype=np.int64)


# ---------------------------------------------------------------------------
# Single-SKU baseline forecasters & deterministic fallback engine
# ---------------------------------------------------------------------------


def _finalize_predictions(
    raw_preds: np.ndarray,
    resolution: str,
    convergence_warnings: int = 0,
) -> _SingleSkuOutcome:
    """Enforce finite, non-negative float64 predictions and count clipped points."""
    arr = np.asarray(raw_preds, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Non-finite forecast values encountered after resolution '{resolution}'."
        )
    clipped_count = int(np.sum(arr < 0.0))
    clipped = np.clip(arr, 0.0, None)
    clipped = np.where(clipped == 0.0, 0.0, clipped)
    return _SingleSkuOutcome(
        preds=clipped,
        resolution=resolution,
        clipped_count=clipped_count,
        convergence_warnings=convergence_warnings,
    )


def _fit_statsmodels_forecast(
    builder: Any,
    max_step: int,
    *,
    use_brute: bool,
) -> tuple[np.ndarray | None, int]:
    """Fit a statsmodels Holt-Winters family model with scoped warning capture."""
    conv_warnings = 0
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = builder()
            fitted = model.fit(optimized=True, use_brute=use_brute)
            raw = np.asarray(fitted.forecast(max_step), dtype=np.float64)
        for rec in caught:
            if issubclass(rec.category, ConvergenceWarning):
                conv_warnings += 1
        if raw.shape != (max_step,) or not np.all(np.isfinite(raw)):
            return None, conv_warnings
        return raw, conv_warnings
    except Exception:
        return None, conv_warnings


def _forecast_sku_naive(
    y: np.ndarray | None,
    steps: np.ndarray | None,
    n_target: int,
) -> _SingleSkuOutcome:
    if y is None or y.size == 0:
        return _finalize_predictions(np.zeros(n_target, dtype=np.float64), "cold_start_zero")
    return _finalize_predictions(np.full(n_target, float(y[-1]), dtype=np.float64), "native")


def _forecast_sku_seasonal_naive(
    y: np.ndarray | None,
    steps: np.ndarray | None,
    n_target: int,
    seasonal_periods: int,
) -> _SingleSkuOutcome:
    if y is None or y.size == 0:
        return _finalize_predictions(np.zeros(n_target, dtype=np.float64), "cold_start_zero")
    if y.size < seasonal_periods:
        return _finalize_predictions(
            np.full(n_target, float(y[-1]), dtype=np.float64),
            "fallback_to_naive_insufficient_history",
        )
    assert steps is not None
    cycle = y[-seasonal_periods:]
    idx = (steps - 1) % seasonal_periods
    return _finalize_predictions(cycle[idx].astype(np.float64, copy=False), "native")


def _forecast_sku_moving_average(
    y: np.ndarray | None,
    n_target: int,
    window: int,
) -> _SingleSkuOutcome:
    if y is None or y.size == 0:
        return _finalize_predictions(np.zeros(n_target, dtype=np.float64), "cold_start_zero")
    if y.size < window:
        mean_val = float(np.mean(y))
        return _finalize_predictions(
            np.full(n_target, mean_val, dtype=np.float64),
            "short_history_mean",
        )
    mean_val = float(np.mean(y[-window:]))
    return _finalize_predictions(
        np.full(n_target, mean_val, dtype=np.float64),
        "native",
    )


def _forecast_sku_ets_cascade(
    requested_model: str,
    y: np.ndarray | None,
    steps: np.ndarray | None,
    n_target: int,
    config: BaselineConfig,
) -> _SingleSkuOutcome:
    """Forecast a single SKU with SES, Holt, or Holt-Winters and deterministic fallback."""
    if y is None or y.size == 0:
        return _finalize_predictions(np.zeros(n_target, dtype=np.float64), "cold_start_zero")

    n = int(y.size)
    if n >= MIN_OBS_SES and float(np.ptp(y)) == 0.0:
        return _finalize_predictions(
            np.full(n_target, float(y[-1]), dtype=np.float64),
            "constant_series",
        )

    assert steps is not None
    max_step = int(steps.max())
    step_idx = steps - 1
    seasonal_periods = config.resolved_seasonal_periods
    init_method = config.initialization_method
    damped = config.damped_trend
    use_brute = config.use_brute

    total_conv_warnings = 0
    fallback_reason: str | None = None

    # Stage 1: Holt-Winters additive seasonal
    if requested_model == "holt_winters":
        min_hw = 2 * seasonal_periods
        if n >= min_hw:
            raw_hw, cw = _fit_statsmodels_forecast(
                lambda: ExponentialSmoothing(
                    y,
                    trend="add",
                    damped_trend=damped,
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                    initialization_method=init_method,
                ),
                max_step,
                use_brute=use_brute,
            )
            total_conv_warnings += cw
            if raw_hw is not None:
                return _finalize_predictions(
                    raw_hw[step_idx],
                    "native",
                    convergence_warnings=total_conv_warnings,
                )
            fallback_reason = "numerical"
        else:
            fallback_reason = "insufficient_history"

    # Stage 2: Holt's linear trend
    if requested_model in ("holt_winters", "holt"):
        if n >= MIN_OBS_HOLT:
            raw_holt, cw = _fit_statsmodels_forecast(
                lambda: Holt(
                    y,
                    damped_trend=damped,
                    initialization_method=init_method,
                ),
                max_step,
                use_brute=use_brute,
            )
            total_conv_warnings += cw
            if raw_holt is not None:
                res = (
                    "native"
                    if requested_model == "holt"
                    else f"fallback_to_holt_{fallback_reason}"
                )
                return _finalize_predictions(
                    raw_holt[step_idx],
                    res,
                    convergence_warnings=total_conv_warnings,
                )
            fallback_reason = "numerical"
        else:
            if fallback_reason is None:
                fallback_reason = "insufficient_history"

    # Stage 3: Simple Exponential Smoothing
    if requested_model in ("holt_winters", "holt", "ses"):
        if n >= MIN_OBS_SES:
            raw_ses, cw = _fit_statsmodels_forecast(
                lambda: SimpleExpSmoothing(
                    y,
                    initialization_method=init_method,
                ),
                max_step,
                use_brute=use_brute,
            )
            total_conv_warnings += cw
            if raw_ses is not None:
                res = (
                    "native"
                    if requested_model == "ses"
                    else f"fallback_to_ses_{fallback_reason}"
                )
                return _finalize_predictions(
                    raw_ses[step_idx],
                    res,
                    convergence_warnings=total_conv_warnings,
                )
            fallback_reason = "numerical"
        else:
            if fallback_reason is None:
                fallback_reason = "insufficient_history"

    # Stage 4: Terminal train-mean fallback
    mean_val = float(np.mean(y))
    terminal_reason = fallback_reason or "insufficient_history"
    return _finalize_predictions(
        np.full(n_target, mean_val, dtype=np.float64),
        f"fallback_to_train_mean_{terminal_reason}",
        convergence_warnings=total_conv_warnings,
    )


def _model_hyperparameters(model_name: str, config: BaselineConfig) -> dict[str, Any]:
    """Return exact hyperparameters recorded in metadata for a given baseline."""
    if model_name == "naive":
        return {}
    if model_name == "seasonal_naive":
        return {"seasonal_periods": config.resolved_seasonal_periods}
    if model_name == "moving_average":
        return {"window": config.resolved_ma_window}
    if model_name == "ses":
        return {
            "initialization_method": config.initialization_method,
            "use_brute": config.use_brute,
            "min_obs": MIN_OBS_SES,
        }
    if model_name == "holt":
        return {
            "damped_trend": config.damped_trend,
            "initialization_method": config.initialization_method,
            "use_brute": config.use_brute,
            "min_obs": MIN_OBS_HOLT,
        }
    if model_name == "holt_winters":
        m = config.resolved_seasonal_periods
        return {
            "trend": "add",
            "damped_trend": config.damped_trend,
            "seasonal": "add",
            "seasonal_periods": m,
            "initialization_method": config.initialization_method,
            "use_brute": config.use_brute,
            "min_obs": 2 * m,
        }
    raise ValueError(
        f"Unsupported baseline model '{model_name}'. "
        f"Supported models: {list(SUPPORTED_BASELINE_MODELS)}."
    )


# ---------------------------------------------------------------------------
# Dataset-level forecasting, leak-free MA tuning & suite orchestration
# ---------------------------------------------------------------------------


def forecast_baseline(
    model_name: str,
    fit_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    config: BaselineConfig | None = None,
    fit_split: str = "train",
    target_split: str = "val",
    output_model_name: str | None = None,
) -> BaselineForecastOutput:
    """Fit a classical baseline on ``fit_df`` and forecast every row in ``target_df``."""
    if model_name not in SUPPORTED_BASELINE_MODELS:
        raise ValueError(
            f"Unsupported baseline model '{model_name}'. "
            f"Supported models: {list(SUPPORTED_BASELINE_MODELS)}."
        )

    cfg = config or BaselineConfig()
    effective_name = output_model_name or model_name

    fit_clean = _validate_and_prepare_demand_df(fit_df, f"fit_df ({fit_split})")
    target_clean = _validate_and_prepare_demand_df(
        target_df, f"target_df ({target_split})"
    )
    _assert_chronological_separation(
        fit_clean,
        target_clean,
        earlier_name=f"fit_df ({fit_split})",
        later_name=f"target_df ({target_split})",
    )

    t0 = time.perf_counter()

    # Pre-index chronologically sorted fit series per SKU in O(N)
    fit_history: dict[str, tuple[pd.Timestamp, np.ndarray]] = {}
    for sku, grp in fit_clean.groupby("stock_code", sort=False):
        sku_str = str(sku)
        dates_col = grp["date"]
        qty_arr = grp["total_quantity"].to_numpy(dtype=np.float64, copy=True)
        fit_history[sku_str] = (pd.Timestamp(dates_col.iloc[-1]), qty_arr)

    resolution_counter: Counter[str] = Counter()
    clipped_total = 0
    clipped_skus = 0
    conv_warnings_total = 0

    pred_chunks: list[np.ndarray] = []
    date_chunks: list[pd.Series] = []
    sku_chunks: list[pd.Series] = []
    y_true_chunks: list[np.ndarray] = []

    step_days = cfg.step_days
    seasonal_periods = cfg.resolved_seasonal_periods
    ma_window = cfg.resolved_ma_window
    n_target_skus = 0

    for sku, tgt_grp in target_clean.groupby("stock_code", sort=True):
        n_target_skus += 1
        sku_str = str(sku)
        tgt_dates = tgt_grp["date"]
        # Target actuals are isolated strictly as y_true and never passed to any forecaster
        tgt_y_true = tgt_grp["total_quantity"].to_numpy(dtype=np.float64, copy=True)
        n_tgt = int(len(tgt_grp))

        hist = fit_history.get(sku_str)
        if hist is None:
            y_hist: np.ndarray | None = None
            steps: np.ndarray | None = None
        else:
            last_fit_date, y_hist = hist
            steps = _compute_calendar_steps(
                last_fit_date, tgt_dates, step_days, sku_str
            )

        if model_name == "naive":
            outcome = _forecast_sku_naive(y_hist, steps, n_tgt)
        elif model_name == "seasonal_naive":
            outcome = _forecast_sku_seasonal_naive(
                y_hist, steps, n_tgt, seasonal_periods
            )
        elif model_name == "moving_average":
            outcome = _forecast_sku_moving_average(y_hist, n_tgt, ma_window)
        else:
            outcome = _forecast_sku_ets_cascade(
                model_name, y_hist, steps, n_tgt, cfg
            )

        resolution_counter[outcome.resolution] += 1
        clipped_total += outcome.clipped_count
        if outcome.clipped_count > 0:
            clipped_skus += 1
        conv_warnings_total += outcome.convergence_warnings

        date_chunks.append(tgt_dates)
        sku_chunks.append(tgt_grp["stock_code"])
        y_true_chunks.append(tgt_y_true)
        pred_chunks.append(outcome.preds)

    runtime_seconds = time.perf_counter() - t0

    forecasts_df = pd.DataFrame(
        {
            "date": pd.concat(date_chunks, ignore_index=True),
            "stock_code": pd.concat(sku_chunks, ignore_index=True).astype("string"),
            "y_true": np.concatenate(y_true_chunks),
            "y_pred": np.concatenate(pred_chunks),
            "model_name": pd.Series(
                [effective_name] * int(len(target_clean)), dtype="string"
            ),
        }
    )
    forecasts_df = validate_forecasts_df(forecasts_df)[list(REQUIRED_FORECAST_COLUMNS)]

    res_counts = dict(sorted(resolution_counter.items()))
    native_count = res_counts.get("native", 0)
    const_count = res_counts.get("constant_series", 0)
    cold_count = res_counts.get("cold_start_zero", 0)
    fallback_count = n_target_skus - native_count - const_count - cold_count

    metadata = ModelRunMetadata(
        model_name=effective_name,
        granularity=cfg.granularity,
        fit_split=fit_split,
        target_split=target_split,
        hyperparameters=_model_hyperparameters(model_name, cfg),
        n_target_skus=n_target_skus,
        n_target_rows=int(len(forecasts_df)),
        runtime_seconds=runtime_seconds,
        resolution_counts=res_counts,
        native_sku_count=native_count,
        constant_series_sku_count=const_count,
        cold_start_sku_count=cold_count,
        fallback_sku_count=fallback_count,
        clipped_negative_prediction_count=clipped_total,
        clipped_negative_sku_count=clipped_skus,
        convergence_warning_count=conv_warnings_total,
    )
    return BaselineForecastOutput(forecasts=forecasts_df, metadata=metadata)


def tune_moving_average_window(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    candidate_windows: Sequence[int] | None = None,
    granularity: str = "weekly",
    rank_by: str = "rmse",
) -> MovingAverageTuningResult:
    """Select the optimal Moving Average trailing window strictly on train -> val."""
    if rank_by not in RANKABLE_METRICS:
        raise ValueError(
            f"Invalid rank_by metric '{rank_by}'. "
            f"Supported values: {sorted(RANKABLE_METRICS)}."
        )
    if granularity not in GRANULARITY_STEP_DAYS:
        raise ValueError(
            f"Invalid granularity '{granularity}'. "
            f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
        )

    if candidate_windows is None:
        candidates = DEFAULT_MA_CANDIDATE_WINDOWS[granularity]
    else:
        if len(candidate_windows) == 0:
            raise ValueError("candidate_windows must not be empty.")
        validated: list[int] = []
        for k in candidate_windows:
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError(
                    f"All candidate_windows must be integers >= 1, got {k!r}."
                )
            validated.append(k)
        candidates = tuple(sorted(set(validated)))

    candidate_forecasts: dict[str, pd.DataFrame] = {}
    name_to_window: dict[str, int] = {}
    for k in candidates:
        label = f"moving_average_k{k}"
        cfg = BaselineConfig(granularity=granularity, ma_window=k, rank_by=rank_by)
        out = forecast_baseline(
            "moving_average",
            train_df,
            val_df,
            config=cfg,
            fit_split="train",
            target_split="val",
            output_model_name=label,
        )
        candidate_forecasts[label] = out.forecasts
        name_to_window[label] = k

    eval_res = compare_models(
        candidate_forecasts,
        rank_by=rank_by,
        require_aligned_keys=True,
    )
    comp = eval_res.overall.copy()
    comp.insert(
        1,
        "window",
        comp["model_name"].astype(str).map(name_to_window).astype(np.int64),
    )
    # Deterministic tie-breaking: lowest rank_by metric, then smallest window k
    comp = (
        comp.sort_values(
            by=[rank_by, "window"],
            ascending=[True, True],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    comp["rank"] = np.arange(1, len(comp) + 1, dtype=np.int64)
    best_window = int(comp.iloc[0]["window"])

    return MovingAverageTuningResult(
        best_window=best_window,
        rank_by=rank_by,
        candidates=candidates,
        comparison=comp,
    )


def _validate_models_selection(models: Sequence[str] | None) -> tuple[str, ...]:
    if models is None:
        return SUPPORTED_BASELINE_MODELS
    selected: list[str] = []
    seen: set[str] = set()
    for raw in models:
        name = str(raw).strip()
        if name not in SUPPORTED_BASELINE_MODELS:
            raise ValueError(
                f"Unsupported baseline model '{name}'. "
                f"Supported models: {list(SUPPORTED_BASELINE_MODELS)}."
            )
        if name not in seen:
            selected.append(name)
            seen.add(name)
    if not selected:
        raise ValueError("At least one baseline model must be selected.")
    return tuple(selected)


def run_baseline_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    test_df: pd.DataFrame | None = None,
    eval_split: str = "val",
    models: Sequence[str] | None = None,
    config: BaselineConfig | None = None,
    tune_ma: bool = True,
    precomputed_ma_tuning: MovingAverageTuningResult | None = None,
) -> BaselineSuiteResult:
    """Run selected baselines on ``val`` or ``test`` and evaluate with ``src/evaluation.py``."""
    if eval_split not in ("val", "test"):
        raise ValueError(
            f"eval_split must be 'val' or 'test', got '{eval_split}'."
        )
    if eval_split == "test" and test_df is None:
        raise ValueError("test_df must be provided when eval_split='test'.")

    cfg = config or BaselineConfig()
    selected_models = _validate_models_selection(models)

    t_suite_start = time.perf_counter()

    # Validate train_df and val_df upfront (and enforce train < val ordering)
    train_clean = _validate_and_prepare_demand_df(train_df, "train_df")
    val_clean = _validate_and_prepare_demand_df(val_df, "val_df")
    _assert_chronological_separation(
        train_clean, val_clean, earlier_name="train_df", later_name="val_df"
    )

    # Leak-free train-only SKU segments (invariant across val and test)
    sku_segments = build_sku_segments(train_clean)

    # Optional leak-free MA window tuning strictly on train -> val
    ma_tuning = precomputed_ma_tuning
    resolved_ma_window = cfg.ma_window
    if (
        "moving_average" in selected_models
        and resolved_ma_window is None
        and tune_ma
        and ma_tuning is None
    ):
        ma_tuning = tune_moving_average_window(
            train_clean,
            val_clean,
            candidate_windows=cfg.resolved_ma_candidate_windows,
            granularity=cfg.granularity,
            rank_by=cfg.rank_by,
        )
    if resolved_ma_window is None and ma_tuning is not None:
        resolved_ma_window = ma_tuning.best_window

    effective_cfg = BaselineConfig(
        granularity=cfg.granularity,
        ma_window=resolved_ma_window,
        ma_candidate_windows=cfg.resolved_ma_candidate_windows,
        seasonal_periods=cfg.resolved_seasonal_periods,
        damped_trend=cfg.damped_trend,
        initialization_method=cfg.initialization_method,
        use_brute=cfg.use_brute,
        rank_by=cfg.rank_by,
        test_fit_mode=cfg.test_fit_mode,
    )

    if eval_split == "val":
        fit_frame = train_clean
        target_frame = val_clean
        fit_split_label = "train"
        active_test_mode: str | None = None
    else:
        assert test_df is not None
        test_clean = _validate_and_prepare_demand_df(test_df, "test_df")
        _assert_chronological_separation(
            val_clean, test_clean, earlier_name="val_df", later_name="test_df"
        )
        active_test_mode = effective_cfg.test_fit_mode
        target_frame = test_clean
        if active_test_mode == "train_val":
            combined_fit = pd.concat([train_clean, val_clean], ignore_index=True)
            # Re-validate combined fit DataFrame for duplicate keys & chronological order
            fit_frame = _validate_and_prepare_demand_df(
                combined_fit, "fit_df (train+val)"
            )
            fit_split_label = "train_val"
        else:
            fit_frame = train_clean
            fit_split_label = "train"

    forecasts_map: dict[str, pd.DataFrame] = {}
    metadata_map: dict[str, ModelRunMetadata] = {}

    for model_name in selected_models:
        out = forecast_baseline(
            model_name,
            fit_frame,
            target_frame,
            config=effective_cfg,
            fit_split=fit_split_label,
            target_split=eval_split,
        )
        forecasts_map[model_name] = out.forecasts
        metadata_map[model_name] = out.metadata

    evaluation = compare_models(
        forecasts_map,
        sku_segments=sku_segments,
        rank_by=effective_cfg.rank_by,
        require_aligned_keys=True,
    )
    total_runtime = time.perf_counter() - t_suite_start

    return BaselineSuiteResult(
        granularity=effective_cfg.granularity,
        eval_split=eval_split,
        fit_split=fit_split_label,
        test_fit_mode=active_test_mode,
        segment_fit_split="train",
        forecasts=forecasts_map,
        model_metadata=metadata_map,
        evaluation=evaluation,
        ma_tuning=ma_tuning,
        total_runtime_seconds=total_runtime,
        config=effective_cfg.to_dict(),
    )


def export_baseline_suite_results(
    suite_result: BaselineSuiteResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Persist per-model forecast CSVs, evaluation tables, and strict RFC 8259 metadata."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{suite_result.granularity}_{suite_result.eval_split}_"
    written: dict[str, Path] = {}

    for model_name, df in suite_result.forecasts.items():
        fc_path = target_dir / f"{prefix}forecasts_{model_name}.csv"
        out_df = df.copy()
        out_df["date"] = pd.to_datetime(out_df["date"]).dt.strftime("%Y-%m-%d")
        out_df.to_csv(fc_path, index=False)
        written[f"forecasts_{model_name}_csv"] = fc_path

    eval_written = export_evaluation_results(
        suite_result.evaluation,
        target_dir,
        prefix=prefix,
    )
    written.update(eval_written)

    metadata_path = target_dir / f"{prefix}run_metadata.json"
    metadata_payload: dict[str, Any] = {
        "granularity": suite_result.granularity,
        "eval_split": suite_result.eval_split,
        "fit_split": suite_result.fit_split,
        "test_fit_mode": suite_result.test_fit_mode,
        "segment_fit_split": suite_result.segment_fit_split,
        "total_runtime_seconds": round(suite_result.total_runtime_seconds, 4),
        "config": suite_result.config,
        "ma_tuning": (
            suite_result.ma_tuning.to_dict()
            if suite_result.ma_tuning is not None
            else None
        ),
        "models": {
            name: meta.to_dict()
            for name, meta in suite_result.model_metadata.items()
        },
        "artifacts": {key: str(path) for key, path in sorted(written.items())},
    }
    _write_strict_json(metadata_path, metadata_payload)
    written["run_metadata_json"] = metadata_path
    return written


def load_processed_splits(
    data_dir: Path | str,
    granularity: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed train, val, and test CSVs with nullable string ``stock_code``."""
    if granularity not in GRANULARITY_STEP_DAYS:
        raise ValueError(
            f"Invalid granularity '{granularity}'. "
            f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
        )
    base = Path(data_dir)
    frames: list[pd.DataFrame] = []
    for split in ("train", "val", "test"):
        csv_path = base / f"{granularity}_{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Processed split file not found: {csv_path}")
        df = pd.read_csv(
            csv_path,
            dtype={"stock_code": "string"},
            parse_dates=["date"],
        )
        frames.append(df)
    return frames[0], frames[1], frames[2]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_int_grid(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--ma-grid must contain at least one positive integer.")
    values: list[int] = []
    for p in parts:
        try:
            val = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid integer in --ma-grid: '{p}'.") from exc
        if val < 1:
            raise ValueError(f"All --ma-grid values must be >= 1, got {val}.")
        values.append(val)
    return tuple(sorted(set(values)))


def _parse_models_arg(raw_values: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_values:
        return None
    names: list[str] = []
    for entry in raw_values:
        for token in entry.split(","):
            tok = token.strip()
            if tok:
                names.append(tok)
    return _validate_models_selection(names)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run leak-free classical statistical demand forecasting baselines "
            "and export standardized evaluation artifacts."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed {granularity}_{train,val,test}.csv splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/baselines"),
        help="Directory where forecast CSVs, evaluation tables, and metadata are written.",
    )
    parser.add_argument(
        "--granularity",
        choices=sorted(GRANULARITY_STEP_DAYS),
        default="weekly",
        help="Time series granularity to run (default: weekly).",
    )
    parser.add_argument(
        "--eval-split",
        choices=sorted(VALID_EVAL_SPLITS),
        default="val",
        help="Target split to evaluate: val, test, or both (default: val).",
    )
    parser.add_argument(
        "--test-fit-mode",
        choices=sorted(VALID_TEST_FIT_MODES),
        default="train_val",
        help="Fit strategy for test evaluation: train_val (refit) or train_only (default: train_val).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Subset of baseline models to run (space- or comma-separated). "
            f"Choices: {', '.join(SUPPORTED_BASELINE_MODELS)}."
        ),
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=None,
        help="Fixed Moving Average trailing window k. If omitted, tunes k on train -> val.",
    )
    parser.add_argument(
        "--ma-grid",
        type=str,
        default=None,
        help="Comma-separated candidate windows k for train -> val MA tuning (e.g., 2,4,8,12).",
    )
    parser.add_argument(
        "--seasonal-periods",
        type=int,
        default=None,
        help="Seasonal cycle length m for seasonal_naive and holt_winters (default: 4 weekly, 7 daily).",
    )
    parser.add_argument(
        "--no-damped-trend",
        action="store_true",
        help="Disable trend damping for holt and holt_winters (default: damped_trend=True).",
    )
    parser.add_argument(
        "--use-brute",
        action="store_true",
        help="Enable statsmodels brute-force parameter grid search (slower; default: False).",
    )
    parser.add_argument(
        "--rank-by",
        choices=sorted(RANKABLE_METRICS),
        default="rmse",
        help="Metric used to rank models and tune MA window k (default: rmse).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, BaselineSuiteResult]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    selected_models = _parse_models_arg(args.models)
    ma_grid = _parse_int_grid(args.ma_grid) if args.ma_grid is not None else None

    cfg = BaselineConfig(
        granularity=args.granularity,
        ma_window=args.ma_window,
        ma_candidate_windows=ma_grid,
        seasonal_periods=args.seasonal_periods,
        damped_trend=not args.no_damped_trend,
        use_brute=args.use_brute,
        rank_by=args.rank_by,
        test_fit_mode=args.test_fit_mode,
    )

    train_df, val_df, test_df = load_processed_splits(args.data_dir, args.granularity)
    splits_to_run = ("val", "test") if args.eval_split == "both" else (args.eval_split,)

    results: dict[str, BaselineSuiteResult] = {}
    shared_ma_tuning: MovingAverageTuningResult | None = None

    for split in splits_to_run:
        suite = run_baseline_suite(
            train_df,
            val_df,
            test_df=test_df if split == "test" else None,
            eval_split=split,
            models=selected_models,
            config=cfg,
            tune_ma=args.ma_window is None,
            precomputed_ma_tuning=shared_ma_tuning,
        )
        if suite.ma_tuning is not None:
            shared_ma_tuning = suite.ma_tuning
        written = export_baseline_suite_results(suite, args.output_dir)
        results[split] = suite

        print(
            f"\n=== Baseline Evaluation: {suite.granularity} / {suite.eval_split} "
            f"(fit={suite.fit_split}, total_runtime={suite.total_runtime_seconds:.2f}s) ==="
        )
        if suite.ma_tuning is not None:
            print(
                f"Selected Moving Average window (train->val by {suite.ma_tuning.rank_by}): "
                f"k={suite.ma_tuning.best_window}"
            )
        print(suite.evaluation.overall.to_string(index=False))
        print(f"Run metadata: {written['run_metadata_json']}")

    return results


if __name__ == "__main__":
    main()
