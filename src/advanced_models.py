"""Global LightGBM demand forecasting models, recursive rollout, tuning, and CLI.

Implements leak-free global machine learning demand forecasters aligned with
the seminar paper exposé and integrated with ``src/features.py``,
``src/data_prep.py``, ``src/evaluation.py``, and ``results/baselines/``:

- ``lgbm_tweedie`` (primary): Compound Poisson-Gamma Tweedie objective for
  zero-inflated, heavy-tailed retail SKU demand.
- ``lgbm_l2``: Squared-error (L2) objective directly aligned with ``RMSE``.
- ``lgbm_l1``: Absolute-error (L1) objective aligned with ``MAE``/``WAPE`` and
  robust to extreme bulk wholesale spikes.

Enforces true leak-free recursive multi-step forecasting (zero teacher forcing),
structural exclusion of target-period demand and auxiliary columns, exact
feature-column and ``CategoricalDtype`` parity across ``.fit()`` and
``.predict()``, fixed-seed determinism, validation-only hyperparameter tuning,
configurable ``train_val`` / ``train_only`` test refit modes, native gain/split
feature importance persistence, and strict RFC 8259 JSON exports.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.evaluation import (
    RANKABLE_METRICS,
    EvaluationResult,
    build_sku_segments,
    compare_models,
    export_evaluation_results,
    validate_forecasts_df,
)
from src.features import (
    GRANULARITY_STEP_DAYS,
    FeatureConfig,
    RecursiveForecastState,
    TrainingFeaturesResult,
    _dates_to_steps,
    assert_chronological_separation,
    build_step_features,
    build_training_features,
    get_active_sku_indices_for_step,
    init_recursive_state,
    update_recursive_state,
    validate_and_prepare_demand_df,
)

SUPPORTED_ADVANCED_MODELS: tuple[str, ...] = (
    "lgbm_tweedie",
    "lgbm_l2",
    "lgbm_l1",
)

MODEL_OBJECTIVES: dict[str, str] = {
    "lgbm_tweedie": "tweedie",
    "lgbm_l2": "regression",
    "lgbm_l1": "regression_l1",
}

VALID_TEST_FIT_MODES: frozenset[str] = frozenset({"train_val", "train_only"})
VALID_EVAL_SPLITS: frozenset[str] = frozenset({"val", "test", "both"})

DEFAULT_MODEL_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "lgbm_tweedie": {
        "n_estimators": 250,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "tweedie_variance_power": 1.5,
    },
    "lgbm_l2": {
        "n_estimators": 200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "lgbm_l1": {
        "n_estimators": 200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
}

DEFAULT_TUNING_GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "lgbm_tweedie": (
        {
            "tweedie_variance_power": 1.2,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "n_estimators": 250,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "tweedie_variance_power": 1.5,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "n_estimators": 250,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "tweedie_variance_power": 1.7,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "n_estimators": 250,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "tweedie_variance_power": 1.5,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "n_estimators": 250,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "tweedie_variance_power": 1.5,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 50,
            "n_estimators": 400,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "tweedie_variance_power": 1.2,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 50,
            "n_estimators": 400,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
    ),
    "lgbm_l2": (
        {
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "n_estimators": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "n_estimators": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 50,
            "n_estimators": 350,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 30,
            "n_estimators": 350,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
    ),
    "lgbm_l1": (
        {
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "n_estimators": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "n_estimators": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 50,
            "n_estimators": 350,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        {
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 30,
            "n_estimators": 350,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
    ),
}


# ---------------------------------------------------------------------------
# Strict RFC 8259 JSON helpers
# ---------------------------------------------------------------------------


def _sanitize_for_json(value: Any) -> Any:
    """Recursively sanitize objects for strict RFC 8259 JSON (NaN -> null, reject inf)."""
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


# ---------------------------------------------------------------------------
# Configuration & structured result dataclasses
# ---------------------------------------------------------------------------


def _validate_model_name(model_name: str) -> str:
    if model_name not in SUPPORTED_ADVANCED_MODELS:
        raise ValueError(
            f"Unsupported advanced model '{model_name}'. "
            f"Supported models: {list(SUPPORTED_ADVANCED_MODELS)}."
        )
    return model_name


def _validate_models_selection(models: Sequence[str] | None) -> tuple[str, ...]:
    if models is None:
        return SUPPORTED_ADVANCED_MODELS
    if len(models) == 0:
        raise ValueError("models selection must not be empty.")
    seen: list[str] = []
    for name in models:
        validated = _validate_model_name(name)
        if validated not in seen:
            seen.append(validated)
    return tuple(seen)


def _validate_hyperparameters(
    model_name: str, params: Mapping[str, Any]
) -> dict[str, Any]:
    _validate_model_name(model_name)
    merged = dict(DEFAULT_MODEL_HYPERPARAMETERS[model_name])
    merged.update(params)

    n_est = merged.get("n_estimators")
    if isinstance(n_est, bool) or not isinstance(n_est, int) or n_est < 1:
        raise ValueError(f"n_estimators must be an integer >= 1, got {n_est!r}.")

    lr = merged.get("learning_rate")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"learning_rate must be a finite float > 0, got {lr!r}.")

    num_leaves = merged.get("num_leaves")
    if isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or num_leaves < 2:
        raise ValueError(f"num_leaves must be an integer >= 2, got {num_leaves!r}.")

    min_child = merged.get("min_child_samples")
    if isinstance(min_child, bool) or not isinstance(min_child, int) or min_child < 1:
        raise ValueError(
            f"min_child_samples must be an integer >= 1, got {min_child!r}."
        )

    if model_name == "lgbm_tweedie":
        p = merged.get("tweedie_variance_power")
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not (1.0 < float(p) < 2.0)
        ):
            raise ValueError(
                f"tweedie_variance_power must be strictly inside (1.0, 2.0), got {p!r}."
            )
        merged["tweedie_variance_power"] = float(p)
    else:
        merged.pop("tweedie_variance_power", None)

    return merged


@dataclass(frozen=True)
class AdvancedModelConfig:
    """Configuration for global LightGBM forecasting, tuning, and evaluation."""

    granularity: str = "weekly"
    random_state: int = 42
    n_jobs: int = 1
    rank_by: str = "rmse"
    test_fit_mode: str = "train_val"
    feature_config: FeatureConfig | None = None

    def __post_init__(self) -> None:
        if self.granularity not in GRANULARITY_STEP_DAYS:
            raise ValueError(
                f"Invalid granularity '{self.granularity}'. "
                f"Supported values: {sorted(GRANULARITY_STEP_DAYS)}."
            )
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
            raise ValueError("random_state must be an integer.")
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, int) or self.n_jobs == 0:
            raise ValueError("n_jobs must be a non-zero integer (e.g., 1 or -1).")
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
        if self.feature_config is not None and self.feature_config.granularity != self.granularity:
            raise ValueError(
                f"feature_config.granularity '{self.feature_config.granularity}' "
                f"does not match config.granularity '{self.granularity}'."
            )

    @property
    def resolved_feature_config(self) -> FeatureConfig:
        if self.feature_config is not None:
            return self.feature_config
        return FeatureConfig(granularity=self.granularity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "rank_by": self.rank_by,
            "test_fit_mode": self.test_fit_mode,
            "multi_step_strategy": "recursive",
            "feature_config": self.resolved_feature_config.to_dict(),
        }


@dataclass(frozen=True)
class FittedAdvancedModel:
    """Container holding a fitted LightGBM model and its exact feature contract."""

    model_name: str
    estimator: lgb.LGBMRegressor
    hyperparameters: dict[str, Any]
    feature_columns: tuple[str, ...]
    stock_code_dtype: pd.CategoricalDtype
    feature_config: FeatureConfig
    n_fit_rows: int
    fit_cutoff: pd.Timestamp
    fit_runtime_seconds: float
    feature_importance: pd.DataFrame


@dataclass(frozen=True)
class AdvancedModelRunMetadata:
    """Structured per-model execution, clipping, cold-start, and importance summary."""

    model_name: str
    objective: str
    granularity: str
    fit_split: str
    target_split: str
    multi_step_strategy: str
    hyperparameters: dict[str, Any]
    random_state: int
    n_fit_rows: int
    n_target_skus: int
    n_target_rows: int
    seen_sku_count: int
    cold_start_sku_count: int
    rollout_steps: int
    clipped_negative_prediction_count: int
    clipped_negative_sku_count: int
    fit_runtime_seconds: float
    forecast_runtime_seconds: float
    runtime_seconds: float
    top_features_by_gain: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "objective": self.objective,
            "granularity": self.granularity,
            "fit_split": self.fit_split,
            "target_split": self.target_split,
            "multi_step_strategy": self.multi_step_strategy,
            "hyperparameters": dict(self.hyperparameters),
            "random_state": self.random_state,
            "n_fit_rows": self.n_fit_rows,
            "n_target_skus": self.n_target_skus,
            "n_target_rows": self.n_target_rows,
            "seen_sku_count": self.seen_sku_count,
            "cold_start_sku_count": self.cold_start_sku_count,
            "rollout_steps": self.rollout_steps,
            "clipped_negative_prediction_count": self.clipped_negative_prediction_count,
            "clipped_negative_sku_count": self.clipped_negative_sku_count,
            "fit_runtime_seconds": round(self.fit_runtime_seconds, 4),
            "forecast_runtime_seconds": round(self.forecast_runtime_seconds, 4),
            "runtime_seconds": round(self.runtime_seconds, 4),
            "top_features_by_gain": self.top_features_by_gain,
        }


@dataclass(frozen=True)
class AdvancedForecastOutput:
    """Forecast DataFrame, fitted model, feature importances, and run metadata."""

    forecasts: pd.DataFrame
    fitted_model: FittedAdvancedModel
    metadata: AdvancedModelRunMetadata


@dataclass(frozen=True)
class ModelTuningResult:
    """Leak-free ``train -> val`` multi-step hyperparameter tuning outcome."""

    model_name: str
    rank_by: str
    best_candidate_index: int
    best_hyperparameters: dict[str, Any]
    candidate_results: list[dict[str, Any]]
    tuning_runtime_seconds: float
    tuning_scope: str = "train_to_val_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "rank_by": self.rank_by,
            "best_candidate_index": self.best_candidate_index,
            "best_hyperparameters": dict(self.best_hyperparameters),
            "tuning_scope": self.tuning_scope,
            "tuning_runtime_seconds": round(self.tuning_runtime_seconds, 4),
            "results": self.candidate_results,
        }


@dataclass(frozen=True)
class AdvancedSuiteResult:
    """Complete advanced-model evaluation result across models, importances, and tuning."""

    granularity: str
    eval_split: str
    fit_split: str
    test_fit_mode: str | None
    segment_fit_split: str
    rank_by: str
    random_state: int
    feature_columns: tuple[str, ...]
    forecasts: dict[str, pd.DataFrame]
    fitted_models: dict[str, FittedAdvancedModel]
    model_metadata: dict[str, AdvancedModelRunMetadata]
    feature_importance: pd.DataFrame
    evaluation: EvaluationResult
    combined_evaluation: EvaluationResult | None
    tuning_results: dict[str, ModelTuningResult]
    total_runtime_seconds: float
    config: dict[str, Any]


# ---------------------------------------------------------------------------
# Feature importance extraction
# ---------------------------------------------------------------------------


def extract_feature_importance(
    estimator: lgb.LGBMRegressor,
    feature_columns: Sequence[str],
    model_name: str,
) -> pd.DataFrame:
    """Extract native LightGBM gain and split feature importances with shares & rank."""
    booster = estimator.booster_
    gain = np.asarray(
        booster.feature_importance(importance_type="gain"), dtype=np.float64
    )
    split = np.asarray(
        booster.feature_importance(importance_type="split"), dtype=np.int64
    )
    features = list(feature_columns)
    if len(gain) != len(features) or len(split) != len(features):
        raise ValueError(
            f"Feature importance length mismatch for '{model_name}': "
            f"expected {len(features)}, got gain={len(gain)}, split={len(split)}."
        )
    if not np.all(np.isfinite(gain)) or np.any(gain < 0.0):
        raise ValueError(f"Non-finite or negative gain importances for '{model_name}'.")

    gain_total = float(np.sum(gain))
    split_total = float(np.sum(split))
    gain_share = gain / gain_total if gain_total > 0.0 else np.zeros_like(gain)
    split_share = (
        split.astype(np.float64) / split_total
        if split_total > 0.0
        else np.zeros(len(features), dtype=np.float64)
    )

    df = pd.DataFrame(
        {
            "model_name": [model_name] * len(features),
            "feature": features,
            "importance_gain": gain,
            "importance_gain_share": gain_share,
            "importance_split": split,
            "importance_split_share": split_share,
        }
    )
    df = (
        df.sort_values(
            by=["importance_gain", "importance_split", "feature"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    df["rank_by_gain"] = np.arange(1, len(df) + 1, dtype=np.int64)
    return df[
        [
            "model_name",
            "rank_by_gain",
            "feature",
            "importance_gain",
            "importance_gain_share",
            "importance_split",
            "importance_split_share",
        ]
    ]


# ---------------------------------------------------------------------------
# Fitting & true leak-free recursive multi-step forecasting
# ---------------------------------------------------------------------------


def _clone_recursive_state(state: RecursiveForecastState) -> RecursiveForecastState:
    """Shallow-clone immutable metadata and deep-copy mutable rollout buffers."""
    return RecursiveForecastState(
        config=state.config,
        feature_columns=state.feature_columns,
        stock_code_dtype=state.stock_code_dtype,
        origin_date=state.origin_date,
        fit_cutoff=state.fit_cutoff,
        fit_cutoff_step=state.fit_cutoff_step,
        max_target_step=state.max_target_step,
        target_skus=state.target_skus,
        sku_to_idx=state.sku_to_idx,
        is_seen_sku=state.is_seen_sku,
        sku_min_target_step=state.sku_min_target_step,
        sku_max_target_step=state.sku_max_target_step,
        y_buffer=state.y_buffer.copy(),
        ewma_state={span: arr.copy() for span, arr in state.ewma_state.items()},
        frozen_features=state.frozen_features,
        stock_code_cat_codes=state.stock_code_cat_codes,
        seen_sku_count=state.seen_sku_count,
        cold_start_sku_count=state.cold_start_sku_count,
    )


def fit_advanced_model(
    model_name: str,
    fit_df: pd.DataFrame,
    *,
    config: AdvancedModelConfig | None = None,
    hyperparameters: Mapping[str, Any] | None = None,
    precomputed_train_features: TrainingFeaturesResult | None = None,
) -> FittedAdvancedModel:
    """Fit a deterministic global LightGBM model strictly on ``fit_df``."""
    _validate_model_name(model_name)
    cfg = config if config is not None else AdvancedModelConfig()
    feat_cfg = cfg.resolved_feature_config
    params = _validate_hyperparameters(model_name, hyperparameters or {})

    t0 = time.perf_counter()
    train_feats = (
        precomputed_train_features
        if precomputed_train_features is not None
        else build_training_features(fit_df, config=feat_cfg)
    )

    if list(train_feats.X.columns) != list(train_feats.feature_columns):
        raise ValueError("Training DataFrame columns do not match expected feature order.")

    objective = MODEL_OBJECTIVES[model_name]
    lgb_kwargs: dict[str, Any] = {
        "objective": objective,
        "random_state": cfg.random_state,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": cfg.n_jobs,
        "verbosity": -1,
        **params,
    }
    estimator = lgb.LGBMRegressor(**lgb_kwargs)
    estimator.fit(
        train_feats.X,
        train_feats.y,
        categorical_feature=["stock_code_cat"],
    )
    fit_runtime = time.perf_counter() - t0

    importance_df = extract_feature_importance(
        estimator, train_feats.feature_columns, model_name
    )

    return FittedAdvancedModel(
        model_name=model_name,
        estimator=estimator,
        hyperparameters=params,
        feature_columns=train_feats.feature_columns,
        stock_code_dtype=train_feats.stock_code_dtype,
        feature_config=feat_cfg,
        n_fit_rows=int(len(train_feats.y)),
        fit_cutoff=train_feats.fit_cutoff,
        fit_runtime_seconds=fit_runtime,
        feature_importance=importance_df,
    )


def _rollout_fitted_model(
    fitted: FittedAdvancedModel,
    target_clean: pd.DataFrame,
    state: RecursiveForecastState,
    *,
    fit_split: str,
    target_split: str,
    random_state: int,
) -> AdvancedForecastOutput:
    """Execute leak-free step-by-step recursive rollout over ``state``."""
    t0 = time.perf_counter()

    rollout_start = state.fit_cutoff_step + 1
    rollout_end = state.max_target_step
    rollout_steps = int(rollout_end - rollout_start + 1)

    raw_pred_buffer = np.full_like(state.y_buffer, np.nan, dtype=np.float64)

    for step in range(rollout_start, rollout_end + 1):
        active_indices = get_active_sku_indices_for_step(state, step)
        if active_indices.size == 0:
            continue
        X_step = build_step_features(state, step, active_indices)
        # Guardrail #1: enforce identical feature columns and CategoricalDtype
        if list(X_step.columns) != list(fitted.feature_columns):
            raise RuntimeError(
                "Feature column ordering mismatch between fit and recursive predict."
            )
        if X_step["stock_code_cat"].dtype != fitted.stock_code_dtype:
            raise RuntimeError(
                "stock_code_cat CategoricalDtype mismatch between fit and predict."
            )

        y_raw = np.asarray(fitted.estimator.predict(X_step), dtype=np.float64)
        if not np.all(np.isfinite(y_raw)):
            raise ValueError(
                f"Model '{fitted.model_name}' emitted non-finite predictions at step {step}."
            )
        raw_pred_buffer[active_indices, step] = y_raw
        y_clipped = np.clip(y_raw, 0.0, None)
        y_clipped = np.where(y_clipped == 0.0, 0.0, y_clipped)
        update_recursive_state(state, step, active_indices, y_clipped)

    # Extract predictions for the exact (stock_code, date) keys in target_clean
    target_sku_indices = (
        target_clean["stock_code"]
        .astype(str)
        .map(state.sku_to_idx)
        .to_numpy(dtype=np.int64)
    )
    target_steps = _dates_to_steps(
        target_clean["date"], state.origin_date, state.config.step_days, "target_df"
    )

    y_raw_target = raw_pred_buffer[target_sku_indices, target_steps]
    y_pred_target = state.y_buffer[target_sku_indices, target_steps]
    if not np.all(np.isfinite(y_pred_target)):
        raise ValueError(
            f"Model '{fitted.model_name}' produced missing or non-finite target forecasts."
        )
    y_pred_target = np.where(y_pred_target == 0.0, 0.0, y_pred_target)

    neg_mask = y_raw_target < 0.0
    clipped_count = int(np.sum(neg_mask))
    clipped_sku_count = int(
        len(set(target_sku_indices[neg_mask].tolist())) if clipped_count > 0 else 0
    )

    forecast_df = pd.DataFrame(
        {
            "date": target_clean["date"].to_numpy(),
            "stock_code": target_clean["stock_code"].astype("string"),
            "y_true": target_clean["total_quantity"].to_numpy(dtype=np.float64),
            "y_pred": y_pred_target.astype(np.float64),
            "model_name": pd.Series(
                [fitted.model_name] * len(target_clean), dtype="string"
            ),
        }
    )
    forecast_df = validate_forecasts_df(forecast_df)

    forecast_runtime = time.perf_counter() - t0
    top_features = [
        _sanitize_for_json(rec)
        for rec in fitted.feature_importance.head(10).to_dict(orient="records")
    ]

    metadata = AdvancedModelRunMetadata(
        model_name=fitted.model_name,
        objective=MODEL_OBJECTIVES[fitted.model_name],
        granularity=state.config.granularity,
        fit_split=fit_split,
        target_split=target_split,
        multi_step_strategy="recursive",
        hyperparameters=dict(fitted.hyperparameters),
        random_state=random_state,
        n_fit_rows=fitted.n_fit_rows,
        n_target_skus=len(state.target_skus),
        n_target_rows=int(len(target_clean)),
        seen_sku_count=state.seen_sku_count,
        cold_start_sku_count=state.cold_start_sku_count,
        rollout_steps=rollout_steps,
        clipped_negative_prediction_count=clipped_count,
        clipped_negative_sku_count=clipped_sku_count,
        fit_runtime_seconds=fitted.fit_runtime_seconds,
        forecast_runtime_seconds=forecast_runtime,
        runtime_seconds=fitted.fit_runtime_seconds + forecast_runtime,
        top_features_by_gain=top_features,
    )

    return AdvancedForecastOutput(
        forecasts=forecast_df,
        fitted_model=fitted,
        metadata=metadata,
    )


def forecast_advanced_model(
    model_name: str,
    fit_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    config: AdvancedModelConfig | None = None,
    hyperparameters: Mapping[str, Any] | None = None,
    fit_split: str = "train",
    target_split: str = "val",
    precomputed_train_features: TrainingFeaturesResult | None = None,
    precomputed_recursive_state: RecursiveForecastState | None = None,
    precomputed_target_clean: pd.DataFrame | None = None,
    fitted_model: FittedAdvancedModel | None = None,
) -> AdvancedForecastOutput:
    """Fit (unless supplied) and recursively forecast ``target_df`` with zero leakage."""
    _validate_model_name(model_name)
    cfg = config if config is not None else AdvancedModelConfig()
    feat_cfg = cfg.resolved_feature_config

    target_clean = (
        precomputed_target_clean
        if precomputed_target_clean is not None
        else validate_and_prepare_demand_df(
            target_df,
            "target_df",
            granularity=cfg.granularity,
            require_target_quantity=True,
        )
    )

    fitted = (
        fitted_model
        if fitted_model is not None
        else fit_advanced_model(
            model_name,
            fit_df,
            config=cfg,
            hyperparameters=hyperparameters,
            precomputed_train_features=precomputed_train_features,
        )
    )

    if precomputed_recursive_state is not None:
        state = _clone_recursive_state(precomputed_recursive_state)
    else:
        # Structurally isolate ONLY (date, stock_code) from target_clean
        state = init_recursive_state(
            fit_df,
            target_clean[["date", "stock_code"]].copy(),
            config=feat_cfg,
            expected_feature_columns=fitted.feature_columns,
            expected_stock_code_dtype=fitted.stock_code_dtype,
        )

    return _rollout_fitted_model(
        fitted,
        target_clean,
        state,
        fit_split=fit_split,
        target_split=target_split,
        random_state=cfg.random_state,
    )


# ---------------------------------------------------------------------------
# Leak-free train -> val hyperparameter tuning
# ---------------------------------------------------------------------------


def tune_advanced_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    config: AdvancedModelConfig | None = None,
    candidate_grid: Sequence[Mapping[str, Any]] | None = None,
    precomputed_train_features: TrainingFeaturesResult | None = None,
    precomputed_val_state: RecursiveForecastState | None = None,
    precomputed_val_clean: pd.DataFrame | None = None,
) -> tuple[ModelTuningResult, AdvancedForecastOutput]:
    """Tune a LightGBM model strictly on ``train_df -> val_df`` via recursive rollout.

    Never reads ``test_df`` and never passes ``val_df`` into LightGBM's
    1-step ``eval_set``. Breaks exact metric ties deterministically by
    candidate grid index.
    """
    _validate_model_name(model_name)
    cfg = config if config is not None else AdvancedModelConfig()
    feat_cfg = cfg.resolved_feature_config

    grid = (
        tuple(dict(c) for c in candidate_grid)
        if candidate_grid is not None
        else DEFAULT_TUNING_GRIDS[model_name]
    )
    if len(grid) == 0:
        raise ValueError(f"candidate_grid for '{model_name}' must not be empty.")

    t_tune_start = time.perf_counter()

    train_clean = validate_and_prepare_demand_df(
        train_df,
        "train_df",
        granularity=cfg.granularity,
        require_target_quantity=True,
        forbid_unseen_sentinel=True,
    )
    val_clean = (
        precomputed_val_clean
        if precomputed_val_clean is not None
        else validate_and_prepare_demand_df(
            val_df,
            "val_df",
            granularity=cfg.granularity,
            require_target_quantity=True,
        )
    )
    assert_chronological_separation(
        train_clean, val_clean, earlier_name="train_df", later_name="val_df"
    )

    train_feats = (
        precomputed_train_features
        if precomputed_train_features is not None
        else build_training_features(train_clean, config=feat_cfg)
    )
    base_val_state = (
        precomputed_val_state
        if precomputed_val_state is not None
        else init_recursive_state(
            train_clean,
            val_clean[["date", "stock_code"]].copy(),
            config=feat_cfg,
            expected_feature_columns=train_feats.feature_columns,
            expected_stock_code_dtype=train_feats.stock_code_dtype,
        )
    )

    candidate_forecasts: dict[str, pd.DataFrame] = {}
    candidate_outputs: dict[int, AdvancedForecastOutput] = {}
    validated_params: dict[int, dict[str, Any]] = {}

    for idx, raw_params in enumerate(grid):
        params = _validate_hyperparameters(model_name, raw_params)
        validated_params[idx] = params
        out = forecast_advanced_model(
            model_name,
            train_clean,
            val_clean,
            config=cfg,
            hyperparameters=params,
            fit_split="train",
            target_split="val",
            precomputed_train_features=train_feats,
            precomputed_recursive_state=base_val_state,
            precomputed_target_clean=val_clean,
        )
        candidate_outputs[idx] = out
        cand_label = f"{model_name}__cand_{idx:03d}"
        cand_df = out.forecasts.copy()
        cand_df["model_name"] = pd.Series(
            [cand_label] * len(cand_df), dtype="string"
        )
        candidate_forecasts[cand_label] = cand_df

    eval_res = compare_models(
        candidate_forecasts,
        rank_by=cfg.rank_by,
        require_aligned_keys=True,
    )

    # Sort deterministically by (rank_by ascending, candidate_index ascending)
    rows_with_idx: list[dict[str, Any]] = []
    for rec in eval_res.overall.to_dict(orient="records"):
        label = str(rec["model_name"])
        cand_idx = int(label.rsplit("_", 1)[-1])
        out = candidate_outputs[cand_idx]
        rows_with_idx.append(
            {
                "candidate_index": cand_idx,
                "hyperparameters": dict(validated_params[cand_idx]),
                "mae": float(rec["mae"]),
                "rmse": float(rec["rmse"]),
                "mape": rec["mape"],
                "wape": rec["wape"],
                "n_obs": int(rec["n_obs"]),
                "zero_demand_count": int(rec["zero_demand_count"]),
                "zero_demand_rate": float(rec["zero_demand_rate"]),
                "mape_n_obs": int(rec["mape_n_obs"]),
                "total_actual_demand": float(rec["total_actual_demand"]),
                "runtime_seconds": round(out.metadata.runtime_seconds, 4),
            }
        )

    def _sort_key(item: dict[str, Any]) -> tuple[int, float, int]:
        val = item[cfg.rank_by]
        is_na = 1 if (val is None or (isinstance(val, float) and math.isnan(val))) else 0
        num_val = float("inf") if is_na else float(val)
        return (is_na, num_val, int(item["candidate_index"]))

    rows_with_idx.sort(key=_sort_key)
    for rank_pos, item in enumerate(rows_with_idx, start=1):
        item["rank"] = rank_pos

    best_idx = int(rows_with_idx[0]["candidate_index"])
    best_params = dict(validated_params[best_idx])
    best_output = candidate_outputs[best_idx]
    tuning_runtime = time.perf_counter() - t_tune_start

    tuning_result = ModelTuningResult(
        model_name=model_name,
        rank_by=cfg.rank_by,
        best_candidate_index=best_idx,
        best_hyperparameters=best_params,
        candidate_results=rows_with_idx,
        tuning_runtime_seconds=tuning_runtime,
    )
    return tuning_result, best_output


# ---------------------------------------------------------------------------
# Baseline loading, suite orchestration & strict artifact export
# ---------------------------------------------------------------------------


def load_baseline_forecasts(
    baselines_dir: Path | str,
    granularity: str,
    eval_split: str,
) -> dict[str, pd.DataFrame]:
    """Load baseline forecast CSVs from ``baselines_dir`` for combined comparison."""
    base_path = Path(baselines_dir)
    if not base_path.is_dir():
        raise FileNotFoundError(f"Baselines directory not found: {base_path}")

    prefix = f"{granularity}_{eval_split}_forecasts_"
    matches = sorted(base_path.glob(f"{prefix}*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No baseline forecast CSVs matching '{prefix}*.csv' found in {base_path}."
        )

    loaded: dict[str, pd.DataFrame] = {}
    for csv_path in matches:
        df = pd.read_csv(
            csv_path,
            dtype={"stock_code": "string", "model_name": "string"},
            parse_dates=["date"],
        )
        validated = validate_forecasts_df(df)
        unique_models = validated["model_name"].astype(str).unique().tolist()
        if len(unique_models) != 1:
            raise ValueError(
                f"Expected exactly 1 model_name in {csv_path}, got {unique_models}."
            )
        model_name = unique_models[0]
        if model_name in loaded:
            raise ValueError(
                f"Duplicate baseline model_name '{model_name}' found in {base_path}."
            )
        loaded[model_name] = validated
    return loaded


def run_advanced_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    test_df: pd.DataFrame | None = None,
    eval_split: str = "val",
    models: Sequence[str] | None = None,
    config: AdvancedModelConfig | None = None,
    tune: bool = True,
    tuning_grids: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    hyperparameters_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_tuning: Mapping[str, ModelTuningResult] | None = None,
    baseline_forecasts: Mapping[str, pd.DataFrame] | None = None,
) -> AdvancedSuiteResult:
    """Train, optionally tune on ``train -> val``, forecast, and evaluate ML models."""
    if eval_split not in {"val", "test"}:
        raise ValueError(
            f"eval_split must be 'val' or 'test', got '{eval_split}'."
        )
    if eval_split == "test" and test_df is None:
        raise ValueError("test_df is required when eval_split='test'.")

    t_suite_start = time.perf_counter()
    cfg = config if config is not None else AdvancedModelConfig()
    feat_cfg = cfg.resolved_feature_config
    selected_models = _validate_models_selection(models)

    # Guardrail #2: strictly validate, reject duplicate keys, and sort per SKU
    train_clean = validate_and_prepare_demand_df(
        train_df,
        "train_df",
        granularity=cfg.granularity,
        require_target_quantity=True,
        forbid_unseen_sentinel=True,
    )
    val_clean = validate_and_prepare_demand_df(
        val_df,
        "val_df",
        granularity=cfg.granularity,
        require_target_quantity=True,
        forbid_unseen_sentinel=True,
    )
    assert_chronological_separation(
        train_clean, val_clean, earlier_name="train_df", later_name="val_df"
    )

    # Always derive SKU segments strictly from train_clean for leak-free invariance
    sku_segments = build_sku_segments(train_clean)

    # Shared train feature matrix & val recursive state (built once, reused cleanly)
    train_feats = build_training_features(train_clean, config=feat_cfg)
    val_state = init_recursive_state(
        train_clean,
        val_clean[["date", "stock_code"]].copy(),
        config=feat_cfg,
        expected_feature_columns=train_feats.feature_columns,
        expected_stock_code_dtype=train_feats.stock_code_dtype,
    )

    tuning_results: dict[str, ModelTuningResult] = (
        dict(precomputed_tuning) if precomputed_tuning is not None else {}
    )
    resolved_params: dict[str, dict[str, Any]] = {}
    val_outputs_from_tuning: dict[str, AdvancedForecastOutput] = {}

    for model_name in selected_models:
        if hyperparameters_by_model and model_name in hyperparameters_by_model:
            resolved_params[model_name] = _validate_hyperparameters(
                model_name, hyperparameters_by_model[model_name]
            )
        elif model_name in tuning_results:
            resolved_params[model_name] = _validate_hyperparameters(
                model_name, tuning_results[model_name].best_hyperparameters
            )
        elif tune:
            custom_grid = (
                tuning_grids[model_name]
                if tuning_grids is not None and model_name in tuning_grids
                else None
            )
            t_res, best_val_out = tune_advanced_model(
                model_name,
                train_clean,
                val_clean,
                config=cfg,
                candidate_grid=custom_grid,
                precomputed_train_features=train_feats,
                precomputed_val_state=val_state,
                precomputed_val_clean=val_clean,
            )
            tuning_results[model_name] = t_res
            resolved_params[model_name] = dict(t_res.best_hyperparameters)
            val_outputs_from_tuning[model_name] = best_val_out
        else:
            resolved_params[model_name] = _validate_hyperparameters(model_name, {})

    forecasts_map: dict[str, pd.DataFrame] = {}
    fitted_map: dict[str, FittedAdvancedModel] = {}
    metadata_map: dict[str, AdvancedModelRunMetadata] = {}

    if eval_split == "val":
        fit_split_label = "train"
        active_test_mode: str | None = None
        for model_name in selected_models:
            if model_name in val_outputs_from_tuning:
                out = val_outputs_from_tuning[model_name]
            else:
                out = forecast_advanced_model(
                    model_name,
                    train_clean,
                    val_clean,
                    config=cfg,
                    hyperparameters=resolved_params[model_name],
                    fit_split="train",
                    target_split="val",
                    precomputed_train_features=train_feats,
                    precomputed_recursive_state=val_state,
                    precomputed_target_clean=val_clean,
                )
            forecasts_map[model_name] = out.forecasts
            fitted_map[model_name] = out.fitted_model
            metadata_map[model_name] = out.metadata
    else:
        assert test_df is not None
        test_clean = validate_and_prepare_demand_df(
            test_df,
            "test_df",
            granularity=cfg.granularity,
            require_target_quantity=True,
        )
        assert_chronological_separation(
            val_clean, test_clean, earlier_name="val_df", later_name="test_df"
        )
        active_test_mode = cfg.test_fit_mode

        if active_test_mode == "train_val":
            combined_fit = pd.concat([train_clean, val_clean], ignore_index=True)
            # Guardrail #2: re-validate concatenated train+val for duplicates & sorting
            fit_frame = validate_and_prepare_demand_df(
                combined_fit,
                "fit_df (train+val)",
                granularity=cfg.granularity,
                require_target_quantity=True,
                forbid_unseen_sentinel=True,
            )
            fit_split_label = "train_val"
            test_fit_feats = build_training_features(fit_frame, config=feat_cfg)
        else:
            fit_frame = train_clean
            fit_split_label = "train"
            test_fit_feats = train_feats

        test_state = init_recursive_state(
            fit_frame,
            test_clean[["date", "stock_code"]].copy(),
            config=feat_cfg,
            expected_feature_columns=test_fit_feats.feature_columns,
            expected_stock_code_dtype=test_fit_feats.stock_code_dtype,
        )

        for model_name in selected_models:
            # In train_only mode, reuse the already-fitted train model if available
            reusable_fitted = (
                val_outputs_from_tuning[model_name].fitted_model
                if (
                    active_test_mode == "train_only"
                    and model_name in val_outputs_from_tuning
                )
                else None
            )
            out = forecast_advanced_model(
                model_name,
                fit_frame,
                test_clean,
                config=cfg,
                hyperparameters=resolved_params[model_name],
                fit_split=fit_split_label,
                target_split="test",
                precomputed_train_features=test_fit_feats,
                precomputed_recursive_state=test_state,
                precomputed_target_clean=test_clean,
                fitted_model=reusable_fitted,
            )
            forecasts_map[model_name] = out.forecasts
            fitted_map[model_name] = out.fitted_model
            metadata_map[model_name] = out.metadata

    importance_df = pd.concat(
        [fitted_map[m].feature_importance for m in selected_models],
        ignore_index=True,
    )

    evaluation = compare_models(
        forecasts_map,
        sku_segments=sku_segments,
        rank_by=cfg.rank_by,
        require_aligned_keys=True,
    )

    combined_evaluation: EvaluationResult | None = None
    if baseline_forecasts:
        overlap = sorted(set(forecasts_map).intersection(set(baseline_forecasts)))
        if overlap:
            raise ValueError(
                f"Model name collision between advanced and baseline forecasts: {overlap}."
            )
        combined_map: dict[str, pd.DataFrame] = {}
        combined_map.update(baseline_forecasts)
        combined_map.update(forecasts_map)
        combined_evaluation = compare_models(
            combined_map,
            sku_segments=sku_segments,
            rank_by=cfg.rank_by,
            require_aligned_keys=True,
        )

    total_runtime = time.perf_counter() - t_suite_start

    return AdvancedSuiteResult(
        granularity=cfg.granularity,
        eval_split=eval_split,
        fit_split=fit_split_label,
        test_fit_mode=active_test_mode,
        segment_fit_split="train",
        rank_by=cfg.rank_by,
        random_state=cfg.random_state,
        feature_columns=feat_cfg.feature_columns(),
        forecasts=forecasts_map,
        fitted_models=fitted_map,
        model_metadata=metadata_map,
        feature_importance=importance_df,
        evaluation=evaluation,
        combined_evaluation=combined_evaluation,
        tuning_results=tuning_results,
        total_runtime_seconds=total_runtime,
        config=cfg.to_dict(),
    )


def evaluate_and_export_advanced(
    suite_result: AdvancedSuiteResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Export forecast CSVs, evaluation tables, feature importances, and strict JSON."""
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

    if suite_result.combined_evaluation is not None:
        combined_written = export_evaluation_results(
            suite_result.combined_evaluation,
            target_dir,
            prefix=f"{prefix}combined_",
        )
        for key, path in combined_written.items():
            written[f"combined_{key}"] = path

    fi_csv = target_dir / f"{prefix}feature_importance.csv"
    fi_json = target_dir / f"{prefix}feature_importance.json"
    suite_result.feature_importance.to_csv(fi_csv, index=False)
    fi_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_name, grp in suite_result.feature_importance.groupby(
        "model_name", sort=False
    ):
        fi_by_model[str(model_name)] = [
            _sanitize_for_json(rec) for rec in grp.to_dict(orient="records")
        ]
    _write_strict_json(
        fi_json,
        {
            "granularity": suite_result.granularity,
            "eval_split": suite_result.eval_split,
            "fit_split": suite_result.fit_split,
            "feature_columns": list(suite_result.feature_columns),
            "by_model": fi_by_model,
        },
    )
    written["feature_importance_csv"] = fi_csv
    written["feature_importance_json"] = fi_json

    metadata_path = target_dir / f"{prefix}run_metadata.json"
    metadata_payload: dict[str, Any] = {
        "granularity": suite_result.granularity,
        "eval_split": suite_result.eval_split,
        "fit_split": suite_result.fit_split,
        "test_fit_mode": suite_result.test_fit_mode,
        "segment_fit_split": suite_result.segment_fit_split,
        "rank_by": suite_result.rank_by,
        "random_state": suite_result.random_state,
        "multi_step_strategy": "recursive",
        "feature_columns": list(suite_result.feature_columns),
        "n_features": len(suite_result.feature_columns),
        "total_runtime_seconds": round(suite_result.total_runtime_seconds, 4),
        "config": suite_result.config,
        "tuning": {
            name: t_res.to_dict()
            for name, t_res in suite_result.tuning_results.items()
        },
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
            "Train, tune (train -> val), recursively forecast, and evaluate "
            "zero-leakage global LightGBM retail demand models."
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
        default=Path("results/advanced"),
        help="Directory where forecast CSVs, evaluation tables, feature importances, and metadata are written.",
    )
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Optional directory containing baseline forecast CSVs (e.g., results/baselines) for combined comparison.",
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
            "Subset of advanced models to run (space- or comma-separated). "
            f"Choices: {', '.join(SUPPORTED_ADVANCED_MODELS)}."
        ),
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip train -> val grid tuning and use default hyperparameters.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic LightGBM training (default: 42).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of LightGBM threads (default: 1 for strict bit-for-bit determinism).",
    )
    parser.add_argument(
        "--rank-by",
        choices=sorted(RANKABLE_METRICS),
        default="rmse",
        help="Metric used to rank models and select tuning hyperparameters (default: rmse).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, AdvancedSuiteResult]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    selected_models = _parse_models_arg(args.models)
    cfg = AdvancedModelConfig(
        granularity=args.granularity,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        rank_by=args.rank_by,
        test_fit_mode=args.test_fit_mode,
    )

    train_df, val_df, test_df = load_processed_splits(args.data_dir, args.granularity)
    splits_to_run = ("val", "test") if args.eval_split == "both" else (args.eval_split,)

    results: dict[str, AdvancedSuiteResult] = {}
    shared_tuning: dict[str, ModelTuningResult] | None = None

    for split in splits_to_run:
        baseline_fc: dict[str, pd.DataFrame] | None = None
        if args.baselines_dir is not None:
            baseline_fc = load_baseline_forecasts(
                args.baselines_dir, args.granularity, split
            )

        suite = run_advanced_suite(
            train_df,
            val_df,
            test_df=test_df if split == "test" else None,
            eval_split=split,
            models=selected_models,
            config=cfg,
            tune=not args.no_tune,
            precomputed_tuning=shared_tuning,
            baseline_forecasts=baseline_fc,
        )
        if suite.tuning_results:
            shared_tuning = copy.deepcopy(suite.tuning_results)

        written = evaluate_and_export_advanced(suite, args.output_dir)
        results[split] = suite

        print(
            f"\n=== Advanced ML Evaluation: {suite.granularity} / {suite.eval_split} "
            f"(fit={suite.fit_split}, strategy=recursive, total_runtime={suite.total_runtime_seconds:.2f}s) ==="
        )
        print(suite.evaluation.overall.to_string(index=False))
        if suite.combined_evaluation is not None:
            print(
                f"\n--- Combined Classical + Advanced Leaderboard ({suite.granularity} / {suite.eval_split}) ---"
            )
            print(suite.combined_evaluation.overall.to_string(index=False))
        print(f"Run metadata: {written['run_metadata_json']}")
        print(f"Feature importance: {written['feature_importance_json']}")

    return results


if __name__ == "__main__":
    main()
