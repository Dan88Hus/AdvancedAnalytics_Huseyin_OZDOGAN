"""Comprehensive unit, leakage-proof, and integration tests for advanced-models."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advanced_models import (
    SUPPORTED_ADVANCED_MODELS,
    AdvancedModelConfig,
    FittedAdvancedModel,
    _rollout_fitted_model,
    evaluate_and_export_advanced,
    extract_feature_importance,
    fit_advanced_model,
    forecast_advanced_model,
    main,
    run_advanced_suite,
    tune_advanced_model,
)
from src.baseline_models import (
    BaselineConfig,
    export_baseline_suite_results,
    run_baseline_suite,
)
from src.evaluation import build_sku_segments, compare_models
from src.features import (
    UNSEEN_SKU_CATEGORY,
    FeatureConfig,
    add_calendar_features,
    build_training_features,
    init_recursive_state,
    validate_and_prepare_demand_df,
)


# ---------------------------------------------------------------------------
# Helpers & synthetic fixtures
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant encountered: {token}")


def _assert_strict_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_json_constant)


def _make_synthetic_weekly_splits(
    *,
    n_train_weeks: int = 24,
    n_val_weeks: int = 4,
    n_test_weeks: int = 4,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create gap-free weekly train/val/test splits with seen and unseen SKUs."""
    rng = np.random.default_rng(seed)
    total_weeks = n_train_weeks + n_val_weeks + n_test_weeks
    all_dates = pd.date_range("2010-01-04", periods=total_weeks, freq="W-MON")
    tr_dates = all_dates[:n_train_weeks]
    va_dates = all_dates[n_train_weeks : n_train_weeks + n_val_weeks]
    te_dates = all_dates[n_train_weeks + n_val_weeks :]

    def _build_rows(
        skus: list[str],
        dates: pd.DatetimeIndex,
        base_scales: dict[str, float],
        zero_probs: dict[str, float],
        start_offsets: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for sku in skus:
            start = (start_offsets or {}).get(sku, 0)
            scale = base_scales[sku]
            zp = zero_probs[sku]
            price = 2.0 + (hash(sku) % 5) * 0.5
            for idx, d in enumerate(dates):
                if idx < start:
                    continue
                if idx == start:
                    q = float(max(1, int(rng.poisson(scale))))
                elif rng.random() < zp:
                    q = 0.0
                else:
                    seasonal = 1.0 + 0.3 * math.sin(2.0 * math.pi * d.isocalendar().week / 52.0)
                    q = float(max(0, int(round(rng.poisson(scale * seasonal)))))
                avg_p = price if q > 0.0 else np.nan
                orders = int(max(1, round(q / 5.0))) if q > 0.0 else 0
                rows.append(
                    {
                        "date": d,
                        "stock_code": sku,
                        "total_quantity": q,
                        "total_revenue": q * price,
                        "avg_price": avg_p,
                        "order_count": orders,
                    }
                )
        return pd.DataFrame(rows)

    scales = {
        "SKU_A1": 40.0,
        "SKU_A2": 30.0,
        "SKU_B1": 12.0,
        "SKU_C1": 3.0,
        "SKU_C2": 2.0,
        "SKU_UNSEEN_VAL": 18.0,
        "SKU_UNSEEN_MID": 15.0,
        "SKU_UNSEEN_TEST": 22.0,
    }
    zprobs = {
        "SKU_A1": 0.05,
        "SKU_A2": 0.10,
        "SKU_B1": 0.30,
        "SKU_C1": 0.65,
        "SKU_C2": 0.75,
        "SKU_UNSEEN_VAL": 0.15,
        "SKU_UNSEEN_MID": 0.10,
        "SKU_UNSEEN_TEST": 0.20,
    }

    seen_skus = ["SKU_A1", "SKU_A2", "SKU_B1", "SKU_C1", "SKU_C2"]
    train_df = _build_rows(seen_skus, tr_dates, scales, zprobs)
    val_df = _build_rows(
        seen_skus + ["SKU_UNSEEN_VAL", "SKU_UNSEEN_MID"],
        va_dates,
        scales,
        zprobs,
        start_offsets={"SKU_UNSEEN_MID": 2},
    )
    test_df = _build_rows(
        seen_skus + ["SKU_UNSEEN_VAL", "SKU_UNSEEN_TEST"],
        te_dates,
        scales,
        zprobs,
    )
    return train_df, val_df, test_df


FAST_PARAMS: dict[str, dict[str, Any]] = {
    "lgbm_tweedie": {
        "n_estimators": 12,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 5,
        "tweedie_variance_power": 1.5,
    },
    "lgbm_l2": {
        "n_estimators": 12,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 5,
    },
    "lgbm_l1": {
        "n_estimators": 12,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 5,
    },
}


# ---------------------------------------------------------------------------
# 1. Calendar & exact hand-calculated causal feature tests
# ---------------------------------------------------------------------------


def test_weekly_and_daily_calendar_features_exact() -> None:
    weekly_df = pd.DataFrame(
        {"date": pd.to_datetime(["2010-11-29", "2011-05-02"])}
    )
    out_w = add_calendar_features(weekly_df, granularity="weekly")

    # 2010-11-29: ISO week 48, November (11), Q4, day 29 -> week_of_month = 5
    r0 = out_w.iloc[0]
    assert r0["iso_week"] == pytest.approx(48.0)
    assert r0["month"] == pytest.approx(11.0)
    assert r0["quarter"] == pytest.approx(4.0)
    assert r0["week_of_month"] == pytest.approx(5.0)
    assert r0["is_year_end_q4"] == pytest.approx(1.0)
    assert r0["is_peak_nov_dec"] == pytest.approx(1.0)
    assert r0["week_sin"] == pytest.approx(math.sin(2.0 * math.pi * 48.0 / 52.0))
    assert r0["week_cos"] == pytest.approx(math.cos(2.0 * math.pi * 48.0 / 52.0))
    assert r0["month_sin"] == pytest.approx(math.sin(2.0 * math.pi * 11.0 / 12.0))
    assert r0["month_cos"] == pytest.approx(math.cos(2.0 * math.pi * 11.0 / 12.0))

    # 2011-05-02: ISO week 18, May (5), Q2
    r1 = out_w.iloc[1]
    assert r1["iso_week"] == pytest.approx(18.0)
    assert r1["month"] == pytest.approx(5.0)
    assert r1["quarter"] == pytest.approx(2.0)
    assert r1["is_year_end_q4"] == pytest.approx(0.0)
    assert r1["is_peak_nov_dec"] == pytest.approx(0.0)

    # Daily calendar features: Saturday 2011-05-07 vs Monday 2011-05-09
    daily_df = pd.DataFrame(
        {"date": pd.to_datetime(["2011-05-07", "2011-05-09"])}
    )
    out_d = add_calendar_features(daily_df, granularity="daily")
    assert out_d.iloc[0]["day_of_week"] == pytest.approx(5.0)
    assert out_d.iloc[0]["is_weekend"] == pytest.approx(1.0)
    assert out_d.iloc[1]["day_of_week"] == pytest.approx(0.0)
    assert out_d.iloc[1]["is_weekend"] == pytest.approx(0.0)
    for col in ("dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        assert np.all(np.isfinite(out_d[col].to_numpy()))

    # Raw unbounded time_idx must be omitted
    assert "time_idx" not in FeatureConfig(granularity="weekly").feature_columns()
    assert "time_idx" not in FeatureConfig(granularity="daily").feature_columns()


def test_hand_calculated_lag_rolling_ewma_intermittency_and_price_features() -> None:
    dates = pd.date_range("2010-01-04", periods=5, freq="W-MON")
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_code": [" sku1 "] * 5,
            "total_quantity": [10.0, 0.0, 20.0, 0.0, 30.0],
            "avg_price": [2.0, np.nan, 2.5, np.nan, 3.0],
            "order_count": [1, 0, 2, 0, 3],
            "total_revenue": [20.0, 0.0, 50.0, 0.0, 90.0],
        }
    )
    res = build_training_features(df, config=FeatureConfig(granularity="weekly"))

    # Row 0: launch week -> strictly no prior observations
    r0 = res.X.iloc[0]
    assert r0["sku_history_length"] == pytest.approx(0.0)
    assert r0["sku_is_cold_start"] == pytest.approx(1.0)
    assert np.isnan(r0["lag_1"])
    assert np.isnan(r0["rolling_mean_4"])
    assert np.isnan(r0["rolling_std_4"])
    assert np.isnan(r0["rolling_max_4"])
    assert np.isnan(r0["ewma_4"])
    assert np.isnan(r0["rolling_zero_rate_4"])
    assert np.isnan(r0["periods_since_last_sale"])
    assert np.isnan(r0["sku_expanding_mean"])
    assert np.isnan(r0["sku_last_known_price"])

    # Row 4 (actual y = 30.0 must NEVER enter its own features)
    r4 = res.X.iloc[4]
    assert r4["lag_1"] == pytest.approx(0.0)
    assert r4["lag_2"] == pytest.approx(20.0)
    assert r4["lag_3"] == pytest.approx(0.0)
    assert r4["lag_4"] == pytest.approx(10.0)
    assert np.isnan(r4["lag_8"])

    expected_vals = np.array([10.0, 0.0, 20.0, 0.0], dtype=np.float64)
    assert r4["rolling_mean_4"] == pytest.approx(7.5)
    assert r4["rolling_std_4"] == pytest.approx(float(np.std(expected_vals, ddof=1)))
    assert r4["rolling_max_4"] == pytest.approx(20.0)
    assert r4["rolling_zero_rate_4"] == pytest.approx(0.5)
    assert r4["periods_since_last_sale"] == pytest.approx(2.0)

    expected_ewma4 = (
        pd.Series([10.0, 0.0, 20.0, 0.0, 30.0])
        .shift(1)
        .ewm(span=4, adjust=False, min_periods=1)
        .mean()
        .iloc[4]
    )
    assert r4["ewma_4"] == pytest.approx(float(expected_ewma4))

    assert r4["sku_history_length"] == pytest.approx(4.0)
    assert r4["sku_is_cold_start"] == pytest.approx(0.0)
    assert r4["sku_expanding_mean"] == pytest.approx(7.5)
    assert r4["sku_expanding_std"] == pytest.approx(float(np.std(expected_vals, ddof=1)))
    assert r4["sku_expanding_zero_rate"] == pytest.approx(0.5)
    assert r4["sku_last_known_price"] == pytest.approx(2.5)
    assert r4["sku_expanding_mean_price"] == pytest.approx(2.25)
    assert r4["sku_expanding_mean_orders"] == pytest.approx(0.75)
    assert r4["sku_expanding_mean_revenue"] == pytest.approx(17.5)
    assert r4["stock_code_cat"] == "SKU1"
    assert UNSEEN_SKU_CATEGORY in res.stock_code_dtype.categories


def test_lag_52_and_yoy_rolling_mean_exact_values() -> None:
    dates = pd.date_range("2009-11-30", periods=56, freq="W-MON")
    vals = np.arange(1.0, 57.0, dtype=np.float64)
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_code": ["SKU_YOY"] * 56,
            "total_quantity": vals,
        }
    )
    res = build_training_features(df, config=FeatureConfig(granularity="weekly"))
    # At index 54: lag_52 = vals[2] = 3.0; lags 50,51,52,53 -> vals[4,3,2,1] = [5,4,3,2] -> mean = 3.5
    r54 = res.X.iloc[54]
    assert r54["lag_52"] == pytest.approx(3.0)
    assert r54["yoy_rolling_mean_4"] == pytest.approx(3.5)
    # At index 51: lag_52 is NaN, lags 50,51 -> vals[1,0] = [2,1] -> mean = 1.5
    r51 = res.X.iloc[51]
    assert np.isnan(r51["lag_52"])
    assert r51["yoy_rolling_mean_4"] == pytest.approx(1.5)


def test_within_fit_causal_leakage_mutating_future_rows_leaves_earlier_identical() -> None:
    train_df, _, _ = _make_synthetic_weekly_splits(n_train_weeks=12, n_val_weeks=2, n_test_weeks=2)
    orig = build_training_features(train_df)

    mutated_df = train_df.copy()
    max_dates = sorted(mutated_df["date"].unique())[-2:]
    mask = mutated_df["date"].isin(max_dates)
    mutated_df.loc[mask, "total_quantity"] = 99999.0
    mutated_df.loc[mask, "avg_price"] = 777.0
    mutated_df.loc[mask, "order_count"] = 500
    mutated_df.loc[mask, "total_revenue"] = 99999.0 * 777.0

    mut = build_training_features(mutated_df)
    earlier_mask = ~orig.keys["date"].isin(max_dates)
    pd.testing.assert_frame_equal(
        orig.X.loc[earlier_mask].reset_index(drop=True),
        mut.X.loc[earlier_mask].reset_index(drop=True),
        check_exact=True,
    )


# ---------------------------------------------------------------------------
# 2. Target-mutation leakage proof & recursive rollout verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", SUPPORTED_ADVANCED_MODELS)
def test_target_mutation_leakage_proof_bit_for_bit_identical(model_name: str) -> None:
    train_df, val_df, _ = _make_synthetic_weekly_splits(n_train_weeks=16, n_val_weeks=4, n_test_weeks=2)
    cfg = AdvancedModelConfig(granularity="weekly", random_state=42)
    params = FAST_PARAMS[model_name]

    out_orig = forecast_advanced_model(
        model_name, train_df, val_df, config=cfg, hyperparameters=params
    )

    rng = np.random.default_rng(999)
    mutated_val = val_df.copy()
    mutated_val["total_quantity"] = rng.uniform(500.0, 50000.0, size=len(mutated_val))
    mutated_val["order_count"] = rng.integers(50, 500, size=len(mutated_val))
    mutated_val["total_revenue"] = rng.uniform(1000.0, 1e6, size=len(mutated_val))
    mutated_val["avg_price"] = np.where(
        np.arange(len(mutated_val)) % 2 == 0,
        np.nan,
        rng.uniform(100.0, 500.0, size=len(mutated_val)),
    )

    out_mut = forecast_advanced_model(
        model_name, train_df, mutated_val, config=cfg, hyperparameters=params
    )

    assert np.array_equal(
        out_orig.forecasts["y_pred"].to_numpy(),
        out_mut.forecasts["y_pred"].to_numpy(),
    )
    # y_true reflects the mutated target actuals, while y_pred is invariant
    assert not np.array_equal(
        out_orig.forecasts["y_true"].to_numpy(),
        out_mut.forecasts["y_true"].to_numpy(),
    )


def test_recursive_rollout_feeds_prior_predictions_and_freezes_group_c() -> None:
    """Prove step-2 lag_1 uses step-1 prediction (not target actual 999) and Group C stays frozen."""
    dates_tr = pd.date_range("2010-01-04", periods=5, freq="W-MON")
    dates_va = pd.date_range("2010-02-08", periods=3, freq="W-MON")
    fit_df = pd.DataFrame(
        {
            "date": dates_tr,
            "stock_code": ["S1"] * 5,
            "total_quantity": [10.0, 0.0, 20.0, 0.0, 30.0],
            "avg_price": [2.0, np.nan, 2.5, np.nan, 4.0],
            "order_count": [1, 0, 2, 0, 3],
            "total_revenue": [20.0, 0.0, 50.0, 0.0, 120.0],
        }
    )
    target_df = pd.DataFrame(
        {
            "date": dates_va,
            "stock_code": ["S1"] * 3,
            "total_quantity": [999.0, 888.0, 777.0],
            "avg_price": [99.0, 88.0, 77.0],
            "order_count": [99, 88, 77],
            "total_revenue": [999.0 * 99, 888.0 * 88, 777.0 * 77],
        }
    )

    feat_cfg = FeatureConfig(granularity="weekly")
    train_feats = build_training_features(fit_df, config=feat_cfg)
    captured_steps: list[pd.DataFrame] = []

    class _SpyEstimator:
        def __init__(self) -> None:
            self._call = 0

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            captured_steps.append(X.copy())
            # Emit 11.0 on step 1, -5.0 on step 2 (clipped to 0.0), 7.5 on step 3
            vals = [11.0, -5.0, 7.5]
            out = np.full(len(X), vals[self._call], dtype=np.float64)
            self._call += 1
            return out

    dummy_fi = pd.DataFrame(
        {
            "model_name": ["lgbm_l2"],
            "rank_by_gain": [1],
            "feature": [train_feats.feature_columns[0]],
            "importance_gain": [1.0],
            "importance_gain_share": [1.0],
            "importance_split": [1],
            "importance_split_share": [1.0],
        }
    )
    fitted = FittedAdvancedModel(
        model_name="lgbm_l2",
        estimator=_SpyEstimator(),  # type: ignore[arg-type]
        hyperparameters={},
        feature_columns=train_feats.feature_columns,
        stock_code_dtype=train_feats.stock_code_dtype,
        feature_config=feat_cfg,
        n_fit_rows=len(fit_df),
        fit_cutoff=train_feats.fit_cutoff,
        fit_runtime_seconds=0.01,
        feature_importance=dummy_fi,
    )

    target_clean = validate_and_prepare_demand_df(target_df, "target_df")
    state = init_recursive_state(
        fit_df,
        target_clean[["date", "stock_code"]].copy(),
        config=feat_cfg,
        expected_feature_columns=fitted.feature_columns,
        expected_stock_code_dtype=fitted.stock_code_dtype,
    )

    out = _rollout_fitted_model(
        fitted,
        target_clean,
        state,
        fit_split="train",
        target_split="val",
        random_state=42,
    )

    assert len(captured_steps) == 3
    # Guardrail #1: exact feature column order and CategoricalDtype at every step
    for step_df in captured_steps:
        assert list(step_df.columns) == list(train_feats.feature_columns)
        assert step_df["stock_code_cat"].dtype == train_feats.stock_code_dtype

    # Step 1: lag_1 == last observed actual (30.0)
    assert captured_steps[0].iloc[0]["lag_1"] == pytest.approx(30.0)
    # Step 2: lag_1 == step-1 prediction (11.0), NEVER target actual 999.0
    assert captured_steps[1].iloc[0]["lag_1"] == pytest.approx(11.0)
    assert captured_steps[1].iloc[0]["lag_2"] == pytest.approx(30.0)
    # Step 3: lag_1 == clipped step-2 prediction (0.0 from raw -5.0), lag_2 == 11.0
    assert captured_steps[2].iloc[0]["lag_1"] == pytest.approx(0.0)
    assert captured_steps[2].iloc[0]["lag_2"] == pytest.approx(11.0)

    # Group C cutoff-frozen features remain fixed across all 3 steps
    for step_df in captured_steps:
        assert step_df.iloc[0]["sku_last_known_price"] == pytest.approx(4.0)
        assert step_df.iloc[0]["sku_history_length"] == pytest.approx(5.0)
        assert step_df.iloc[0]["sku_expanding_zero_rate"] == pytest.approx(0.4)
        assert step_df.iloc[0]["periods_since_last_sale"] == pytest.approx(1.0)

    # Negative raw prediction (-5.0) clipped to exact +0.0 and counted in metadata
    preds = out.forecasts["y_pred"].to_numpy()
    assert preds.tolist() == pytest.approx([11.0, 0.0, 7.5])
    assert not math.copysign(1.0, preds[1]) < 0.0  # exact +0.0, not -0.0
    assert out.metadata.clipped_negative_prediction_count == 1
    assert out.metadata.clipped_negative_sku_count == 1


# ---------------------------------------------------------------------------
# 3. Validation, duplicate rejection, chronological sorting & determinism
# ---------------------------------------------------------------------------


def test_input_validation_duplicates_chronological_and_sorting() -> None:
    train_df, val_df, _ = _make_synthetic_weekly_splits(n_train_weeks=12, n_val_weeks=3, n_test_weeks=2)

    # Scrambled fit_df produces bit-for-bit identical features and predictions
    scrambled_train = train_df.sample(frac=1.0, random_state=77).reset_index(drop=True)
    cfg = AdvancedModelConfig(granularity="weekly", random_state=42)
    out_sorted = forecast_advanced_model(
        "lgbm_tweedie", train_df, val_df, config=cfg, hyperparameters=FAST_PARAMS["lgbm_tweedie"]
    )
    out_scrambled = forecast_advanced_model(
        "lgbm_tweedie",
        scrambled_train,
        val_df,
        config=cfg,
        hyperparameters=FAST_PARAMS["lgbm_tweedie"],
    )
    assert np.array_equal(
        out_sorted.forecasts["y_pred"].to_numpy(),
        out_scrambled.forecasts["y_pred"].to_numpy(),
    )

    # Duplicate (stock_code, date) in fit_df fails fast
    dup_fit = pd.concat([train_df, train_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        build_training_features(dup_fit)

    # Duplicate (stock_code, date) in target_df fails fast
    dup_val = pd.concat([val_df, val_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        forecast_advanced_model(
            "lgbm_l2", train_df, dup_val, config=cfg, hyperparameters=FAST_PARAMS["lgbm_l2"]
        )

    # Overlapping fit and target date range fails fast
    overlap_val = val_df.copy()
    overlap_val.iloc[0, overlap_val.columns.get_loc("date")] = train_df["date"].max()
    with pytest.raises(ValueError, match="Temporal overlap"):
        forecast_advanced_model(
            "lgbm_l2", train_df, overlap_val, config=cfg, hyperparameters=FAST_PARAMS["lgbm_l2"]
        )

    # Misaligned weekly date fails fast
    bad_date_val = val_df.copy()
    bad_date_val.iloc[0, bad_date_val.columns.get_loc("date")] = val_df["date"].min() + pd.Timedelta(days=2)
    with pytest.raises(ValueError, match="misaligned"):
        forecast_advanced_model(
            "lgbm_l2", train_df, bad_date_val, config=cfg, hyperparameters=FAST_PARAMS["lgbm_l2"]
        )

    # Invalid model name and Tweedie variance power fail fast
    with pytest.raises(ValueError, match="Unsupported advanced model"):
        fit_advanced_model("xgboost", train_df, config=cfg)

    for bad_p in (1.0, 2.0, 0.5, 2.5):
        with pytest.raises(ValueError, match="tweedie_variance_power"):
            fit_advanced_model(
                "lgbm_tweedie",
                train_df,
                config=cfg,
                hyperparameters={"tweedie_variance_power": bad_p},
            )


def test_determinism_cold_start_and_feature_importance() -> None:
    train_df, val_df, _ = _make_synthetic_weekly_splits(n_train_weeks=16, n_val_weeks=4, n_test_weeks=2)
    cfg = AdvancedModelConfig(granularity="weekly", random_state=42)

    for model_name in SUPPORTED_ADVANCED_MODELS:
        params = FAST_PARAMS[model_name]
        run1 = forecast_advanced_model(
            model_name, train_df, val_df, config=cfg, hyperparameters=params
        )
        run2 = forecast_advanced_model(
            model_name, train_df, val_df, config=cfg, hyperparameters=params
        )
        assert np.array_equal(
            run1.forecasts["y_pred"].to_numpy(),
            run2.forecasts["y_pred"].to_numpy(),
        )
        pd.testing.assert_frame_equal(
            run1.fitted_model.feature_importance,
            run2.fitted_model.feature_importance,
            check_exact=True,
        )

        # Finite, non-negative, exact cold-start accounting
        y_pred = run1.forecasts["y_pred"].to_numpy()
        assert np.all(np.isfinite(y_pred))
        assert np.all(y_pred >= 0.0)
        assert run1.metadata.cold_start_sku_count == 2  # SKU_UNSEEN_VAL + SKU_UNSEEN_MID
        assert run1.metadata.seen_sku_count == 5

        # Feature importance invariants
        fi = extract_feature_importance(
            run1.fitted_model.estimator,
            run1.fitted_model.feature_columns,
            model_name,
        )
        assert len(fi) == len(run1.fitted_model.feature_columns)
        assert np.all(np.isfinite(fi["importance_gain"].to_numpy()))
        assert np.all(fi["importance_gain"].to_numpy() >= 0.0)
        assert fi["rank_by_gain"].tolist() == list(range(1, len(fi) + 1))
        if fi["importance_gain"].sum() > 0.0:
            assert fi["importance_gain_share"].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Tuning, train_val vs train_only test modes, evaluation & CLI tests
# ---------------------------------------------------------------------------


def test_validation_tuning_and_train_val_vs_train_only_test_modes() -> None:
    train_df, val_df, test_df = _make_synthetic_weekly_splits(
        n_train_weeks=18, n_val_weeks=4, n_test_weeks=4
    )
    cfg_tv = AdvancedModelConfig(
        granularity="weekly", random_state=42, test_fit_mode="train_val"
    )
    grid = {
        "lgbm_tweedie": [
            {**FAST_PARAMS["lgbm_tweedie"], "tweedie_variance_power": 1.2},
            {**FAST_PARAMS["lgbm_tweedie"], "tweedie_variance_power": 1.6},
        ],
        "lgbm_l2": [
            {**FAST_PARAMS["lgbm_l2"], "num_leaves": 5},
            {**FAST_PARAMS["lgbm_l2"], "num_leaves": 9},
        ],
    }

    # Tuning runs strictly on train -> val without test_df
    tune_res, best_out = tune_advanced_model(
        "lgbm_tweedie",
        train_df,
        val_df,
        config=cfg_tv,
        candidate_grid=grid["lgbm_tweedie"],
    )
    assert tune_res.tuning_scope == "train_to_val_only"
    assert len(tune_res.candidate_results) == 2
    assert tune_res.candidate_results[0]["rank"] == 1
    assert best_out.metadata.target_split == "val"

    # Test evaluation under train_val refit
    suite_tv = run_advanced_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        models=("lgbm_tweedie", "lgbm_l2"),
        config=cfg_tv,
        tune=True,
        tuning_grids=grid,
    )
    assert suite_tv.fit_split == "train_val"
    assert suite_tv.test_fit_mode == "train_val"
    assert suite_tv.segment_fit_split == "train"
    # SKU_UNSEEN_VAL is seen in train+val, leaving only SKU_UNSEEN_TEST as cold-start
    assert suite_tv.model_metadata["lgbm_tweedie"].cold_start_sku_count == 1
    assert suite_tv.model_metadata["lgbm_tweedie"].rollout_steps == 4

    # Test evaluation under train_only bridges the 4-week val gap recursively (8 rollout steps)
    cfg_to = AdvancedModelConfig(
        granularity="weekly", random_state=42, test_fit_mode="train_only"
    )
    suite_to = run_advanced_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        models=("lgbm_tweedie", "lgbm_l2"),
        config=cfg_to,
        tune=False,
        hyperparameters_by_model={
            "lgbm_tweedie": FAST_PARAMS["lgbm_tweedie"],
            "lgbm_l2": FAST_PARAMS["lgbm_l2"],
        },
    )
    assert suite_to.fit_split == "train"
    assert suite_to.test_fit_mode == "train_only"
    assert suite_to.model_metadata["lgbm_tweedie"].cold_start_sku_count == 2
    assert suite_to.model_metadata["lgbm_tweedie"].rollout_steps == 8

    # Mutating val_df actuals in train_only mode with fixed hyperparams leaves test predictions identical
    mut_val = val_df.copy()
    mut_val["total_quantity"] = 12345.0
    suite_to_mut = run_advanced_suite(
        train_df,
        mut_val,
        test_df=test_df,
        eval_split="test",
        models=("lgbm_tweedie",),
        config=cfg_to,
        tune=False,
        hyperparameters_by_model={"lgbm_tweedie": FAST_PARAMS["lgbm_tweedie"]},
    )
    assert np.array_equal(
        suite_to.forecasts["lgbm_tweedie"]["y_pred"].to_numpy(),
        suite_to_mut.forecasts["lgbm_tweedie"]["y_pred"].to_numpy(),
    )


def test_combined_baseline_comparison_export_and_cli_strict_json(
    tmp_path: Path,
) -> None:
    train_df, val_df, test_df = _make_synthetic_weekly_splits(
        n_train_weeks=18, n_val_weeks=4, n_test_weeks=4
    )
    data_dir = tmp_path / "processed"
    baselines_dir = tmp_path / "baselines"
    adv_dir = tmp_path / "advanced"
    data_dir.mkdir(parents=True)

    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        out = frame.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        out.to_csv(data_dir / f"weekly_{split_name}.csv", index=False)

    # Export classical baseline forecasts for val and test
    b_cfg = BaselineConfig(granularity="weekly", ma_window=4)
    for split_name in ("val", "test"):
        b_suite = run_baseline_suite(
            train_df,
            val_df,
            test_df=test_df if split_name == "test" else None,
            eval_split=split_name,
            models=("naive", "moving_average"),
            config=b_cfg,
            tune_ma=False,
        )
        export_baseline_suite_results(b_suite, baselines_dir)

    # Run advanced CLI end-to-end across both val and test with --baselines-dir
    results = main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(adv_dir),
            "--baselines-dir",
            str(baselines_dir),
            "--granularity",
            "weekly",
            "--eval-split",
            "both",
            "--test-fit-mode",
            "train_val",
            "--models",
            "lgbm_tweedie",
            "lgbm_l2",
            "--no-tune",
            "--seed",
            "42",
        ]
    )

    assert set(results.keys()) == {"val", "test"}
    for split_name in ("val", "test"):
        suite = results[split_name]
        assert suite.combined_evaluation is not None
        combined_models = set(suite.combined_evaluation.overall["model_name"].tolist())
        assert combined_models == {"naive", "moving_average", "lgbm_tweedie", "lgbm_l2"}
        assert "abc_segment" in suite.combined_evaluation.by_segment
        assert "intermittency_segment" in suite.combined_evaluation.by_segment
        assert "unseen" in set(
            suite.combined_evaluation.by_segment["abc_segment"]["abc_segment"].tolist()
        )

        # Verify direct compare_models compatibility with require_aligned_keys=True
        sku_segs = build_sku_segments(train_df)
        cmp = compare_models(
            suite.forecasts, sku_segments=sku_segs, require_aligned_keys=True
        )
        assert len(cmp.overall) == 2

        prefix = f"weekly_{split_name}_"
        for expected_file in (
            f"{prefix}forecasts_lgbm_tweedie.csv",
            f"{prefix}forecasts_lgbm_l2.csv",
            f"{prefix}overall.csv",
            f"{prefix}overall.json",
            f"{prefix}by_abc_segment.csv",
            f"{prefix}by_intermittency_segment.csv",
            f"{prefix}combined_overall.csv",
            f"{prefix}combined_overall.json",
            f"{prefix}combined_by_abc_segment.csv",
            f"{prefix}combined_by_intermittency_segment.csv",
            f"{prefix}feature_importance.csv",
            f"{prefix}feature_importance.json",
            f"{prefix}run_metadata.json",
        ):
            assert (adv_dir / expected_file).is_file(), f"Missing {expected_file}"

        meta = _assert_strict_json(adv_dir / f"{prefix}run_metadata.json")
        assert meta["multi_step_strategy"] == "recursive"
        assert meta["segment_fit_split"] == "train"
        assert meta["n_features"] == len(suite.feature_columns)

        fi_json = _assert_strict_json(adv_dir / f"{prefix}feature_importance.json")
        assert set(fi_json["by_model"].keys()) == {"lgbm_tweedie", "lgbm_l2"}

    # Every JSON file written under adv_dir must parse strictly (RFC 8259)
    json_files = list(adv_dir.glob("*.json"))
    assert len(json_files) >= 12
    for jf in json_files:
        _assert_strict_json(jf)
