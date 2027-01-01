"""Mathematical, statsmodels-parity, fallback, leak-freedom, and integration tests
for ``src/baseline_models.py``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.holtwinters import (
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.baseline_models as bm
from src.baseline_models import (
    SUPPORTED_BASELINE_MODELS,
    BaselineConfig,
    export_baseline_suite_results,
    forecast_baseline,
    main,
    run_baseline_suite,
    tune_moving_average_window,
)
from src.evaluation import (
    UNSEEN_SEGMENT_LABEL,
    build_sku_segments,
    compare_models,
    validate_forecasts_df,
)


# ---------------------------------------------------------------------------
# Helpers for miniature synthetic time-series fixtures
# ---------------------------------------------------------------------------


def _make_weekly_series(
    stock_code: str,
    values: list[float] | np.ndarray,
    start: str = "2020-01-06",
) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=len(values), freq="7D")
    return pd.DataFrame(
        {
            "date": dates,
            "stock_code": pd.Series([stock_code] * len(values), dtype="string"),
            "total_quantity": np.asarray(values, dtype=np.float64),
        }
    )


def _make_daily_series(
    stock_code: str,
    values: list[float] | np.ndarray,
    start: str = "2020-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=len(values), freq="1D")
    return pd.DataFrame(
        {
            "date": dates,
            "stock_code": pd.Series([stock_code] * len(values), dtype="string"),
            "total_quantity": np.asarray(values, dtype=np.float64),
        }
    )


def _build_multi_sku_weekly_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic weekly train (24w), val (4w), and test (4w) splits.

    Covers:
    - SKU_A: high-volume periodic + upward trend (class A, smooth)
    - SKU_B: medium-volume level + mild noise (class B, moderate)
    - SKU_C: intermittent sparse series with many zeros (class C, intermittent)
    - SKU_ZERO: all-zero training history
    - SKU_SHORT: short training history (3 weeks, triggers fallback)
    - SKU_UNSEEN_VAL: cold-start SKU appearing first in val (and continuing in test)
    - SKU_UNSEEN_TEST: cold-start SKU appearing only in test
    """
    n_train, n_val, n_test = 24, 4, 4
    base_start = pd.Timestamp("2020-01-06")
    val_start = (base_start + pd.Timedelta(days=7 * n_train)).strftime("%Y-%m-%d")
    test_start = (
        base_start + pd.Timedelta(days=7 * (n_train + n_val))
    ).strftime("%Y-%m-%d")

    seasonal_pattern = np.array([20.0, 40.0, 60.0, 30.0])
    a_full = np.tile(seasonal_pattern, 8) + np.arange(32) * 1.5
    b_full = np.array(
        [10.0, 12.0, 0.0, 11.0, 13.0, 0.0, 12.0, 14.0] * 4, dtype=np.float64
    )
    c_full = np.array(
        [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0] * 4, dtype=np.float64
    )
    zero_full = np.zeros(32, dtype=np.float64)

    short_start = (base_start + pd.Timedelta(days=7 * (n_train - 3))).strftime(
        "%Y-%m-%d"
    )

    train_df = pd.concat(
        [
            _make_weekly_series("SKU_A", a_full[:n_train], "2020-01-06"),
            _make_weekly_series("SKU_B", b_full[:n_train], "2020-01-06"),
            _make_weekly_series("SKU_C", c_full[:n_train], "2020-01-06"),
            _make_weekly_series("SKU_ZERO", zero_full[:n_train], "2020-01-06"),
            _make_weekly_series("SKU_SHORT", [6.0, 8.0, 10.0], short_start),
        ],
        ignore_index=True,
    )

    val_df = pd.concat(
        [
            _make_weekly_series("SKU_A", a_full[n_train : n_train + n_val], val_start),
            _make_weekly_series("SKU_B", b_full[n_train : n_train + n_val], val_start),
            _make_weekly_series("SKU_C", c_full[n_train : n_train + n_val], val_start),
            _make_weekly_series(
                "SKU_ZERO", zero_full[n_train : n_train + n_val], val_start
            ),
            _make_weekly_series("SKU_SHORT", [9.0, 11.0, 10.0, 12.0], val_start),
            _make_weekly_series("SKU_UNSEEN_VAL", [5.0, 0.0, 7.0, 6.0], val_start),
        ],
        ignore_index=True,
    )

    test_df = pd.concat(
        [
            _make_weekly_series("SKU_A", a_full[n_train + n_val :], test_start),
            _make_weekly_series("SKU_B", b_full[n_train + n_val :], test_start),
            _make_weekly_series("SKU_C", c_full[n_train + n_val :], test_start),
            _make_weekly_series("SKU_ZERO", zero_full[n_train + n_val :], test_start),
            _make_weekly_series("SKU_SHORT", [10.0, 12.0, 11.0, 13.0], test_start),
            _make_weekly_series("SKU_UNSEEN_VAL", [6.0, 8.0, 7.0, 9.0], test_start),
            _make_weekly_series("SKU_UNSEEN_TEST", [3.0, 0.0, 2.0, 4.0], test_start),
        ],
        ignore_index=True,
    )
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 1. Input validation, duplicate rejection, chronological sorting & offsets
# ---------------------------------------------------------------------------


def test_config_validation_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="granularity"):
        BaselineConfig(granularity="monthly")
    with pytest.raises(ValueError, match="ma_window"):
        BaselineConfig(ma_window=0)
    with pytest.raises(ValueError, match="seasonal_periods"):
        BaselineConfig(seasonal_periods=1)
    with pytest.raises(ValueError, match="test_fit_mode"):
        BaselineConfig(test_fit_mode="invalid_mode")
    with pytest.raises(ValueError, match="rank_by"):
        BaselineConfig(rank_by="smape")


def test_temporal_overlap_and_inversion_fail_fast() -> None:
    fit_df = _make_weekly_series("A", [10.0, 20.0, 30.0, 40.0], "2020-01-06")
    # Overlap on 2020-01-27 (equal to max fit date)
    overlap_target = _make_weekly_series("A", [50.0, 60.0], "2020-01-27")
    with pytest.raises(ValueError, match="Temporal leakage"):
        forecast_baseline("naive", fit_df, overlap_target)

    # Inverted order (target before fit)
    earlier_target = _make_weekly_series("A", [5.0], "2019-12-30")
    with pytest.raises(ValueError, match="Temporal leakage"):
        forecast_baseline("naive", fit_df, earlier_target)


def test_duplicate_keys_in_fit_or_target_fail_fast() -> None:
    fit_df = _make_weekly_series("A", [10.0, 20.0, 30.0], "2020-01-06")
    dup_fit = pd.concat([fit_df, fit_df.iloc[[1]]], ignore_index=True)
    target_df = _make_weekly_series("A", [40.0, 50.0], "2020-01-27")

    with pytest.raises(ValueError, match="duplicate"):
        forecast_baseline("moving_average", dup_fit, target_df)

    dup_target = pd.concat([target_df, target_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        forecast_baseline("moving_average", fit_df, dup_target)


def test_duplicate_keys_across_train_val_concat_fail_fast() -> None:
    train_df = _make_weekly_series("A", [10.0, 20.0, 30.0, 40.0], "2020-01-06")
    # Duplicate inside val_df
    val_df = _make_weekly_series("A", [50.0, 60.0], "2020-02-03")
    val_dup = pd.concat([val_df, val_df.iloc[[0]]], ignore_index=True)
    test_df = _make_weekly_series("A", [70.0, 80.0], "2020-02-17")

    with pytest.raises(ValueError, match="duplicate"):
        run_baseline_suite(
            train_df,
            val_dup,
            test_df=test_df,
            eval_split="test",
            models=["naive"],
            config=BaselineConfig(test_fit_mode="train_val"),
        )


def test_unsorted_fit_rows_are_sorted_chronologically_per_sku() -> None:
    fit_sorted = _make_weekly_series(
        "SKU1", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "2020-01-06"
    )
    fit_scrambled = fit_sorted.iloc[[4, 1, 5, 0, 3, 2]].reset_index(drop=True)
    target_df = _make_weekly_series("SKU1", [70.0, 80.0], "2020-02-17")

    for model_name in ("naive", "seasonal_naive", "moving_average", "ses", "holt"):
        out_sorted = forecast_baseline(model_name, fit_sorted, target_df)
        out_scrambled = forecast_baseline(model_name, fit_scrambled, target_df)
        assert out_scrambled.forecasts["y_pred"].tolist() == pytest.approx(
            out_sorted.forecasts["y_pred"].tolist(), abs=1e-12
        )


def test_granularity_misaligned_target_dates_raise_value_error() -> None:
    fit_df = _make_weekly_series("A", [10.0, 20.0, 30.0, 40.0], "2020-01-06")
    # 3 days after last fit date (2020-01-27) -> not a multiple of 7 days
    bad_target = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-30"]),
            "stock_code": pd.Series(["A"], dtype="string"),
            "total_quantity": [50.0],
        }
    )
    with pytest.raises(ValueError, match="not aligned to 7-day granularity"):
        forecast_baseline("naive", fit_df, bad_target)


def test_non_adjacent_calendar_offset_alignment() -> None:
    """Test train_only -> test offset h=17..20 aligns exact seasonal phase."""
    fit_df = _make_weekly_series("A", [10.0, 20.0, 30.0, 40.0], "2020-01-06")
    # Last fit date = 2020-01-27. 17 weeks later = 2020-05-25.
    target_start = (pd.Timestamp("2020-01-27") + pd.Timedelta(days=7 * 17)).strftime(
        "%Y-%m-%d"
    )
    target_df = _make_weekly_series("A", [0.0, 0.0, 0.0, 0.0], target_start)
    cfg = BaselineConfig(granularity="weekly", seasonal_periods=4)

    out = forecast_baseline("seasonal_naive", fit_df, target_df, config=cfg)
    # h = 17, 18, 19, 20 -> (h - 1) % 4 = 0, 1, 2, 3 -> [10, 20, 30, 40]
    assert out.forecasts["y_pred"].tolist() == pytest.approx(
        [10.0, 20.0, 30.0, 40.0], abs=1e-12
    )

    # Offset h = 18 (18 weeks after last fit date) -> (18 - 1) % 4 = 1 -> 20.0
    target_h18 = _make_weekly_series(
        "A",
        [0.0],
        (pd.Timestamp("2020-01-27") + pd.Timedelta(days=7 * 18)).strftime("%Y-%m-%d"),
    )
    out_h18 = forecast_baseline("seasonal_naive", fit_df, target_h18, config=cfg)
    assert out_h18.forecasts["y_pred"].tolist() == pytest.approx([20.0], abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Mathematical correctness & direct statsmodels reference parity
# ---------------------------------------------------------------------------


def test_naive_seasonal_naive_and_moving_average_exact_hand_calculations() -> None:
    fit_df = _make_weekly_series(
        "SKU1", [10.0, 20.0, 30.0, 40.0, 50.0], "2020-01-06"
    )
    target_df = _make_weekly_series(
        "SKU1", [0.0, 0.0, 0.0, 0.0, 0.0], "2020-02-10"
    )
    cfg = BaselineConfig(granularity="weekly", ma_window=4, seasonal_periods=4)

    naive_out = forecast_baseline("naive", fit_df, target_df, config=cfg)
    assert naive_out.forecasts["y_pred"].tolist() == pytest.approx(
        [50.0, 50.0, 50.0, 50.0, 50.0]
    )

    snaive_out = forecast_baseline("seasonal_naive", fit_df, target_df, config=cfg)
    # Last 4 values are [20, 30, 40, 50]
    assert snaive_out.forecasts["y_pred"].tolist() == pytest.approx(
        [20.0, 30.0, 40.0, 50.0, 20.0]
    )

    ma_out = forecast_baseline("moving_average", fit_df, target_df, config=cfg)
    # Mean of last 4: (20 + 30 + 40 + 50) / 4 = 35.0
    assert ma_out.forecasts["y_pred"].tolist() == pytest.approx(
        [35.0, 35.0, 35.0, 35.0, 35.0]
    )
    assert ma_out.metadata.native_sku_count == 1
    assert ma_out.metadata.fallback_sku_count == 0


def test_ses_holt_and_holt_winters_match_statsmodels_reference_and_recover_patterns() -> None:
    # Linear trend series: 10, 14, 18, ..., 54 (12 weeks)
    y_linear = np.arange(12, dtype=np.float64) * 4.0 + 10.0
    fit_lin = _make_weekly_series("LIN", y_linear, "2020-01-06")
    tgt_lin = _make_weekly_series("LIN", [58.0, 62.0, 66.0, 70.0], "2020-03-30")

    # Undamped Holt recovers exact linear extrapolation [58, 62, 66, 70]
    cfg_undamped = BaselineConfig(granularity="weekly", damped_trend=False)
    holt_undamped = forecast_baseline("holt", fit_lin, tgt_lin, config=cfg_undamped)
    assert holt_undamped.forecasts["y_pred"].tolist() == pytest.approx(
        [58.0, 62.0, 66.0, 70.0], abs=1e-2
    )

    # Damped Holt matches statsmodels Holt(damped_trend=True) and extrapolates less aggressively
    cfg_damped = BaselineConfig(granularity="weekly", damped_trend=True)
    holt_damped = forecast_baseline("holt", fit_lin, tgt_lin, config=cfg_damped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_holt = np.clip(
            Holt(y_linear, damped_trend=True, initialization_method="estimated")
            .fit(optimized=True, use_brute=False)
            .forecast(4),
            0.0,
            None,
        )
    assert holt_damped.forecasts["y_pred"].tolist() == pytest.approx(
        ref_holt.tolist(), abs=1e-8
    )
    assert holt_damped.forecasts["y_pred"].iloc[-1] <= holt_undamped.forecasts["y_pred"].iloc[-1]

    # SES direct parity against statsmodels SimpleExpSmoothing
    y_noisy = np.array([12.0, 15.0, 11.0, 18.0, 14.0, 16.0, 13.0, 17.0, 15.0, 19.0])
    fit_ses = _make_weekly_series("NOISY", y_noisy, "2020-01-06")
    tgt_ses = _make_weekly_series("NOISY", [15.0, 15.0, 15.0], "2020-03-16")
    ses_out = forecast_baseline("ses", fit_ses, tgt_ses, config=cfg_damped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_ses = np.clip(
            SimpleExpSmoothing(y_noisy, initialization_method="estimated")
            .fit(optimized=True, use_brute=False)
            .forecast(3),
            0.0,
            None,
        )
    assert ses_out.forecasts["y_pred"].tolist() == pytest.approx(
        ref_ses.tolist(), abs=1e-8
    )

    # Holt-Winters additive seasonal recovery on exact 4-week periodic series (with zero demand!)
    y_periodic = np.tile([0.0, 20.0, 40.0, 10.0], 6)  # 24 weeks, includes 0.0
    fit_hw = _make_weekly_series("PER", y_periodic, "2020-01-06")
    tgt_hw = _make_weekly_series("PER", [0.0, 20.0, 40.0, 10.0], "2020-06-22")
    hw_out = forecast_baseline("holt_winters", fit_hw, tgt_hw, config=cfg_damped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_hw = np.clip(
            ExponentialSmoothing(
                y_periodic,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=4,
                initialization_method="estimated",
            )
            .fit(optimized=True, use_brute=False)
            .forecast(4),
            0.0,
            None,
        )
    assert hw_out.forecasts["y_pred"].tolist() == pytest.approx(
        ref_hw.tolist(), abs=1e-8
    )
    assert hw_out.forecasts["y_pred"].tolist() == pytest.approx(
        [0.0, 20.0, 40.0, 10.0], abs=1e-2
    )


def test_negative_trend_extrapolation_clipped_to_zero_and_counted() -> None:
    # Steep downward linear series -> undamped Holt extrapolates [-20, -50, -80, -110]
    fit_df = _make_weekly_series(
        "DECLINE", [100.0, 70.0, 40.0, 10.0], "2020-01-06"
    )
    target_df = _make_weekly_series("DECLINE", [0.0, 0.0, 0.0, 0.0], "2020-02-03")
    cfg = BaselineConfig(granularity="weekly", damped_trend=False)

    out = forecast_baseline("holt", fit_df, target_df, config=cfg)
    preds = out.forecasts["y_pred"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert np.all(preds == 0.0)
    # Verify no -0.0 sign bit
    assert not np.any(np.signbit(preds))
    assert out.metadata.clipped_negative_prediction_count == 4
    assert out.metadata.clipped_negative_sku_count == 1


# ---------------------------------------------------------------------------
# 3. Fallback chain, constant/all-zero stability, cold-start & leak-freedom
# ---------------------------------------------------------------------------


def test_short_history_fallback_cascade_and_metadata_reconciliation() -> None:
    # Construct 4 SKUs ending on 2020-02-24 with lengths 6, 3, 1, and 0 (unseen)
    fit_df = pd.concat(
        [
            _make_weekly_series(
                "LEN6", [10.0, 14.0, 12.0, 18.0, 16.0, 22.0], "2020-01-20"
            ),
            _make_weekly_series("LEN3", [5.0, 9.0, 7.0], "2020-02-10"),
            _make_weekly_series("LEN1", [15.0], "2020-02-24"),
        ],
        ignore_index=True,
    )
    target_df = pd.concat(
        [
            _make_weekly_series("LEN6", [20.0, 20.0], "2020-03-02"),
            _make_weekly_series("LEN3", [8.0, 8.0], "2020-03-02"),
            _make_weekly_series("LEN1", [15.0, 15.0], "2020-03-02"),
            _make_weekly_series("LEN0_UNSEEN", [4.0, 6.0], "2020-03-02"),
        ],
        ignore_index=True,
    )
    cfg = BaselineConfig(granularity="weekly", seasonal_periods=4, ma_window=4)

    hw_out = forecast_baseline("holt_winters", fit_df, target_df, config=cfg)
    meta = hw_out.metadata
    assert meta.n_target_skus == 4
    assert sum(meta.resolution_counts.values()) == 4
    assert meta.resolution_counts == {
        "cold_start_zero": 1,
        "fallback_to_holt_insufficient_history": 1,
        "fallback_to_ses_insufficient_history": 1,
        "fallback_to_train_mean_insufficient_history": 1,
    }
    assert meta.cold_start_sku_count == 1
    assert meta.fallback_sku_count == 3
    assert meta.native_sku_count == 0

    # Check exact values for LEN1 (train_mean = 15.0) and LEN0_UNSEEN (0.0)
    len1_preds = hw_out.forecasts.loc[
        hw_out.forecasts["stock_code"] == "LEN1", "y_pred"
    ].tolist()
    unseen_preds = hw_out.forecasts.loc[
        hw_out.forecasts["stock_code"] == "LEN0_UNSEEN", "y_pred"
    ].tolist()
    assert len1_preds == pytest.approx([15.0, 15.0])
    assert unseen_preds == pytest.approx([0.0, 0.0])

    # Moving average & seasonal naive short-history fallbacks
    ma_out = forecast_baseline("moving_average", fit_df, target_df, config=cfg)
    assert ma_out.metadata.resolution_counts == {
        "cold_start_zero": 1,
        "native": 1,
        "short_history_mean": 2,
    }
    len3_ma = ma_out.forecasts.loc[
        ma_out.forecasts["stock_code"] == "LEN3", "y_pred"
    ].tolist()
    assert len3_ma == pytest.approx([7.0, 7.0])

    snaive_out = forecast_baseline("seasonal_naive", fit_df, target_df, config=cfg)
    assert snaive_out.metadata.resolution_counts == {
        "cold_start_zero": 1,
        "fallback_to_naive_insufficient_history": 2,
        "native": 1,
    }
    len3_snaive = snaive_out.forecasts.loc[
        snaive_out.forecasts["stock_code"] == "LEN3", "y_pred"
    ].tolist()
    assert len3_snaive == pytest.approx([7.0, 7.0])


def test_large_seasonal_period_52_on_74_week_history_falls_back_gracefully() -> None:
    y74 = (np.sin(np.arange(74) * 2 * np.pi / 4.0) * 5.0 + 15.0).astype(np.float64)
    fit_df = _make_weekly_series("SKU74", y74, "2009-11-30")
    tgt_start = (pd.Timestamp("2009-11-30") + pd.Timedelta(days=7 * 74)).strftime(
        "%Y-%m-%d"
    )
    target_df = _make_weekly_series("SKU74", [10.0, 12.0, 14.0, 16.0], tgt_start)

    cfg52 = BaselineConfig(granularity="weekly", seasonal_periods=52)
    out = forecast_baseline("holt_winters", fit_df, target_df, config=cfg52)
    assert np.all(np.isfinite(out.forecasts["y_pred"].to_numpy()))
    assert out.metadata.resolution_counts == {
        "fallback_to_holt_insufficient_history": 1
    }


def test_all_zero_and_constant_series_are_exact_finite_and_warning_free() -> None:
    fit_df = pd.concat(
        [
            _make_weekly_series("ALL_ZERO", [0.0] * 16, "2020-01-06"),
            _make_weekly_series("CONST_5", [5.0] * 16, "2020-01-06"),
        ],
        ignore_index=True,
    )
    target_df = pd.concat(
        [
            _make_weekly_series("ALL_ZERO", [0.0, 1.0, 0.0], "2020-04-27"),
            _make_weekly_series("CONST_5", [5.0, 5.0, 5.0], "2020-04-27"),
        ],
        ignore_index=True,
    )

    for model_name in ("ses", "holt", "holt_winters"):
        out = forecast_baseline(model_name, fit_df, target_df)
        z_preds = out.forecasts.loc[
            out.forecasts["stock_code"] == "ALL_ZERO", "y_pred"
        ].tolist()
        c_preds = out.forecasts.loc[
            out.forecasts["stock_code"] == "CONST_5", "y_pred"
        ].tolist()
        assert z_preds == pytest.approx([0.0, 0.0, 0.0])
        assert c_preds == pytest.approx([5.0, 5.0, 5.0])
        assert out.metadata.constant_series_sku_count == 2
        assert out.metadata.fallback_sku_count == 0


def test_statsmodels_numerical_failure_triggers_deterministic_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_df = _make_weekly_series(
        "SKU_NUM", [10.0, 15.0, 12.0, 18.0, 14.0, 20.0, 16.0, 22.0, 18.0, 24.0]
    )
    target_df = _make_weekly_series("SKU_NUM", [20.0, 22.0], "2020-03-16")

    def _always_fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("Simulated L-BFGS failure")

    # Fail ExponentialSmoothing -> should fall back to Holt cleanly
    monkeypatch.setattr(bm, "ExponentialSmoothing", _always_fail)
    out_hw = forecast_baseline("holt_winters", fit_df, target_df)
    assert out_hw.metadata.resolution_counts == {"fallback_to_holt_numerical": 1}
    assert np.all(np.isfinite(out_hw.forecasts["y_pred"].to_numpy()))

    # Also fail Holt & SimpleExpSmoothing -> should cascade all the way to train_mean
    monkeypatch.setattr(bm, "Holt", _always_fail)
    monkeypatch.setattr(bm, "SimpleExpSmoothing", _always_fail)
    out_all_fail = forecast_baseline("holt_winters", fit_df, target_df)
    assert out_all_fail.metadata.resolution_counts == {
        "fallback_to_train_mean_numerical": 1
    }
    expected_mean = float(fit_df["total_quantity"].mean())
    assert out_all_fail.forecasts["y_pred"].tolist() == pytest.approx(
        [expected_mean, expected_mean]
    )


def test_strict_temporal_leak_freedom_target_mutation_invariance() -> None:
    train_df, val_df, _ = _build_multi_sku_weekly_splits()
    mutated_val = val_df.copy()
    mutated_val["total_quantity"] = mutated_val["total_quantity"] * 999.0 + 123.45

    for model_name in SUPPORTED_BASELINE_MODELS:
        out_orig = forecast_baseline(model_name, train_df, val_df)
        out_mut = forecast_baseline(model_name, train_df, mutated_val)
        np.testing.assert_array_equal(
            out_orig.forecasts["y_pred"].to_numpy(),
            out_mut.forecasts["y_pred"].to_numpy(),
        )


def test_daily_granularity_defaults_to_seasonal_period_7() -> None:
    y_daily = np.tile([2.0, 5.0, 8.0, 10.0, 15.0, 20.0, 4.0], 4)  # 28 days
    fit_df = _make_daily_series("DAY_SKU", y_daily, "2020-01-01")
    target_df = _make_daily_series(
        "DAY_SKU", [2.0, 5.0, 8.0, 10.0, 15.0, 20.0, 4.0], "2020-01-29"
    )
    cfg = BaselineConfig(granularity="daily")
    assert cfg.resolved_seasonal_periods == 7
    assert cfg.resolved_ma_window == 7

    hw_out = forecast_baseline("holt_winters", fit_df, target_df, config=cfg)
    assert hw_out.metadata.native_sku_count == 1
    assert hw_out.metadata.hyperparameters["seasonal_periods"] == 7
    assert hw_out.forecasts["y_pred"].tolist() == pytest.approx(
        [2.0, 5.0, 8.0, 10.0, 15.0, 20.0, 4.0], abs=1e-2
    )


# ---------------------------------------------------------------------------
# 4. Leak-free MA tuning, test refit modes & src/evaluation.py integration
# ---------------------------------------------------------------------------


def test_tune_moving_average_window_selects_best_k_strictly_on_val() -> None:
    # Train has older low regime [0, 0, 0, 0] followed by recent high regime [20, 20]
    # Val stays at 20 -> k=2 predicts 20 (RMSE=0), k=4 predicts 10, k=6 predicts 6.67
    train_df = _make_weekly_series(
        "SHIFT", [0.0, 0.0, 0.0, 0.0, 20.0, 20.0], "2020-01-06"
    )
    val_df = _make_weekly_series("SHIFT", [20.0, 20.0], "2020-02-17")

    tuning = tune_moving_average_window(
        train_df, val_df, candidate_windows=[6, 4, 2], granularity="weekly"
    )
    assert tuning.best_window == 2
    assert tuning.candidates == (2, 4, 6)
    assert float(tuning.comparison.iloc[0]["rmse"]) == pytest.approx(0.0)

    # Tie-breaking test: constant train -> all k give identical RMSE -> smallest k wins
    const_train = _make_weekly_series("C", [10.0, 10.0, 10.0, 10.0], "2020-01-06")
    const_val = _make_weekly_series("C", [12.0, 12.0], "2020-02-03")
    tie_tuning = tune_moving_average_window(
        const_train, const_val, candidate_windows=[4, 2, 3], granularity="weekly"
    )
    assert tie_tuning.best_window == 2


def test_suite_compare_models_integration_and_test_fit_modes() -> None:
    train_df, val_df, test_df = _build_multi_sku_weekly_splits()

    # 1. Validation suite (fit on train, tune MA on train -> val)
    val_suite = run_baseline_suite(
        train_df,
        val_df,
        eval_split="val",
        config=BaselineConfig(granularity="weekly", ma_candidate_windows=(2, 4, 8)),
        tune_ma=True,
    )
    assert val_suite.fit_split == "train"
    assert val_suite.segment_fit_split == "train"
    assert val_suite.ma_tuning is not None
    assert set(val_suite.forecasts.keys()) == set(SUPPORTED_BASELINE_MODELS)

    # Every model DataFrame passes validate_forecasts_df & compare_models
    for df in val_suite.forecasts.values():
        validated = validate_forecasts_df(df)
        assert len(validated) == len(val_df)

    rechecked = compare_models(
        val_suite.forecasts,
        sku_segments=build_sku_segments(train_df),
        require_aligned_keys=True,
    )
    assert len(rechecked.overall) == len(SUPPORTED_BASELINE_MODELS)
    assert "abc_segment" in rechecked.by_segment
    assert "intermittency_segment" in rechecked.by_segment
    assert UNSEEN_SEGMENT_LABEL in set(
        rechecked.by_segment["abc_segment"]["abc_segment"].astype(str)
    )
    assert not np.isinf(rechecked.overall[["mae", "rmse", "wape"]].to_numpy()).any()

    # 2. Test suite under train_val refit vs train_only
    test_refit = run_baseline_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        config=BaselineConfig(
            granularity="weekly",
            ma_candidate_windows=(2, 4, 8),
            test_fit_mode="train_val",
        ),
        tune_ma=True,
    )
    test_train_only = run_baseline_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        config=BaselineConfig(
            granularity="weekly",
            ma_candidate_windows=(2, 4, 8),
            test_fit_mode="train_only",
        ),
        tune_ma=True,
    )

    assert test_refit.fit_split == "train_val"
    assert test_refit.test_fit_mode == "train_val"
    # In train_val, SKU_UNSEEN_VAL has val history so only SKU_UNSEEN_TEST is cold-start (1)
    assert test_refit.model_metadata["naive"].cold_start_sku_count == 1
    # In train_only, both SKU_UNSEEN_VAL and SKU_UNSEEN_TEST are cold-start (2)
    assert test_train_only.fit_split == "train"
    assert test_train_only.test_fit_mode == "train_only"
    assert test_train_only.model_metadata["naive"].cold_start_sku_count == 2


def test_export_and_cli_smoke_writes_valid_csv_and_strict_json(
    tmp_path: Path,
) -> None:
    train_df, val_df, test_df = _build_multi_sku_weekly_splits()
    data_dir = tmp_path / "processed"
    out_dir = tmp_path / "results"
    data_dir.mkdir()

    train_df.to_csv(data_dir / "weekly_train.csv", index=False)
    val_df.to_csv(data_dir / "weekly_val.csv", index=False)
    test_df.to_csv(data_dir / "weekly_test.csv", index=False)

    results = main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--granularity",
            "weekly",
            "--eval-split",
            "both",
            "--test-fit-mode",
            "train_val",
            "--ma-grid",
            "2,4,8",
        ]
    )
    assert set(results.keys()) == {"val", "test"}

    def _reject_nonstandard_json(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant found: {token}")

    for split in ("val", "test"):
        prefix = f"weekly_{split}_"
        assert (out_dir / f"{prefix}overall.csv").is_file()
        assert (out_dir / f"{prefix}by_abc_segment.csv").is_file()
        assert (out_dir / f"{prefix}by_intermittency_segment.csv").is_file()
        assert (out_dir / f"{prefix}by_sku.csv").is_file()
        assert (out_dir / f"{prefix}summary.json").is_file()
        meta_path = out_dir / f"{prefix}run_metadata.json"
        assert meta_path.is_file()

        meta_obj = json.loads(
            meta_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_json,
        )
        assert meta_obj["granularity"] == "weekly"
        assert meta_obj["eval_split"] == split
        assert meta_obj["segment_fit_split"] == "train"
        assert meta_obj["ma_tuning"] is not None
        assert set(meta_obj["models"].keys()) == set(SUPPORTED_BASELINE_MODELS)

        for model_name in SUPPORTED_BASELINE_MODELS:
            fc_csv = out_dir / f"{prefix}forecasts_{model_name}.csv"
            assert fc_csv.is_file()
            loaded = pd.read_csv(fc_csv, dtype={"stock_code": "string"})
            validate_forecasts_df(loaded)
            assert meta_obj["models"][model_name]["n_target_rows"] == len(loaded)

    # Also verify export helper directly works on a custom output directory
    custom_out = tmp_path / "custom_export"
    written = export_baseline_suite_results(results["val"], custom_out)
    assert "run_metadata_json" in written
    assert written["run_metadata_json"].is_file()
