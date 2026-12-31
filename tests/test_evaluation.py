"""Unit tests for src.evaluation using hand-calculated miniature series.

Covers core accuracy metrics (MAE, RMSE, zero-demand-safe masked MAPE, WAPE),
strict input and Pandas index-alignment validation, leak-free train-only SKU
segmentation (ABC and intermittency tiers with cold-start handling),
standardized forecast evaluation, multi-model comparison with key-alignment
checks, and deterministic CSV / strict RFC 8259 JSON export.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    METRIC_SUMMARY_COLUMNS,
    REQUIRED_FORECAST_COLUMNS,
    UNSEEN_SEGMENT_LABEL,
    EvaluationResult,
    assign_abc_segments,
    assign_intermittency_segments,
    build_sku_segments,
    compare_models,
    compute_metric_summary,
    evaluate_forecasts,
    export_evaluation_results,
    mae,
    mape,
    rmse,
    validate_forecasts_df,
    wape,
)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant encountered: {token}")


# ---------------------------------------------------------------------------
# 1. Core metrics & input validation tests
# ---------------------------------------------------------------------------


def test_core_metrics_match_hand_calculated_values() -> None:
    y_true = [10.0, 0.0, 5.0, 15.0]
    y_pred = [8.0, 2.0, 5.0, 11.0]

    # |e| = [2, 2, 0, 4] -> mean = 2.0
    assert mae(y_true, y_pred) == pytest.approx(2.0)
    # e^2 = [4, 4, 0, 16] -> sqrt(24 / 4) = sqrt(6)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(6.0))
    # Positive y_true: 10 (20%), 5 (0%), 15 (4/15 = 26.6667%) -> avg = 15.5556%
    expected_mape = 100.0 * (2.0 / 10.0 + 0.0 / 5.0 + 4.0 / 15.0) / 3.0
    assert mape(y_true, y_pred) == pytest.approx(expected_mape)
    # sum(|e|) / sum(y_true) = 8 / 30 -> 26.6667%
    assert wape(y_true, y_pred) == pytest.approx(100.0 * 8.0 / 30.0)


def test_mape_and_wape_partial_zero_demand_and_summary_diagnostics() -> None:
    y_true = [10.0, 0.0, 20.0, 0.0]
    y_pred = [12.0, 5.0, 15.0, 0.0]

    # Positive rows: |10-12|/10 = 0.20, |20-15|/20 = 0.25 -> mean = 22.5%
    assert mape(y_true, y_pred) == pytest.approx(22.5)
    # WAPE penalizes the 5-unit over-forecast on the zero-demand day: (2+5+5+0)/30 = 40%
    assert wape(y_true, y_pred) == pytest.approx(40.0)

    summary = compute_metric_summary(y_true, y_pred)
    assert summary["mae"] == pytest.approx(3.0)
    assert summary["rmse"] == pytest.approx(math.sqrt((4.0 + 25.0 + 25.0 + 0.0) / 4.0))
    assert summary["mape"] == pytest.approx(22.5)
    assert summary["wape"] == pytest.approx(40.0)
    assert summary["n_obs"] == 4
    assert summary["zero_demand_count"] == 2
    assert summary["zero_demand_rate"] == pytest.approx(0.5)
    assert summary["mape_n_obs"] == 2
    assert summary["total_actual_demand"] == pytest.approx(30.0)


def test_mape_and_wape_all_zero_actuals_return_nan_safely() -> None:
    y_true = [0.0, 0.0, 0.0]
    y_pred = [0.0, 1.5, 2.0]

    mape_val = mape(y_true, y_pred)
    wape_val = wape(y_true, y_pred)

    assert math.isnan(mape_val)
    assert not math.isinf(mape_val)
    assert math.isnan(wape_val)
    assert not math.isinf(wape_val)
    assert mae(y_true, y_pred) == pytest.approx(3.5 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt((0.0 + 2.25 + 4.0) / 3.0))

    summary = compute_metric_summary(y_true, y_pred)
    assert summary["n_obs"] == 3
    assert summary["zero_demand_count"] == 3
    assert summary["zero_demand_rate"] == pytest.approx(1.0)
    assert summary["mape_n_obs"] == 0
    assert summary["total_actual_demand"] == pytest.approx(0.0)
    assert math.isnan(summary["mape"])
    assert math.isnan(summary["wape"])


def test_metrics_perfect_forecast_zero_error() -> None:
    y_true = [0.0, 4.0, 0.0, 12.5]
    y_pred = [0.0, 4.0, 0.0, 12.5]

    assert mae(y_true, y_pred) == 0.0
    assert rmse(y_true, y_pred) == 0.0
    assert mape(y_true, y_pred) == 0.0
    assert wape(y_true, y_pred) == 0.0


def test_metrics_under_and_over_forecast_symmetry() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    delta = np.array([3.0, 2.0, 5.0])
    y_over = y_true + delta
    y_under = y_true - delta

    assert mae(y_true, y_over) == pytest.approx(mae(y_true, y_under))
    assert rmse(y_true, y_over) == pytest.approx(rmse(y_true, y_under))
    assert mape(y_true, y_over) == pytest.approx(mape(y_true, y_under))
    assert wape(y_true, y_over) == pytest.approx(wape(y_true, y_under))


def test_negative_predictions_allowed_but_negative_actuals_rejected_for_mape_wape() -> None:
    # Linear regression models may emit negative predictions; they must be penalized, not clipped.
    y_true = [2.0, 4.0]
    y_pred = [-2.0, 4.0]
    assert mae(y_true, y_pred) == pytest.approx(2.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(8.0))
    assert mape(y_true, y_pred) == pytest.approx(100.0)
    assert wape(y_true, y_pred) == pytest.approx(100.0 * 4.0 / 6.0)

    # Negative actuals are invalid for retail demand percentage errors.
    with pytest.raises(ValueError, match="negative"):
        mape([-1.0, 5.0], [1.0, 5.0])
    with pytest.raises(ValueError, match="negative"):
        wape([-1.0, 5.0], [1.0, 5.0])
    with pytest.raises(ValueError, match="negative"):
        compute_metric_summary([-1.0, 5.0], [1.0, 5.0])


def test_validation_rejects_misaligned_pandas_series_indices() -> None:
    s_true = pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2])
    s_reordered = pd.Series([10.0, 30.0, 20.0], index=[0, 2, 1])
    s_different = pd.Series([10.0, 20.0, 30.0], index=["a", "b", "c"])
    s_aligned = pd.Series([12.0, 18.0, 30.0], index=[0, 1, 2])

    assert mae(s_true, s_aligned) == pytest.approx(4.0 / 3.0)

    for fn in (mae, rmse, mape, wape, compute_metric_summary):
        with pytest.raises(ValueError, match="Index mismatch"):
            fn(s_true, s_reordered)
        with pytest.raises(ValueError, match="Index mismatch"):
            fn(s_true, s_different)


@pytest.mark.parametrize(
    ("bad_true", "bad_pred", "pattern"),
    [
        ([], [], "empty"),
        ([1.0, 2.0], [1.0], "Shape mismatch"),
        ([[1.0, 2.0]], [[1.0, 2.0]], "1-dimensional"),
        ([1.0, float("nan")], [1.0, 2.0], "non-finite"),
        ([1.0, 2.0], [1.0, float("inf")], "non-finite"),
        ([1.0, 2.0], [1.0, float("-inf")], "non-finite"),
        ([True, False], [1.0, 0.0], "booleans"),
        (pd.Series([True, False]), pd.Series([1.0, 0.0]), "booleans"),
        (np.array([True, 1.0], dtype=object), [1.0, 1.0], "booleans"),
        (["a", "b"], [1.0, 2.0], "numeric"),
    ],
)
def test_validation_rejects_invalid_metric_inputs(
    bad_true: object, bad_pred: object, pattern: str
) -> None:
    for fn in (mae, rmse, mape, wape):
        with pytest.raises(ValueError, match=pattern):
            fn(bad_true, bad_pred)


def test_mape_rejects_unsupported_zero_handling_policy() -> None:
    with pytest.raises(ValueError, match="zero_handling"):
        mape([1.0, 2.0], [1.0, 2.0], zero_handling="epsilon")


# ---------------------------------------------------------------------------
# 2. Leak-free train-only SKU segmentation tests
# ---------------------------------------------------------------------------


def test_abc_segments_volume_revenue_and_tie_breaking() -> None:
    train_df = pd.DataFrame(
        {
            "stock_code": [" sku_1 ", "SKU_1", "sku_2", "sku_3"],
            "total_quantity": [40.0, 30.0, 20.0, 10.0],  # 70, 20, 10 -> cum 0.70, 0.90, 1.00
            "total_revenue": [10.0, 10.0, 75.0, 5.0],  # SKU_2=75 (A), SKU_1=20 (B), SKU_3=5 (C)
        }
    )

    vol_abc = assign_abc_segments(train_df, value_col="total_quantity")
    vol_map = dict(zip(vol_abc["stock_code"], vol_abc["abc_segment"]))
    assert vol_map == {"SKU_1": "A", "SKU_2": "B", "SKU_3": "C"}
    assert vol_abc["train_share"].tolist() == pytest.approx([0.70, 0.20, 0.10])
    assert vol_abc["train_cum_share"].tolist() == pytest.approx([0.70, 0.90, 1.00])

    rev_abc = assign_abc_segments(train_df, value_col="total_revenue")
    rev_map = dict(zip(rev_abc["stock_code"], rev_abc["abc_segment"]))
    assert rev_map == {"SKU_2": "A", "SKU_1": "B", "SKU_3": "C"}

    # Tie-breaking: identical totals sort deterministically by stock_code ascending
    tie_df = pd.DataFrame(
        {
            "stock_code": ["SKU_Z", "SKU_A", "SKU_M"],
            "total_quantity": [10.0, 10.0, 10.0],
        }
    )
    tie_abc = assign_abc_segments(tie_df)
    assert tie_abc["stock_code"].tolist() == ["SKU_A", "SKU_M", "SKU_Z"]


def test_abc_segments_single_dominant_sku_and_all_zero_edge_cases() -> None:
    # Single dominant SKU (> 80%) must still be class A rather than leaving A empty.
    dominant_df = pd.DataFrame(
        {
            "stock_code": ["MEGA", "MID", "TAIL"],
            "total_quantity": [85.0, 10.0, 5.0],
        }
    )
    dom_abc = assign_abc_segments(dominant_df)
    assert dict(zip(dom_abc["stock_code"], dom_abc["abc_segment"])) == {
        "MEGA": "A",
        "MID": "B",
        "TAIL": "C",
    }

    # Single-SKU catalog
    single_df = pd.DataFrame({"stock_code": ["ONLY"], "total_quantity": [50.0]})
    single_abc = assign_abc_segments(single_df)
    assert single_abc["abc_segment"].tolist() == ["A"]

    # All-zero training demand -> all C
    zero_df = pd.DataFrame(
        {"stock_code": ["Z1", "Z2"], "total_quantity": [0.0, 0.0]}
    )
    zero_abc = assign_abc_segments(zero_df)
    assert zero_abc["abc_segment"].tolist() == ["C", "C"]


def test_intermittency_segments_and_custom_thresholds() -> None:
    rows = []
    # SMOOTH: 1 zero out of 10 -> 0.10 (< 0.20)
    rows.extend(
        {"stock_code": "SMOOTH", "total_quantity": 0.0 if i == 0 else 5.0}
        for i in range(10)
    )
    # BOUNDARY_MOD: 2 zeros out of 10 -> 0.20 (>= 0.20, < 0.50 -> moderate)
    rows.extend(
        {"stock_code": "BOUNDARY_MOD", "total_quantity": 0.0 if i < 2 else 3.0}
        for i in range(10)
    )
    # MODERATE: 7 zeros out of 20 -> 0.35
    rows.extend(
        {"stock_code": "MODERATE", "total_quantity": 0.0 if i < 7 else 2.0}
        for i in range(20)
    )
    # INTERM: 8 zeros out of 10 -> 0.80 (>= 0.50)
    rows.extend(
        {"stock_code": "INTERM", "total_quantity": 0.0 if i < 8 else 1.0}
        for i in range(10)
    )
    train_df = pd.DataFrame(rows)

    seg_default = assign_intermittency_segments(train_df)
    seg_map = dict(zip(seg_default["stock_code"], seg_default["intermittency_segment"]))
    assert seg_map == {
        "SMOOTH": "smooth",
        "BOUNDARY_MOD": "moderate",
        "MODERATE": "moderate",
        "INTERM": "intermittent",
    }

    # Custom daily-like thresholds (0.50, 0.85)
    seg_custom = assign_intermittency_segments(train_df, thresholds=(0.50, 0.85))
    custom_map = dict(zip(seg_custom["stock_code"], seg_custom["intermittency_segment"]))
    assert custom_map == {
        "SMOOTH": "smooth",
        "BOUNDARY_MOD": "smooth",
        "MODERATE": "smooth",
        "INTERM": "moderate",
    }


def test_segments_strict_train_only_invariance_and_null_stock_code_rejection() -> None:
    train_df = pd.DataFrame(
        {
            "stock_code": ["A1", "A1", "B1", "B1", "C1", "C1"],
            "total_quantity": [40.0, 30.0, 20.0, 0.0, 10.0, 0.0],
        }
    )
    segments = build_sku_segments(train_df)

    # Evaluate on two test frames with drastically different future demand for C1
    # plus an unseen cold-start SKU "NEW_SKU".
    test_low = pd.DataFrame(
        {
            "date": ["2011-09-01", "2011-09-01", "2011-09-01", "2011-09-01"],
            "stock_code": ["A1", "B1", "C1", "NEW_SKU"],
            "y_true": [10.0, 5.0, 1.0, 8.0],
            "y_pred": [10.0, 5.0, 1.0, 6.0],
            "model_name": ["m1"] * 4,
        }
    )
    test_spike = test_low.copy()
    test_spike.loc[test_spike["stock_code"] == "C1", "y_true"] = 999_999.0

    res_low = evaluate_forecasts(test_low, sku_segments=segments)
    res_spike = evaluate_forecasts(test_spike, sku_segments=segments)

    # Segment assignment for every SKU must remain completely invariant to test demand.
    assert dict(zip(res_low.by_sku["stock_code"], res_low.by_sku["abc_segment"])) == {
        "A1": "A",
        "B1": "B",
        "C1": "C",
        "NEW_SKU": UNSEEN_SEGMENT_LABEL,
    }
    assert dict(zip(res_spike.by_sku["stock_code"], res_spike.by_sku["abc_segment"])) == {
        "A1": "A",
        "B1": "B",
        "C1": "C",
        "NEW_SKU": UNSEEN_SEGMENT_LABEL,
    }
    assert dict(
        zip(res_low.by_sku["stock_code"], res_low.by_sku["intermittency_segment"])
    ) == {
        "A1": "smooth",
        "B1": "intermittent",
        "C1": "intermittent",
        "NEW_SKU": UNSEEN_SEGMENT_LABEL,
    }

    # Genuine missing/blank stock codes must raise ValueError, never stringify to "NAN".
    bad_train = pd.DataFrame(
        {"stock_code": ["A1", None], "total_quantity": [10.0, 5.0]}
    )
    with pytest.raises(ValueError, match="missing or blank"):
        assign_abc_segments(bad_train)


# ---------------------------------------------------------------------------
# 3. Forecast evaluation & multi-model comparison tests
# ---------------------------------------------------------------------------


def _make_sample_train_and_forecasts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        {
            "stock_code": [
                "SKU_A",
                "SKU_A",
                "SKU_B",
                "SKU_B",
                "SKU_ZERO",
                "SKU_ZERO",
            ],
            "total_quantity": [40.0, 40.0, 15.0, 0.0, 5.0, 0.0],
        }
    )
    # Train totals: SKU_A=80 (A, smooth 0.0), SKU_B=15 (B, intermittent 0.5), SKU_ZERO=5 (C, intermittent 0.5)
    # Test includes unseen cold-start SKU_NEW and all-zero test demand for SKU_ZERO.
    base_rows = [
        ("2011-09-05", "SKU_A", 10.0),
        ("2011-09-12", "SKU_A", 20.0),
        ("2011-09-05", "SKU_B", 0.0),
        ("2011-09-12", "SKU_B", 10.0),
        ("2011-09-05", "SKU_ZERO", 0.0),
        ("2011-09-12", "SKU_ZERO", 0.0),
        ("2011-09-05", "SKU_NEW", 5.0),
        ("2011-09-12", "SKU_NEW", 0.0),
    ]
    model_a = pd.DataFrame(base_rows, columns=["date", "stock_code", "y_true"])
    model_a["y_pred"] = [14.0, 16.0, 2.0, 6.0, 1.0, 1.0, 5.0, 3.0]
    model_a["model_name"] = "naive"

    model_b = pd.DataFrame(base_rows, columns=["date", "stock_code", "y_true"])
    model_b["y_pred"] = [11.0, 19.0, 0.0, 9.0, 0.0, 0.0, 4.0, 1.0]
    model_b["model_name"] = "lgbm"

    return train_df, model_a, model_b


def test_evaluate_forecasts_hand_calculated_and_conservation() -> None:
    train_df, model_a, _ = _make_sample_train_and_forecasts()
    segments = build_sku_segments(train_df)

    result = evaluate_forecasts(model_a, sku_segments=segments)
    assert isinstance(result, EvaluationResult)
    assert list(result.overall.columns) == ["model_name", *METRIC_SUMMARY_COLUMNS]

    # Hand calculations for model_a:
    # y_true = [10, 20, 0, 10, 0, 0, 5, 0] (sum = 45, 4 zeros, 4 positives)
    # y_pred = [14, 16, 2,  6, 1, 1, 5, 3]
    # |err|  = [ 4,  4, 2,  4, 1, 1, 0, 3] -> sum = 19, mae = 19/8 = 2.375
    # err^2  = [16, 16, 4, 16, 1, 1, 0, 9] -> sum = 63, rmse = sqrt(63/8)
    # pos APEs: 4/10=40%, 4/20=20%, 4/10=40%, 0/5=0% -> mean = 25.0%
    # wape = 100 * 19 / 45
    ov = result.overall.iloc[0]
    assert ov["model_name"] == "naive"
    assert ov["n_obs"] == 8
    assert ov["zero_demand_count"] == 4
    assert ov["zero_demand_rate"] == pytest.approx(0.5)
    assert ov["mape_n_obs"] == 4
    assert ov["total_actual_demand"] == pytest.approx(45.0)
    assert ov["mae"] == pytest.approx(19.0 / 8.0)
    assert ov["rmse"] == pytest.approx(math.sqrt(63.0 / 8.0))
    assert ov["mape"] == pytest.approx(25.0)
    assert ov["wape"] == pytest.approx(100.0 * 19.0 / 45.0)

    # Check exact conservation across both segment axes and by_sku
    for seg_col in ("abc_segment", "intermittency_segment"):
        seg_df = result.by_segment[seg_col]
        assert int(seg_df["n_obs"].sum()) == int(ov["n_obs"])
        assert int(seg_df["zero_demand_count"].sum()) == int(ov["zero_demand_count"])
        assert int(seg_df["mape_n_obs"].sum()) == int(ov["mape_n_obs"])
        assert float(seg_df["total_actual_demand"].sum()) == pytest.approx(
            float(ov["total_actual_demand"])
        )

    assert int(result.by_sku["n_obs"].sum()) == int(ov["n_obs"])
    assert int(result.by_sku["zero_demand_count"].sum()) == int(ov["zero_demand_count"])

    # Verify all-zero SKU_ZERO has NaN mape and wape without errors or inf
    zero_row = result.by_sku.loc[result.by_sku["stock_code"] == "SKU_ZERO"].iloc[0]
    assert zero_row["mae"] == pytest.approx(1.0)
    assert zero_row["rmse"] == pytest.approx(1.0)
    assert math.isnan(zero_row["mape"])
    assert math.isnan(zero_row["wape"])
    assert zero_row["zero_demand_count"] == 2
    assert zero_row["mape_n_obs"] == 0

    # Verify unseen SKU_NEW appears under "unseen" segment
    abc_df = result.by_segment["abc_segment"]
    unseen_row = abc_df.loc[abc_df["abc_segment"] == UNSEEN_SEGMENT_LABEL].iloc[0]
    assert unseen_row["n_obs"] == 2
    assert unseen_row["mae"] == pytest.approx(1.5)
    assert unseen_row["mape"] == pytest.approx(0.0)
    assert unseen_row["wape"] == pytest.approx(60.0)


def test_evaluate_forecasts_validation_rejects_bad_frames() -> None:
    _, model_a, _ = _make_sample_train_and_forecasts()

    # Missing required column
    with pytest.raises(ValueError, match="missing required columns"):
        validate_forecasts_df(model_a.drop(columns=["y_pred"]))

    # Duplicate (model_name, stock_code, date) key
    dup_df = pd.concat([model_a, model_a.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_forecasts(dup_df)

    # Unparseable date
    bad_date = model_a.copy()
    bad_date.loc[0, "date"] = "not-a-date"
    with pytest.raises(ValueError, match="date"):
        validate_forecasts_df(bad_date)

    # Missing model_name
    bad_model = model_a.copy()
    bad_model.loc[0, "model_name"] = "   "
    with pytest.raises(ValueError, match="model_name"):
        validate_forecasts_df(bad_model)


def test_compare_models_ranking_tie_breaking_and_input_formats() -> None:
    train_df, model_a, model_b = _make_sample_train_and_forecasts()
    segments = build_sku_segments(train_df)

    # Mapping input (without model_name column inside values)
    res_map = compare_models(
        {
            "naive": model_a.drop(columns=["model_name"]),
            "lgbm": model_b.drop(columns=["model_name"]),
        },
        sku_segments=segments,
        rank_by="rmse",
    )
    # Sequence input
    res_seq = compare_models([model_a, model_b], sku_segments=segments, rank_by="rmse")
    # Combined DataFrame input
    res_df = compare_models(
        pd.concat([model_a, model_b], ignore_index=True),
        sku_segments=segments,
        rank_by="rmse",
    )

    pd.testing.assert_frame_equal(res_map.overall, res_seq.overall)
    pd.testing.assert_frame_equal(res_map.overall, res_df.overall)

    # lgbm has strictly lower RMSE than naive -> ranked 1
    assert res_map.overall["model_name"].tolist() == ["lgbm", "naive"]
    assert res_map.overall["rank"].tolist() == [1, 2]

    # Within each ABC segment, lgbm also outperforms naive
    abc_cmp = res_map.by_segment["abc_segment"]
    for _, grp in abc_cmp.groupby("abc_segment"):
        assert grp["rank"].tolist() == [1, 2]
        assert grp["model_name"].tolist() == ["lgbm", "naive"]

    # Deterministic alphabetical tie-breaking + NaN-last ordering
    tie_b = model_b.copy()
    tie_b["model_name"] = "z_model"
    tie_a = model_b.copy()
    tie_a["model_name"] = "a_model"
    tie_cmp = compare_models([tie_b, tie_a], rank_by="mae")
    assert tie_cmp.overall["model_name"].tolist() == ["a_model", "z_model"]
    assert tie_cmp.overall["rank"].tolist() == [1, 2]

    # NaN-last placement when ranking by MAPE across models with different coverage
    all_zero_model = pd.DataFrame(
        {
            "date": ["2011-09-05"],
            "stock_code": ["SKU_ZERO"],
            "y_true": [0.0],
            "y_pred": [0.0],
            "model_name": ["aaa_zero_only"],
        }
    )
    pos_model = pd.DataFrame(
        {
            "date": ["2011-09-05"],
            "stock_code": ["SKU_A"],
            "y_true": [10.0],
            "y_pred": [15.0],
            "model_name": ["zzz_positive"],
        }
    )
    nan_cmp = compare_models(
        [all_zero_model, pos_model], rank_by="mape", require_aligned_keys=False
    )
    assert nan_cmp.overall["model_name"].tolist() == ["zzz_positive", "aaa_zero_only"]
    assert math.isnan(nan_cmp.overall.iloc[1]["mape"])


def test_compare_models_key_alignment_enforcement_and_opt_out() -> None:
    _, model_a, model_b = _make_sample_train_and_forecasts()

    # Dropping one row from model_b fails under default require_aligned_keys=True
    with pytest.raises(ValueError, match="key mismatch"):
        compare_models([model_a, model_b.iloc[:-1]])

    # Different y_true for identical (stock_code, date) fails
    corrupted_b = model_b.copy()
    corrupted_b.loc[0, "y_true"] = 999.0
    with pytest.raises(ValueError, match="y_true mismatch"):
        compare_models([model_a, corrupted_b])

    # Explicit opt-out succeeds
    relaxed = compare_models([model_a, model_b.iloc[:-1]], require_aligned_keys=False)
    assert set(relaxed.overall["model_name"]) == {"naive", "lgbm"}
    assert relaxed.metadata["require_aligned_keys"] is False


# ---------------------------------------------------------------------------
# 4. Deterministic CSV & strict RFC 8259 JSON export tests
# ---------------------------------------------------------------------------


def test_export_evaluation_results_writes_csv_and_strict_rfc8259_json(
    tmp_path: Path,
) -> None:
    train_df, model_a, model_b = _make_sample_train_and_forecasts()
    segments = build_sku_segments(train_df)
    comparison = compare_models([model_a, model_b], sku_segments=segments)

    out_dir = tmp_path / "nested" / "eval_outputs"
    written = export_evaluation_results(comparison, out_dir, prefix="val_")

    expected_keys = {
        "overall_csv",
        "overall_json",
        "by_abc_segment_csv",
        "by_abc_segment_json",
        "by_intermittency_segment_csv",
        "by_intermittency_segment_json",
        "by_sku_csv",
        "by_sku_json",
        "summary_json",
    }
    assert set(written.keys()) == expected_keys
    for path in written.values():
        assert path.exists() and path.stat().st_size > 0

    # Round-trip CSV checks
    overall_csv = pd.read_csv(written["overall_csv"])
    assert list(overall_csv.columns) == ["rank", "model_name", *METRIC_SUMMARY_COLUMNS]
    assert overall_csv["model_name"].tolist() == ["lgbm", "naive"]

    # Strict RFC 8259 JSON parsing across every exported JSON file
    for key, path in written.items():
        if key.endswith("_json"):
            parsed = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            assert parsed is not None

    # Verify all-zero SKU_ZERO exported NaN mape/wape as JSON null (None in Python)
    by_sku_records = json.loads(
        written["by_sku_json"].read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    zero_recs = [r for r in by_sku_records if r["stock_code"] == "SKU_ZERO"]
    assert len(zero_recs) == 2
    for rec in zero_recs:
        assert rec["mape"] is None
        assert rec["wape"] is None
        assert rec["zero_demand_count"] == 2
        assert rec["mape_n_obs"] == 0

    # Verify summary.json structure
    summary_payload = json.loads(
        written["summary_json"].read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary_payload["metadata"]["rank_by"] == "rmse"
    assert summary_payload["metadata"]["zero_handling"] == "masked"
    assert summary_payload["by_sku_row_count"] == len(comparison.by_sku)
    assert len(summary_payload["overall"]) == 2
    assert set(summary_payload["by_segment"].keys()) == {
        "abc_segment",
        "intermittency_segment",
    }
