"""Unit and integration tests for ``src/reporting.py``."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import src.advanced_models as adv_mod
import src.baseline_models as base_mod
import src.reporting as rep_mod
from src.advanced_models import (
    AdvancedModelConfig,
    evaluate_and_export_advanced,
    run_advanced_suite,
)
from src.baseline_models import (
    BaselineConfig,
    export_baseline_suite_results,
    run_baseline_suite,
)
from src.evaluation import build_sku_segments
from src.reporting import (
    ALL_MODELS,
    ReportingConfig,
    compute_file_sha256,
    escape_latex,
    export_table_bundle,
    extract_locked_hyperparameters,
    format_latex_table,
    format_markdown_table,
    main,
    run_reporting_pipeline,
    select_representative_skus,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _reject_non_rfc_constant(token: str) -> Any:
    raise AssertionError(f"Non-RFC 8259 JSON constant encountered: {token!r}")


def _build_synthetic_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create a realistic synthetic weekly workspace with persisted val artifacts only."""
    data_dir = tmp_path / "processed"
    baselines_dir = tmp_path / "baselines"
    advanced_dir = tmp_path / "advanced"
    output_dir = tmp_path / "reports"
    data_dir.mkdir(parents=True)
    baselines_dir.mkdir(parents=True)
    advanced_dir.mkdir(parents=True)

    # 20 train weeks + 4 val weeks + 6 test weeks (weekly Monday-aligned)
    all_dates = pd.date_range("2010-12-06", periods=30, freq="W-MON")
    train_dates = all_dates[:20]
    val_dates = all_dates[20:24]
    test_dates = all_dates[24:30]

    rng = np.random.default_rng(42)

    def _make_rows(
        stock_code: str,
        dates: pd.DatetimeIndex,
        quantities: list[float],
        base_price: float,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for dt, q in zip(dates, quantities, strict=True):
            q_val = float(max(0.0, round(q, 2)))
            if q_val > 0:
                price = round(base_price, 2)
                rev = round(q_val * price, 2)
                orders = int(max(1, round(q_val / 10.0)))
            else:
                price = math.nan
                rev = 0.0
                orders = 0
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "stock_code": stock_code,
                    "total_quantity": q_val,
                    "total_revenue": rev,
                    "avg_price": price,
                    "order_count": orders,
                }
            )
        return rows

    # SKUs covering A/B/C + smooth/moderate/intermittent + val-only unseen + true train+val cold-start
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    # 1. Smooth high-volume A SKUs (zero rate < 0.20)
    for idx, base in enumerate((120.0, 90.0), start=1):
        code = f"SKU_SMOOTH_{idx}"
        tr_q = [base + 12.0 * math.sin(i / 2.0) + float(rng.integers(-4, 5)) for i in range(20)]
        va_q = [base + 10.0 * math.sin((20 + i) / 2.0) for i in range(4)]
        te_q = [base * 1.25 + 15.0 * math.sin((24 + i) / 2.0) for i in range(6)]
        train_rows.extend(_make_rows(code, train_dates, tr_q, 3.5))
        val_rows.extend(_make_rows(code, val_dates, va_q, 3.5))
        test_rows.extend(_make_rows(code, test_dates, te_q, 3.5))

    # 2. Moderate B SKU (zero rate ~0.35)
    code = "SKU_MOD_1"
    tr_q = [0.0 if (i % 3 == 1) else 24.0 + (i % 4) * 3.0 for i in range(20)]
    va_q = [22.0, 0.0, 26.0, 20.0]
    te_q = [28.0, 0.0, 32.0, 0.0, 35.0, 30.0]
    train_rows.extend(_make_rows(code, train_dates, tr_q, 2.2))
    val_rows.extend(_make_rows(code, val_dates, va_q, 2.2))
    test_rows.extend(_make_rows(code, test_dates, te_q, 2.2))

    # 3. Intermittent C SKUs (zero rate >= 0.60)
    for idx, peak in enumerate((18.0, 10.0), start=1):
        code = f"SKU_INTER_{idx}"
        tr_q = [peak if (i % 4 == 0) else 0.0 for i in range(20)]
        va_q = [0.0, peak, 0.0, 0.0]
        te_q = [0.0, peak * 1.2, 0.0, 0.0, peak * 1.4, 0.0]
        train_rows.extend(_make_rows(code, train_dates, tr_q, 1.5))
        val_rows.extend(_make_rows(code, val_dates, va_q, 1.5))
        test_rows.extend(_make_rows(code, test_dates, te_q, 1.5))

    # 4. Val-only SKU (unseen in train, seen in val -> in test's train-derived unseen segment, NOT train+val cold-start)
    val_rows.extend(_make_rows("SKU_VAL_ONLY", val_dates, [30.0, 25.0, 0.0, 35.0], 4.0))
    test_rows.extend(_make_rows("SKU_VAL_ONLY", test_dates, [40.0, 38.0, 0.0, 42.0, 45.0, 50.0], 4.0))

    # 5. Two true train+val cold-start SKUs (absent from both train and val)
    test_rows.extend(_make_rows("SKU_COLD_1", test_dates, [25.0, 30.0, 0.0, 28.0, 35.0, 40.0], 5.0))
    test_rows.extend(_make_rows("SKU_COLD_2", test_dates[1:], [15.0, 0.0, 20.0, 22.0, 18.0], 3.0))

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    test_df = pd.DataFrame(test_rows)

    train_df.to_csv(data_dir / "weekly_train.csv", index=False)
    val_df.to_csv(data_dir / "weekly_val.csv", index=False)
    test_df.to_csv(data_dir / "weekly_test.csv", index=False)

    cleaning_summary = {
        "input_path": "data/raw/synthetic.xlsx",
        "output_dir": str(data_dir),
        "raw_rows": 5000,
        "rows_removed_by_rule": {
            "exact_duplicates_removed": 120,
            "missing_invoice_date_removed": 0,
            "missing_stock_code_removed": 0,
            "cancelled_invoices_removed": 80,
            "non_positive_quantity_removed": 25,
            "non_positive_price_removed": 15,
            "non_merchandise_removed": 30,
            "anomalies_removed": 0,
        },
        "total_rows_removed": 270,
        "cleaned_rows": 4730,
        "missing_customer_id_retained": 610,
        "unique_skus": 8,
        "excluded_non_merchandise_codes": ["POST", "M", "DOT"],
        "anomaly_report": {
            "action": "flag",
            "max_quantity": 10000.0,
            "max_price": 10000.0,
            "detected_total": 2,
            "detected_quantity": 2,
            "detected_price": 0,
            "removed": 0,
        },
    }
    (data_dir / "cleaning_summary.json").write_text(
        json.dumps(cleaning_summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Run genuine val baseline + advanced suites (fast tiny grids) so val artifacts match production schema
    tr_typed = pd.read_csv(
        data_dir / "weekly_train.csv", dtype={"stock_code": "string"}, parse_dates=["date"]
    )
    va_typed = pd.read_csv(
        data_dir / "weekly_val.csv", dtype={"stock_code": "string"}, parse_dates=["date"]
    )

    b_cfg = BaselineConfig(
        granularity="weekly",
        ma_candidate_windows=(2, 4),
        seasonal_periods=4,
        damped_trend=True,
        use_brute=False,
        rank_by="rmse",
    )
    b_val = run_baseline_suite(
        tr_typed, va_typed, eval_split="val", config=b_cfg, tune_ma=True
    )
    export_baseline_suite_results(b_val, baselines_dir)

    fast_grids = {
        "lgbm_tweedie": [
            {
                "n_estimators": 12,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 5,
                "subsample": 1.0,
                "subsample_freq": 0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
                "tweedie_variance_power": 1.5,
            }
        ],
        "lgbm_l2": [
            {
                "n_estimators": 12,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 5,
                "subsample": 1.0,
                "subsample_freq": 0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
            }
        ],
        "lgbm_l1": [
            {
                "n_estimators": 12,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 5,
                "subsample": 1.0,
                "subsample_freq": 0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
            }
        ],
    }
    a_cfg = AdvancedModelConfig(
        granularity="weekly", random_state=42, n_jobs=1, rank_by="rmse"
    )
    a_val = run_advanced_suite(
        tr_typed,
        va_typed,
        eval_split="val",
        config=a_cfg,
        tune=True,
        tuning_grids=fast_grids,
        baseline_forecasts=b_val.forecasts,
    )
    evaluate_and_export_advanced(a_val, advanced_dir)

    return {
        "data_dir": data_dir,
        "baselines_dir": baselines_dir,
        "advanced_dir": advanced_dir,
        "output_dir": output_dir,
    }


@pytest.fixture(scope="module")
def synthetic_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("reporting_ws")
    return _build_synthetic_workspace(base)


def test_extract_locked_hyperparameters_and_validation_guards(
    tmp_path: Path, synthetic_workspace: dict[str, Path]
) -> None:
    locked = extract_locked_hyperparameters(
        synthetic_workspace["baselines_dir"],
        synthetic_workspace["advanced_dir"],
        granularity="weekly",
    )
    assert locked.granularity == "weekly"
    assert locked.ma_window in (2, 4)
    assert locked.seasonal_periods == 4
    assert locked.random_state == 42
    assert set(locked.advanced_hyperparameters.keys()) == {
        "lgbm_tweedie",
        "lgbm_l2",
        "lgbm_l1",
    }
    assert locked.advanced_hyperparameters["lgbm_tweedie"]["tweedie_variance_power"] == 1.5

    # Reject metadata not from eval_split='val'
    bad_b = tmp_path / "bad_baselines"
    bad_b.mkdir()
    b_meta = json.loads(
        (synthetic_workspace["baselines_dir"] / "weekly_val_run_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    b_meta["eval_split"] = "test"
    (bad_b / "weekly_val_run_metadata.json").write_text(
        json.dumps(b_meta, indent=2), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="eval_split='val'"):
        extract_locked_hyperparameters(bad_b, synthetic_workspace["advanced_dir"], "weekly")


def test_missing_test_artifacts_fail_fast_without_run_flag(
    synthetic_workspace: dict[str, Path], tmp_path: Path
) -> None:
    cfg = ReportingConfig(
        data_dir=synthetic_workspace["data_dir"],
        baselines_dir=synthetic_workspace["baselines_dir"],
        advanced_dir=synthetic_workspace["advanced_dir"],
        output_dir=tmp_path / "out_missing",
        granularity="weekly",
        run_test_eval=False,
        dpi=100,
    )
    with pytest.raises(FileNotFoundError, match="--run-test-eval"):
        run_reporting_pipeline(cfg)


def test_invalid_dpi_rejected() -> None:
    with pytest.raises(ValueError, match="dpi"):
        ReportingConfig(dpi=0)
    with pytest.raises(ValueError, match="dpi"):
        ReportingConfig(dpi=10)


def test_locked_test_orchestration_zero_tuning_and_full_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _build_synthetic_workspace(tmp_path)

    # Spy: neither baseline nor advanced tuning may ever be called during locked test eval
    def _forbid_baseline_tuning(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("tune_moving_average_window must NEVER be called on test!")

    def _forbid_advanced_tuning(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("tune_advanced_model must NEVER be called on test!")

    monkeypatch.setattr(base_mod, "tune_moving_average_window", _forbid_baseline_tuning)
    monkeypatch.setattr(adv_mod, "tune_advanced_model", _forbid_advanced_tuning)

    cfg = ReportingConfig(
        data_dir=ws["data_dir"],
        baselines_dir=ws["baselines_dir"],
        advanced_dir=ws["advanced_dir"],
        output_dir=ws["output_dir"],
        granularity="weekly",
        run_test_eval=True,
        dpi=120,
    )
    result = run_reporting_pipeline(cfg)

    assert result.test_eval_executed is True
    assert result.alignment_verified is True
    assert matplotlib.get_backend().lower() == "agg"
    assert plt.get_fignums() == []

    # Verify combined test summaries persisted under advanced_dir
    for suffix in (
        "overall.csv",
        "overall.json",
        "by_abc_segment.csv",
        "by_intermittency_segment.csv",
        "by_sku.csv",
        "summary.json",
    ):
        assert (ws["advanced_dir"] / f"weekly_test_combined_{suffix}").is_file()

    # Verify persisted test metadata confirms train_val refit, train segments, and zero tuning
    b_test_meta = json.loads(
        (ws["baselines_dir"] / "weekly_test_run_metadata.json").read_text(encoding="utf-8"),
        parse_constant=_reject_non_rfc_constant,
    )
    a_test_meta = json.loads(
        (ws["advanced_dir"] / "weekly_test_run_metadata.json").read_text(encoding="utf-8"),
        parse_constant=_reject_non_rfc_constant,
    )
    assert b_test_meta["test_fit_mode"] == "train_val"
    assert b_test_meta["segment_fit_split"] == "train"
    assert b_test_meta["ma_tuning"] is None
    assert a_test_meta["test_fit_mode"] == "train_val"
    assert a_test_meta["segment_fit_split"] == "train"
    assert a_test_meta["tuning"] == {}

    # Verify all 5 PNG figures exist, are valid PNGs, and have non-zero size
    expected_figs = {
        "fig1_model_comparison",
        "fig2_segment_performance",
        "fig3_feature_importance",
        "fig4_forecast_trajectories",
        "fig5_zero_demand_diagnostics",
    }
    assert set(result.figures.keys()) == expected_figs
    for fig_path in result.figures.values():
        assert fig_path.is_file()
        raw = fig_path.read_bytes()
        assert len(raw) > 1000
        assert raw[:8] == PNG_SIGNATURE

    # Verify all 9 table files exist and obey Guardrail #1 (LaTeX escaping only in .tex)
    expected_tables = {
        "table1_overall_leaderboard",
        "table2_segment_comparison",
        "table3_dataset_and_risk_summary",
    }
    assert set(result.tables.keys()) == expected_tables
    for stem, ext_map in result.tables.items():
        assert set(ext_map.keys()) == {"csv", "md", "tex"}
        csv_text = ext_map["csv"].read_text(encoding="utf-8")
        md_text = ext_map["md"].read_text(encoding="utf-8")
        tex_text = ext_map["tex"].read_text(encoding="utf-8")

        for label, body in (("csv", csv_text), ("md", md_text), ("tex", tex_text)):
            assert not re.search(r"(?<![A-Za-z0-9_])(?:NaN|nan|[+-]?inf)(?![A-Za-z0-9_])", body), (
                f"Forbidden NaN/inf literal in {stem}.{label}"
            )

        # Markdown: pipe-delimited and ZERO stray LaTeX escapes
        assert md_text.startswith("| ")
        assert r"\_" not in md_text
        assert r"\%" not in md_text

        # LaTeX: booktabs syntax & properly escaped underscores/percents
        assert r"\toprule" in tex_text
        assert r"\midrule" in tex_text
        assert r"\bottomrule" in tex_text

    # Specifically verify unescaped model names in table1.md vs escaped in table1.tex
    t1_md = result.tables["table1_overall_leaderboard"]["md"].read_text(encoding="utf-8")
    t1_tex = result.tables["table1_overall_leaderboard"]["tex"].read_text(encoding="utf-8")
    assert "lgbm_tweedie" in t1_md
    assert "moving_average" in t1_md
    assert r"lgbm\_tweedie" in t1_tex
    assert r"moving\_average" in t1_tex
    assert r"(\%)" in t1_tex

    # Verify Guardrail #2: distinct labeling of train-unseen (3 SKUs: VAL_ONLY + COLD_1 + COLD_2)
    # vs train_val true cold-start (2 SKUs: COLD_1 + COLD_2)
    t3_csv = pd.read_csv(result.tables["table3_dataset_and_risk_summary"]["csv"])
    metrics_col = t3_csv["metric"].tolist()
    val_map = dict(zip(t3_csv["metric"], t3_csv["value"], strict=True))
    assert "Test SKUs unseen in train (evaluation unseen segment)" in metrics_col
    assert "Test SKUs unseen in train + val (train_val fit-time true cold-start)" in metrics_col
    assert val_map["Test SKUs unseen in train (evaluation unseen segment)"] == "3"
    assert val_map["Test SKUs unseen in train + val (train_val fit-time true cold-start)"] == "2"

    # Verify report_summary.md numeric consistency & clean Markdown (Guardrails #1 & #2)
    summary_text = result.summary_path.read_text(encoding="utf-8")
    assert r"\_" not in summary_text
    assert r"\%" not in summary_text
    assert "5,000" in summary_text
    assert "4,730" in summary_text
    assert "3` SKUs belong to the train-derived `unseen` evaluation segment" in summary_text
    assert "2` true `train_val` fit-time cold-start SKUs" in summary_text

    t1_df = pd.read_csv(result.tables["table1_overall_leaderboard"]["csv"])
    top_test = t1_df.iloc[0]
    assert str(top_test["model_name"]) in summary_text
    assert f"{float(top_test['test_rmse']):.2f}" in summary_text
    assert f"{float(top_test['test_wape_pct']):.2f}%" in summary_text

    # Verify representative SKU selection picked a true train+val cold-start SKU for unseen
    rep = result.selected_representative_skus
    assert set(rep.keys()) == {"smooth", "intermittent", "unseen"}
    assert rep["unseen"]["true_train_val_cold_start"] is True
    assert rep["unseen"]["stock_code"] in {"SKU_COLD_1", "SKU_COLD_2"}

    # Verify strict RFC 8259 report_manifest.json and SHA-256 checksums
    manifest_raw = result.manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_raw, parse_constant=_reject_non_rfc_constant)
    assert manifest["alignment_verified"] is True
    assert manifest["test_eval_executed"] is True
    assert manifest["test_fit_mode"] == "train_val"
    assert manifest["segment_fit_split"] == "train"
    assert set(manifest["models"]) == set(ALL_MODELS)
    assert manifest["summary"]["sha256"] == compute_file_sha256(result.summary_path)
    for fig_entry in manifest["figures"].values():
        p = Path(fig_entry["path"])
        assert fig_entry["sha256"] == compute_file_sha256(p)
    for tbl_entry in manifest["tables"].values():
        for file_entry in tbl_entry["files"].values():
            p = Path(file_entry["path"])
            assert file_entry["sha256"] == compute_file_sha256(p)
    for inp_entry in manifest["input_artifacts"]:
        p = Path(inp_entry["path"])
        assert inp_entry["sha256"] == compute_file_sha256(p)

    # Re-running WITHOUT --run-test-eval reuses persisted test artifacts cleanly
    result_reuse = main(
        [
            "--data-dir",
            str(ws["data_dir"]),
            "--baselines-dir",
            str(ws["baselines_dir"]),
            "--advanced-dir",
            str(ws["advanced_dir"]),
            "--output-dir",
            str(tmp_path / "reports_reused"),
            "--granularity",
            "weekly",
            "--dpi",
            "100",
        ]
    )
    assert result_reuse.test_eval_executed is False
    assert result_reuse.alignment_verified is True
    assert result_reuse.selected_representative_skus == result.selected_representative_skus


def test_stale_test_metadata_mismatch_fails_fast(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    run_reporting_pipeline(
        ReportingConfig(
            data_dir=ws["data_dir"],
            baselines_dir=ws["baselines_dir"],
            advanced_dir=ws["advanced_dir"],
            output_dir=ws["output_dir"],
            granularity="weekly",
            run_test_eval=True,
            dpi=100,
        )
    )

    # Mutate persisted test metadata moving_average window so it no longer matches val-locked k
    b_test_path = ws["baselines_dir"] / "weekly_test_run_metadata.json"
    b_test_meta = json.loads(b_test_path.read_text(encoding="utf-8"))
    b_test_meta["models"]["moving_average"]["hyperparameters"]["window"] = 999
    b_test_path.write_text(json.dumps(b_test_meta, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="Stale baseline test artifact"):
        run_reporting_pipeline(
            ReportingConfig(
                data_dir=ws["data_dir"],
                baselines_dir=ws["baselines_dir"],
                advanced_dir=ws["advanced_dir"],
                output_dir=tmp_path / "out_stale",
                granularity="weekly",
                run_test_eval=False,
                dpi=100,
            )
        )


def test_misaligned_nine_model_forecasts_fail_fast(tmp_path: Path) -> None:
    ws = _build_synthetic_workspace(tmp_path)
    run_reporting_pipeline(
        ReportingConfig(
            data_dir=ws["data_dir"],
            baselines_dir=ws["baselines_dir"],
            advanced_dir=ws["advanced_dir"],
            output_dir=ws["output_dir"],
            granularity="weekly",
            run_test_eval=True,
            dpi=100,
        )
    )

    # Corrupt y_true on one model's test forecast CSV
    naive_path = ws["baselines_dir"] / "weekly_test_forecasts_naive.csv"
    df = pd.read_csv(naive_path, dtype={"stock_code": "string", "model_name": "string"})
    df.loc[0, "y_true"] = float(df.loc[0, "y_true"]) + 123.45
    df.to_csv(naive_path, index=False)

    with pytest.raises(ValueError):
        run_reporting_pipeline(
            ReportingConfig(
                data_dir=ws["data_dir"],
                baselines_dir=ws["baselines_dir"],
                advanced_dir=ws["advanced_dir"],
                output_dir=tmp_path / "out_corrupt",
                granularity="weekly",
                run_test_eval=False,
                dpi=100,
            )
        )


def test_table_formatters_escape_latex_only_and_render_nan_as_dashes(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        [
            {"model_name": "lgbm_tweedie", "metric_pct": 81.33, "note": "A & B 100%"},
            {"model_name": "all_zero_sku", "metric_pct": float("nan"), "note": "50% zero"},
        ]
    )

    # Direct escape helper check
    assert escape_latex("lgbm_tweedie 100% & #1") == r"lgbm\_tweedie 100\% \& \#1"

    md = format_markdown_table(
        df,
        headers=["Model", "WAPE (%)", "Note"],
        align=["l", "r", "l"],
        formatters={"metric_pct": ".2f"},
    )
    tex = format_latex_table(
        df,
        headers=["Model", "WAPE (%)", "Note"],
        align=["l", "r", "l"],
        caption="Test 100% & summary_table",
        label="tab:test_escape",
        formatters={"metric_pct": ".2f"},
    )

    # Markdown: clean unescaped identifiers + '--' for NaN
    assert "lgbm_tweedie" in md
    assert "A & B 100%" in md
    assert "--" in md
    assert r"\_" not in md
    assert r"\%" not in md
    assert "NaN" not in md and "nan" not in md

    # LaTeX: properly escaped special characters + booktabs + '--' for NaN
    assert r"lgbm\_tweedie" in tex
    assert r"A \& B 100\%" in tex
    assert r"\caption{Test 100\% \& summary\_table}" in tex
    assert "--" in tex
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert "NaN" not in tex and "nan" not in tex

    # export_table_bundle rejects infinity cleanly
    bad_df = pd.DataFrame([{"model_name": "m1", "metric_pct": float("inf")}])
    with pytest.raises(ValueError, match="infinity"):
        export_table_bundle(
            bad_df,
            tmp_path / "tables",
            "bad_inf",
            headers=["Model", "WAPE (%)"],
            align=["l", "r"],
            caption="Bad",
            label="tab:bad",
        )


def test_select_representative_skus_is_deterministic(
    synthetic_workspace: dict[str, Path],
) -> None:
    tr = pd.read_csv(
        synthetic_workspace["data_dir"] / "weekly_train.csv",
        dtype={"stock_code": "string"},
        parse_dates=["date"],
    )
    va = pd.read_csv(
        synthetic_workspace["data_dir"] / "weekly_val.csv",
        dtype={"stock_code": "string"},
        parse_dates=["date"],
    )
    te = pd.read_csv(
        synthetic_workspace["data_dir"] / "weekly_test.csv",
        dtype={"stock_code": "string"},
        parse_dates=["date"],
    )
    segs = build_sku_segments(tr)

    first = select_representative_skus(tr, va, te, sku_segments=segs)
    second = select_representative_skus(tr, va, te, sku_segments=segs)
    assert first == second
    assert first["smooth"]["stock_code"].startswith("SKU_SMOOTH_")
    assert first["intermittent"]["stock_code"].startswith("SKU_INTER_")
    assert first["unseen"]["true_train_val_cold_start"] is True
    assert first["unseen"]["stock_code"] in {"SKU_COLD_1", "SKU_COLD_2"}
