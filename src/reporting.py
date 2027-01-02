"""Reproducible locked test-set orchestration, figures, tables, and seminar report.

Orchestrates zero-leakage final ``test``-set evaluation using validation-locked
hyperparameters across all 6 classical baselines (``src/baseline_models.py``)
and all 3 global LightGBM models (``src/advanced_models.py``), verifies strict
9-model ``(stock_code, date)`` and ``y_true`` alignment via ``src/evaluation.py``,
generates 5 publication-ready headless ``matplotlib`` PNG figures, exports 3
pure-Python CSV/Markdown/LaTeX (``booktabs``) summary tables, synthesizes an
artifact-grounded ``report_summary.md``, and writes a strict RFC 8259
``report_manifest.json`` with SHA-256 artifact checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _configure_headless_matplotlib() -> None:
    """Ensure matplotlib uses a writable config/cache directory before import."""
    if "MPLCONFIGDIR" not in os.environ:
        default_cfg = Path.home() / ".config" / "matplotlib"
        if not (default_cfg.exists() and os.access(default_cfg, os.W_OK)):
            cache_dir = Path(tempfile.gettempdir()) / "matplotlib-cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(cache_dir)


_configure_headless_matplotlib()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from src.advanced_models import (  # noqa: E402
    SUPPORTED_ADVANCED_MODELS,
    AdvancedModelConfig,
    evaluate_and_export_advanced,
    run_advanced_suite,
)
from src.baseline_models import (  # noqa: E402
    SUPPORTED_BASELINE_MODELS,
    BaselineConfig,
    export_baseline_suite_results,
    load_processed_splits,
    run_baseline_suite,
)
from src.evaluation import (  # noqa: E402
    EvaluationResult,
    _sanitize_for_json,
    build_sku_segments,
    compare_models,
    export_evaluation_results,
    validate_forecasts_df,
)

CLASSICAL_MODELS: tuple[str, ...] = tuple(SUPPORTED_BASELINE_MODELS)
ADVANCED_MODELS: tuple[str, ...] = tuple(SUPPORTED_ADVANCED_MODELS)
ALL_MODELS: tuple[str, ...] = CLASSICAL_MODELS + ADVANCED_MODELS

ABC_SEGMENT_ORDER: tuple[str, ...] = ("A", "B", "C", "unseen")
INTERMITTENCY_SEGMENT_ORDER: tuple[str, ...] = (
    "smooth",
    "moderate",
    "intermittent",
    "unseen",
)

SUPPORTED_GRANULARITIES: frozenset[str] = frozenset({"weekly", "daily"})
MIN_DPI: int = 50
DEFAULT_DPI: int = 300

MODEL_FAMILY_LABELS: dict[str, str] = {
    **{m: "Classical" for m in CLASSICAL_MODELS},
    **{m: "Global ML" for m in ADVANCED_MODELS},
}

# Colorblind-friendly palette (Okabe-Ito inspired)
PALETTE: dict[str, str] = {
    "classical_test": "#4E79A7",
    "classical_val": "#A7C4E0",
    "ml_test": "#009E73",
    "ml_val": "#8FD3BF",
    "lgbm_tweedie": "#009E73",
    "lgbm_l1": "#E69F00",
    "lgbm_l2": "#D55E00",
    "moving_average": "#4E79A7",
    "actual": "#1A1A1A",
    "mape_bar": "#CC6677",
    "wape_bar": "#336699",
    "val_shade": "#EEF4FA",
    "test_shade": "#FDF3E7",
    "grid": "#CCCCCC",
}

_PLOT_RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

_COMBINED_SUMMARY_SUFFIXES: tuple[str, ...] = (
    "overall.csv",
    "overall.json",
    "by_abc_segment.csv",
    "by_abc_segment.json",
    "by_intermittency_segment.csv",
    "by_intermittency_segment.json",
    "by_sku.csv",
    "by_sku.json",
    "summary.json",
)

_FORBIDDEN_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])(?:NaN|nan|[+-]?inf|[+-]?Infinity)(?![A-Za-z0-9_])")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LockedHyperparameters:
    """Validation-locked hyperparameters extracted strictly from ``val`` metadata."""

    granularity: str
    rank_by: str
    ma_window: int
    seasonal_periods: int
    damped_trend: bool
    initialization_method: str
    use_brute: bool
    random_state: int
    n_jobs: int
    advanced_hyperparameters: dict[str, dict[str, Any]]
    baseline_val_metadata_path: Path
    advanced_val_metadata_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "rank_by": self.rank_by,
            "baselines": {
                "moving_average_window": self.ma_window,
                "seasonal_periods": self.seasonal_periods,
                "damped_trend": self.damped_trend,
                "initialization_method": self.initialization_method,
                "use_brute": self.use_brute,
            },
            "advanced": {
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "models": {
                    k: dict(v) for k, v in self.advanced_hyperparameters.items()
                },
            },
        }


@dataclass(frozen=True)
class ReportingConfig:
    """Configuration for the reproducible reporting pipeline."""

    data_dir: Path = Path("data/processed")
    baselines_dir: Path = Path("results/baselines")
    advanced_dir: Path = Path("results/advanced")
    output_dir: Path = Path("results/reports")
    granularity: str = "weekly"
    run_test_eval: bool = False
    force_test_eval: bool = False
    dpi: int = DEFAULT_DPI

    def __post_init__(self) -> None:
        if self.granularity not in SUPPORTED_GRANULARITIES:
            raise ValueError(
                f"Invalid granularity '{self.granularity}'. "
                f"Supported values: {sorted(SUPPORTED_GRANULARITIES)}."
            )
        if not isinstance(self.dpi, int) or isinstance(self.dpi, bool) or self.dpi < MIN_DPI:
            raise ValueError(
                f"dpi must be an integer >= {MIN_DPI}, got {self.dpi!r}."
            )


@dataclass
class LoadedReportingArtifacts:
    """Verified, key-aligned upstream artifacts ready for figure/table generation."""

    granularity: str
    locked_params: LockedHyperparameters
    cleaning_summary: dict[str, Any]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    sku_segments: pd.DataFrame
    val_forecasts: dict[str, pd.DataFrame]
    test_forecasts: dict[str, pd.DataFrame]
    val_combined: EvaluationResult
    test_combined: EvaluationResult
    val_baseline_metadata: dict[str, Any]
    test_baseline_metadata: dict[str, Any]
    val_advanced_metadata: dict[str, Any]
    test_advanced_metadata: dict[str, Any]
    val_feature_importance: pd.DataFrame
    test_feature_importance: pd.DataFrame
    input_artifact_paths: list[Path]
    test_eval_executed: bool
    alignment_verified: bool


@dataclass
class ReportingResult:
    """Complete output record returned by ``run_reporting_pipeline``."""

    granularity: str
    output_dir: Path
    figures: dict[str, Path]
    tables: dict[str, dict[str, Path]]
    summary_path: Path
    manifest_path: Path
    selected_representative_skus: dict[str, dict[str, Any]]
    val_overall: pd.DataFrame
    test_overall: pd.DataFrame
    test_eval_executed: bool
    alignment_verified: bool
    total_runtime_seconds: float
    manifest: dict[str, Any]


# ---------------------------------------------------------------------------
# Strict JSON & checksum helpers
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard RFC 8259 JSON constant encountered: {token!r}.")


def _read_strict_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(parsed).__name__}.")
    return parsed


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_for_json(payload)
    serialized = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    path.write_text(serialized, encoding="utf-8")


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 checksum for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_numeric_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float, np.number)) and isinstance(
        right, (int, float, np.number)
    ):
        lf = float(left)
        rf = float(right)
        if math.isnan(lf) or math.isnan(rf):
            return False
        return math.isclose(lf, rf, rel_tol=1e-12, abs_tol=1e-12)
    return left == right


def _dicts_equal_numeric(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    return all(_normalize_numeric_equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------
# Locked hyperparameter extraction & zero-leakage test orchestration
# ---------------------------------------------------------------------------


def extract_locked_hyperparameters(
    baselines_dir: Path | str,
    advanced_dir: Path | str,
    granularity: str = "weekly",
) -> LockedHyperparameters:
    """Extract validation-locked hyperparameters strictly from ``val`` metadata."""
    if granularity not in SUPPORTED_GRANULARITIES:
        raise ValueError(
            f"Invalid granularity '{granularity}'. "
            f"Supported values: {sorted(SUPPORTED_GRANULARITIES)}."
        )

    b_dir = Path(baselines_dir)
    a_dir = Path(advanced_dir)
    b_meta_path = b_dir / f"{granularity}_val_run_metadata.json"
    a_meta_path = a_dir / f"{granularity}_val_run_metadata.json"

    b_meta = _read_strict_json(b_meta_path)
    a_meta = _read_strict_json(a_meta_path)

    for label, meta, path in (
        ("baseline", b_meta, b_meta_path),
        ("advanced", a_meta, a_meta_path),
    ):
        if meta.get("granularity") != granularity:
            raise ValueError(
                f"{label} metadata at {path} has granularity="
                f"{meta.get('granularity')!r}, expected {granularity!r}."
            )
        if meta.get("eval_split") != "val" or meta.get("fit_split") != "train":
            raise ValueError(
                f"{label} metadata at {path} must be from eval_split='val' and "
                f"fit_split='train', got eval_split={meta.get('eval_split')!r}, "
                f"fit_split={meta.get('fit_split')!r}."
            )

    b_cfg = b_meta.get("config")
    if not isinstance(b_cfg, dict):
        raise ValueError(f"Missing 'config' mapping in {b_meta_path}.")

    # Extract locked moving_average window k from val metadata
    ma_window: Any = None
    ma_tuning = b_meta.get("ma_tuning")
    if isinstance(ma_tuning, dict) and ma_tuning.get("best_window") is not None:
        ma_window = ma_tuning["best_window"]
    if ma_window is None:
        models_block = b_meta.get("models")
        if isinstance(models_block, dict):
            ma_block = models_block.get("moving_average")
            if isinstance(ma_block, dict):
                ma_hp = ma_block.get("hyperparameters")
                if isinstance(ma_hp, dict) and ma_hp.get("window") is not None:
                    ma_window = ma_hp["window"]
    if ma_window is None:
        ma_window = b_cfg.get("ma_window")
    if (
        not isinstance(ma_window, int)
        or isinstance(ma_window, bool)
        or ma_window < 1
    ):
        raise ValueError(
            f"Could not extract valid locked moving_average window (>= 1) "
            f"from {b_meta_path}; got {ma_window!r}."
        )

    seasonal_periods = b_cfg.get("seasonal_periods")
    if (
        not isinstance(seasonal_periods, int)
        or isinstance(seasonal_periods, bool)
        or seasonal_periods < 2
    ):
        raise ValueError(
            f"Invalid seasonal_periods in {b_meta_path}: {seasonal_periods!r}."
        )

    damped_trend = bool(b_cfg.get("damped_trend", True))
    initialization_method = str(b_cfg.get("initialization_method", "estimated"))
    use_brute = bool(b_cfg.get("use_brute", False))
    rank_by = str(b_cfg.get("rank_by", "rmse"))

    # Extract locked advanced hyperparameters per model
    a_cfg = a_meta.get("config")
    if not isinstance(a_cfg, dict):
        raise ValueError(f"Missing 'config' mapping in {a_meta_path}.")

    a_tuning = a_meta.get("tuning")
    a_models = a_meta.get("models")
    locked_adv: dict[str, dict[str, Any]] = {}
    for model_name in ADVANCED_MODELS:
        params: Any = None
        if isinstance(a_tuning, dict) and isinstance(a_tuning.get(model_name), dict):
            params = a_tuning[model_name].get("best_hyperparameters")
        if params is None and isinstance(a_models, dict) and isinstance(a_models.get(model_name), dict):
            params = a_models[model_name].get("hyperparameters")
        if not isinstance(params, dict) or not params:
            raise ValueError(
                f"Missing locked hyperparameters for '{model_name}' in {a_meta_path}."
            )
        locked_adv[model_name] = dict(params)

    random_state = a_meta.get("random_state", a_cfg.get("random_state", 42))
    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise ValueError(f"Invalid random_state in {a_meta_path}: {random_state!r}.")
    n_jobs = a_cfg.get("n_jobs", 1)
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError(f"Invalid n_jobs in {a_meta_path}: {n_jobs!r}.")
    adv_rank_by = str(a_meta.get("rank_by", rank_by))
    if adv_rank_by != rank_by:
        raise ValueError(
            f"Rank metric mismatch between baseline val metadata ({rank_by!r}) "
            f"and advanced val metadata ({adv_rank_by!r})."
        )

    return LockedHyperparameters(
        granularity=granularity,
        rank_by=rank_by,
        ma_window=ma_window,
        seasonal_periods=seasonal_periods,
        damped_trend=damped_trend,
        initialization_method=initialization_method,
        use_brute=use_brute,
        random_state=random_state,
        n_jobs=n_jobs,
        advanced_hyperparameters=locked_adv,
        baseline_val_metadata_path=b_meta_path,
        advanced_val_metadata_path=a_meta_path,
    )


def _required_test_artifact_paths(
    baselines_dir: Path,
    advanced_dir: Path,
    granularity: str,
) -> list[Path]:
    paths: list[Path] = [
        baselines_dir / f"{granularity}_test_run_metadata.json",
        advanced_dir / f"{granularity}_test_run_metadata.json",
        advanced_dir / f"{granularity}_test_feature_importance.csv",
    ]
    for m in CLASSICAL_MODELS:
        paths.append(baselines_dir / f"{granularity}_test_forecasts_{m}.csv")
    for m in ADVANCED_MODELS:
        paths.append(advanced_dir / f"{granularity}_test_forecasts_{m}.csv")
    return paths


def _verify_test_metadata_parity(
    test_baseline_meta: Mapping[str, Any],
    test_advanced_meta: Mapping[str, Any],
    locked: LockedHyperparameters,
) -> None:
    """Verify persisted test artifacts used train_val refit, train segments, and val-locked params."""
    for label, meta in (
        ("baseline", test_baseline_meta),
        ("advanced", test_advanced_meta),
    ):
        if meta.get("granularity") != locked.granularity:
            raise ValueError(
                f"{label} test metadata granularity={meta.get('granularity')!r} "
                f"does not match {locked.granularity!r}. Re-run with --force-test-eval."
            )
        if meta.get("eval_split") != "test":
            raise ValueError(
                f"{label} test metadata has eval_split={meta.get('eval_split')!r}, expected 'test'."
            )
        if meta.get("test_fit_mode") != "train_val" or meta.get("fit_split") != "train_val":
            raise ValueError(
                f"{label} test metadata must use locked train_val refit mode, got "
                f"test_fit_mode={meta.get('test_fit_mode')!r}, fit_split={meta.get('fit_split')!r}. "
                f"Re-run with --force-test-eval."
            )
        if meta.get("segment_fit_split") != "train":
            raise ValueError(
                f"{label} test metadata must derive sku_segments strictly from 'train', got "
                f"segment_fit_split={meta.get('segment_fit_split')!r}."
            )

    # Ensure zero tuning occurred during test evaluation
    if test_baseline_meta.get("ma_tuning") is not None:
        raise ValueError(
            "Baseline test metadata contains non-null 'ma_tuning'; test evaluation must "
            "use locked val hyperparameters with zero test-set tuning. Re-run with --force-test-eval."
        )
    if test_advanced_meta.get("tuning"):
        raise ValueError(
            "Advanced test metadata contains non-empty 'tuning'; test evaluation must "
            "use locked val hyperparameters with zero test-set tuning. Re-run with --force-test-eval."
        )

    # Verify baseline locked hyperparameters match val metadata
    b_models = test_baseline_meta.get("models", {})
    ma_test_window = (
        b_models.get("moving_average", {})
        .get("hyperparameters", {})
        .get("window")
    )
    if ma_test_window != locked.ma_window:
        raise ValueError(
            f"Stale baseline test artifact: moving_average window={ma_test_window!r} "
            f"differs from val-locked k={locked.ma_window}. Re-run with --force-test-eval."
        )
    b_cfg = test_baseline_meta.get("config", {})
    if b_cfg.get("seasonal_periods") != locked.seasonal_periods:
        raise ValueError(
            f"Stale baseline test artifact: seasonal_periods={b_cfg.get('seasonal_periods')!r} "
            f"differs from val-locked {locked.seasonal_periods}. Re-run with --force-test-eval."
        )

    # Verify advanced locked hyperparameters match val metadata
    if test_advanced_meta.get("random_state") != locked.random_state:
        raise ValueError(
            f"Stale advanced test artifact: random_state={test_advanced_meta.get('random_state')!r} "
            f"differs from val-locked {locked.random_state}. Re-run with --force-test-eval."
        )
    a_models = test_advanced_meta.get("models", {})
    for model_name, expected_hp in locked.advanced_hyperparameters.items():
        actual_hp = a_models.get(model_name, {}).get("hyperparameters")
        if not isinstance(actual_hp, dict) or not _dicts_equal_numeric(
            actual_hp, expected_hp
        ):
            raise ValueError(
                f"Stale advanced test artifact for '{model_name}': hyperparameters "
                f"{actual_hp!r} differ from val-locked {expected_hp!r}. "
                f"Re-run with --force-test-eval."
            )


def ensure_test_evaluation(
    *,
    data_dir: Path | str,
    baselines_dir: Path | str,
    advanced_dir: Path | str,
    locked_params: LockedHyperparameters,
    run_test_eval: bool = False,
    force_test_eval: bool = False,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
) -> bool:
    """Ensure locked ``test`` artifacts exist, running zero-tuning ``train_val`` refit if requested.

    Returns ``True`` if locked ``test`` evaluation was executed in this call,
    or ``False`` if complete persisted ``test`` artifacts were reused.
    """
    b_dir = Path(baselines_dir)
    a_dir = Path(advanced_dir)
    granularity = locked_params.granularity

    required = _required_test_artifact_paths(b_dir, a_dir, granularity)
    missing = [p for p in required if not p.is_file()]

    should_run = force_test_eval or (run_test_eval and bool(missing))
    if not should_run:
        if missing:
            missing_list = ", ".join(str(p) for p in missing[:5])
            extra = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise FileNotFoundError(
                f"Required persisted test artifacts are missing ({missing_list}{extra}). "
                f"Re-run with --run-test-eval to execute locked train_val test evaluation."
            )
        return False

    train_df, val_df, test_df = (
        splits
        if splits is not None
        else load_processed_splits(data_dir, granularity)
    )

    locked_baseline_cfg = BaselineConfig(
        granularity=granularity,
        ma_window=locked_params.ma_window,
        seasonal_periods=locked_params.seasonal_periods,
        damped_trend=locked_params.damped_trend,
        initialization_method=locked_params.initialization_method,
        use_brute=locked_params.use_brute,
        rank_by=locked_params.rank_by,
        test_fit_mode="train_val",
    )
    baseline_test_suite = run_baseline_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        models=CLASSICAL_MODELS,
        config=locked_baseline_cfg,
        tune_ma=False,
    )
    export_baseline_suite_results(baseline_test_suite, b_dir)

    locked_advanced_cfg = AdvancedModelConfig(
        granularity=granularity,
        random_state=locked_params.random_state,
        n_jobs=locked_params.n_jobs,
        rank_by=locked_params.rank_by,
        test_fit_mode="train_val",
    )
    advanced_test_suite = run_advanced_suite(
        train_df,
        val_df,
        test_df=test_df,
        eval_split="test",
        models=ADVANCED_MODELS,
        config=locked_advanced_cfg,
        tune=False,
        hyperparameters_by_model=locked_params.advanced_hyperparameters,
        baseline_forecasts=baseline_test_suite.forecasts,
    )
    evaluate_and_export_advanced(advanced_test_suite, a_dir)
    return True


def _load_nine_model_forecasts(
    baselines_dir: Path,
    advanced_dir: Path,
    granularity: str,
    split: str,
) -> tuple[dict[str, pd.DataFrame], list[Path]]:
    forecasts: dict[str, pd.DataFrame] = {}
    paths: list[Path] = []
    sources: list[tuple[str, Path]] = [
        (m, baselines_dir / f"{granularity}_{split}_forecasts_{m}.csv")
        for m in CLASSICAL_MODELS
    ] + [
        (m, advanced_dir / f"{granularity}_{split}_forecasts_{m}.csv")
        for m in ADVANCED_MODELS
    ]

    for model_name, csv_path in sources:
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Expected forecast CSV for model '{model_name}' ({split}) not found: {csv_path}"
            )
        df = pd.read_csv(
            csv_path,
            dtype={"stock_code": "string", "model_name": "string"},
            parse_dates=["date"],
        )
        validated = validate_forecasts_df(df)
        unique_models = validated["model_name"].astype(str).unique().tolist()
        if unique_models != [model_name]:
            raise ValueError(
                f"Forecast CSV {csv_path} expected model_name={model_name!r}, "
                f"found {unique_models!r}."
            )
        forecasts[model_name] = validated
        paths.append(csv_path)

    return forecasts, paths


def load_and_verify_artifacts(config: ReportingConfig) -> LoadedReportingArtifacts:
    """Load, optionally run locked ``test`` eval, and strictly verify 9-model alignment."""
    granularity = config.granularity
    data_dir = Path(config.data_dir)
    b_dir = Path(config.baselines_dir)
    a_dir = Path(config.advanced_dir)

    locked = extract_locked_hyperparameters(b_dir, a_dir, granularity=granularity)
    cleaning_path = data_dir / "cleaning_summary.json"
    cleaning_summary = _read_strict_json(cleaning_path)

    train_df, val_df, test_df = load_processed_splits(data_dir, granularity)

    test_eval_executed = ensure_test_evaluation(
        data_dir=data_dir,
        baselines_dir=b_dir,
        advanced_dir=a_dir,
        locked_params=locked,
        run_test_eval=config.run_test_eval,
        force_test_eval=config.force_test_eval,
        splits=(train_df, val_df, test_df),
    )

    val_b_meta_path = b_dir / f"{granularity}_val_run_metadata.json"
    test_b_meta_path = b_dir / f"{granularity}_test_run_metadata.json"
    val_a_meta_path = a_dir / f"{granularity}_val_run_metadata.json"
    test_a_meta_path = a_dir / f"{granularity}_test_run_metadata.json"

    val_b_meta = _read_strict_json(val_b_meta_path)
    test_b_meta = _read_strict_json(test_b_meta_path)
    val_a_meta = _read_strict_json(val_a_meta_path)
    test_a_meta = _read_strict_json(test_a_meta_path)

    _verify_test_metadata_parity(test_b_meta, test_a_meta, locked)

    val_forecasts, val_fc_paths = _load_nine_model_forecasts(
        b_dir, a_dir, granularity, "val"
    )
    test_forecasts, test_fc_paths = _load_nine_model_forecasts(
        b_dir, a_dir, granularity, "test"
    )

    # Strictly train-only SKU segments per openspec/specs/evaluation/spec.md
    sku_segments = build_sku_segments(train_df)

    # Strict 9-model alignment verification on both val and test
    val_combined = compare_models(
        val_forecasts,
        sku_segments=sku_segments,
        rank_by=locked.rank_by,
        require_aligned_keys=True,
    )
    test_combined = compare_models(
        test_forecasts,
        sku_segments=sku_segments,
        rank_by=locked.rank_by,
        require_aligned_keys=True,
    )

    # Ensure combined test summaries are persisted under advanced_dir
    combined_prefix = f"{granularity}_test_combined_"
    missing_combined = [
        a_dir / f"{combined_prefix}{suffix}"
        for suffix in _COMBINED_SUMMARY_SUFFIXES
        if not (a_dir / f"{combined_prefix}{suffix}").is_file()
    ]
    if missing_combined or test_eval_executed:
        export_evaluation_results(test_combined, a_dir, prefix=combined_prefix)

    val_fi_path = a_dir / f"{granularity}_val_feature_importance.csv"
    test_fi_path = a_dir / f"{granularity}_test_feature_importance.csv"
    if not val_fi_path.is_file():
        raise FileNotFoundError(f"Validation feature importance CSV not found: {val_fi_path}")
    if not test_fi_path.is_file():
        raise FileNotFoundError(f"Test feature importance CSV not found: {test_fi_path}")

    val_fi = pd.read_csv(val_fi_path)
    test_fi = pd.read_csv(test_fi_path)

    input_paths: list[Path] = [
        cleaning_path,
        data_dir / f"{granularity}_train.csv",
        data_dir / f"{granularity}_val.csv",
        data_dir / f"{granularity}_test.csv",
        val_b_meta_path,
        test_b_meta_path,
        val_a_meta_path,
        test_a_meta_path,
        val_fi_path,
        test_fi_path,
        *val_fc_paths,
        *test_fc_paths,
    ]

    return LoadedReportingArtifacts(
        granularity=granularity,
        locked_params=locked,
        cleaning_summary=cleaning_summary,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        sku_segments=sku_segments,
        val_forecasts=val_forecasts,
        test_forecasts=test_forecasts,
        val_combined=val_combined,
        test_combined=test_combined,
        val_baseline_metadata=val_b_meta,
        test_baseline_metadata=test_b_meta,
        val_advanced_metadata=val_a_meta,
        test_advanced_metadata=test_a_meta,
        val_feature_importance=val_fi,
        test_feature_importance=test_fi,
        input_artifact_paths=input_paths,
        test_eval_executed=test_eval_executed,
        alignment_verified=True,
    )


# ---------------------------------------------------------------------------
# Deterministic representative SKU selection (for fig4)
# ---------------------------------------------------------------------------


def select_representative_skus(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sku_segments: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Deterministically select one ``smooth``, ``intermittent``, and ``unseen`` SKU from ``test_df``.

    Uses strictly train-derived ``sku_segments`` (never leaking ``val``/``test`` into
    segment labels) and prefers true ``train + val`` cold-start SKUs for the
    ``unseen`` panel so the trajectory reflects zero historical fit context.
    """
    segments_df = sku_segments if sku_segments is not None else build_sku_segments(train_df)
    seg_lookup = dict(
        zip(
            segments_df["stock_code"].astype(str),
            segments_df["intermittency_segment"].astype(str),
            strict=True,
        )
    )
    abc_lookup = dict(
        zip(
            segments_df["stock_code"].astype(str),
            segments_df["abc_segment"].astype(str),
            strict=True,
        )
    )

    train_skus = set(train_df["stock_code"].astype(str).unique())
    val_skus = set(val_df["stock_code"].astype(str).unique())

    t_df = test_df[["stock_code", "date", "total_quantity"]].copy()
    t_df["stock_code"] = t_df["stock_code"].astype(str)
    t_df["is_zero"] = (t_df["total_quantity"] == 0).astype(np.int64)
    t_df["is_pos"] = (t_df["total_quantity"] > 0).astype(np.int64)

    stats = (
        t_df.groupby("stock_code", sort=True)
        .agg(
            test_n_obs=("total_quantity", "size"),
            test_total_quantity=("total_quantity", "sum"),
            test_zero_count=("is_zero", "sum"),
            test_positive_periods=("is_pos", "sum"),
            test_std=("total_quantity", "std"),
        )
        .reset_index()
    )
    stats["test_zero_rate"] = stats["test_zero_count"] / stats["test_n_obs"]
    stats["test_std"] = stats["test_std"].fillna(0.0)
    stats["in_train"] = stats["stock_code"].isin(train_skus)
    stats["in_val"] = stats["stock_code"].isin(val_skus)
    stats["intermittency_segment"] = stats["stock_code"].map(seg_lookup).fillna("unseen")
    stats["abc_segment"] = stats["stock_code"].map(abc_lookup).fillna("unseen")

    selected: dict[str, dict[str, Any]] = {}

    # 1. Smooth SKU: full/maximal test coverage, positive variance, closest to 90th pct volume
    smooth_all = stats[stats["intermittency_segment"] == "smooth"]
    if not smooth_all.empty:
        max_n = int(smooth_all["test_n_obs"].max())
        cand = smooth_all[
            (smooth_all["test_n_obs"] == max_n)
            & (smooth_all["test_positive_periods"] >= 2)
            & (smooth_all["test_std"] > 0.0)
        ]
        if cand.empty:
            cand = smooth_all
        q90 = float(cand["test_total_quantity"].quantile(0.90))
        cand_sorted = cand.assign(
            _dist=(cand["test_total_quantity"] - q90).abs()
        ).sort_values(by=["_dist", "stock_code"], ascending=[True, True], kind="mergesort")
        row = cand_sorted.iloc[0]
        selected["smooth"] = _format_rep_sku_record(row, "smooth")

    # 2. Intermittent SKU: maximal coverage, 0.40 <= zero_rate <= 0.85, >=2 positive spikes, highest volume
    inter_all = stats[stats["intermittency_segment"] == "intermittent"]
    if not inter_all.empty:
        max_n = int(inter_all["test_n_obs"].max())
        cand = inter_all[
            (inter_all["test_n_obs"] == max_n)
            & (inter_all["test_zero_rate"] >= 0.40)
            & (inter_all["test_zero_rate"] <= 0.85)
            & (inter_all["test_positive_periods"] >= 2)
        ]
        if cand.empty:
            cand = inter_all[inter_all["test_positive_periods"] >= 1]
        if cand.empty:
            cand = inter_all
        cand_sorted = cand.sort_values(
            by=["test_total_quantity", "stock_code"],
            ascending=[False, True],
            kind="mergesort",
        )
        row = cand_sorted.iloc[0]
        selected["intermittent"] = _format_rep_sku_record(row, "intermittent")

    # 3. Unseen SKU: prefer true train+val cold-start (not in_val) with >=4 test periods, near 85th pct volume
    unseen_all = stats[stats["intermittency_segment"] == "unseen"]
    if not unseen_all.empty:
        true_cold = unseen_all[~unseen_all["in_val"]]
        cand = true_cold[
            (true_cold["test_n_obs"] >= 4) & (true_cold["test_positive_periods"] >= 2)
        ]
        if cand.empty:
            cand = true_cold[true_cold["test_positive_periods"] >= 1]
        if cand.empty:
            cand = true_cold
        if cand.empty:
            cand = unseen_all
        q85 = float(cand["test_total_quantity"].quantile(0.85))
        cand_sorted = cand.assign(
            _dist=(cand["test_total_quantity"] - q85).abs()
        ).sort_values(by=["_dist", "stock_code"], ascending=[True, True], kind="mergesort")
        row = cand_sorted.iloc[0]
        selected["unseen"] = _format_rep_sku_record(row, "unseen")

    return selected


def _format_rep_sku_record(row: pd.Series, segment: str) -> dict[str, Any]:
    return {
        "stock_code": str(row["stock_code"]),
        "segment": segment,
        "abc_segment": str(row["abc_segment"]),
        "in_train": bool(row["in_train"]),
        "in_val": bool(row["in_val"]),
        "true_train_val_cold_start": bool((not row["in_train"]) and (not row["in_val"])),
        "test_n_obs": int(row["test_n_obs"]),
        "test_total_quantity": float(row["test_total_quantity"]),
        "test_zero_rate": float(row["test_zero_rate"]),
    }


# ---------------------------------------------------------------------------
# Publication-ready figures (pure matplotlib, headless Agg, 300 DPI)
# ---------------------------------------------------------------------------


def _feature_semantic_tag(feature_name: str) -> str:
    if feature_name == "stock_code_cat":
        return "SKU ID"
    if feature_name.startswith("ewma_"):
        return "EWMA"
    if feature_name in {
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
        "day_of_week",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "day_of_year",
        "doy_sin",
        "doy_cos",
    }:
        return "Calendar"
    if "zero_rate" in feature_name or feature_name == "periods_since_last_sale":
        return "Intermittency"
    if feature_name.startswith(("lag_", "rolling_", "yoy_")):
        return "Lag/Rolling"
    return "SKU History"


def plot_model_comparison(
    val_overall: pd.DataFrame,
    test_overall: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Figure 1: Side-by-side val vs. test RMSE and WAPE (%) leaderboard across 9 models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    merged = (
        test_overall[["rank", "model_name", "rmse", "wape"]]
        .rename(columns={"rank": "test_rank", "rmse": "test_rmse", "wape": "test_wape"})
        .merge(
            val_overall[["model_name", "rmse", "wape"]].rename(
                columns={"rmse": "val_rmse", "wape": "val_wape"}
            ),
            on="model_name",
            how="inner",
            validate="one_to_one",
        )
        .sort_values(by=["test_rank", "model_name"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )

    # Reverse so rank #1 appears at the top of horizontal bar charts
    plot_df = merged.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df), dtype=float)
    bar_h = 0.36

    with matplotlib.rc_context(_PLOT_RC):
        fig, (ax_rmse, ax_wape) = plt.subplots(1, 2, figsize=(13.8, 6.2), sharey=True)
        try:
            for idx, row in plot_df.iterrows():
                model = str(row["model_name"])
                is_ml = model in ADVANCED_MODELS
                c_test = PALETTE["ml_test"] if is_ml else PALETTE["classical_test"]
                c_val = PALETTE["ml_val"] if is_ml else PALETTE["classical_val"]
                y = float(y_pos[idx])

                # RMSE bars
                v_rmse = float(row["val_rmse"])
                t_rmse = float(row["test_rmse"])
                ax_rmse.barh(
                    y - bar_h / 2,
                    v_rmse,
                    height=bar_h,
                    color=c_val,
                    edgecolor=c_test,
                    linewidth=0.8,
                    hatch="///",
                )
                ax_rmse.barh(
                    y + bar_h / 2,
                    t_rmse,
                    height=bar_h,
                    color=c_test,
                    edgecolor="#222222",
                    linewidth=0.6,
                )

                # WAPE bars
                v_wape = float(row["val_wape"]) if pd.notna(row["val_wape"]) else 0.0
                t_wape = float(row["test_wape"]) if pd.notna(row["test_wape"]) else 0.0
                ax_wape.barh(
                    y - bar_h / 2,
                    v_wape,
                    height=bar_h,
                    color=c_val,
                    edgecolor=c_test,
                    linewidth=0.8,
                    hatch="///",
                )
                ax_wape.barh(
                    y + bar_h / 2,
                    t_wape,
                    height=bar_h,
                    color=c_test,
                    edgecolor="#222222",
                    linewidth=0.6,
                )

            max_rmse = float(max(plot_df["val_rmse"].max(), plot_df["test_rmse"].max(), 1.0))
            max_wape = float(
                max(
                    plot_df["val_wape"].fillna(0.0).max(),
                    plot_df["test_wape"].fillna(0.0).max(),
                    1.0,
                )
            )

            for idx, row in plot_df.iterrows():
                y = float(y_pos[idx])
                v_rmse = float(row["val_rmse"])
                t_rmse = float(row["test_rmse"])
                ax_rmse.text(
                    v_rmse + max_rmse * 0.012,
                    y - bar_h / 2,
                    f"{v_rmse:.1f}",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    color="#444444",
                )
                ax_rmse.text(
                    t_rmse + max_rmse * 0.012,
                    y + bar_h / 2,
                    f"{t_rmse:.1f}",
                    va="center",
                    ha="left",
                    fontsize=8.4,
                    fontweight="bold",
                    color="#111111",
                )

                v_wape = row["val_wape"]
                t_wape = row["test_wape"]
                if pd.notna(v_wape):
                    ax_wape.text(
                        float(v_wape) + max_wape * 0.012,
                        y - bar_h / 2,
                        f"{float(v_wape):.1f}%",
                        va="center",
                        ha="left",
                        fontsize=8.2,
                        color="#444444",
                    )
                if pd.notna(t_wape):
                    ax_wape.text(
                        float(t_wape) + max_wape * 0.012,
                        y + bar_h / 2,
                        f"{float(t_wape):.1f}%",
                        va="center",
                        ha="left",
                        fontsize=8.4,
                        fontweight="bold",
                        color="#111111",
                    )

            y_labels = [
                f"#{int(r['test_rank'])}  {r['model_name']}"
                + ("  [ML]" if r["model_name"] in ADVANCED_MODELS else "")
                for _, r in plot_df.iterrows()
            ]
            ax_rmse.set_yticks(y_pos)
            ax_rmse.set_yticklabels(y_labels)
            ax_rmse.set_xlim(0.0, max_rmse * 1.18)
            ax_wape.set_xlim(0.0, max_wape * 1.20)
            ax_rmse.set_xlabel("RMSE (units, lower is better)")
            ax_wape.set_xlabel("WAPE (%, lower is better)")
            ax_rmse.set_title("Root Mean Squared Error (RMSE)")
            ax_wape.set_title("Weighted Absolute Percentage Error (WAPE)")
            ax_rmse.grid(axis="y", visible=False)
            ax_wape.grid(axis="y", visible=False)

            legend_handles = [
                Patch(facecolor=PALETTE["ml_test"], edgecolor="#222222", label="Global LightGBM — Test (Q4)"),
                Patch(facecolor=PALETTE["ml_val"], edgecolor=PALETTE["ml_test"], hatch="///", label="Global LightGBM — Validation"),
                Patch(facecolor=PALETTE["classical_test"], edgecolor="#222222", label="Classical Baseline — Test (Q4)"),
                Patch(facecolor=PALETTE["classical_val"], edgecolor=PALETTE["classical_test"], hatch="///", label="Classical Baseline — Validation"),
            ]
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=4,
                frameon=False,
                bbox_to_anchor=(0.5, -0.02),
            )
            fig.suptitle(
                "Overall Model Leaderboard: Validation vs. Locked Final Test Set (Ordered by Test RMSE)",
                fontsize=13.0,
                fontweight="bold",
                y=0.98,
            )
            fig.subplots_adjust(left=0.18, right=0.98, top=0.88, bottom=0.14, wspace=0.12)
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)

    return output_path


def plot_segment_performance(
    test_overall: pd.DataFrame,
    test_by_abc: pd.DataFrame,
    test_by_intermittency: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Figure 2: Annotated ABC and intermittency segment performance heatmaps on ``test``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_order = (
        test_overall.sort_values(by=["rank", "model_name"], kind="mergesort")["model_name"]
        .astype(str)
        .tolist()
    )
    abc_cols = [c for c in ABC_SEGMENT_ORDER if c in set(test_by_abc["abc_segment"].astype(str))]
    inter_cols = [
        c
        for c in INTERMITTENCY_SEGMENT_ORDER
        if c in set(test_by_intermittency["intermittency_segment"].astype(str))
    ]

    def _build_matrices(
        seg_df: pd.DataFrame, seg_col: str, col_order: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rmse_mat = np.full((len(model_order), len(col_order)), np.nan, dtype=float)
        wape_mat = np.full((len(model_order), len(col_order)), np.nan, dtype=float)
        lookup = {
            (str(r["model_name"]), str(r[seg_col])): (r["rmse"], r["wape"])
            for _, r in seg_df.iterrows()
        }
        for i, m in enumerate(model_order):
            for j, seg in enumerate(col_order):
                if (m, seg) in lookup:
                    rv, wv = lookup[(m, seg)]
                    rmse_mat[i, j] = float(rv) if pd.notna(rv) else np.nan
                    wape_mat[i, j] = float(wv) if pd.notna(wv) else np.nan

        # Normalize per column by WAPE (fallback to RMSE if WAPE all-NaN) for readable contrast
        norm_mat = np.full_like(wape_mat, 0.5)
        for j in range(len(col_order)):
            col_vals = wape_mat[:, j]
            if np.all(np.isnan(col_vals)):
                col_vals = rmse_mat[:, j]
            valid = col_vals[~np.isnan(col_vals)]
            if valid.size == 0:
                continue
            lo = float(np.min(valid))
            hi = float(np.max(valid))
            if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-12):
                norm_mat[:, j] = 0.25
            else:
                norm_mat[:, j] = np.clip((col_vals - lo) / (hi - lo), 0.0, 1.0)
        return rmse_mat, wape_mat, norm_mat

    abc_rmse, abc_wape, abc_norm = _build_matrices(test_by_abc, "abc_segment", abc_cols)
    int_rmse, int_wape, int_norm = _build_matrices(
        test_by_intermittency, "intermittency_segment", inter_cols
    )

    with matplotlib.rc_context(_PLOT_RC):
        fig, (ax_abc, ax_int) = plt.subplots(1, 2, figsize=(14.2, 6.6), sharey=True)
        try:
            cmap = plt.get_cmap("YlOrRd")
            y_labels = [
                f"{m} [ML]" if m in ADVANCED_MODELS else m for m in model_order
            ]

            for ax, title, cols, rmse_m, wape_m, norm_m in (
                (ax_abc, "ABC Demand Volume Segments (Test)", abc_cols, abc_rmse, abc_wape, abc_norm),
                (ax_int, "Intermittency Segments (Test)", inter_cols, int_rmse, int_wape, int_norm),
            ):
                ax.grid(False)
                # Keep color intensity inside [0.06, 0.80] so text stays crisp
                scaled = 0.06 + 0.74 * np.nan_to_num(norm_m, nan=0.0)
                ax.imshow(scaled, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

                ax.set_xticks(np.arange(len(cols)))
                ax.set_xticklabels(cols, fontweight="bold")
                ax.set_yticks(np.arange(len(model_order)))
                ax.set_yticklabels(y_labels)
                ax.set_title(title)

                # Highlight best (lowest RMSE) cell per column
                for j in range(len(cols)):
                    col_rmse = rmse_m[:, j]
                    valid_idx = np.where(~np.isnan(col_rmse))[0]
                    best_i = int(valid_idx[int(np.argmin(col_rmse[valid_idx]))]) if valid_idx.size else -1

                    for i in range(len(model_order)):
                        rv = rmse_m[i, j]
                        wv = wape_m[i, j]
                        r_txt = f"{rv:.1f}" if not math.isnan(rv) else "--"
                        w_txt = f"({wv:.1f}%)" if not math.isnan(wv) else "(--)"
                        cell_val = float(scaled[i, j])
                        txt_color = "white" if cell_val > 0.62 else "#111111"
                        ax.text(
                            j,
                            i,
                            f"{r_txt}\n{w_txt}",
                            ha="center",
                            va="center",
                            fontsize=8.3,
                            fontweight="bold" if i == best_i else "normal",
                            color=txt_color,
                        )
                        if i == best_i:
                            rect = Rectangle(
                                (j - 0.48, i - 0.48),
                                0.96,
                                0.96,
                                fill=False,
                                edgecolor="#006B4E",
                                linewidth=2.0,
                            )
                            ax.add_patch(rect)

            fig.suptitle(
                "Test-Set Performance Across Train-Derived ABC & Intermittency Segments",
                fontsize=13.0,
                fontweight="bold",
                y=0.98,
            )
            fig.text(
                0.5,
                0.01,
                "Cell text: RMSE (WAPE %). Shading scaled per column by WAPE % (lighter = lower error); green box = lowest RMSE in segment.",
                ha="center",
                fontsize=9.2,
                color="#333333",
            )
            fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.10, wspace=0.12)
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)

    return output_path


def plot_feature_importance(
    feature_importance_df: pd.DataFrame,
    output_path: Path,
    *,
    top_n: int = 15,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Figure 3: Top-15 features by normalized gain share comparing ``lgbm_tweedie`` and ``lgbm_l1``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tw = (
        feature_importance_df[feature_importance_df["model_name"] == "lgbm_tweedie"][
            ["feature", "importance_gain_share"]
        ]
        .rename(columns={"importance_gain_share": "tweedie_share"})
    )
    l1 = (
        feature_importance_df[feature_importance_df["model_name"] == "lgbm_l1"][
            ["feature", "importance_gain_share"]
        ]
        .rename(columns={"importance_gain_share": "l1_share"})
    )
    if tw.empty or l1.empty:
        raise ValueError(
            "feature_importance_df must contain both 'lgbm_tweedie' and 'lgbm_l1'."
        )

    merged = tw.merge(l1, on="feature", how="outer").fillna(0.0)
    merged["max_share"] = merged[["tweedie_share", "l1_share"]].max(axis=1)
    top_df = (
        merged.sort_values(
            by=["max_share", "tweedie_share", "feature"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .head(top_n)
        .iloc[::-1]
        .reset_index(drop=True)
    )

    y_pos = np.arange(len(top_df), dtype=float)
    bar_h = 0.37

    with matplotlib.rc_context(_PLOT_RC):
        fig, ax = plt.subplots(figsize=(11.8, 7.2))
        try:
            tw_pct = top_df["tweedie_share"].to_numpy(dtype=float) * 100.0
            l1_pct = top_df["l1_share"].to_numpy(dtype=float) * 100.0

            ax.barh(
                y_pos + bar_h / 2,
                tw_pct,
                height=bar_h,
                color=PALETTE["lgbm_tweedie"],
                edgecolor="#1A1A1A",
                linewidth=0.5,
                label="lgbm_tweedie (Tweedie gain share)",
            )
            ax.barh(
                y_pos - bar_h / 2,
                l1_pct,
                height=bar_h,
                color=PALETTE["lgbm_l1"],
                edgecolor="#1A1A1A",
                linewidth=0.5,
                label="lgbm_l1 (L1 gain share)",
            )

            max_pct = float(max(np.max(tw_pct), np.max(l1_pct), 1.0))
            for i in range(len(top_df)):
                ax.text(
                    tw_pct[i] + max_pct * 0.012,
                    y_pos[i] + bar_h / 2,
                    f"{tw_pct[i]:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    color="#006B4E",
                    fontweight="bold",
                )
                ax.text(
                    l1_pct[i] + max_pct * 0.012,
                    y_pos[i] - bar_h / 2,
                    f"{l1_pct[i]:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    color="#9A6700",
                )

            y_labels = [
                f"{feat}  [{_feature_semantic_tag(str(feat))}]"
                for feat in top_df["feature"]
            ]
            ax.set_yticks(y_pos)
            ax.set_yticklabels(y_labels)
            ax.set_xlim(0.0, max_pct * 1.18)
            ax.set_xlabel("Normalized Feature Importance Gain Share (%)")
            ax.set_title(
                f"Global LightGBM Top-{len(top_df)} Features by Gain Share (Locked train_val Refit): lgbm_tweedie vs. lgbm_l1"
            )
            ax.grid(axis="y", visible=False)
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
            fig.subplots_adjust(left=0.31, right=0.97, top=0.92, bottom=0.10)
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)

    return output_path


def plot_forecast_trajectories(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_forecasts: Mapping[str, pd.DataFrame],
    test_forecasts: Mapping[str, pd.DataFrame],
    representative_skus: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    *,
    train_tail_periods: int = 26,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Figure 4: Aggregate demand trajectory + 3 representative SKU panels (smooth/intermittent/unseen)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Aggregate actuals across train tail + val + test
    tr_agg = (
        train_df.groupby("date", as_index=False)["total_quantity"]
        .sum()
        .sort_values("date")
        .tail(train_tail_periods)
    )
    va_agg = val_df.groupby("date", as_index=False)["total_quantity"].sum().sort_values("date")
    te_agg = test_df.groupby("date", as_index=False)["total_quantity"].sum().sort_values("date")
    actual_agg = pd.concat([tr_agg, va_agg, te_agg], ignore_index=True).sort_values("date")

    val_start = pd.Timestamp(va_agg["date"].min())
    test_start = pd.Timestamp(te_agg["date"].min())
    test_end = pd.Timestamp(te_agg["date"].max())

    focus_models = [
        ("moving_average", "moving_average (Classical)", PALETTE["moving_average"], "--", 1.8),
        ("lgbm_tweedie", "lgbm_tweedie (Global ML)", PALETTE["lgbm_tweedie"], "-", 2.0),
        ("lgbm_l1", "lgbm_l1 (Global ML)", PALETTE["lgbm_l1"], "-.", 1.9),
    ]

    sku_order = [s for s in ("smooth", "intermittent", "unseen") if s in representative_skus]

    with matplotlib.rc_context(_PLOT_RC):
        fig = plt.figure(figsize=(14.4, 9.4))
        try:
            gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1.0], hspace=0.38, wspace=0.24)
            ax_top = fig.add_subplot(gs[0, :])

            # Shade validation and test Q4 regions
            ax_top.axvspan(val_start, test_start, color=PALETTE["val_shade"], alpha=0.85, zorder=0)
            ax_top.axvspan(test_start, test_end, color=PALETTE["test_shade"], alpha=0.85, zorder=0)
            ax_top.axvline(val_start, color="#666666", linestyle=":", linewidth=1.2)
            ax_top.axvline(test_start, color="#AA5500", linestyle="--", linewidth=1.3)

            ax_top.plot(
                actual_agg["date"],
                actual_agg["total_quantity"],
                color=PALETTE["actual"],
                linewidth=2.2,
                marker="o",
                markersize=3.2,
                label="Actual Demand",
                zorder=5,
            )

            for m_key, m_label, color, ls, lw in focus_models:
                va_m = (
                    val_forecasts[m_key]
                    .groupby("date", as_index=False)["y_pred"]
                    .sum()
                    .sort_values("date")
                )
                te_m = (
                    test_forecasts[m_key]
                    .groupby("date", as_index=False)["y_pred"]
                    .sum()
                    .sort_values("date")
                )
                ax_top.plot(
                    va_m["date"],
                    va_m["y_pred"],
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    label=m_label,
                    zorder=4,
                )
                ax_top.plot(
                    te_m["date"],
                    te_m["y_pred"],
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    zorder=4,
                )

            y_max_top = float(actual_agg["total_quantity"].max())
            ax_top.text(
                val_start,
                y_max_top * 1.03,
                " Validation Split",
                fontsize=9.0,
                color="#335577",
                fontweight="bold",
                va="bottom",
            )
            ax_top.text(
                test_start,
                y_max_top * 1.03,
                " Locked Test Split (Q4 Peak)",
                fontsize=9.0,
                color="#994400",
                fontweight="bold",
                va="bottom",
            )
            ax_top.set_ylim(0.0, y_max_top * 1.15)
            ax_top.set_ylabel("Aggregate Demand (units)")
            ax_top.set_title("Aggregate Demand Trajectory: Train Tail, Validation, and Q4 Test Holdout")
            ax_top.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
            ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax_top.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

            # Bottom 3 representative SKU panels
            for col_idx, seg_name in enumerate(sku_order):
                ax = fig.add_subplot(gs[1, col_idx])
                info = representative_skus[seg_name]
                sku_code = str(info["stock_code"])

                sku_te = test_df[test_df["stock_code"].astype(str) == sku_code].sort_values("date")
                sku_va = val_df[val_df["stock_code"].astype(str) == sku_code].sort_values("date").tail(6)

                if not sku_va.empty and seg_name != "unseen":
                    ax.plot(
                        sku_va["date"],
                        sku_va["total_quantity"],
                        color="#888888",
                        linewidth=1.3,
                        linestyle=":",
                        label="Val Actual (context)",
                    )
                    ax.axvline(test_start, color="#AA5500", linestyle="--", linewidth=1.0)

                ax.plot(
                    sku_te["date"],
                    sku_te["total_quantity"],
                    color=PALETTE["actual"],
                    linewidth=2.0,
                    marker="o",
                    markersize=3.5,
                    label="Actual",
                    zorder=5,
                )

                for m_key, _m_label, color, ls, lw in focus_models:
                    fc_te = test_forecasts[m_key]
                    sku_fc = fc_te[fc_te["stock_code"].astype(str) == sku_code].sort_values("date")
                    ax.plot(
                        sku_fc["date"],
                        sku_fc["y_pred"],
                        color=color,
                        linestyle=ls,
                        linewidth=lw,
                        label=m_key,
                        zorder=4,
                    )

                cold_tag = (
                    " (train+val unseen)"
                    if seg_name == "unseen" and info.get("true_train_val_cold_start")
                    else ""
                )
                z_pct = float(info["test_zero_rate"]) * 100.0
                tot_u = float(info["test_total_quantity"])
                ax.set_title(
                    f"{seg_name.capitalize()} SKU {sku_code}{cold_tag}\n"
                    f"Test vol={tot_u:,.0f} | zeros={z_pct:.0f}%",
                    fontsize=10.0,
                )
                if col_idx == 0:
                    ax.set_ylabel("SKU Demand (units)")
                ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
                ax.tick_params(axis="x", labelrotation=25)
                if col_idx == 2:
                    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

            fig.suptitle(
                "Forecast Trajectories: Aggregate Q4 Peak and Representative SKUs",
                fontsize=13.2,
                fontweight="bold",
                y=0.98,
            )
            fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.08)
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)

    return output_path


def plot_zero_demand_diagnostics(
    val_by_intermittency: pd.DataFrame,
    test_by_intermittency: pd.DataFrame,
    test_overall: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Figure 5: Exposé Risk #4 — Zero-demand share vs. Masked MAPE and WAPE divergence."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract per-segment zero-demand rates (identical across models within a split)
    val_seg = (
        val_by_intermittency.groupby("intermittency_segment", as_index=False)
        .first()[["intermittency_segment", "zero_demand_rate", "n_obs", "mape_n_obs"]]
    )
    test_seg = (
        test_by_intermittency.groupby("intermittency_segment", as_index=False)
        .first()[["intermittency_segment", "zero_demand_rate", "n_obs", "mape_n_obs"]]
    )

    seg_order = [
        s
        for s in INTERMITTENCY_SEGMENT_ORDER
        if s in set(test_seg["intermittency_segment"].astype(str))
    ]
    val_map = {str(r["intermittency_segment"]): r for _, r in val_seg.iterrows()}
    test_map = {str(r["intermittency_segment"]): r for _, r in test_seg.iterrows()}

    test_overall_zero_pct = float(test_overall.iloc[0]["zero_demand_rate"]) * 100.0

    # Right panel: Masked MAPE vs. WAPE ordered by test RMSE rank
    rank_df = (
        test_overall.sort_values(by=["rank", "model_name"], kind="mergesort")
        .iloc[::-1]
        .reset_index(drop=True)
    )

    with matplotlib.rc_context(_PLOT_RC):
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.0, 6.0))
        try:
            # Left panel: Per-segment zero-demand share (%)
            x = np.arange(len(seg_order), dtype=float)
            w = 0.35
            val_zeros = [
                float(val_map[s]["zero_demand_rate"]) * 100.0 if s in val_map else 0.0
                for s in seg_order
            ]
            test_zeros = [
                float(test_map[s]["zero_demand_rate"]) * 100.0 if s in test_map else 0.0
                for s in seg_order
            ]

            ax_left.bar(
                x - w / 2,
                val_zeros,
                width=w,
                color=PALETTE["classical_val"],
                edgecolor=PALETTE["classical_test"],
                hatch="///",
                label="Validation zero-demand %",
            )
            ax_left.bar(
                x + w / 2,
                test_zeros,
                width=w,
                color=PALETTE["classical_test"],
                edgecolor="#222222",
                linewidth=0.6,
                label="Test (Q4) zero-demand %",
            )
            ax_left.axhline(
                test_overall_zero_pct,
                color="#B22222",
                linestyle="--",
                linewidth=1.3,
                label=f"Test overall zero-demand ({test_overall_zero_pct:.1f}%)",
            )

            max_z = max(max(val_zeros, default=0.0), max(test_zeros, default=0.0), 10.0)
            for idx, s in enumerate(seg_order):
                ax_left.text(
                    x[idx] - w / 2,
                    val_zeros[idx] + max_z * 0.02,
                    f"{val_zeros[idx]:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    color="#444444",
                )
                ax_left.text(
                    x[idx] + w / 2,
                    test_zeros[idx] + max_z * 0.02,
                    f"{test_zeros[idx]:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#111111",
                )

            ax_left.set_xticks(x)
            ax_left.set_xticklabels(seg_order, fontweight="bold")
            ax_left.set_ylim(0.0, min(105.0, max_z * 1.24))
            ax_left.set_ylabel("Zero-Demand Observations Masked from MAPE (%)")
            ax_left.set_title("Zero-Demand Exclusion Share by Intermittency Segment")
            ax_left.grid(axis="x", visible=False)
            ax_left.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

            # Right panel: Masked MAPE (%) vs WAPE (%) across 9 models on test
            y_pos = np.arange(len(rank_df), dtype=float)
            bar_h = 0.36
            mape_vals = rank_df["mape"].fillna(0.0).to_numpy(dtype=float)
            wape_vals = rank_df["wape"].fillna(0.0).to_numpy(dtype=float)

            ax_right.barh(
                y_pos + bar_h / 2,
                mape_vals,
                height=bar_h,
                color=PALETTE["mape_bar"],
                edgecolor="#222222",
                linewidth=0.5,
                label="Masked MAPE (%) — excludes zero-demand rows",
            )
            ax_right.barh(
                y_pos - bar_h / 2,
                wape_vals,
                height=bar_h,
                color=PALETTE["wape_bar"],
                edgecolor="#222222",
                linewidth=0.5,
                label="WAPE (%) — includes all zero-demand errors",
            )

            max_err = float(max(np.max(mape_vals), np.max(wape_vals), 10.0))
            for i in range(len(rank_df)):
                mv = rank_df.iloc[i]["mape"]
                wv = rank_df.iloc[i]["wape"]
                if pd.notna(mv):
                    ax_right.text(
                        float(mv) + max_err * 0.012,
                        y_pos[i] + bar_h / 2,
                        f"{float(mv):.1f}%",
                        va="center",
                        ha="left",
                        fontsize=8.2,
                        color="#882233",
                    )
                if pd.notna(wv):
                    ax_right.text(
                        float(wv) + max_err * 0.012,
                        y_pos[i] - bar_h / 2,
                        f"{float(wv):.1f}%",
                        va="center",
                        ha="left",
                        fontsize=8.3,
                        fontweight="bold",
                        color="#1D3F66",
                    )

            y_labels = [
                f"#{int(r['rank'])} {r['model_name']}"
                for _, r in rank_df.iterrows()
            ]
            ax_right.set_yticks(y_pos)
            ax_right.set_yticklabels(y_labels)
            ax_right.set_xlim(0.0, max_err * 1.20)
            ax_right.set_xlabel("Percentage Error (%, lower is better)")
            ax_right.set_title("Test Masked MAPE vs. WAPE Divergence (Ordered by RMSE Rank)")
            ax_right.grid(axis="y", visible=False)
            ax_right.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.13),
                ncol=1,
                frameon=True,
                facecolor="white",
                framealpha=0.95,
            )

            fig.suptitle(
                "Zero-Demand Diagnostics (Exposé Risk #4): Masked MAPE Exclusion & Metric Divergence",
                fontsize=12.8,
                fontweight="bold",
                y=0.98,
            )
            fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18, wspace=0.28)
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)

    return output_path


# ---------------------------------------------------------------------------
# Pure-Python CSV / Markdown / LaTeX (booktabs) table formatting & builders
# ---------------------------------------------------------------------------


_LATEX_SPECIAL_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters strictly for ``.tex`` output."""
    return "".join(_LATEX_SPECIAL_MAP.get(ch, ch) for ch in str(text))


def _format_cell_value(value: Any, fmt: str | None) -> str:
    if value is None:
        return "--"
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return "--"
        return format(fval, fmt) if fmt else f"{fval:.2f}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        ival = int(value)
        return format(ival, fmt) if fmt else str(ival)
    if pd.isna(value):
        return "--"
    return str(value)


def _assert_no_forbidden_literals(serialized: str, context: str) -> None:
    match = _FORBIDDEN_LITERAL_RE.search(serialized)
    if match is not None:
        raise ValueError(
            f"Forbidden non-finite literal {match.group(0)!r} found in {context}."
        )


def format_markdown_table(
    df: pd.DataFrame,
    *,
    headers: Sequence[str],
    align: Sequence[str],
    formatters: Mapping[str, str] | None = None,
) -> str:
    """Render a clean GFM pipe table without ``tabulate`` and with zero LaTeX escaping."""
    cols = list(df.columns)
    if len(headers) != len(cols) or len(align) != len(cols):
        raise ValueError("headers and align must match the number of DataFrame columns.")
    fmt_map = formatters or {}

    def _md_cell(text: str) -> str:
        return text.replace("|", r"\|").replace("\n", " ")

    rows_str: list[list[str]] = [[_md_cell(h) for h in headers]]
    for _, rec in df.iterrows():
        rows_str.append(
            [_md_cell(_format_cell_value(rec[c], fmt_map.get(c))) for c in cols]
        )

    widths = [
        max(len(r[j]) for r in rows_str)
        for j in range(len(cols))
    ]
    widths = [max(w, 3) for w in widths]

    def _pad(val: str, width: int, al: str) -> str:
        if al == "r":
            return val.rjust(width)
        if al == "c":
            return val.center(width)
        return val.ljust(width)

    header_line = "| " + " | ".join(
        _pad(rows_str[0][j], widths[j], align[j]) for j in range(len(cols))
    ) + " |"

    sep_cells: list[str] = []
    for j, al in enumerate(align):
        dashes = "-" * max(widths[j] - 1, 2)
        if al == "r":
            sep_cells.append(dashes + ":")
        elif al == "c":
            sep_cells.append(":" + "-" * max(widths[j] - 2, 1) + ":")
        else:
            sep_cells.append(":" + dashes)
    sep_line = "| " + " | ".join(sep_cells) + " |"

    data_lines = [
        "| "
        + " | ".join(_pad(r[j], widths[j], align[j]) for j in range(len(cols)))
        + " |"
        for r in rows_str[1:]
    ]

    output = "\n".join([header_line, sep_line, *data_lines]) + "\n"
    _assert_no_forbidden_literals(output, "Markdown table")
    return output


def format_latex_table(
    df: pd.DataFrame,
    *,
    headers: Sequence[str],
    align: Sequence[str],
    caption: str,
    label: str,
    formatters: Mapping[str, str] | None = None,
) -> str:
    """Render a publication-ready ``booktabs`` LaTeX table without ``jinja2``."""
    cols = list(df.columns)
    if len(headers) != len(cols) or len(align) != len(cols):
        raise ValueError("headers and align must match the number of DataFrame columns.")
    fmt_map = formatters or {}
    col_spec = "".join(align)

    lines: list[str] = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(escape_latex(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for _, rec in df.iterrows():
        cells = [
            escape_latex(_format_cell_value(rec[c], fmt_map.get(c)))
            for c in cols
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    output = "\n".join(lines) + "\n"
    _assert_no_forbidden_literals(output, f"LaTeX table ({label})")
    return output


def export_table_bundle(
    df: pd.DataFrame,
    tables_dir: Path,
    stem: str,
    *,
    headers: Sequence[str],
    align: Sequence[str],
    caption: str,
    label: str,
    formatters: Mapping[str, str] | None = None,
) -> dict[str, Path]:
    """Export a table DataFrame to ``.csv``, ``.md``, and ``.tex`` with strict validation."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Reject infinite values upfront; represent missing/NaN cleanly
    csv_df = df.copy()
    for col in csv_df.columns:
        if pd.api.types.is_numeric_dtype(csv_df[col]):
            arr = csv_df[col].to_numpy(dtype=float, na_value=np.nan)
            if np.any(np.isinf(arr)):
                raise ValueError(f"Table '{stem}' column '{col}' contains non-finite infinity.")

    csv_path = tables_dir / f"{stem}.csv"
    md_path = tables_dir / f"{stem}.md"
    tex_path = tables_dir / f"{stem}.tex"

    csv_text = csv_df.to_csv(index=False, na_rep="")
    _assert_no_forbidden_literals(csv_text, f"CSV table ({stem})")
    csv_path.write_text(csv_text, encoding="utf-8")

    md_text = format_markdown_table(
        df, headers=headers, align=align, formatters=formatters
    )
    md_path.write_text(md_text, encoding="utf-8")

    tex_text = format_latex_table(
        df,
        headers=headers,
        align=align,
        caption=caption,
        label=label,
        formatters=formatters,
    )
    tex_path.write_text(tex_text, encoding="utf-8")

    return {"csv": csv_path, "md": md_path, "tex": tex_path}


def build_table1_overall_leaderboard(
    val_overall: pd.DataFrame,
    test_overall: pd.DataFrame,
) -> pd.DataFrame:
    """Build Table 1: Overall val vs. test leaderboard across all 9 models."""
    val_sub = val_overall[["model_name", "rmse", "mae", "wape", "mape"]].rename(
        columns={
            "rmse": "val_rmse",
            "mae": "val_mae",
            "wape": "val_wape_pct",
            "mape": "val_mape_pct",
        }
    )
    test_sub = test_overall[
        ["rank", "model_name", "rmse", "mae", "wape", "mape"]
    ].rename(
        columns={
            "rank": "test_rank",
            "rmse": "test_rmse",
            "mae": "test_mae",
            "wape": "test_wape_pct",
            "mape": "test_mape_pct",
        }
    )
    merged = (
        test_sub.merge(val_sub, on="model_name", how="inner", validate="one_to_one")
        .sort_values(by=["test_rank", "model_name"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    merged.insert(
        2,
        "model_family",
        merged["model_name"].map(lambda m: MODEL_FAMILY_LABELS.get(str(m), "Other")),
    )
    return merged[
        [
            "test_rank",
            "model_name",
            "model_family",
            "val_rmse",
            "val_mae",
            "val_wape_pct",
            "val_mape_pct",
            "test_rmse",
            "test_mae",
            "test_wape_pct",
            "test_mape_pct",
        ]
    ]


def build_table2_segment_comparison(
    test_by_abc: pd.DataFrame,
    test_by_intermittency: pd.DataFrame,
) -> pd.DataFrame:
    """Build Table 2: Test-set segment performance across ABC and intermittency tiers."""
    rows: list[dict[str, Any]] = []

    for scheme, seg_df, seg_col, order in (
        ("ABC", test_by_abc, "abc_segment", ABC_SEGMENT_ORDER),
        ("Intermittency", test_by_intermittency, "intermittency_segment", INTERMITTENCY_SEGMENT_ORDER),
    ):
        available = set(seg_df[seg_col].astype(str))
        for seg in order:
            if seg not in available:
                continue
            sub = seg_df[seg_df[seg_col].astype(str) == seg].sort_values(
                by=["rank", "model_name"], kind="mergesort"
            )
            best_row = sub.iloc[0]
            by_m = {str(r["model_name"]): r for _, r in sub.iterrows()}

            ma_rmse = float(by_m["moving_average"]["rmse"]) if "moving_average" in by_m else math.nan
            tw_rmse = float(by_m["lgbm_tweedie"]["rmse"]) if "lgbm_tweedie" in by_m else math.nan
            l1_rmse = float(by_m["lgbm_l1"]["rmse"]) if "lgbm_l1" in by_m else math.nan
            l2_rmse = float(by_m["lgbm_l2"]["rmse"]) if "lgbm_l2" in by_m else math.nan

            valid_wapes = sub["wape"].dropna()
            best_wape = float(valid_wapes.min()) if not valid_wapes.empty else math.nan

            delta_pct = (
                ((tw_rmse - ma_rmse) / ma_rmse) * 100.0
                if (not math.isnan(ma_rmse) and not math.isnan(tw_rmse) and ma_rmse > 0.0)
                else math.nan
            )

            rows.append(
                {
                    "segment_scheme": scheme,
                    "segment": seg,
                    "n_obs": int(best_row["n_obs"]),
                    "zero_demand_pct": float(best_row["zero_demand_rate"]) * 100.0,
                    "best_model_rmse": str(best_row["model_name"]),
                    "best_rmse": float(best_row["rmse"]),
                    "moving_average_rmse": ma_rmse,
                    "lgbm_tweedie_rmse": tw_rmse,
                    "lgbm_l1_rmse": l1_rmse,
                    "lgbm_l2_rmse": l2_rmse,
                    "best_wape_pct": best_wape,
                    "tweedie_vs_ma_rmse_pct": delta_pct,
                }
            )

    return pd.DataFrame(rows)


def build_table3_dataset_and_risk_summary(
    artifacts: LoadedReportingArtifacts,
) -> pd.DataFrame:
    """Build Table 3: Cleaning stats, split summaries, distinct cold-start counts, and risk audit."""
    cs = artifacts.cleaning_summary
    rules = cs.get("rows_removed_by_rule", {})
    anom = cs.get("anomaly_report", {})

    train_skus = set(artifacts.train_df["stock_code"].astype(str).unique())
    val_skus = set(artifacts.val_df["stock_code"].astype(str).unique())
    test_skus = set(artifacts.test_df["stock_code"].astype(str).unique())

    val_unseen_train = len(val_skus - train_skus)
    test_unseen_train = len(test_skus - train_skus)
    test_seen_val_only = len((test_skus & val_skus) - train_skus)
    test_unseen_train_val = len(test_skus - (train_skus | val_skus))

    rows: list[dict[str, str]] = [
        {
            "category": "Data Cleaning",
            "metric": "Raw transaction rows",
            "value": f"{int(cs['raw_rows']):,}",
            "notes": "Concatenated 2009-2010 and 2010-2011 workbook sheets",
        },
        {
            "category": "Data Cleaning",
            "metric": "Exact duplicate rows removed",
            "value": f"{int(rules.get('exact_duplicates_removed', 0)):,}",
            "notes": "Includes December 2010 inter-sheet overlap",
        },
        {
            "category": "Data Cleaning",
            "metric": "Cancelled invoices removed",
            "value": f"{int(rules.get('cancelled_invoices_removed', 0)):,}",
            "notes": "Invoices prefixed with C/c",
        },
        {
            "category": "Data Cleaning",
            "metric": "Invalid quantity / price rows removed",
            "value": (
                f"{int(rules.get('non_positive_quantity_removed', 0)) + int(rules.get('non_positive_price_removed', 0)):,}"
            ),
            "notes": (
                f"Quantity <= 0: {int(rules.get('non_positive_quantity_removed', 0)):,}; "
                f"Price <= 0: {int(rules.get('non_positive_price_removed', 0)):,}"
            ),
        },
        {
            "category": "Data Cleaning",
            "metric": "Non-merchandise rows removed",
            "value": f"{int(rules.get('non_merchandise_removed', 0)):,}",
            "notes": f"{len(cs.get('excluded_non_merchandise_codes', []))} service/fee stock codes excluded",
        },
        {
            "category": "Data Cleaning",
            "metric": "Cleaned merchandise rows retained",
            "value": f"{int(cs['cleaned_rows']):,}",
            "notes": (
                f"Unique SKUs: {int(cs['unique_skus']):,}; "
                f"missing Customer ID retained: {int(cs.get('missing_customer_id_retained', 0)):,}"
            ),
        },
        {
            "category": "Data Cleaning",
            "metric": "Flagged extreme anomalies",
            "value": f"{int(anom.get('detected_total', 0)):,}",
            "notes": (
                f"Action={anom.get('action', 'flag')}, removed={int(anom.get('removed', 0)):,} "
                f"(quantity > {anom.get('max_quantity', 10000):,.0f})"
            ),
        },
    ]

    for split_label, df in (
        ("Train split", artifacts.train_df),
        ("Validation split", artifacts.val_df),
        ("Test split (Q4 holdout)", artifacts.test_df),
    ):
        n_rows = len(df)
        n_skus = int(df["stock_code"].nunique())
        n_periods = int(df["date"].nunique())
        z_rate = float((df["total_quantity"] == 0).mean()) * 100.0 if n_rows else 0.0
        tot_qty = float(df["total_quantity"].sum())
        d_min = pd.Timestamp(df["date"].min()).strftime("%Y-%m-%d")
        d_max = pd.Timestamp(df["date"].max()).strftime("%Y-%m-%d")
        rows.append(
            {
                "category": f"Split ({artifacts.granularity})",
                "metric": split_label,
                "value": f"{n_rows:,} rows | {n_skus:,} SKUs",
                "notes": (
                    f"{d_min} to {d_max} ({n_periods} periods); "
                    f"zero-demand={z_rate:.2f}%; total demand={tot_qty:,.0f}"
                ),
            }
        )

    # Guardrail #2: Explicitly separate train-unseen segment membership vs train+val fit-time cold-start
    rows.extend(
        [
            {
                "category": "Cold-Start & Segments",
                "metric": "Val SKUs unseen in train (val cold-start)",
                "value": f"{val_unseen_train:,}",
                "notes": "Absent from train fit; assigned to train-derived unseen segment",
            },
            {
                "category": "Cold-Start & Segments",
                "metric": "Test SKUs unseen in train (evaluation unseen segment)",
                "value": f"{test_unseen_train:,}",
                "notes": (
                    f"Train-only segment membership per evaluation spec "
                    f"({test_seen_val_only:,} first seen in val + {test_unseen_train_val:,} true cold-start)"
                ),
            },
            {
                "category": "Cold-Start & Segments",
                "metric": "Test SKUs unseen in train + val (train_val fit-time true cold-start)",
                "value": f"{test_unseen_train_val:,}",
                "notes": (
                    "True zero-history SKUs at train_val refit time; "
                    "classical baselines predict 0.0 while LightGBM maps to __UNSEEN__"
                ),
            },
        ]
    )

    # Fallback, clipping, and convergence warning diagnostics from test metadata
    b_test_models = artifacts.test_baseline_metadata.get("models", {})
    a_test_models = artifacts.test_advanced_metadata.get("models", {})

    b_fallbacks = sum(int(m.get("fallback_sku_count", 0)) for m in b_test_models.values())
    b_clipped = sum(
        int(m.get("clipped_negative_prediction_count", 0)) for m in b_test_models.values()
    )
    b_conv = sum(int(m.get("convergence_warning_count", 0)) for m in b_test_models.values())
    a_clipped = sum(
        int(m.get("clipped_negative_prediction_count", 0)) for m in a_test_models.values()
    )

    b_clip_detail = ", ".join(
        f"{name}={int(b_test_models[name].get('clipped_negative_prediction_count', 0)):,}"
        for name in CLASSICAL_MODELS
        if name in b_test_models
        and int(b_test_models[name].get("clipped_negative_prediction_count", 0)) > 0
    ) or "none"
    a_clip_detail = ", ".join(
        f"{name}={int(a_test_models[name].get('clipped_negative_prediction_count', 0)):,}"
        for name in ADVANCED_MODELS
        if name in a_test_models
    ) or "none"

    rows.extend(
        [
            {
                "category": "Model Risk Audit (Test)",
                "metric": "Classical short-history / numerical fallbacks",
                "value": f"{b_fallbacks:,} SKU-model pairs",
                "notes": f"Across {len(b_test_models)} classical models on train_val refit; convergence warnings={b_conv:,}",
            },
            {
                "category": "Model Risk Audit (Test)",
                "metric": "Classical negative predictions clipped to 0.0",
                "value": f"{b_clipped:,} points",
                "notes": f"Breakdown: {b_clip_detail}",
            },
            {
                "category": "Model Risk Audit (Test)",
                "metric": "Global LightGBM negative predictions clipped to 0.0",
                "value": f"{a_clipped:,} points",
                "notes": f"Breakdown: {a_clip_detail}",
            },
        ]
    )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Artifact-grounded Markdown summary & strict RFC 8259 manifest
# ---------------------------------------------------------------------------


def generate_report_summary(
    artifacts: LoadedReportingArtifacts,
    table1: pd.DataFrame,
    table2: pd.DataFrame,
    table3: pd.DataFrame,
    representative_skus: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Synthesize an artifact-grounded ``report_summary.md`` with zero hardcoded values."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t1_by_model = {str(r["model_name"]): r for _, r in table1.iterrows()}
    best_test = table1.iloc[0]
    best_val_row = table1.sort_values(by=["val_rmse", "model_name"], kind="mergesort").iloc[0]
    best_test_wape = table1.sort_values(by=["test_wape_pct", "model_name"], kind="mergesort").iloc[0]
    best_test_mae = table1.sort_values(by=["test_mae", "model_name"], kind="mergesort").iloc[0]

    best_classical_test = table1[table1["model_family"] == "Classical"].iloc[0]
    tw_row = t1_by_model["lgbm_tweedie"]
    l1_row = t1_by_model["lgbm_l1"]
    l2_row = t1_by_model["lgbm_l2"]
    naive_row = t1_by_model["naive"]
    ma_row = t1_by_model["moving_average"]

    # Segment rows
    t2_abc = {
        str(r["segment"]): r
        for _, r in table2[table2["segment_scheme"] == "ABC"].iterrows()
    }
    t2_int = {
        str(r["segment"]): r
        for _, r in table2[table2["segment_scheme"] == "Intermittency"].iterrows()
    }

    # Feature importance top 5 for Tweedie & L1 on test refit
    fi_test = artifacts.test_feature_importance
    tw_top5 = (
        fi_test[fi_test["model_name"] == "lgbm_tweedie"]
        .sort_values("rank_by_gain")
        .head(5)
    )
    l1_top5 = (
        fi_test[fi_test["model_name"] == "lgbm_l1"]
        .sort_values("rank_by_gain")
        .head(5)
    )

    def _fmt_top_features(df: pd.DataFrame) -> str:
        return ", ".join(
            f"`{r['feature']}` ({float(r['importance_gain_share']) * 100.0:.1f}%)"
            for _, r in df.iterrows()
        )

    # Distinct cold-start counts (Guardrail #2)
    train_skus = set(artifacts.train_df["stock_code"].astype(str).unique())
    val_skus = set(artifacts.val_df["stock_code"].astype(str).unique())
    test_skus = set(artifacts.test_df["stock_code"].astype(str).unique())
    val_unseen_train = len(val_skus - train_skus)
    test_unseen_train = len(test_skus - train_skus)
    test_seen_val_only = len((test_skus & val_skus) - train_skus)
    test_unseen_train_val = len(test_skus - (train_skus | val_skus))

    val_zero_pct = float(artifacts.val_combined.overall.iloc[0]["zero_demand_rate"]) * 100.0
    test_zero_pct = float(artifacts.test_combined.overall.iloc[0]["zero_demand_rate"]) * 100.0
    val_total_demand = float(artifacts.val_combined.overall.iloc[0]["total_actual_demand"])
    test_total_demand = float(artifacts.test_combined.overall.iloc[0]["total_actual_demand"])
    q4_surge_pct = (
        ((test_total_demand - val_total_demand) / val_total_demand) * 100.0
        if val_total_demand > 0
        else 0.0
    )

    cs = artifacts.cleaning_summary
    locked = artifacts.locked_params

    # Masked MAPE ranks on test for Risk #4 analysis
    mape_ranked = table1.sort_values(by=["test_mape_pct", "model_name"], kind="mergesort").reset_index(drop=True)
    naive_mape_rank = int(mape_ranked[mape_ranked["model_name"] == "naive"].index[0]) + 1

    lines: list[str] = [
        f"# Retail Demand Forecasting — Empirical Evaluation Report ({artifacts.granularity.capitalize()})",
        "",
        "## 1. Executive Summary & Experimental Protocol",
        "",
        f"- **Dataset & Cleaning Audit**: From `{int(cs['raw_rows']):,}` raw transaction rows in `online_retail_II.xlsx`, "
        f"`{int(cs['total_rows_removed']):,}` invalid/duplicate/non-merchandise rows were removed, retaining "
        f"`{int(cs['cleaned_rows']):,}` merchandise rows across `{int(cs['unique_skus']):,}` unique SKUs "
        f"(`{int(cs.get('missing_customer_id_retained', 0)):,}` guest-checkout rows retained; "
        f"`{int(cs.get('anomaly_report', {}).get('detected_total', 0)):,}` extreme quantity anomalies flagged without target leakage).",
        f"- **Zero-Leakage Locked Test Protocol**: All hyperparameters were locked strictly from `train -> val` "
        f"(`moving_average` window `k = {locked.ma_window}`, `seasonal_periods = {locked.seasonal_periods}`, "
        f"`lgbm_tweedie` `tweedie_variance_power = {locked.advanced_hyperparameters['lgbm_tweedie'].get('tweedie_variance_power')}`, "
        f"`random_state = {locked.random_state}`). Final evaluation refit all `9` models on `train + val` (`test_fit_mode = train_val`) "
        f"with **zero test-set tuning**, evaluated against train-only SKU segments (`segment_fit_split = train`), "
        f"and verified exact 9-model `(stock_code, date)` and `y_true` alignment (`alignment_verified = true`).",
        f"- **Q4 Holiday Demand Shift**: Total demand rose from `{val_total_demand:,.0f}` units in `val` "
        f"(`{len(artifacts.val_df):,}` rows, `{val_zero_pct:.2f}%` zero-demand) to `{test_total_demand:,.0f}` units in `test` "
        f"(`{len(artifacts.test_df):,}` rows, `{test_zero_pct:.2f}%` zero-demand; `{q4_surge_pct:+.1f}%` volume surge).",
        "",
        "## 2. Overall Leaderboard (`val` vs. `test`)",
        "",
        f"- **Best Validation RMSE**: `{best_val_row['model_name']}` (`RMSE = {float(best_val_row['val_rmse']):.2f}`, "
        f"`MAE = {float(best_val_row['val_mae']):.2f}`, `WAPE = {float(best_val_row['val_wape_pct']):.2f}%`, "
        f"`Masked MAPE = {float(best_val_row['val_mape_pct']):.2f}%`).",
        f"- **Best Test RMSE**: `{best_test['model_name']}` (`RMSE = {float(best_test['test_rmse']):.2f}`, "
        f"`MAE = {float(best_test['test_mae']):.2f}`, `WAPE = {float(best_test['test_wape_pct']):.2f}%`, "
        f"`Masked MAPE = {float(best_test['test_mape_pct']):.2f}%`).",
        f"- **Best Test MAE & WAPE**: `{best_test_mae['model_name']}` achieved the lowest test `MAE = {float(best_test_mae['test_mae']):.2f}` "
        f"and `{best_test_wape['model_name']}` achieved the lowest test `WAPE = {float(best_test_wape['test_wape_pct']):.2f}%`.",
        f"- **Top Classical Baseline on Test**: `{best_classical_test['model_name']}` (`test_rank = #{int(best_classical_test['test_rank'])}`, "
        f"`RMSE = {float(best_classical_test['test_rmse']):.2f}`, `WAPE = {float(best_classical_test['test_wape_pct']):.2f}%`).",
        f"- **Global LightGBM Objective Comparison on Test**: "
        f"`lgbm_tweedie` (`RMSE = {float(tw_row['test_rmse']):.2f}`, `WAPE = {float(tw_row['test_wape_pct']):.2f}%`), "
        f"`lgbm_l1` (`RMSE = {float(l1_row['test_rmse']):.2f}`, `WAPE = {float(l1_row['test_wape_pct']):.2f}%`), "
        f"`lgbm_l2` (`RMSE = {float(l2_row['test_rmse']):.2f}`, `WAPE = {float(l2_row['test_wape_pct']):.2f}%`), "
        f"versus `moving_average` (`RMSE = {float(ma_row['test_rmse']):.2f}`, `WAPE = {float(ma_row['test_wape_pct']):.2f}%`).",
        "",
        "## 3. Segment Performance & Cold-Start Analysis (`test`)",
        "",
        f"- **Distinct Cold-Start Accounting**: In `val`, `{val_unseen_train:,}` SKUs were unseen in `train`. "
        f"In `test`, **`{test_unseen_train:,}` SKUs belong to the train-derived `unseen` evaluation segment** "
        f"(comprising `{test_seen_val_only:,}` SKUs first introduced in `val` that have history during `train_val` refit, "
        f"plus **`{test_unseen_train_val:,}` true `train_val` fit-time cold-start SKUs** with zero prior observations in `train + val`).",
    ]

    if "A" in t2_abc and "B" in t2_abc and "C" in t2_abc:
        lines.append(
            f"- **ABC Volume Segments (Test)**: "
            f"`A` best=`{t2_abc['A']['best_model_rmse']}` (`RMSE = {float(t2_abc['A']['best_rmse']):.2f}`, `moving_average = {float(t2_abc['A']['moving_average_rmse']):.2f}`, `lgbm_tweedie = {float(t2_abc['A']['lgbm_tweedie_rmse']):.2f}`); "
            f"`B` best=`{t2_abc['B']['best_model_rmse']}` (`RMSE = {float(t2_abc['B']['best_rmse']):.2f}`, `lgbm_tweedie = {float(t2_abc['B']['lgbm_tweedie_rmse']):.2f}`); "
            f"`C` best=`{t2_abc['C']['best_model_rmse']}` (`RMSE = {float(t2_abc['C']['best_rmse']):.2f}`, `lgbm_tweedie = {float(t2_abc['C']['lgbm_tweedie_rmse']):.2f}`)."
        )
    if "unseen" in t2_abc:
        u = t2_abc["unseen"]
        lines.append(
            f"- **Train-Unseen Evaluation Segment (`unseen`, `{int(u['n_obs']):,}` rows)**: "
            f"Best model is `{u['best_model_rmse']}` (`RMSE = {float(u['best_rmse']):.2f}`), with "
            f"`lgbm_tweedie` `RMSE = {float(u['lgbm_tweedie_rmse']):.2f}`, `lgbm_l1` `RMSE = {float(u['lgbm_l1_rmse']):.2f}`, "
            f"and `moving_average` `RMSE = {float(u['moving_average_rmse']):.2f}` "
            f"(`lgbm_tweedie` vs. `moving_average`: `{float(u['tweedie_vs_ma_rmse_pct']):+.2f}%` RMSE)."
        )
    if "intermittent" in t2_int and "smooth" in t2_int and "moderate" in t2_int:
        lines.append(
            f"- **Intermittency Segments & Heavy-Tail Sensitivity (Test)**: "
            f"`smooth` (`{float(t2_int['smooth']['zero_demand_pct']):.1f}%` zeros): best=`{t2_int['smooth']['best_model_rmse']}` (`RMSE = {float(t2_int['smooth']['best_rmse']):.2f}`); "
            f"`moderate` (`{float(t2_int['moderate']['zero_demand_pct']):.1f}%` zeros): best=`{t2_int['moderate']['best_model_rmse']}` (`RMSE = {float(t2_int['moderate']['best_rmse']):.2f}`); "
            f"`intermittent` (`{float(t2_int['intermittent']['zero_demand_pct']):.1f}%` zeros): best=`{t2_int['intermittent']['best_model_rmse']}` (`RMSE = {float(t2_int['intermittent']['best_rmse']):.2f}`, "
            f"while `lgbm_l2` reaches `RMSE = {float(t2_int['intermittent']['lgbm_l2_rmse']):.2f}`)."
        )

    lines.extend(
        [
            "",
            "## 4. Global LightGBM Feature Importance (`train_val` Refit)",
            "",
            f"- **`lgbm_tweedie` Top-5 by Gain Share**: {_fmt_top_features(tw_top5)}.",
            f"- **`lgbm_l1` Top-5 by Gain Share**: {_fmt_top_features(l1_top5)}.",
            "",
            "## 5. Zero-Demand & Exposé Risk #4 Metric Divergence Diagnostics",
            "",
            f"- Across the locked `test` split, `{test_zero_pct:.2f}%` of observations have zero demand and are excluded from `Masked MAPE` "
            f"(rising to `{float(t2_int['intermittent']['zero_demand_pct']):.2f}%` in the `intermittent` segment)."
            if "intermittent" in t2_int
            else f"- Across the locked `test` split, `{test_zero_pct:.2f}%` of observations have zero demand and are excluded from `Masked MAPE`.",
            f"- **`naive` Metric Divergence**: On `test`, `naive` ranks `#{naive_mape_rank}` on `Masked MAPE` "
            f"(`{float(naive_row['test_mape_pct']):.2f}%`) while ranking `#{int(naive_row['test_rank'])}` on `RMSE` "
            f"(`{float(naive_row['test_rmse']):.2f}`) and recording `WAPE = {float(naive_row['test_wape_pct']):.2f}%`, "
            f"demonstrating why scale-aware `WAPE` and `RMSE` must accompany `Masked MAPE`.",
            "",
            "## 6. Deterministically Selected Representative SKUs (`fig4`)",
            "",
        ]
    )

    for seg in ("smooth", "intermittent", "unseen"):
        if seg in representative_skus:
            r = representative_skus[seg]
            cold_note = (
                "true train+val cold-start"
                if r.get("true_train_val_cold_start")
                else ("seen in val only" if (not r["in_train"] and r["in_val"]) else "seen in train")
            )
            lines.append(
                f"- **`{seg}`**: `stock_code = {r['stock_code']}` (`{cold_note}`, "
                f"`{r['test_n_obs']}` test periods, total test volume `{r['test_total_quantity']:,.0f}` units, "
                f"test zero-demand rate `{r['test_zero_rate'] * 100.0:.1f}%`)."
            )

    lines.extend(
        [
            "",
            "## 7. Generated Artifacts",
            "",
            "- **Figures (`figures/`)**: `fig1_model_comparison.png`, `fig2_segment_performance.png`, "
            "`fig3_feature_importance.png`, `fig4_forecast_trajectories.png`, `fig5_zero_demand_diagnostics.png`.",
            "- **Tables (`tables/`)**: `table1_overall_leaderboard.{csv,md,tex}`, "
            "`table2_segment_comparison.{csv,md,tex}`, `table3_dataset_and_risk_summary.{csv,md,tex}`.",
            "- **Audit Manifest**: `report_manifest.json` (strict RFC 8259 JSON with SHA-256 checksums and locked hyperparameters).",
            "",
        ]
    )

    summary_text = "\n".join(lines)
    _assert_no_forbidden_literals(summary_text, "report_summary.md")
    output_path.write_text(summary_text, encoding="utf-8")
    return output_path


def write_report_manifest(
    *,
    artifacts: LoadedReportingArtifacts,
    figures: Mapping[str, Path],
    tables: Mapping[str, Mapping[str, Path]],
    table_row_counts: Mapping[str, int],
    summary_path: Path,
    representative_skus: Mapping[str, Mapping[str, Any]],
    dpi: int,
    total_runtime_seconds: float,
    output_path: Path,
) -> dict[str, Any]:
    """Write strict RFC 8259 ``report_manifest.json`` with SHA-256 hashes of all inputs/outputs."""
    input_entries: list[dict[str, Any]] = []
    seen_inputs: set[Path] = set()
    for path in artifacts.input_artifact_paths:
        resolved = path.resolve()
        if resolved in seen_inputs:
            continue
        seen_inputs.add(resolved)
        input_entries.append(
            {
                "path": str(path),
                "size_bytes": int(path.stat().st_size),
                "sha256": compute_file_sha256(path),
            }
        )

    figure_entries: dict[str, dict[str, Any]] = {}
    for key, path in sorted(figures.items()):
        figure_entries[key] = {
            "path": str(path),
            "dpi": int(dpi),
            "size_bytes": int(path.stat().st_size),
            "sha256": compute_file_sha256(path),
        }

    table_entries: dict[str, dict[str, Any]] = {}
    for stem, fmt_paths in sorted(tables.items()):
        table_entries[stem] = {
            "row_count": int(table_row_counts[stem]),
            "files": {
                ext: {
                    "path": str(path),
                    "size_bytes": int(path.stat().st_size),
                    "sha256": compute_file_sha256(path),
                }
                for ext, path in sorted(fmt_paths.items())
            },
        }

    manifest: dict[str, Any] = {
        "granularity": artifacts.granularity,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(float(total_runtime_seconds), 4),
        "dpi": int(dpi),
        "matplotlib_backend": str(matplotlib.get_backend()),
        "test_eval_executed": bool(artifacts.test_eval_executed),
        "test_fit_mode": "train_val",
        "segment_fit_split": "train",
        "alignment_verified": bool(artifacts.alignment_verified),
        "models": list(ALL_MODELS),
        "locked_hyperparameters": artifacts.locked_params.to_dict(),
        "selected_representative_skus": {
            k: dict(v) for k, v in representative_skus.items()
        },
        "summary": {
            "path": str(summary_path),
            "size_bytes": int(summary_path.stat().st_size),
            "sha256": compute_file_sha256(summary_path),
        },
        "figures": figure_entries,
        "tables": table_entries,
        "input_artifacts": input_entries,
    }
    _write_strict_json(output_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# End-to-end reporting orchestrator & CLI
# ---------------------------------------------------------------------------


def run_reporting_pipeline(config: ReportingConfig | None = None) -> ReportingResult:
    """Execute the full locked reporting pipeline: verify/run test, figures, tables, summary, manifest."""
    cfg = config if config is not None else ReportingConfig()
    t0 = time.perf_counter()

    artifacts = load_and_verify_artifacts(cfg)

    output_dir = Path(cfg.output_dir)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    representative_skus = select_representative_skus(
        artifacts.train_df,
        artifacts.val_df,
        artifacts.test_df,
        sku_segments=artifacts.sku_segments,
    )

    val_overall = artifacts.val_combined.overall
    test_overall = artifacts.test_combined.overall
    test_by_abc = artifacts.test_combined.by_segment["abc_segment"]
    test_by_inter = artifacts.test_combined.by_segment["intermittency_segment"]
    val_by_inter = artifacts.val_combined.by_segment["intermittency_segment"]

    # 1. Generate all 5 publication-ready figures
    figures: dict[str, Path] = {
        "fig1_model_comparison": plot_model_comparison(
            val_overall,
            test_overall,
            figures_dir / "fig1_model_comparison.png",
            dpi=cfg.dpi,
        ),
        "fig2_segment_performance": plot_segment_performance(
            test_overall,
            test_by_abc,
            test_by_inter,
            figures_dir / "fig2_segment_performance.png",
            dpi=cfg.dpi,
        ),
        "fig3_feature_importance": plot_feature_importance(
            artifacts.test_feature_importance,
            figures_dir / "fig3_feature_importance.png",
            dpi=cfg.dpi,
        ),
        "fig4_forecast_trajectories": plot_forecast_trajectories(
            artifacts.train_df,
            artifacts.val_df,
            artifacts.test_df,
            artifacts.val_forecasts,
            artifacts.test_forecasts,
            representative_skus,
            figures_dir / "fig4_forecast_trajectories.png",
            dpi=cfg.dpi,
        ),
        "fig5_zero_demand_diagnostics": plot_zero_demand_diagnostics(
            val_by_inter,
            test_by_inter,
            test_overall,
            figures_dir / "fig5_zero_demand_diagnostics.png",
            dpi=cfg.dpi,
        ),
    }

    # 2. Build and export all 3 summary table bundles (CSV, Markdown, LaTeX)
    table1 = build_table1_overall_leaderboard(val_overall, test_overall)
    table2 = build_table2_segment_comparison(test_by_abc, test_by_inter)
    table3 = build_table3_dataset_and_risk_summary(artifacts)

    tables: dict[str, dict[str, Path]] = {
        "table1_overall_leaderboard": export_table_bundle(
            table1,
            tables_dir,
            "table1_overall_leaderboard",
            headers=[
                "Rank",
                "Model",
                "Family",
                "Val RMSE",
                "Val MAE",
                "Val WAPE (%)",
                "Val MAPE (%)",
                "Test RMSE",
                "Test MAE",
                "Test WAPE (%)",
                "Test MAPE (%)",
            ],
            align=["r", "l", "l", "r", "r", "r", "r", "r", "r", "r", "r"],
            caption=(
                f"Overall {cfg.granularity} forecasting leaderboard across validation and locked Q4 test splits "
                "(ordered by Test RMSE)."
            ),
            label="tab:overall_leaderboard",
            formatters={
                "test_rank": "d",
                "val_rmse": ",.2f",
                "val_mae": ",.2f",
                "val_wape_pct": ".2f",
                "val_mape_pct": ".2f",
                "test_rmse": ",.2f",
                "test_mae": ",.2f",
                "test_wape_pct": ".2f",
                "test_mape_pct": ".2f",
            },
        ),
        "table2_segment_comparison": export_table_bundle(
            table2,
            tables_dir,
            "table2_segment_comparison",
            headers=[
                "Scheme",
                "Segment",
                "Obs",
                "Zero (%)",
                "Best Model",
                "Best RMSE",
                "MA RMSE",
                "Tweedie RMSE",
                "L1 RMSE",
                "L2 RMSE",
                "Best WAPE (%)",
                "Tweedie vs MA (%)",
            ],
            align=["l", "l", "r", "r", "l", "r", "r", "r", "r", "r", "r", "r"],
            caption=(
                f"Test-set ({cfg.granularity}) segment performance across train-derived ABC and intermittency tiers."
            ),
            label="tab:segment_comparison",
            formatters={
                "n_obs": ",d",
                "zero_demand_pct": ".2f",
                "best_rmse": ",.2f",
                "moving_average_rmse": ",.2f",
                "lgbm_tweedie_rmse": ",.2f",
                "lgbm_l1_rmse": ",.2f",
                "lgbm_l2_rmse": ",.2f",
                "best_wape_pct": ".2f",
                "tweedie_vs_ma_rmse_pct": "+.2f",
            },
        ),
        "table3_dataset_and_risk_summary": export_table_bundle(
            table3,
            tables_dir,
            "table3_dataset_and_risk_summary",
            headers=["Category", "Metric", "Value", "Notes"],
            align=["l", "l", "l", "l"],
            caption=(
                f"Dataset cleaning, chronological split structure ({cfg.granularity}), cold-start counts, "
                "and model fallback/clipping audit summary."
            ),
            label="tab:dataset_risk_summary",
        ),
    }

    # 3. Synthesize artifact-grounded report_summary.md
    summary_path = generate_report_summary(
        artifacts,
        table1,
        table2,
        table3,
        representative_skus,
        output_dir / "report_summary.md",
    )

    # 4. Write strict RFC 8259 manifest with SHA-256 checksums
    total_runtime = time.perf_counter() - t0
    manifest_path = output_dir / "report_manifest.json"
    manifest = write_report_manifest(
        artifacts=artifacts,
        figures=figures,
        tables=tables,
        table_row_counts={
            "table1_overall_leaderboard": len(table1),
            "table2_segment_comparison": len(table2),
            "table3_dataset_and_risk_summary": len(table3),
        },
        summary_path=summary_path,
        representative_skus=representative_skus,
        dpi=cfg.dpi,
        total_runtime_seconds=total_runtime,
        output_path=manifest_path,
    )

    return ReportingResult(
        granularity=cfg.granularity,
        output_dir=output_dir,
        figures=figures,
        tables=tables,
        summary_path=summary_path,
        manifest_path=manifest_path,
        selected_representative_skus=representative_skus,
        val_overall=val_overall,
        test_overall=test_overall,
        test_eval_executed=artifacts.test_eval_executed,
        alignment_verified=artifacts.alignment_verified,
        total_runtime_seconds=total_runtime,
        manifest=manifest,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python -m src.reporting``."""
    parser = argparse.ArgumentParser(
        description=(
            "Run locked final test-set evaluation (optional) and generate publication-ready "
            "figures, CSV/Markdown/LaTeX tables, report summary, and RFC 8259 manifest."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed train/val/test CSVs and cleaning_summary.json.",
    )
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=Path("results/baselines"),
        help="Directory containing classical baseline val/test artifacts.",
    )
    parser.add_argument(
        "--advanced-dir",
        type=Path,
        default=Path("results/advanced"),
        help="Directory containing global LightGBM val/test and combined artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/reports"),
        help="Output directory for figures/, tables/, report_summary.md, and report_manifest.json.",
    )
    parser.add_argument(
        "--granularity",
        choices=sorted(SUPPORTED_GRANULARITIES),
        default="weekly",
        help="Time-series granularity to report (default: weekly).",
    )
    parser.add_argument(
        "--run-test-eval",
        action="store_true",
        help="Execute locked train_val test evaluation if test artifacts are not yet persisted.",
    )
    parser.add_argument(
        "--force-test-eval",
        action="store_true",
        help="Force re-execution of locked train_val test evaluation even if test files exist.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PNG resolution in dots per inch (default: {DEFAULT_DPI}, min: {MIN_DPI}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> ReportingResult:
    """CLI entry point for ``python -m src.reporting``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = ReportingConfig(
        data_dir=args.data_dir,
        baselines_dir=args.baselines_dir,
        advanced_dir=args.advanced_dir,
        output_dir=args.output_dir,
        granularity=args.granularity,
        run_test_eval=bool(args.run_test_eval or args.force_test_eval),
        force_test_eval=bool(args.force_test_eval),
        dpi=args.dpi,
    )
    result = run_reporting_pipeline(config)

    print(
        f"[reporting] Completed {result.granularity} report in {result.total_runtime_seconds:.2f}s "
        f"(test_eval_executed={result.test_eval_executed}, alignment_verified={result.alignment_verified})"
    )
    print(f"[reporting] Figures ({len(result.figures)}): {result.output_dir / 'figures'}")
    print(f"[reporting] Tables ({sum(len(v) for v in result.tables.values())} files): {result.output_dir / 'tables'}")
    print(f"[reporting] Summary: {result.summary_path}")
    print(f"[reporting] Manifest: {result.manifest_path}")
    return result


if __name__ == "__main__":
    main()
