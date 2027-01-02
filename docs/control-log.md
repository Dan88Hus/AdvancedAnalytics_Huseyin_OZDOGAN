# Control Log — Human Review, Verification, and Intervention

> **Provenance & Commit-Granularity Note:** During development (`2026-12-31` to `2027-01-02`), human design reviews, specification fixes, and pre-implementation guardrails were applied iteratively before committing each completed and archived OpenSpec capability as a single consolidated commit (followed by a documentation commit updating `docs/control-log.md` and `docs/traceability.md`). Rather than fabricating split "agent draft" vs. "human fix" commit hashes, each entry below cites the verified commit hash(es) where the resulting code, tests, or log updates were recorded in git history.

## CL-01: Nullable string handling for Invoice and StockCode before null filtering
change: 2026-12-31-data-prep
author: HO
ai_output: Initial `data-prep` design and implementation plan for multi-sheet Excel ingestion and transaction cleaning in `src/data_prep.py`.
risk: Casting `Invoice` or `StockCode` with plain Python `str` / `.astype(str)` before null filtering converts genuine missing values (`NaN`/`None`) into literal `"nan"`/`"None"` strings, silently retaining invalid rows as bogus SKUs or invoices.
check: Reviewed `openspec/changes/archive/2026-12-31-data-prep/design.md` and `spec.md` prior to implementation; added an explicit pre-apply guardrail requiring nullable `"string"` dtype preservation and verified via unit tests and end-to-end CLI execution.
finding: Guardrail enforced nullable string handling before null checks; missing `Invoice`/`StockCode` values survive Excel read as genuine `<NA>` and are filtered/retained without ever stringifying to `"NAN"` or `"NONE"`.
decision: modified
evidence: commit 0fdb1c3; tests/test_data_prep.py::test_ingest_and_dedup_concatenates_sheets_and_handles_dec_2010_overlap; tests/test_data_prep.py::test_clean_transactions_applies_all_rules_and_preserves_null_safety

## CL-02: Monday-aligned weekly resampling, partial-week leakage guard, and hand-calculated aggregates
change: 2026-12-31-data-prep
author: HO
ai_output: `src/data_prep.py` daily/weekly resampling (`W-SUN` / `W-MON` alignment), per-SKU active-span zero-filling, `0.70 / 0.15 / 0.15` chronological splitting, and `data/processed/cleaning_summary.json`.
risk: Pandas weekly resampling boundary misalignment (Risk #3) or splitting mid-week can leak future transactions from a partial week into `train` or `val`, and incorrect revenue/price aggregation can corrupt SKU demand totals.
check: Audited `design.md` and `spec.md`, cross-checked hand-calculated synthetic daily/weekly demand, weighted `avg_price = total_revenue / total_quantity`, distinct invoice `order_count`, and non-Monday cutoff clamping in pytest (`15/15` passed in `0.43s`), and executed the CLI end-to-end on `data/raw/online_retail_II.xlsx`.
finding: Verified exact Monday alignment, zero partial-week leakage, and real-data audit counts (`1,067,371` raw rows -> `1,003,417` cleaned rows; `34,335` exact duplicates removed; `226,838` missing-`Customer ID` rows retained; `7` quantity anomalies `> 10,000` flagged without leakage).
decision: accepted
evidence: commit 0fdb1c3; commit d6d2ef2; tests/test_data_prep.py::test_resample_weekly_aligns_to_mondays_and_zero_fills_empty_weeks; tests/test_data_prep.py::test_split_chronologically_weekly_prevents_partial_week_future_leakage; tests/test_data_prep.py::test_end_to_end_pipeline_and_cli_on_synthetic_workbook

## CL-03: ABC Pareto cutoff wording synchronization and single-dominant-SKU edge case
change: 2026-12-31-evaluation
author: HO
ai_output: Draft `evaluation` specification and design documents (`design.md` and `spec.md`) defining train-only ABC Pareto tier assignment.
risk: Ambiguous boundary rules between `design.md` and `spec.md` can leave class `A` empty when a single SKU accounts for more than 80% of total training volume or cause inconsistent assignments on boundary shares.
check: Audited `design.md` against `spec.md` prior to implementation (before commit `5abf001`) and verified both standard Pareto splits and single-dominant-SKU / all-zero edge cases via unit tests under `.venv/bin/pytest -v -W error`.
finding: Synchronized ABC cutoff wording across `design.md` and `spec.md` (`cum_share <= threshold` with the top-ranked positive SKU guaranteed class `A`), preventing empty-`A` edge cases while preserving deterministic alphabetical tie-breaking.
decision: modified
evidence: commit 5abf001; tests/test_evaluation.py::test_abc_segments_volume_revenue_and_tie_breaking; tests/test_evaluation.py::test_abc_segments_single_dominant_sku_and_all_zero_edge_cases

## CL-04: Hand-calculated zero-demand-safe MAPE/WAPE cross-check and strict RFC 8259 JSON export
change: 2026-12-31-evaluation
author: HO
ai_output: `src/evaluation.py` core metrics (`mae`, `rmse`, masked `mape`, `wape`), zero-demand diagnostics, duplicate-key rejection, and CSV/JSON export helpers.
risk: Division-by-zero or `inf` outputs on intermittent zero-demand periods (Risk #4), silent Pandas Series index realignment, or non-standard `NaN` tokens breaking strict RFC 8259 JSON parsers.
check: Cross-checked `mae`, `rmse`, `mape`, `wape`, and segment conservation against independent hand calculations in `tests/test_evaluation.py`, validated strict JSON parsing with a custom `parse_constant` rejector, ran `.venv/bin/pytest -v -W error` (`42/42` passed in `0.65s`, 0 warnings), and ran a read-only integration smoke check on `data/processed/weekly_{train,val}.csv`.
finding: All hand-calculated metrics matched exactly (`0-100+` percentage scaling for both `MAPE` and `WAPE`), all-zero SKUs emitted JSON `null` under `allow_nan=False`, and the real-data smoke check verified `4,223` train SKUs segmented and `47,954` val rows (`39.89%` zero-demand, `240` cold-start `"unseen"` SKUs, `0` `inf` values).
decision: accepted
evidence: commit 5abf001; commit 25dc6a4; tests/test_evaluation.py::test_core_metrics_match_hand_calculated_values; tests/test_evaluation.py::test_mape_and_wape_partial_zero_demand_and_summary_diagnostics; tests/test_evaluation.py::test_export_evaluation_results_writes_csv_and_strict_rfc8259_json

## CL-05: Strict OpenSpec validation warnings (>500-char requirements) and fit_df duplicate/sorting guardrails
change: 2027-01-01-baseline-models
author: HO
ai_output: Initial `baseline-models` OpenSpec specification and implementation plan for `src/baseline_models.py`.
risk: Overly long requirement paragraphs fail strict OpenSpec validation, and duplicate `(stock_code, date)` keys or unsorted rows in `fit_df` (especially after `concat([train_df, val_df])` in `train_val` mode) silently corrupt classical time-series state initialization.
check: Ran `openspec validate baseline-models --strict` locally (unavailable inside the agent sandbox) prior to coding, inspected `design.md` for `train_val` concatenation edge cases, and re-validated after edits (`3/3` specs, 0 warnings).
finding: Caught `7` `[WARNING]` violations for requirement paragraphs exceeding 500 characters; instructed the agent to tighten all 8 requirements to 265–421 characters and added an explicit implementation guardrail enforcing duplicate `(stock_code, date)` rejection and chronological per-SKU sorting before commit `efa1646`.
decision: modified
evidence: commit efa1646; commit 0ec21f3; tests/test_baseline_models.py::test_duplicate_keys_in_fit_or_target_fail_fast; tests/test_baseline_models.py::test_duplicate_keys_across_train_val_concat_fail_fast; tests/test_baseline_models.py::test_unsorted_fit_rows_are_sorted_chronologically_per_sku

## CL-06: Direct statsmodels reference parity, seasonality cycle policy (m=4 vs m=52), and fallback verification
change: 2027-01-01-baseline-models
author: HO
ai_output: Six classical baseline implementations in `src/baseline_models.py` (`naive`, `seasonal_naive`, `moving_average`, `ses`, `holt`, `holt_winters`) with damped additive trend/seasonality, `m=4` weekly / `m=7` daily defaults, `use_brute=False`, and deterministic fallback cascade.
risk: Wrapper bugs diverging from reference `statsmodels` estimators, unhandled crashes when `seasonal_periods=52` exceeds available 74-week training histories (`74 < 2 * 52`), or numerical L-BFGS failures producing `NaN`/`inf` forecasts.
check: Verified direct numerical parity against `statsmodels.tsa.holtwinters` (`SimpleExpSmoothing`, `Holt`, `ExponentialSmoothing`) within `abs=1e-8`, hand-checked `naive`/`seasonal_naive`/`moving_average`, ran `.venv/bin/pytest -v -W error` (`61/61` passed in `2.54s`), and ran the full `weekly` / `val` CLI suite across `3,207` SKUs (~65s).
finding: All reference parity, `m=52` graceful fallback, and simulated L-BFGS numerical fallback checks passed cleanly; on `weekly` `val`, `moving_average` (`k=12`) ranked #1 (`RMSE 79.89`, `MAE 25.48`, `WAPE 82.62%`) over `ses` (`81.28`), `holt` (`83.20`), and `holt_winters` (`86.44`) with zero numerical failures across all `3,207` SKUs.
decision: accepted
evidence: commit efa1646; commit 0ec21f3; tests/test_baseline_models.py::test_ses_holt_and_holt_winters_match_statsmodels_reference_and_recover_patterns; tests/test_baseline_models.py::test_large_seasonal_period_52_on_74_week_history_falls_back_gracefully; tests/test_baseline_models.py::test_short_history_fallback_cascade_and_metadata_reconciliation; tests/test_baseline_models.py::test_statsmodels_numerical_failure_triggers_deterministic_fallback

## CL-07: Structural exclusion of target-period avg_price leakage vector and recursive rollout verification
change: 2027-01-01-advanced-models
author: HO
ai_output: Feature engineering (`src/features.py`) and global LightGBM recursive forecasting design (`src/advanced_models.py`) for `lgbm_tweedie`, `lgbm_l2`, and `lgbm_l1`.
risk: Reading target-period `avg_price` during inference creates a subtle target-leakage vector because `avg_price.isna() == (total_quantity == 0)` in zero-filled demand tables; likewise, teacher-forced multi-step evaluation or non-causal expanding stats would invalidate validation tuning.
check: Audited `design.md` and `spec.md` (passing `openspec validate advanced-models --strict` with 0 errors/0 warnings on first pass), verified structural exclusion of target-period `total_quantity`, `order_count`, `total_revenue`, and `avg_price`, and verified bit-for-bit target-mutation invariance and spy-estimator recursive step checks in pytest.
finding: Confirmed zero within-fit causal leakage (`shift(1).expanding()`), `fit_cutoff`-frozen Group C inference statistics, true recursive prediction feedback, and bit-for-bit target-mutation invariance across all three LightGBM objectives; real `weekly` `val` benchmark confirmed `lgbm_tweedie` #1 on `RMSE` (`78.40`, `0` clipped negatives, `-14.07` RMSE gain on `unseen`), `lgbm_l1` best on `MAE` (`23.34`) and `WAPE` (`75.67%`), and `lgbm_l2` degrading to `RMSE 93.52` / intermittent `WAPE 232.77%`.
decision: accepted
evidence: commit 29a839a; commit 0942dd3; tests/test_advanced_models.py::test_target_mutation_leakage_proof_bit_for_bit_identical[lgbm_tweedie]; tests/test_advanced_models.py::test_within_fit_causal_leakage_mutating_future_rows_leaves_earlier_identical; tests/test_advanced_models.py::test_recursive_rollout_feeds_prior_predictions_and_freezes_group_c

## CL-08: LightGBM 4.7.0 CategoricalDtype parity and duplicate-key/sorting pre-apply guardrails
change: 2027-01-01-advanced-models
author: HO
ai_output: Pre-implementation plan for `src/features.py` and `src/advanced_models.py` using `lightgbm 4.7.0` categorical `stock_code_cat` encoding and `train_val` refitting.
risk: Mismatched `CategoricalDtype` categories or feature column ordering between `.fit()` and recursive `.predict()` raises warnings or errors under `lightgbm 4.7.0` + `pytest -W error`, and duplicate/unsorted `(stock_code, date)` rows corrupt lag alignment.
check: Added two explicit pre-apply guardrails prior to implementation approval (enforcing exact column order and `CategoricalDtype` parity at every recursive step plus duplicate-key rejection and chronological sorting on `fit_df` and `target_df`), then verified `.venv/bin/pytest -v -W error` (`73/73` passed in `3.87s`) and `12/12` strict RFC 8259 JSON outputs.
finding: Both guardrails were implemented and verified via spy-estimator assertions on every rollout step, determinism checks, and input-validation failure tests before commit `29a839a`.
decision: modified
evidence: commit 29a839a; commit 0942dd3; tests/test_advanced_models.py::test_recursive_rollout_feeds_prior_predictions_and_freezes_group_c; tests/test_advanced_models.py::test_input_validation_duplicates_chronological_and_sorting; tests/test_advanced_models.py::test_determinism_cold_start_and_feature_importance

## CL-09: Scoped LaTeX-only escaping and 505 train-unseen vs. 268 train_val true cold-start distinction
change: 2027-01-02-reporting
author: HO
ai_output: `reporting` specification and implementation design for `src/reporting.py` exporting `.csv`/`.md`/`.tex` tables, `report_summary.md`, and locked `train_val` test evaluation artifacts.
risk: Applying LaTeX escaping globally pollutes Markdown tables and `report_summary.md` with stray `\_` and `\%` escapes, and conflating train-derived `unseen` SKUs (`505`) with `train_val` fit-time true cold-start SKUs (`268`) misrepresents cold-start exposure in the thesis.
check: Ran `openspec validate reporting --strict` locally (0 errors, 0 warnings), added both requirements as explicit implementation guardrails prior to approval, and verified via automated assertions on `.md`/`.tex` exports, `table3`, `report_summary.md`, and `report_manifest.json` (`81/81` pytest `-W error` passed).
finding: LaTeX escaping is strictly scoped to `.tex` exports (`table1`–`table3`), Markdown files remain clean, and both `table3_dataset_and_risk_summary` and `report_summary.md` explicitly distinguish the `505` train-derived `unseen` test SKUs from the `268` true `train_val` fit-time cold-start SKUs (committed in `4132548`).
decision: modified
evidence: commit 4132548; commit c457d5c; tests/test_reporting.py::test_table_formatters_escape_latex_only_and_render_nan_as_dashes; tests/test_reporting.py::test_locked_test_orchestration_zero_tuning_and_full_outputs

## CL-10: Visual inspection caught fig5 right-panel legend overlap
change: 2027-01-02-reporting
author: HO
ai_output: Rendered publication figure `results/reports/figures/fig5_zero_demand_diagnostics.png` generated by `src/reporting.py`.
risk: Overlapping legend and data elements degrade readability of the Risk #4 zero-demand metric-divergence chart in the seminar thesis; automated tests check PNG signature, file size, and headless `Agg` backend but cannot detect visual legend overlap.
check: Manually inspected all five rendered 300 DPI PNG figures (`fig1`–`fig5`) after running the locked `--run-test-eval` reporting pipeline (`107.81s`), prior to commit `4132548`.
finding: Caught a legend overlap on the right panel of `fig5_zero_demand_diagnostics.png`; instructed legend placement adjustment, re-rendered the figure, re-verified visually, and confirmed `28/28` SHA-256 checksums in `report_manifest.json` and `37/37` strict RFC 8259 JSON files before committing `4132548`.
decision: modified
evidence: commit 4132548; commit c457d5c; tests/test_reporting.py::test_locked_test_orchestration_zero_tuning_and_full_outputs

## CL-11: Post-test unseen-segment RMSE outlier diagnostic (SKU 23843) and sensitivity analysis
change: 2027-01-02-reporting
author: HO
ai_output: Final locked `weekly_test` evaluation outputs reporting overall `lgbm_tweedie` `RMSE = 394.35` (#1) and an unusually high `unseen` segment `RMSE = 1029.79` (`6,363` rows).
risk: Reporting headline `test` RMSE without diagnosing the abrupt jump from `val` (`78.40`) to `test` (`394.35`) could misattribute a single extreme wholesale transaction to systematic model failure or mask true model ranking stability.
check: Conducted an independent post-test residual diagnostic on the `unseen` test segment (`6,363` rows) and recomputed the 9-model RMSE and WAPE leaderboard excluding the single extreme row, plus re-verified the full test suite (`.venv/bin/pytest -v -W error` -> `81 passed in 11.45s`).
finding: Isolated a single cold-start outlier row (`2011-12-05`, `stock_code = 23843`, `in_val = False`, `total_quantity = 80,995`, `y_pred = 36.96`, `order_count = 1`) accounting for `97.13%` of `unseen` SSE. Excluding this single row preserves the ranking (`lgbm_tweedie` remains #1 on RMSE with a wider margin, `113.69` vs. `ses` `118.55`, and `lgbm_l1` remains #1 on WAPE at `72.28%`); official test artifacts were kept unmodified (no retroactive test filtering) and the sensitivity analysis was logged in commit `93a671d`.
decision: accepted
evidence: commit c457d5c; commit 93a671d; tests/test_reporting.py::test_locked_test_orchestration_zero_tuning_and_full_outputs

### Post-Test Sensitivity Note (`23843` on `2011-12-05` Excluded)
- Full suite re-verified: `.venv/bin/pytest -v -W error` -> `81 passed in 11.45s`.
- Excluding the single cold-start outlier row (`stock_code = 23843`, `2011-12-05`, `80,995` units, `order_count = 1`) keeps `lgbm_tweedie` #1 on RMSE with a wider margin (`113.69` vs. `ses` `118.55`, `moving_average` `119.17`, `lgbm_l1` `119.26`, `lgbm_l2` `120.25`, `holt` `121.73`, `holt_winters` `123.22`, `naive` `130.98`, `seasonal_naive` `136.61`).
- WAPE stays stable (moving only ~0.3–0.9 pp across models), with `lgbm_l1` leading at `72.28%` vs. `moving_average` `77.47%`, `ses` `79.44%`, and `lgbm_tweedie` `81.72%`.

## CL-12: Pre-submission repository compliance audit of empty placeholder files and session archive
change: post-archive-governance-audit (all 5 archived changes complete)
author: HO
ai_output: Initial repository scaffold (`76407d0`) and post-reporting working tree after `93a671d`.
risk: Empty 0-byte placeholder files (`README.md`, `requirements.txt`, `AGENTS.md`, `docs/ai-declaration.md`), incomplete `.gitignore` (missing `.venv/`, `.pytest_cache/`, `.env`), high-level-only `docs/traceability.md`, and undocumented empty `opencode.json` / `docs/sessions/` create reproducibility and seminar assessment compliance gaps.
check: Audited file sizes on disk, tracked files via `git ls-files`, `.venv/bin/pip list`, `pytest --collect-only -q` (`81` tests), and every requirement/scenario across all 5 `openspec/specs/*/spec.md` files without rewriting git history.
finding: Confirmed all 5 placeholder files were still 0 bytes from `76407d0` and `docs/sessions/` was empty; populated `README.md`, pinned `requirements.txt` (Python `3.14.10`), consolidated `AGENTS.md` (with explicit 2027-01-02 consolidation note), expanded `docs/control-log.md` and `docs/traceability.md`, drafted `docs/ai-declaration.md` with explicit `[CONFIRM MODEL VERSION]` placeholders, updated `.gitignore`, and left `opencode.json` untouched (0 bytes) rather than fabricating historical OpenCode permissions or fake session transcripts.
decision: modified
evidence: commit 76407d0 (initial 0-byte placeholders); commit 93a671d (pre-audit HEAD); working-tree documentation alignment pending human review and commit
