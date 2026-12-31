
| Capability | OpenSpec Spec | Implementation | Pytest Verification | Key Risks Covered | Commit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data-prep` | `openspec/specs/data-prep/spec.md` (11 reqs) | `src/data_prep.py` | `tests/test_data_prep.py` (15 passed) | Risk #1 (temporal leakage), Risk #3 (Pandas resampling alignment), Risk #5 (hand-calculated synthetic tests) | `0fdb1c3` |
| `evaluation` | `openspec/specs/evaluation/spec.md` (9 reqs) | `src/evaluation.py` | `tests/test_evaluation.py` (27 passed; 42 total) | Risk #1 (train-only segmentation), Risk #3 (strict Series index alignment), Risk #4 (zero-demand-safe MAPE + WAPE), Risk #5 (hand-calculated synthetic tests) | `5abf001` |
