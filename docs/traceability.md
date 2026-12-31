
| Capability | OpenSpec Spec | Implementation | Pytest Verification | Key Risks Covered | Commit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data-prep` | `openspec/specs/data-prep/spec.md` (11 reqs) | `src/data_prep.py` | `tests/test_data_prep.py` (15 passed) | Risk #1 (temporal leakage), Risk #3 (Pandas resampling alignment), Risk #5 (hand-calculated synthetic tests) | `0fdb1c3` |
