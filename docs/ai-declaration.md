# AI Assistance & Reproducibility Declaration

## 1. Author & Submission Details

- **Author:** Huseyin Ozdogan (`HO`)
- **Repository:** `retail-demand-forecasting`
- **Date of Declaration:** `2027-01-02` *(update upon final submission if needed)*

## 2. AI Tools, Models, and Workflow

AI assistance was used throughout software engineering, specification authoring, test authoring, and empirical diagnostic analysis under human supervision and verification:

| Role in Workflow | Tool / Platform | Model / Version | Scope of Use |
| :--- | :--- | :--- | :--- |
| Primary Coding Agent | **Google Antigravity** | `[CONFIRM MODEL VERSION]` | Drafting OpenSpec artifacts (`proposal.md`, `design.md`, `spec.md`, `tasks.md`), implementing `src/*.py` modules and `tests/test_*.py` synthetic tests, executing local test/CLI verification commands, and generating reporting/documentation artifacts. |
| Spec-Driven Governance | **OpenSpec** (`openspec/config.yaml`, `schema: spec-driven`) | `[CONFIRM OPENSPEC CLI VERSION]` | Structuring all five capabilities (`data-prep`, `evaluation`, `baseline-models`, `advanced-models`, `reporting`), running local `openspec validate --all --strict`, and archiving completed change specs. |
| External Design & Review Chat | `[CONFIRM EXTERNAL CHAT TOOL, e.g., ChatGPT / Claude / Gemini Web]` | `[CONFIRM MODEL VERSION]` | Architectural design review, risk-mitigation checks (e.g., temporal leakage, zero-demand metrics, cold-start accounting), and pre-approval guardrail formulation prior to agent execution. |

### Unused Tooling Note (`opencode.json`)

- **OpenCode was not used** in this project. An empty 0-byte `opencode.json` placeholder file was created during the initial repository scaffold (`commit 76407d0`) and remained unused throughout development.
- To preserve historical integrity, `opencode.json` has been intentionally left empty (0 bytes) rather than fabricating retroactive OpenCode permission or tool configurations.
- Similarly, `AGENTS.md` was initially committed as an empty 0-byte placeholder in `76407d0` and was consolidated on `2027-01-02` from `openspec/config.yaml` and actual session prompts (explicitly noted at the top of `AGENTS.md` and logged in `docs/control-log.md` entry `CL-12`).

## 3. Human Control, Verification, and Responsibility

All architectural decisions, statistical modeling choices, leakage guardrails, specification approvals, and final empirical interpretations were reviewed and approved by the author (`HO`). Specific human interventions, independent cross-checks (hand-calculated metrics, direct `statsmodels` parity, target-mutation invariance tests, visual figure inspection catching `fig5` legend overlap, and the post-test `stock_code = 23843` outlier sensitivity analysis) are documented in `docs/control-log.md` (`CL-01`–`CL-12`) and mapped to automated tests in `docs/traceability.md`. The author assumes full academic responsibility for all code, results, and written analysis.

## 4. Dataset Provenance & Data Protection

- **Public Dataset Only:** All experiments use exclusively the publicly available UCI Machine Learning Repository **Online Retail II** dataset (`data/raw/online_retail_II.xlsx`).
- **No Partner or Confidential Data:** No proprietary company data, partner datasets, or personally identifiable non-public data were used, processed, or sent to any AI service.
- **No Credentials Committed:** No API keys, tokens, passwords, or `.env` files are stored in the repository or git history (`.env` is explicitly excluded in `.gitignore`).

## 5. Agent Session Exports (`docs/sessions/`)

- **Current Status:** `docs/sessions/` is currently **empty** (0 files as of `2027-01-02`).
- **Explanation:** Interactive Antigravity and external chat sessions from `2026-12-31` to `2027-01-02` were not exported to `docs/sessions/` at the time of execution. No synthetic or reconstructed session transcripts have been fabricated. If raw session exports are later retrieved by the author, they may be archived under `docs/sessions/` before final submission; otherwise, the contemporaneous OpenSpec archives (`openspec/changes/archive/`), git history (`76407d0`..`93a671d`), and `docs/control-log.md` serve as the verifiable audit trail.
