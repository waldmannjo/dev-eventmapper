# CLAUDE.md

## Project Overview

**Eventmapper** is a Streamlit application that maps logistics event codes from carrier documents to standardized AEB event codes. Uses OpenAI GPT for document analysis/extraction and a hybrid ML pipeline for semantic mapping.

## Quick Start

```bash
.\venv\Scripts\activate        # Windows (venv required - system Python lacks ML deps)
source venv/bin/activate        # Linux/Mac
streamlit run app.py           # Run the app
pip install -r requirements.txt # Install deps
pytest tests/ -v               # Run tests (~25s)
venv/bin/python -m pytest tests/ -q   # without an activated venv (bare `python` is not on PATH)
pytest -m eval                 # offline eval gate on the real history (~20 s, free; needs examples/history_* cache)
```

## Key Files

| File | What it does |
|------|-------------|
| `app.py` | Streamlit UI, `MODEL_CONFIG`, `MAPPER_CONFIG` |
| `backend/mapper.py` | Hybrid mapping engine (exact history lookup -> k-NN -> BM25 -> Cross-Encoder -> LLM) |
| `codes.py` | 32 AEB event codes with bilingual descriptions and keywords |
| `examples/CES_...xlsx` | 11k+ historical mappings for k-NN matching |

## Pipeline (5 steps)

Upload -> LLM Analysis -> LLM Extraction -> Merge/Clean -> **Hybrid Mapping**

Step 4 (mapping) is the core logic. See [ARCHITECTURE.md](ARCHITECTURE.md) for details.

## Critical Constraints

- **SSL verification is disabled** globally for corporate proxy compatibility (`backend/netcompat.py`, applied by importing `backend`). Do not remove.
- **Always use the venv** (`.\venv\Scripts\activate`). System Python lacks `sentence-transformers` etc.
- The history disk cache (`examples/history_*`) is keyed on content (model, `EMB_DIMENSIONS`, embedded text, rows) and rebuilds itself; after changing any of these, **restart Streamlit** so the in-memory copy reloads.
- When changing OpenAI model IDs, update **all** of: `MODEL_CONFIG` + `PRICING` in `app.py` (same keys; add a `cached_input` rate only once verified on the OpenAI pricing page), the `model_name` defaults in `backend/{analyzer,extractor,merger}.py`, and tests asserting IDs/prices (`test_cost_tracking.py`, `test_analyzer_extra_instructions.py`).
- **Releases:** run `python scripts/release.py` (dry run) → `--apply`; it derives the bump from Conventional Commits since the last `vX.Y.Z` tag and writes `VERSION` + a draft `CHANGELOG` entry (module level in `app.py`, drives the "What's new?" popover). Curate the draft, release via PR, then tag the merge on `main` (`git tag vX.Y.Z && git push origin vX.Y.Z`) — the tag is the baseline for the next bump — and run `python scripts/release.py --publish` to create the GitHub release (notes = top `CHANGELOG` entry; needs `gh` auth and the pushed tag).
  - Bump rule: breaking (`type!:` or `BREAKING CHANGE:` footer, e.g. CSV/output format change, removed feature) → major; `feat` → minor; `fix`/`harden`/`ui`/`refactor`/`perf` → patch; `docs`/`test`/`chore`/`ci` → no release. Mark breaking commits explicitly — the script can't infer it.
  - A commit and its `git revert` in the same range cancel out (no bump, no changelog line); a revert of a pre-tag commit counts as patch.
  - Type commits by effect on the app, not on the repo: dev tooling/scripts → `chore:` (no release), even on a `feat/` branch.
- **PyTorch is CPU-only:** `requirements.txt` (also Streamlit Cloud's install list) pulls `torch` from the PyTorch CPU index (`--extra-index-url …/whl/cpu`, resolves to `+cpu`); keep that line. To upgrade the venv: `venv/bin/pip install 'torch==X+cpu' --index-url https://download.pytorch.org/whl/cpu`. Tests fake the models, so after a torch/sentence-transformers bump also run one real Step-4 mapping in the app.
- **All user-facing text is English**, including `progress_callback` messages in `backend/mapper.py`.
- **LLM fallback prompt / definition sets** (`build_fallback_prompt`, `backend/code_definitions.py`): measure any change with `scripts/validate_phase1.py --definitions <set> --decisions …` against the current default's run, and compare with `scripts/compare_validation_runs.py` (paired McNemar; ~$0.13 and ~16 min per run). A rerun of an unchanged prompt flips ~5% of LLM rows, so judge by the paired test, not raw accuracy. `MAPPER_CONFIG["llm_definition_set"]` in `app.py` must equal `DEFAULT_DEFINITION_SET` (a test pins it).
- **Step-4 exports:** the plain CSV (`_plain_mapping_csv`, headerless, `;`) feeds a downstream import, so never change its columns (`PLAIN_EXPORT_COLUMNS`; extra input columns appear only in the UI and the explanation export); new `df_final` columns go into `EXPLANATION_COLUMNS`. "Download with explanation" must stay a `;` CSV (not .xlsx), with formula defusing (`_defuse_formula`).

## Testing

- Pure helpers live in `app.py` and are tested by importing from `app` (see `tests/test_app_helpers.py`).
- UI smoke test: use the `real_streamlit` fixture (`conftest.py`) for `AppTest.from_file("app.py")`, because `tests/test_cost_tracking.py` replaces `streamlit` in `sys.modules` for the whole session. Enter a dummy key into `at.sidebar.text_input[0]` first, or the app calls `st.stop()` before rendering.
- Step-4 fakes: a fake `CrossEncoder.predict` must return float32 like the real one; `normalize_input` lowercases embedded text, so marker strings in fake embeddings must be lowercase.
- pandas is unpinned: test pandas-3 text-column behaviour with `pd.option_context("future.infer_string", True)`.

## Git Workflow

- Main branch: `main`. Create feature branches for all changes.
- Never push directly to main.
- Merge PRs with `gh pr merge <N> --merge` (merge commits, no squash), then `git switch main && git pull --ff-only && git branch -d <branch>`. GitHub deletes the remote branch on merge (`deleteBranchOnMerge`), so a `git push origin --delete` afterwards fails.
- Untracked drafts in `docs/` (decks, `*.html`, `*.pptx`) are not part of feature work — stage files explicitly, never `git add -A`.

## Deep Dive References

| Document | Content |
|----------|---------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Full technical architecture, modules, config, data files, common patterns |
| [docs/phase1-improvements.md](docs/phase1-improvements.md) | Phase 1 feature details, testing, rollback procedures |
| [docs/plans/](docs/plans/) | Design docs and implementation plans (per-feature `YYYY-MM-DD-*-design.md` + impl notes) |
