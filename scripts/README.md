# Scripts

## release.py

Computes the next version from Conventional Commits since the last `vX.Y.Z` tag
and writes `VERSION` plus a draft `CHANGELOG` entry into `app.py`. After the
release tag is pushed, `--publish` creates the GitHub release with the top
`CHANGELOG` entry as notes. Rules and
release steps: see the module docstring and `CLAUDE.md` → Releases.

```bash
python scripts/release.py              # dry run
python scripts/release.py --apply      # write app.py
python scripts/release.py --set 1.0.0  # explicit version
python scripts/release.py --publish    # GitHub release for the pushed tag
```

## offline_eval.py

Free, offline diagnostics of the Step-4 signals; no OpenAI calls. Needs the
history cache in `examples/` (built by the first Step-4 run in the app) and
refuses a stale one. k-NN settings come from `MAPPER_CONFIG` in `app.py`.

```bash
python scripts/offline_eval.py pipeline   # leave-one-out replay: exact lookup -> k-NN -> review rule, per-source precision, per-code P/R, confusions
python scripts/offline_eval.py knn        # k-NN coverage/precision per threshold, consensus band and residual rows
python scripts/offline_eval.py keywords   # keyword-boost precision, unreachable keywords, BM25 label bias
```

`pipeline` reports two scenarios: *seen* (the description may occur elsewhere
in the history, so the exact lookup runs first) and *unseen* (every copy of the
description is left out, so only k-NN can decide, as for a new carrier's wording).
History vectors stand in for queries; since 2.2.0 production k-NN queries use the
same description-only template, so this replays production k-NN exactly. The
review rule is production's `_needs_review`; the exact lookup and the vote are
reimplemented here, so changes to the mapper's own k-NN code need `validate_phase1.py`.
`--threshold/--k/--consensus` sweep a candidate setting (printed as not production);
`pipeline --pairs` lists 2-copy descriptions whose copies disagree.

**Gate:** `pytest -m eval` (`tests/test_offline_eval_gate.py`, ~20 s) asserts
floors on the `pipeline` and `keywords` metrics. A plain `pytest tests/` lists
these tests as skipped. The 11 pipeline checks skip with a reason when the cache is
missing or stale; the 4 keyword checks read the workbook and always run.

## validate_phase1.py

Validates Phase 1 (Quick Wins) improvements against a held-out validation set.

**Usage:**

```bash
export OPENAI_API_KEY="your-api-key"
python scripts/validate_phase1.py
```

**What it does:**

1. Loads historical data from `examples/CES_Umschlüsselungseinträge_all.xlsx`
2. Splits into 80% train / 20% validation (stratified by code)
3. Runs the improved mapping pipeline on validation set
4. Computes accuracy and detailed metrics
5. Saves results to `validation_results_phase1.csv`

**Success Criteria:**

- Overall accuracy improvement: >=10%
- High-confidence predictions: >=95% accuracy
- Cost reduction: ~40% (from dimension reduction)
