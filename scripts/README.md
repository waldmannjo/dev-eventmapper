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

Runs the real mapper (`run_mapping_step4`, with `MAPPER_CONFIG` from `app.py`)
on a holdout of the history and scores it against the history's codes. Use it
for changes to the mapper itself, which the `offline_eval.py` replay does not
cover. Without `--max-llm-rows 0`, every LLM row costs real money.

```bash
export OPENAI_API_KEY="..."   # the key in .env; the shell's key is rejected
python scripts/validate_phase1.py --prepare-only        # split only, no provider calls
python scripts/validate_phase1.py --max-llm-rows 0      # free tiers through the real mapper, ~1 cent, ~15 min CPU
python scripts/validate_phase1.py --decisions out.csv   # full run incl. LLM; row-level decisions to out.csv
```

**What it does:**

1. Reads the workbook (`--data`, default `examples/CES_Umschlüsselungseinträge_all.xlsx`),
   repairs mojibake as the app does and drops rows without a supported code.
2. Splits 80/20 with `GroupShuffleSplit` (seed 42) grouped by normalized description
   (or by `--group-column`, e.g. a carrier column), then removes from the training
   index every description that also occurs in the holdout. No holdout description
   is in the index, so `history-exact` never fires: the run measures *new wording*,
   like `offline_eval.py pipeline`'s *unseen* scenario, but on an 80% index.
3. Takes embeddings from the history cache in `examples/` wherever the text matches
   (the training index and the description-only k-NN queries). Only the structured
   query template and the 32 catalog texts go to the API. `--no-cache`, or a missing
   or stale cache, embeds everything.
4. Maps the holdout with `run_mapping_step4` at `--threshold` (default 0.60, the app's
   slider default) and `--model` (default `gpt-6-luna`). `--max-llm-rows N` caps
   LLM rows. The rest get source `llm-deferred` and keep the embedding/cross-encoder
   code.
   `--definitions NAME` picks the LLM fallback's definition set from
   `backend/code_definitions.py` (`catalog`, `catalog-no-keywords`), overriding
   `MAPPER_CONFIG`'s `llm_definition_set`; the report records the set used.
5. Prints a JSON report: accuracy, macro-F1, per-code precision/recall, review rate,
   unreviewed-error rate (wrong codes without a review flag, per row, as in the gate),
   per-source share/accuracy/unreviewed accuracy, top confusions, token usage and
   how many embeddings came from the cache. `--decisions` writes the row-level
   decisions with `expected_code`.

There is no pass/fail threshold. Compare a change against a baseline run on the same
split (the report includes the workbook hash). Baseline 2026-12-22 (`--max-llm-rows 0`,
8,815 training / 2,163 holdout rows): `history-knn` decides 45.5% at 92.2%
(unreviewed 98.2%), unreviewed-error rate 0.60%; the other 54.5% would go to the LLM.
Most of the runtime is the cross-encoder on CPU.

## compare_validation_runs.py

Paired comparison of two `validate_phase1.py --decisions` files on the same split,
e.g. a prompt change against a baseline. It scores both runs on the rows the
*baseline* sent to the LLM (`llm-batch`/`llm-failed`), reports both accuracies, the
discordant pairs with McNemar's exact p, per-code accuracy (codes with ≥ 20 rows;
`--min-support N` changes that), the arm's `llm-failed` count, and how many non-LLM
rows differ (should be 0 on the same split). It refuses runs whose rows are not aligned.

```bash
python scripts/compare_validation_runs.py base.csv arm.csv --json arm.json --cached-rate 0.025
```

`--json` adds the arm's Step-4 LLM tokens (incl. cached) and cost at `app.py`'s
`PRICING`; cached tokens are charged at `--cached-rate` (USD per million) if given,
else at the model's `cached_input` rate, else at the full input rate.
