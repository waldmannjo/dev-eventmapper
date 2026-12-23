# Q2 LLM Fallback Prompt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Step-4 LLM fallback prompt with a static all-32-definitions prefix, top-5 history neighbours and a strict 32-code schema, select the definition set by config, and decide by an A/B run on the Q0 holdout whether it ships.

**Architecture:** A new `backend/code_definitions.py` derives named definition sets from `CODES`. A pure `build_fallback_prompt` in `backend/mapper.py` builds `(instructions, input)`, where `instructions` is the cacheable static prefix. `classify_single_row` sends it with a strict `json_schema` and reports `cached_input_tokens`, which flows through the batch aggregation and `app.py` cost helpers. `scripts/validate_phase1.py --definitions` plus a small `scripts/compare_validation_runs.py` produce the paired A/B numbers.

**Tech Stack:** Python, OpenAI Responses API (`AsyncOpenAI`), pandas, scipy (`binomtest`), pytest.

**Spec:** [docs/plans/2026-12-22-q2-llm-fallback-prompt-design.md](2026-12-22-q2-llm-fallback-prompt-design.md) (approved 2026-12-22, including the A0 noise-floor run).

## Global Constraints

- Always use the venv: `venv/bin/python -m pytest tests/ -q`; scripts with `venv/bin/python`.
- OpenAI key: source the project's `.env` (`set -a; . ./.env; set +a`); the shell's `OPENAI_API_KEY` is invalid.
- All user-facing text is English, including `progress_callback` messages.
- Do not edit `CODES` in `codes.py` (the keyword boost and catalog embeddings read it).
- Every LLM decision keeps `needs_review=True`; one request per row (row-independence invariant).
- Never change the plain CSV export (`PLAIN_EXPORT_COLUMNS`).
- The CE shortlist is not sent to the LLM; `code` is an enum of all 32 codes, never a shortlist.
- `MAPPER_CONFIG["llm_definition_set"]` defaults to `"catalog"` until the A/B decides.
- Stage files explicitly; never `git add -A` (untracked drafts in `docs/`). Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Raw run outputs go to `input_examples/validate_phase1_q2_2026-12-22_<arm>.{csv,json,err}` (gitignored, keep them).
- Approved spend: A0 ≈ $0.17, probe ≈ $0.001, A1 + A2 ≈ $1 worst case. Stop and ask before spending more.

## Review Focus

1. **The model's answer is unusable** (invented code slipping past the schema, `resp.status == "incomplete"`, empty `output_text`) → the row becomes `llm-failed` and keeps its pre-LLM code; the batch never crashes. Pinned in Task 4.
2. **No history neighbours** (history load failed, empty index, blank description) → the prompt says "none found" and the call still goes out. Pinned in Task 3.
3. **Awkward text in the row or neighbours** (newlines, quotes, umlauts, very long descriptions) → each neighbour stays on one line, the text is otherwise intact. Pinned in Task 3.
4. **A typo in `llm_definition_set`** → `ValueError` naming the valid sets, raised before any embedding or LLM spend. Pinned in Task 4.
5. **Usage without `input_tokens_details`** (fakes, older models, `None`) → `cached_input_tokens` is 0, no exception. Pinned in Task 4.

---

### Task 0: Start the A0 noise-floor run

Runs on the current branch, whose code is still identical to `main` (only the design note differs). Start it first and in the background (~17 min); Tasks 1–5 proceed meanwhile.

**Files:** none committed.

- [ ] **Step 1: Confirm the branch has no code changes against `main`**

Run: `git diff --stat main -- backend app.py scripts codes.py`
Expected: no output.

- [ ] **Step 2: Start the run in the background**

```bash
set -a; . ./.env; set +a
venv/bin/python scripts/validate_phase1.py --model gpt-6-luna \
  --decisions input_examples/validate_phase1_q2_2026-12-22_a0.csv \
  > input_examples/validate_phase1_q2_2026-12-22_a0.json \
  2> input_examples/validate_phase1_q2_2026-12-22_a0.err
```

Wait until the log shows the cross-encoder loaded (about a minute) before editing `backend/` or `app.py`, so the run has imported the unchanged code. Expected on completion: exit 0; the JSON part of the `.json` file shows `per_source["llm-batch"]` near 1,179 rows. (Stdout may start with `LLM Error:` lines before the JSON, as in the parity run.) Scoring happens in Task 7.

---

### Task 1: Definition sets module

**Files:**
- Create: `backend/code_definitions.py`
- Test: `tests/test_code_definitions.py`

**Interfaces:**
- Produces: `DEFINITION_SETS: dict[str, dict[str, str]]` with keys `"catalog"` and `"catalog-no-keywords"`, each mapping code → definition in `CODES` order; `get_definitions(name: str) -> dict[str, str]`.

- [ ] **Step 1: Write the failing tests**

```python
from backend.code_definitions import DEFINITION_SETS, get_definitions
from codes import CODES
import pytest

CODE_ORDER = [c for c, _, _ in CODES]

def test_every_set_covers_all_32_codes_in_catalog_order():
    assert set(DEFINITION_SETS) == {"catalog", "catalog-no-keywords"}
    for definitions in DEFINITION_SETS.values():
        assert list(definitions) == CODE_ORDER and len(CODE_ORDER) == 32

def test_catalog_is_the_codes_long_text_verbatim():
    assert DEFINITION_SETS["catalog"] == {c: long for c, _, long in CODES}

def test_every_catalog_entry_has_exactly_one_keywords_tail():
    assert all(d.count("Keywords:") == 1 for d in DEFINITION_SETS["catalog"].values())

def test_no_keywords_set_strips_the_tail_and_keeps_the_rest():
    for code, text in DEFINITION_SETS["catalog-no-keywords"].items():
        assert "Keywords:" not in text and text == text.strip() and text
        assert DEFINITION_SETS["catalog"][code].startswith(text)

def test_unknown_set_names_the_valid_ones():
    with pytest.raises(ValueError, match="catalog-no-keywords"):
        get_definitions("catlog")
```

- [ ] **Step 2: Run to verify they fail**

Run: `venv/bin/python -m pytest tests/test_code_definitions.py -q`
Expected: FAIL, `ModuleNotFoundError: backend.code_definitions`.

- [ ] **Step 3: Implement `backend/code_definitions.py`**

Build both sets from `CODES` at import; strip with `text.split("Keywords:")[0].strip()`. `get_definitions` returns the dict or raises `ValueError(f"Unknown definition set '{name}'. Valid: catalog, catalog-no-keywords")` (list built from `DEFINITION_SETS`). Module docstring: Q4 adds further sets here.

- [ ] **Step 4: Run to verify they pass**

Run: `venv/bin/python -m pytest tests/test_code_definitions.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/code_definitions.py tests/test_code_definitions.py
git commit -m "refactor: add swappable LLM definition sets derived from the catalog"
```

---

### Task 2: Carry cached input tokens through the app's cost helpers

Must land before Task 4, which adds the key to the usage dicts `_add_step_cost` receives.

**Files:**
- Modify: `app.py:132-150` (`_make_usage`, `_add_step_cost`)
- Test: `tests/test_cost_tracking.py`

**Interfaces:**
- Produces: `_make_usage(input_tokens: int, output_tokens: int, model: str, cached_input_tokens: int = 0) -> dict` returning the existing keys plus `"cached_input_tokens"`; `_add_step_cost` sums `cached_input_tokens` like the other counters. Cost formula unchanged.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_cost_tracking.py`)

```python
def test_make_usage_carries_cached_tokens_without_changing_cost():
    from app import _make_usage
    plain = _make_usage(1_000_000, 0, "gpt-6-luna")
    cached = _make_usage(1_000_000, 0, "gpt-6-luna", cached_input_tokens=600_000)
    assert plain["cached_input_tokens"] == 0
    assert cached["cached_input_tokens"] == 600_000
    assert cached["cost_usd"] == plain["cost_usd"]

def test_add_step_cost_sums_cached_tokens():
    from app import _add_step_cost
    costs = {}
    _add_step_cost(costs, "step4_llm", {"input_tokens": 10, "output_tokens": 1, "model": "gpt-6-luna", "cached_input_tokens": 4})
    _add_step_cost(costs, "step4_llm", {"input_tokens": 10, "output_tokens": 1, "model": "gpt-6-luna"})
    assert costs["step4_llm"]["cached_input_tokens"] == 4
    assert costs["step4_llm"]["input_tokens"] == 20
```

- [ ] **Step 2: Run to verify they fail**

Run: `venv/bin/python -m pytest tests/test_cost_tracking.py -q -k cached`
Expected: FAIL (`KeyError`/`TypeError` on `cached_input_tokens`).

- [ ] **Step 3: Implement** the signature above; add `"cached_input_tokens"` to the summed fields in `_add_step_cost`.

- [ ] **Step 4: Run the cost tests**

Run: `venv/bin/python -m pytest tests/test_cost_tracking.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_cost_tracking.py
git commit -m "refactor: carry cached input tokens through step cost tracking"
```

---

### Task 3: Pure fallback prompt builder

**Files:**
- Modify: `backend/mapper.py` (new function next to `classify_single_row`)
- Test: `tests/test_fallback_prompt.py` (new)

**Interfaces:**
- Consumes: `get_definitions` (Task 1); neighbour dicts as returned by `_historical_matches`: `{"input": str, "mapped_code": str, "score": float}`.
- Produces: `build_fallback_prompt(row_text: str, neighbours: list[dict], definitions: dict[str, str]) -> tuple[str, str]` returning `(instructions, input_text)`; constant `NEIGHBOUR_HEADING = "Most similar history rows (code | cosine | description):"`; constant `MAX_PROMPT_NEIGHBOURS = 5`.

Fixed formats (tests pin them):
- `instructions`: role and task, short neutral conventions (map the event the carrier reports; the history rows show how this company labels, weigh them by cosine; the definitions describe the catalog), then one line per code `- {code} ({short label}): {definition}` in `CODES` order (short label from `CODES[i][1]`), then output guidance. Nothing row-specific.
- `input_text`: `"Carrier event to map:\n{row_text}\n\n"` + either `NEIGHBOUR_HEADING` followed by up to 5 lines `- {code} | {score:.2f} | {description}` sorted by score descending, or `"Most similar history rows: none found."`. Whitespace runs (incl. newlines) inside a neighbour description collapse to one space.

- [ ] **Step 1: Write the failing tests**

```python
from backend.mapper import build_fallback_prompt, NEIGHBOUR_HEADING
from backend.code_definitions import get_definitions
from codes import CODES

DEFS = get_definitions("catalog")
def n(code, score, text): return {"input": text, "mapped_code": code, "score": score}

def test_instructions_are_identical_for_different_rows():
    a, _ = build_fallback_prompt("Status code: 1. Description: x", [n("DEL", 0.9, "a")], DEFS)
    b, _ = build_fallback_prompt("Status code: 2. Description: y", [], DEFS)
    assert a == b

def test_instructions_carry_all_32_codes_with_short_label_and_definition():
    instructions, _ = build_fallback_prompt("r", [], DEFS)
    for code, short, long in CODES:
        assert f"- {code} ({short}): {long}" in instructions

def test_definition_set_changes_only_the_definitions():
    with_kw, _ = build_fallback_prompt("r", [], DEFS)
    without_kw, _ = build_fallback_prompt("r", [], get_definitions("catalog-no-keywords"))
    assert "Keywords:" in with_kw and "Keywords:" not in without_kw

def test_input_has_row_and_top5_neighbours_sorted_with_code_and_cosine():
    neighbours = [n("INF", 0.80 + i / 100, f"hist {i}") for i in range(7)]
    _, text = build_fallback_prompt("Status code: 0. Reason code: A. Description: row", neighbours, DEFS)
    assert "Status code: 0. Reason code: A. Description: row" in text
    lines = text.split(NEIGHBOUR_HEADING)[1].strip().splitlines()
    assert lines == [f"- INF | {0.80 + i / 100:.2f} | hist {i}" for i in (6, 5, 4, 3, 2)]

def test_no_neighbours_says_none_found():
    _, text = build_fallback_prompt("r", [], DEFS)
    assert "Most similar history rows: none found." in text and NEIGHBOUR_HEADING not in text

def test_neighbour_text_stays_on_one_line_and_intact():
    _, text = build_fallback_prompt("r", [n("DAM", 0.91, 'Ware  "beschädigt"\nbeim Empfänger')], DEFS)
    assert '- DAM | 0.91 | Ware "beschädigt" beim Empfänger' in text

def test_no_fake_similarity_lines():
    instructions, text = build_fallback_prompt("r", [n("DEL", 0.9, "a")], DEFS)
    assert "similarity:" not in instructions + text
```

- [ ] **Step 2: Run to verify they fail**

Run: `venv/bin/python -m pytest tests/test_fallback_prompt.py -q`
Expected: FAIL, `ImportError: build_fallback_prompt`.

- [ ] **Step 3: Implement `build_fallback_prompt`** per the formats above. Wording of the role/conventions/output guidance is the builder's call; keep conventions neutral (nothing that decides INF vs ETA etc. — that is Q4).

- [ ] **Step 4: Run to verify they pass**

Run: `venv/bin/python -m pytest tests/test_fallback_prompt.py -q`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/mapper.py tests/test_fallback_prompt.py
git commit -m "feat: add the definitions-based LLM fallback prompt builder"
```

---

### Task 4: Strict schema, new `classify_single_row`, wiring and cached tokens

This is the behaviour change. Keep it one commit so it can be reverted alone if the A/B fails (Task 8).

**Files:**
- Modify: `backend/mapper.py` — `classify_single_row` (`:476`), `run_llm_batch_async` (`:534`), the fallback block in `run_mapping_step4` (`:835-893`), the defaults dict (`:593`)
- Modify: `app.py` — add `"llm_definition_set": "catalog"` to `MAPPER_CONFIG`
- Rewrite: `tests/test_llm_score_context.py` → delete it; its subject (similarity lines, gap note) is gone
- Modify: `tests/test_mapping_cost_controls.py:25-31`, `tests/test_cost_tracking.py:130-160`, `tests/test_history_template_knn.py:129-131`
- Test: `tests/test_fallback_prompt.py` (extend)

**Interfaces:**
- Consumes: `build_fallback_prompt`, `NEIGHBOUR_HEADING`, `MAX_PROMPT_NEIGHBOURS` (Task 3); `get_definitions` (Task 1); `_make_usage(..., cached_input_tokens=0)` (Task 2).
- Produces:
  - `FALLBACK_RESPONSE_FORMAT: dict` — `{"type": "json_schema", "name": "event_code_mapping", "strict": True, "schema": {"type": "object", "properties": {"reasoning": {"type": "string"}, "code": {"type": "string", "enum": [<32 codes in CODES order>]}, "confidence": {"type": "number", "description": "Your certainty from 0 to 1 that code is correct."}}, "required": ["reasoning", "code", "confidence"], "additionalProperties": False}}` — property order exactly reasoning, code, confidence.
  - `async classify_single_row(async_client, row_text: str, neighbours: list[dict], definitions: dict[str, str], model_name: str, semaphore, health=None) -> tuple[dict | None, dict]`; usage dict keys `input_tokens`, `output_tokens`, `cached_input_tokens`, `model`. Calls `responses.create(model=, instructions=, input=, text={"format": FALLBACK_RESPONSE_FORMAT})`. Returns `None` result when `resp.status == "incomplete"`.
  - `tasks_data` items: `{"index": idx, "text": row_text, "neighbours": list[dict]}`; `run_llm_batch_async(api_key, tasks_data, model_name, definitions, progress_callback=None, health=None)`; aggregated usage adds `cached_input_tokens`.
  - `run_mapping_step4` resolves `get_definitions(cfg["llm_definition_set"])` right after the config merge (before any embedding call) and passes it down; neighbours = `_historical_matches(df_hist, history_rankings[pos], MAX_PROMPT_NEIGHBOURS)` or `[]`.
- Removed: `CE_NO_SIGNAL_THRESHOLD`, the all-32 candidate fallback, `hist_str`, the contrastive block. `find_contrastive_example` / `get_similar_historical_entries` stay (tested and used elsewhere); only their prompt use goes.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_fallback_prompt.py`)

```python
import asyncio, json
from unittest.mock import AsyncMock, Mock
import pandas as pd
import pytest
from backend.mapper import classify_single_row, FALLBACK_RESPONSE_FORMAT

def _resp(payload, cached=None, status="completed"):
    details = None if cached is None else Mock(cached_tokens=cached)
    return Mock(output_text=json.dumps(payload), status=status,
                usage=Mock(input_tokens=100, output_tokens=20, input_tokens_details=details))

def _classify(resp):
    client = Mock(); client.responses.create = AsyncMock(return_value=resp)
    out = asyncio.run(classify_single_row(client, "row", [], DEFS, "gpt-6-luna", asyncio.Semaphore(1)))
    return out, client.responses.create.call_args.kwargs

def test_request_uses_strict_schema_with_all_32_codes_reasoning_first():
    (_, _), kwargs = _classify(_resp({"reasoning": "r", "code": "DEL", "confidence": 0.9}, cached=0))
    fmt = kwargs["text"]["format"]
    assert fmt is FALLBACK_RESPONSE_FORMAT and fmt["strict"] is True
    assert fmt["schema"]["properties"]["code"]["enum"] == [c for c, _, _ in CODES]
    assert list(fmt["schema"]["properties"]) == ["reasoning", "code", "confidence"]
    assert kwargs["instructions"] == build_fallback_prompt("row", [], DEFS)[0]

def test_cached_tokens_are_reported():
    (_, usage), _ = _classify(_resp({"reasoning": "r", "code": "DEL", "confidence": 0.9}, cached=64))
    assert usage == {"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 64, "model": "gpt-6-luna"}

def test_missing_token_details_count_as_zero_cached():
    (_, usage), _ = _classify(_resp({"reasoning": "r", "code": "DEL", "confidence": 0.9}))
    assert usage["cached_input_tokens"] == 0

def test_incomplete_response_is_no_decision():
    (result, _), _ = _classify(_resp({"reasoning": "r", "code": "DEL", "confidence": 0.9}, status="incomplete"))
    assert result is None

def test_unknown_definition_set_fails_before_any_spend():
    from backend.mapper import run_mapping_step4
    client = Mock()
    df = pd.DataFrame({"Statuscode": ["1"], "Reasoncode": [""], "Description": ["x"]})
    with pytest.raises(ValueError, match="catalog-no-keywords"):
        run_mapping_step4(client, df, "gpt-6-luna", config={"llm_definition_set": "catlog"})
    client.embeddings.create.assert_not_called()
```

Also add to `tests/test_mapping_explainability.py` (it has the `_run`/`_llm_response` harness):

```python
def test_invented_code_from_the_model_becomes_llm_failed():
    create = AsyncMock(return_value=_llm_response({"code": "XYZ", "confidence": 0.9}))
    df = _run(["clearwin row"], threshold=1.0, ce_logits=CLEAR, llm_create=create)
    assert df.loc[0, "source"] == "llm-failed"
```

Existing harnesses build usage as bare `Mock`s, whose auto-attributes (`input_tokens_details.cached_tokens`) are `Mock`s, not ints: treat any non-`int` `cached_tokens` as 0.

- [ ] **Step 2: Run to verify they fail**

Run: `venv/bin/python -m pytest tests/test_fallback_prompt.py -q`
Expected: FAIL (`ImportError: FALLBACK_RESPONSE_FORMAT`).

- [ ] **Step 3: Implement** the interfaces above in `backend/mapper.py`; add the `MAPPER_CONFIG` key in `app.py` and `"llm_definition_set": "catalog"` to `run_mapping_step4`'s defaults.

- [ ] **Step 4: Update the old-prompt tests**
  - `git rm tests/test_llm_score_context.py`.
  - `tests/test_mapping_cost_controls.py`: call `classify_single_row(client, "input", [], get_definitions("catalog"), "test", asyncio.Semaphore(1))`; give the response `status="completed"` and `usage.input_tokens_details=None`; expected usage gains `"cached_input_tokens": 0`.
  - `tests/test_cost_tracking.py::test_run_llm_batch_async_returns_tuple`: tasks `[{"index": 0, "text": "test", "neighbours": []}]`, pass `get_definitions("catalog")` as `definitions`, set `status`/`input_tokens_details`; assert `raw_usage["cached_input_tokens"] == 0`.
  - `tests/test_history_template_knn.py:129-131`: split on `NEIGHBOUR_HEADING`, assert `examples.count("| hist input") == 3` and `"distractor" not in examples`.

- [ ] **Step 5: Run the full suite and the eval gate**

Run: `venv/bin/python -m pytest tests/ -q && venv/bin/python -m pytest -m eval -q`
Expected: all pass; the eval gate passes unchanged (free tiers untouched).

- [ ] **Step 6: Commit**

```bash
git add backend/mapper.py app.py tests/test_fallback_prompt.py tests/test_mapping_explainability.py \
  tests/test_mapping_cost_controls.py tests/test_cost_tracking.py tests/test_history_template_knn.py
git commit -m "feat: send all 32 definitions and top-5 history rows to the LLM fallback with a strict schema"
```

(`git rm` already staged the deletion.)

---

### Task 5: A/B tooling — `--definitions` flag and paired comparison script

**Files:**
- Modify: `scripts/validate_phase1.py` (argparse, config, metadata)
- Create: `scripts/compare_validation_runs.py`
- Modify: `scripts/README.md` (one paragraph on both)
- Test: `tests/test_compare_validation_runs.py`

**Interfaces:**
- Produces: `validate_phase1.py --definitions NAME` sets `config["llm_definition_set"]` and is recorded in metadata as `"llm_definition_set"`.
- Produces: `paired_comparison(baseline: pd.DataFrame, arm: pd.DataFrame, min_support: int = 20) -> dict` with keys `llm_rows`, `baseline_accuracy`, `arm_accuracy`, `only_baseline_right`, `only_arm_right`, `mcnemar_p`, `arm_llm_failed`, `non_llm_mismatches`, `per_code` (`{code: {"support", "baseline", "arm", "delta"}}` for expected codes with support ≥ `min_support`). LLM rows = rows whose **baseline** `source` is `llm-batch` or `llm-failed`. McNemar = `scipy.stats.binomtest(only_arm_right, only_arm_right + only_baseline_right, 0.5).pvalue` (1.0 when no discordant pairs). Raises `ValueError` if the two frames differ in length or in `Statuscode`/`Reasoncode`/`Description` at any position (compare after `fillna("")`).
- CLI: `compare_validation_runs.py BASELINE.csv ARM.csv [--json ARM.json] [--cached-rate USD_PER_M]` prints the dict as JSON plus, with `--json`, `step4_llm` input/cached/output tokens and cost at `PRICING` rates (cached tokens at `--cached-rate` if given, else full input rate).

- [ ] **Step 1: Write the failing tests**

```python
import pandas as pd, pytest
from scripts.compare_validation_runs import paired_comparison

def frame(sources, codes, expected):
    n = len(codes)
    return pd.DataFrame({"Statuscode": [str(i) for i in range(n)], "Reasoncode": [""] * n,
                         "Description": [f"d{i}" for i in range(n)], "source": sources,
                         "final_code": codes, "needs_review": [True] * n, "expected_code": expected})

def test_counts_only_baseline_llm_rows_and_discordant_pairs():
    base = frame(["llm-batch", "llm-batch", "llm-failed", "history-knn"], ["A", "B", "C", "D"], ["A", "X", "C", "D"])
    arm = frame(["llm-batch", "llm-batch", "llm-batch", "history-knn"], ["X", "X", "C", "D"], ["A", "X", "C", "D"])
    r = paired_comparison(base, arm, min_support=1)
    assert r["llm_rows"] == 3
    assert (r["only_baseline_right"], r["only_arm_right"]) == (1, 1)
    assert r["baseline_accuracy"] == r["arm_accuracy"] == pytest.approx(2 / 3)
    assert r["mcnemar_p"] == pytest.approx(1.0) and r["non_llm_mismatches"] == 0

def test_non_llm_row_differences_are_counted():
    base = frame(["history-knn"], ["D"], ["D"]); arm = frame(["history-knn"], ["E"], ["D"])
    assert paired_comparison(base, arm)["non_llm_mismatches"] == 1

def test_misaligned_rows_are_rejected():
    base = frame(["llm-batch"], ["A"], ["A"]); arm = base.assign(Description=["other"])
    with pytest.raises(ValueError):
        paired_comparison(base, arm)
```

- [ ] **Step 2: Run to verify they fail**

Run: `venv/bin/python -m pytest tests/test_compare_validation_runs.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement** the script and the flag. A non-LLM mismatch = any of `source`, `final_code`, `needs_review` differs on a row outside the LLM set.

- [ ] **Step 4: Run to verify they pass**

Run: `venv/bin/python -m pytest tests/test_compare_validation_runs.py -q && venv/bin/python scripts/validate_phase1.py --prepare-only --definitions catalog-no-keywords`
Expected: 3 passed; the prepare-only JSON shows `"llm_definition_set": "catalog-no-keywords"` and 8,815 / 2,163 rows.

- [ ] **Step 5: Commit**

```bash
git add scripts/validate_phase1.py scripts/compare_validation_runs.py scripts/README.md tests/test_compare_validation_runs.py
git commit -m "chore: add --definitions and a paired run comparison for the Q2 A/B"
```

---

### Task 6: Pre-flight probe (gate for the A/B spend)

**Files:** scratch script in the session scratchpad, not committed.

- [ ] **Step 1: Look up GPT-6 Luna's cached-input price and the minimum cacheable prompt length** in the current OpenAI docs (pricing page, prompt caching guide; also whether `prompt_cache_key` exists for the Responses API). Record the values and the source URL.

- [ ] **Step 2: Run the probe** — for each set (`catalog`, `catalog-no-keywords`): build the prompt for one holdout row with `build_fallback_prompt`, call `responses.create` twice with `model="gpt-6-luna"` and `FALLBACK_RESPONSE_FORMAT`, print `status`, `output_text`, `input_tokens`, `cached_tokens`.

Expected: strict schema accepted (valid JSON, `code` in the 32); first call's `input_tokens` recorded per set; second call `cached_tokens > 0` for every set above the minimum length.

- [ ] **Step 3: Gate**
  - Schema rejected → stop, report to the owner (spec: no silent fallback).
  - `catalog-no-keywords` below the cacheable minimum → note it; that arm runs uncached and its cost comparison is flagged as skewed. Continue.

---

### Task 7: A1/A2 runs and scoring

**Files:** outputs only (gitignored).

- [ ] **Step 1: Confirm A0 finished and score it**

Run: `venv/bin/python scripts/compare_validation_runs.py input_examples/validate_phase1_parity_2026-12-22_gpt-6-luna.csv input_examples/validate_phase1_q2_2026-12-22_a0.csv`
Expected: `non_llm_mismatches` 0 (or only the ≈0.1–0.2% tie rows documented in Q0 step 3a — list them if > 0). **Noise floor** = |A0 − baseline| LLM-row accuracy.

- [ ] **Step 2: Run A1 then A2, sequentially** (not in parallel — the nano run showed connection bursts at 15 concurrent):

```bash
set -a; . ./.env; set +a
for arm in catalog catalog-no-keywords; do
  tag=$([ $arm = catalog ] && echo a1 || echo a2)
  venv/bin/python scripts/validate_phase1.py --model gpt-6-luna --definitions $arm \
    --decisions input_examples/validate_phase1_q2_2026-12-22_$tag.csv \
    > input_examples/validate_phase1_q2_2026-12-22_$tag.json \
    2> input_examples/validate_phase1_q2_2026-12-22_$tag.err
done
```

Expected: exit 0 each; `llm-failed` from connection errors ≤ 1% of LLM rows (else rerun that arm).

- [ ] **Step 3: Score** each arm against the baseline, and A2 against A1:

Run: `compare_validation_runs.py <baseline.csv> <a1.csv> --json <a1.json> [--cached-rate X]`, same for a2, then `<a1.csv> <a2.csv>`.

**A0 result (2026-12-22):** 59.46% vs baseline 59.46%, 31/31 discordant rows (5.3% of LLM rows flip between identical runs), 0 `llm-failed`, $0.162. The noise floor of rule 1 is therefore 0 points, so rule 1 reduces to McNemar p < 0.05 against the baseline. Per-code run-to-run noise reaches 6 points on ~30-row codes (OFD −5.9), which matters for rule 4. Choosing the better of A1/A2 and then testing it at 0.05 makes the effective α about 0.10; report both arms' p-values.

**Failure attribution for rule 2:** `--json` adds `arm_llm_errors` (connection / incomplete / other `LLM Error:` lines). Invalid-code failures print nothing, so they are `arm_llm_failed` minus the sum of `arm_llm_errors`.

- [ ] **Step 4: Apply the acceptance rule from the spec** (better arm must: beat 59.5% by more than the noise floor with McNemar p < 0.05; 0 invalid-code `llm-failed`; cost ≤ $0.50; no code with ≥ 20 paired rows down > 10 points — check INF, WRN, ERR, WAD/UTD). Default set: the passing arm with higher accuracy; within the noise floor of each other → `catalog-no-keywords`.

---

### Task 8: Decide, document, wrap up

**Files:**
- Modify: `app.py` (`MAPPER_CONFIG["llm_definition_set"]`), `backend/mapper.py` defaults — only if the winner is `catalog-no-keywords`
- Modify: `docs/plans/2026-12-21-architecture-audit.md` (Status "Resume here" block: Q2 results), `docs/plans/2026-12-22-q2-llm-fallback-prompt-design.md` (Status line), `ARCHITECTURE.md:38` (LLM fallback description)

- [ ] **Step 1 (pass): set the default** to the winning set in both places; run `venv/bin/python -m pytest tests/ -q`; commit `feat: default the LLM fallback to the <set> definitions`.

- [ ] **Step 1 (fail): drop the prompt change by hand, not by `git revert`.** Commit b2aadef (Task 4) also carries the mapper-side cached-token plumbing, so a plain revert would lose it (review finding, 2026-12-22). Restore the old prompt path in `classify_single_row` and the fallback block of `run_mapping_step4` (old signature, CE shortlist, `hist_str`, contrastive example, `json_object`) and remove `build_fallback_prompt` with its tests, but **keep** `_cached_input_tokens`, the `cached_input_tokens` usage key and its aggregation in `run_llm_batch_async`, `backend/code_definitions.py`, and `compare_validation_runs.py`. Remove the then-dead `llm_definition_set` key (`app.py`, mapper defaults) and `validate_phase1.py --definitions`, so no report records a set that was not used. Restore `tests/test_llm_score_context.py` from `main`. Run the full suite; commit as `revert:`-style `fix:` with the reason.

- [ ] **Step 2: Real Step-4 run in the app** (pass case only): run Step 4 on `input_examples/TOF.pdf` with GPT-6 Luna via the `run` skill; confirm LLM rows map, nothing is `llm-failed`, the cost panel shows Step 4 without error. Costs cents.

- [ ] **Step 3: Record results** in the audit status block (per arm: LLM-row accuracy, holdout accuracy, macro-F1, McNemar, tokens incl. cached, cost, wall time, top confusions, calibration bands; decision) and set the design note's Status line. Update `ARCHITECTURE.md:38` if the prompt shipped.

- [ ] **Step 4: Commit the docs**

```bash
git add docs/plans/2026-12-21-architecture-audit.md docs/plans/2026-12-22-q2-llm-fallback-prompt-design.md ARCHITECTURE.md
git commit -m "docs: record the Q2 A/B result"
```

- [ ] **Step 5: Hand over** for docs-sync and the PR (owner decides on release; the prompt change is `feat` → minor bump).
