# Q2 — LLM fallback prompt rewrite (design)

Roadmap item Q2 in [2026-12-21-architecture-audit.md](2026-12-21-architecture-audit.md). Status: approved 2026-12-22; implemented and A/B-tested on branch `feat/q2-llm-fallback-prompt`. Result: `catalog-no-keywords` ships as the default (results in the audit's status block).

## Why

Since Q1, the LLM only sees rows whose wording the history does not know (54.5% of the Q0 holdout). On those rows GPT-6 Luna is right **59.5%** of the time (Q0 step 3c parity run, 1,179 rows). The prompt it gets is weak:

- The cross-encoder scores below 0.20 on nearly every such row, so the row gets **all 32 codes as short labels with a fake `similarity: 0%` line and no definitions**. Definitions are only sent for a ≤3-code shortlist (`classify_single_row`, `backend/mapper.py:476`).
- History neighbours appear as 3 lines without cosine, plus a "contrastive" example tied to the CE top-1.
- Output is plain `json_object`; an invented code becomes `llm-failed`.

The top errors sit at the INF/WRN/ERR boundary and WAD→UTD — exactly where definitions should help, unless they contradict the history's conventions (Q4).

## Goals

- Every LLM row gets the same static prefix: labelling conventions + all 32 codes **with definitions**.
- Per row: the input row and its **top-5 history neighbours with cosine and code**.
- Strict structured output: `code` is an enum of all 32 → no invalid-code `llm-failed` by construction.
- Definition sets are **swappable** so the Q4 "Use for / Not for" lines can be added later as a new set and measured.
- Record `cached_tokens` so the real cost of a ~3× longer prompt is visible.
- Measure on the Q0 holdout against the Luna baseline before it ships.

## Non-goals

- Q4 itself (deciding catalog vs history conventions). Only the slot for it.
- Q3 (sending 3/5 and 4/5 k-NN bands to the LLM), Q6 (removing the cross-encoder), Q5 (retrieval fixes).
- Changing the review rule: every LLM decision stays `needs_review=True`, so the unreviewed-error rate (0.60%) is unchanged by construction.
- Changing the plain CSV export or `PLAIN_EXPORT_COLUMNS`.
- Pricing cached tokens in the app (follow-up; see Cost).

## Anti-goals

- Shipping a prompt that is not measurably better than the baseline on identical rows.
- Restricting the model to the CE shortlist (removes today's freedom of choice; the CE top-1 is right ~20–24%).
- Batching several rows into one request (row-independence invariant).
- Editing `CODES` in `codes.py`: the keyword boost and catalog embeddings read it.

## Approaches (definition storage)

| | Approach | Trade-off | |
|---|---|---|---|
| a | Python module `backend/code_definitions.py` with named sets, picked by one `MAPPER_CONFIG` key | Test-checked, no loader; domain owner cannot edit directly | **Chosen** |
| b | One Markdown/YAML file per set under `definitions/`, loaded and validated at startup | Owner-editable; needs loader + validation | Rejected for now: Q4 lines will likely come back as a list from a conversation, not as direct edits; moving to files later is cheap |

## Design

### 1. `backend/code_definitions.py`

- `DEFINITION_SETS: dict[str, dict[str, str]]`, code → definition text, in `CODES` order.
- **Derived from `CODES` at import, not pasted**, so it cannot drift from `codes.py`:
  - `catalog`: the long text as is (EN + DE + `Keywords:` tail).
  - `catalog-no-keywords`: the long text with the trailing `Keywords: …` part stripped.
- `get_definitions(name)` raises `ValueError` on an unknown set name.
- Later Q4 adds e.g. `conventions` (catalog-no-keywords + "Use for / Not for" lines) as a third entry.

Size check (chars/4 estimate): `catalog` ≈ 2,200 tokens, `catalog-no-keywords` ≈ 1,050 tokens. Real counts come from the API probe (step 6).

### 2. Pure prompt builder

`build_fallback_prompt(row_text, neighbours, definitions) -> (instructions, input)` in `backend/mapper.py`, no API call, testable and countable.

- **`instructions` (static, identical for every row and run with the same set → cacheable prefix):** role; task; short neutral labelling conventions (map the event the carrier reports; history neighbours show how this company labels — weigh them by similarity; definitions describe the code catalog); the 32 codes with `code (short label): definition`; output guidance.
- **`input` (per row):** the structured row text (`Status code … Reason code … Description …`, as today) and up to 5 history neighbours as `code  cosine  description`, highest first. With no neighbours, the block says so.
- **Dropped:** the `similarity: 0%` lines, the CE gap note, the CE-shortlist branch (incl. `CE_NO_SIGNAL_THRESHOLD`), and the contrastive example (the top-5 with codes covers it). The CE still runs and fills the `candidates` explanation column; it no longer reaches the prompt.

Conventions text is kept neutral on purpose: anything that decides INF vs ETA etc. is Q4.

### 3. Strict schema

`text.format = {"type": "json_schema", "name": "event_code_mapping", "strict": true, "schema": …}`:

- `reasoning` (string), `code` (enum of the 32 codes), `confidence` (number); all required; `additionalProperties: false`.
- **Order: `reasoning` before `code`**, so the model writes its justification before committing to a code (structured output is generated in schema order).
- `confidence` range 0–1 is stated in the description; `_parse_llm_confidence` keeps validating it.
- `_apply_llm_result` keeps its `in _CODE_DEFINITIONS` guard as defence in depth.

### 4. Selection

- `MAPPER_CONFIG["llm_definition_set"]`, default `"catalog"` **until the A/B decides**; the winner becomes the default in the same PR.
- `run_mapping_step4` resolves the set once per run and passes the definitions down; `classify_single_row` takes `(async_client, row_text, neighbours, definitions, model_name, semaphore, health=None)`.
- `scripts/validate_phase1.py --definitions <set>` overrides the config key and records it in the report metadata.

### 5. Cached-token plumbing

- `classify_single_row` reads `resp.usage.input_tokens_details.cached_tokens` (0 if absent) into the raw usage as `cached_input_tokens`.
- `run_llm_batch_async` sums it.
- `app.py` `_make_usage` / `_add_step_cost` accept and carry the key (today `_make_usage(**raw_usage)` would raise `TypeError`); cost formula unchanged until a cached rate is verified.
- `validate_phase1.py` reports it in `mapping_usage`.

Note: 15 requests start at once, so the first wave runs on a cold cache; hits start once the first response has been written. `prompt_cache_key` on the request may raise the hit rate — use it only if the current OpenAI docs confirm it for the Responses API.

### 6. Pre-flight probe (before any A/B spend)

One real call per set with GPT-6 Luna on a holdout row (≈ $0.001):
- strict `json_schema` with a 32-value enum is accepted;
- real `input_tokens` of each prefix — if `catalog-no-keywords` falls under the provider's minimum cacheable length (1,024 tokens to date; check the docs), that arm runs uncached and the cost comparison is skewed; record it.
- a second call shows `cached_tokens > 0`.

If strict schema is rejected, stop and report back; do not fall back silently.

## A/B run and acceptance rule (fixed before running)

**Setup:** `validate_phase1.py --model gpt-6-luna`, LLM on, `MAPPER_CONFIG`, the Q0 step-3a split (`GroupShuffleSplit(random_state=42)` → deterministic; 8,815 / 2,163 rows). Before scoring, join each run's decisions CSV to `input_examples/validate_phase1_parity_2026-12-22_gpt-6-luna.csv` on row position + `Statuscode`/`Reasoncode`/`Description` and confirm all non-LLM rows have identical source, code and review flag.

**Arms:**
- **A0 (noise floor, recommended):** current prompt rerun on `main` code, ≈ $0.17, ~17 min. Without it, a gain of ~2 points cannot be told apart from run-to-run noise.
- **A1:** new prompt, `catalog`.
- **A2:** new prompt, `catalog-no-keywords`.

Total ≈ $1 worst case (A1/A2 up to ~3× baseline each without cache hits).

**Ship the new prompt if the better of A1/A2, on the 1,179 LLM rows:**
1. beats the Luna baseline (59.5%) by more than the A0-vs-baseline difference, with paired McNemar exact p < 0.05;
2. has 0 `llm-failed` from invalid codes (connection failures reported separately; rerun if > 1%);
3. costs ≤ 3× the baseline run ($0.50), counting `cached_tokens` at the verified cached rate if one exists, else at full rate;
4. drops no code with ≥ 20 paired rows by more than 10 points (check INF, WRN, ERR, WAD/UTD explicitly).

**Default set:** the arm that meets the rule with the higher accuracy; if A1 and A2 are within the A0 noise floor, `catalog-no-keywords` (cheaper, and it avoids the keyword contradictions found in Q5).

**If neither arm meets the rule:** do not ship the prompt change. Record the result in the audit, keep the definitions module and cached-token plumbing (useful either way, merged as separate commits), and make Q4 the prerequisite for a second attempt.

Report per arm: LLM-row accuracy, holdout accuracy, macro-F1, per-code P/R on LLM rows, top confusions, McNemar vs baseline (and A1 vs A2), input/cached/output tokens, cost, wall time, calibration bands. Raw outputs saved locally under `input_examples/validate_phase1_q2_2026-12-22_<arm>.{csv,json,err}` (gitignored); the summary goes into the audit's status block.

## Tests

- `code_definitions`: every set covers exactly the 32 codes in `CODES` order; every `catalog` entry has exactly one `Keywords:` tail; no `catalog-no-keywords` entry contains `Keywords:`; unknown set → `ValueError`.
- `build_fallback_prompt`: instructions identical across different rows (cache invariant); all 32 codes present; neighbours sorted, capped at 5, with cosine and code; no-neighbour case; no `similarity:` text.
- `classify_single_row` with a fake client: sends the strict schema with the 32-code enum; reads `cached_tokens`; tolerates missing `input_tokens_details`.
- Cost tracking: `cached_input_tokens` survives `run_llm_batch_async` aggregation and `_add_step_cost`.
- **Rewrite, not patch:** `tests/test_llm_score_context.py` mirrors the old `similarity:` formatting and is obsolete; `tests/test_mapping_cost_controls.py` calls `classify_single_row` positionally and needs the new signature.
- `pytest -m eval` must still pass (free tiers unchanged).

## Left to the builder

- Exact wording of the role, conventions and output guidance.
- Neighbour line format and how the structured row text is quoted.
- Whether the probe lives in a scratch script (not committed) or as a `validate_phase1.py` option.
- Commit split and Conventional Commit types (dev tooling → `chore:`; the prompt change is an app behaviour change).
