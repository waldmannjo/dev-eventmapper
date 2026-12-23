# Architecture & Mapping-Quality Audit — Eventmapper

**Date:** 2026-12-21 · **Base:** `main` @ a9422aa (v2.1.0)
**Method:** 6 read-only analysts (mapping engine, data/eval, LLM steps 0–3, cost, app architecture, reliability/ops) + 3 adversarial verifiers that re-opened every cited line and re-ran measurements. No OpenAI calls were made; all numbers are offline.
**Evidence labels:** **[M]** measured offline · **[I]** inferred/modeled · **[P]** measured on a *proxy* (history vectors used as queries — production queries use a different template, see Q1; treat as upper bounds).

Reproducible measurements: `scripts/offline_eval.py knn` (k-NN leave-one-out per threshold, consensus band and residual rows), `scripts/offline_eval.py keywords` (keyword/BM25 diagnostics) and `scripts/offline_eval.py pipeline` (leave-one-out replay of exact lookup → k-NN → review rule; asserted by `pytest -m eval`). The original agent scratch scripts and raw findings were in a session scratchpad that has since been cleared; the integrity fixes from §2 (I1–I7) were merged in PR #37.

---

## Status 2026-12-22

**Resume here (end of session 2026-12-23):**
- **Q2 done (branch `feat/q2-llm-fallback-prompt`, PR pending):** the LLM fallback now sends every row the same static prefix (conventions + all 32 codes with definitions), its top-5 history neighbours with code and cosine, and a strict `json_schema` (`code` = enum of the 32). Definition sets live in `backend/code_definitions.py`; `MAPPER_CONFIG["llm_definition_set"]` picks one. Design: [2026-12-22-q2-llm-fallback-prompt-design.md](2026-12-22-q2-llm-fallback-prompt-design.md), plan: [2026-12-22-q2-llm-fallback-prompt.md](2026-12-22-q2-llm-fallback-prompt.md).
  - **A/B on the Q0 step-3a split** (1,179 LLM rows, gpt-6-luna, `MAPPER_CONFIG`; acceptance rule fixed before the runs). Non-LLM rows identical in every run.

    | Run | LLM-row acc. | Discordant (base/arm) | McNemar p | Holdout acc. / macro-F1 | Cost | Worst code |
    |---|---|---|---|---|---|---|
    | Baseline (old prompt, parity run) | 59.5% | | | 74.3% / 0.648 | $0.165 | |
    | A0 (old prompt rerun, noise floor) | 59.5% | 31/31 | 1.0 | 74.3% / 0.640 | $0.162 | OFD −5.9 |
    | A1 `catalog` | 63.0% | 62/104 | 0.0014 | 76.3% / 0.666 | $0.139 | ITR −10.7, ERR −10.3 ✗ |
    | **A2 `catalog-no-keywords`** | **64.4%** | 54/112 | 8e-6 | **77.0% / 0.674** | **$0.125** | ITR −7.1, IOD −6.8, ERR −6.4 |

  - **Decision: A2 ships, `catalog-no-keywords` is the default.** It is the only arm that met all four rules (beat the baseline beyond the A0 noise floor at p < 0.05; 0 invalid-code `llm-failed`; cost ≤ 3× baseline; no code with ≥ 20 rows down > 10 points). A2 vs A1 alone: 64.4% vs 63.0%, p = 0.08.
  - **Noise:** A0 flipped 62 of 1,179 LLM rows (5.3%) with an unchanged prompt; per-code swings reach 6 points on ~30-row codes. Picking the better of two arms makes the effective α ≈ 0.10; A2 also passes at 0.025.
  - **Per code (A2 vs baseline):** WAD 39% → 89% (the WAD→UTD confusion is gone), MPW +16, INF +7, UTD +8. **ERR drops in both arms** (−10.3 / −6.4), so it is likely real, not noise — a Q4 candidate. INF↔WRN remains the top confusion (~50 rows).
  - **Cost:** the prompt is longer (A2 ≈ 1,310 input tokens per row, `catalog` ≈ 2,450), but 92% of input tokens came from the prompt cache (gpt-6-luna cached input $0.01 vs $0.10 per 1M), so A2 is 24% cheaper than the old prompt. Pre-flight probe: top-level `instructions` are cached as a prefix on gpt-6-luna; only each row's ~35-token tail is a cache write. Cached tokens are reported as `cached_input_tokens`, and the app's cost display charges them at gpt-6-luna's `cached_input` rate in `PRICING` ($0.01); models without a verified cached rate still charge the full input rate. Cache writes (1.25× input, ~35 tokens per row) are not priced separately.
  - **Calibration (A2):** confidence ≥ 0.95 covers 372 rows at 83.1%; 0.85–0.95 444 at 62.8%; below 0.85 363 at ~47%. Every LLM decision stays `needs_review`.
  - **Real Step-4 run in the app (2026-12-23):** the 74 TOF rows from `input_examples/final_mapping_explained.csv` via "Test: Direct Mapping": 68 `history-exact`, 3 `history-knn`, 3 `llm-batch`, 0 `llm-failed`, 6 flagged for review; all 74 codes equal the 2026-12-22 run; Step-4 LLM cost $0.0009.
  - Tools: `validate_phase1.py --definitions`, `scripts/compare_validation_runs.py` (paired comparison, McNemar, per-code deltas, tokens incl. cached, `LLM Error:` lines by kind). Raw outputs (gitignored): `input_examples/validate_phase1_q2_2026-12-22_{a0,a1,a2}.{csv,json,err}`.
  - **Next:** Q4 (catalog vs history conventions, domain owner) now matters, since definitions reach the LLM: add a `conventions` set (catalog-no-keywords + "Use for / Not for" lines for INF/WRN/ERR, ETA/INF, WAD/UTD …) and rerun the same A/B against A2. Q3 (route 3/5 and 4/5 k-NN bands to the Q2 prompt) is unblocked.
- Q1 (exact lookup + description-only k-NN) and Q1b (history encoding repair) are merged in PR #40 and released as v2.2.0 (PR #41).
- GPT-6 Luna is the default model for every step, then Terra and Sol; GPT-5.x stays selectable, marked outdated (§6 decision 1, PR #42), released as v2.3.0 (PR #43). Checked on TOF.pdf, then in the Q0 parity run (step 3c below): Luna beats nano on the same LLM rows.
- **Q0 steps 1–2 merged** in PR #45 (merge faec30e, no release); step 3a merged in PR #47 (merge e2d672f). Step 3 is done:
  - **Gold set (local only, `input_examples/` is gitignored):** fixed the sheet references in `input_examples/few-shot-examples.md`. DPDDE reason codes are in sheet "Additional_Exception Codes", not "Additional Exchange Codes". The POSTCH entry was a copy of DACHSERAO's; it now points to sheet "Events" (status codes) and sheet "Subevents" (reason codes). The owner confirmed on 2026-12-22 that the Subevents are POSTCH's reason codes. Separately, the invalid `TRA` code in `test_mapping_evaluation.py` is now `ITR`.
  - **Gate:** `pytest -m eval` (`tests/test_offline_eval_gate.py`, ~20 s, free) asserts floors on `scripts/offline_eval.py pipeline` and `keywords`. `pipeline` replays the 2.2.0 free tiers leave-one-out on the real history: exact lookup, then k-NN, then the review rule, with `MAPPER_CONFIG`'s k-NN settings. It reports per-source precision, per-code P/R, confusions and the unreviewed-error rate. The gate skips when the cache is missing or stale. There is no CI, so "gate" means local, opt-in.
  - **Baseline 2026-12-22** (10,978 rows). *Seen* (the description may occur elsewhere in the history): 70.8% decided at 95.1% precision. Exact lookup: 35.8% of rows at 96.1%. k-NN: 35.0% at 94.1% (5-of-5 98.6%, reviewed bands 81.5%). Unreviewed-error rate 1.75% of rows. *Unseen* (new wording): k-NN decides 49.1% at 91.7% (5-of-5 97.3%), unreviewed-error rate 0.97%.
  - **Finding: single-copy exact matches agree with the new row's code only ~90% of the time** (exact_single_copy_precision 0.901; 9.0% of rows). Among descriptions that occur exactly twice in the history, 49 pairs carry two different codes (`offline_eval.py pipeline --pairs`). **All 49 pairs have different carrier status/reason codes**, so they are not duplicates with a wrong label. The carrier's code is what tells them apart: "…: collect from receiver" is PUP with reason STA28 and OFD with STA36, for every status code; "sorted - forwarded …" is HOU for SRTEDAA and HIN for SRTEDEE. Forcing one code per pair would make those descriptions exact matches that skip review, with half of them wrong, so the pairs stay as they are.
  - **Tried and reverted 2026-12-22: review single-copy exact matches.** Commit adb0181 let an exact match skip review only with 2+ agreeing history copies. History-wide replay looked good: seen rows that skip review went 61.5% → 52.5%, their precision 97.2% → 98.4%, unreviewed-error rate 1.75% → 0.86%. **A real Step-4 run on TOF.pdf** (app, GPT-6 Luna, 72 rows: 66 `history-exact`, 3 `history-knn`, 3 LLM) **flagged 69 of 72 rows instead of 6**: 63 of the 66 exact matches rest on a single history copy. That copy is the same TOF event in another code format: the history stores status and reason code joined and padded (input `27/01` = history `2701`, `40` = `4000`, `7` = `700`), so a plain code comparison matched 0 of 63. The ~10% disagreement comes from identical text under *different* carrier codes. Re-importing a known carrier, the main use case, does not have that problem, and the rule cost it nearly the whole review load Q1 had removed. **Owner decision: revert** (commit 7f8ea6d). Single-copy exact matches skip review again, as decided under Q1 below, and the gate floors are back at the values above.
  - **Follow-up (optional, measure first):** a code-aware rule. Flag a single-copy exact match only when the input's status/reason code clearly differs from the history copy's, after normalizing the joined/padded history format. It needs a normalization rule that holds across carriers; measure it on the gate and on TOF before shipping.
  - **Q0 step 3a done 2026-12-22:** `validate_phase1.py` now takes embeddings from the history cache wherever the text matches (training index and description-only k-NN queries; only the structured query template and the 32 catalog texts go to the API), passes `MAPPER_CONFIG`, repairs mojibake like the app, takes `--max-llm-rows`, and reports per-code P/R, per-source unreviewed accuracy, the unreviewed-error rate and top confusions. `scripts/README.md` describes the real split. **Baseline** (`--max-llm-rows 0`, real mapper, 8,815 training / 2,163 holdout rows by normalized description, so no `history-exact`; 60,475 embedding tokens ≈ $0.008, 14 min, almost all cross-encoder CPU): `history-knn` decides 45.5% at 92.2% (unreviewed 712 rows at 98.2%, reviewed 272 at 76.5%), unreviewed-error rate 0.60%. **It agrees with the gate's *unseen* replay** (49.1% at 91.7%, 5-of-5 97.3%, 0.97%); the lower coverage fits the 80% index. **Row-level check:** replaying the gate's vote on the same split (cached vectors, k 5, 0.93, 0.60, `_needs_review`) gives the real mapper's k-NN membership, code and review flag on all 2,163 rows, *if* ties are broken in production's order (`np.argsort(scores)[::-1]`). With a stable order, 3 rows differ in membership and 2 in the review flag: each is a tie among identical history descriptions with different codes at the 5th-neighbour boundary (e.g. 5× "HELD CUSTOMS DUE TO MISSING DA", 4 MDA / 2 CUS), so production's vote there depends on the history's row order; `offline_eval.py`'s `argpartition` breaks such ties arbitrarily too (≈0.1–0.2% of rows). Saved locally (gitignored): `input_examples/validate_phase1_baseline_2026-12-22_nollm.{csv,json}`. **The embedding/cross-encoder tier decides 0 rows:** the 54.5% non-k-NN rows have confidence 0.00005–0.44 (median 0.0007), all below the 0.60 LLM threshold, and their top-1 code is right only 19.7% of the time. Every new-wording row that k-NN cannot place goes to the LLM, mostly with the all-32-codes prompt (Q2/Q6 evidence).
  - **Q0 step 3b done 2026-12-22: fresh-query probe instead of the planned production-template probe** (owner decision). The planned probe (≈200 holdout rows in the structured `Status code … Reason code … Description` template against the history vectors) dates from before 2.2.0, when k-NN queried in that template. Since Q1, k-NN queries use the history's description-only template, and step 3a ran all 2,163 holdout rows through the real mapper. One assumption was still untested: the gate and step 3a take query vectors from the cache, while production embeds every query fresh. **Probe:** 200 holdout rows (seed 42) from the step 3a split, real mapper with `MAPPER_CONFIG` and LLM off. The training index came from the cache, and every query (description template, structured template, catalog) was embedded fresh: 12,423 tokens ≈ $0.0016, 1 min 40 s. **Result: 200 of 200 rows have the same `source`, `final_code` and `needs_review` as the step 3a baseline** (85 `history-knn`, 115 `llm-deferred`; k-NN 91.8%, unreviewed 62 rows at 96.8%). Fresh vs cached cosine: median 0.9999996, minimum 0.998. Top-1 history score shift: median 1.6e-5, maximum 0.0019. 7 of the 200 rows sit within that maximum shift of `knn_threshold` 0.93 and could flip in principle, but none did. **So the cached vectors are faithful stand-ins for production queries, and the gate's and step 3a's numbers stand as real numbers.** The probe script was a session scratch file and is not in the repo.
  - **Q0 step 3c done 2026-12-22: Luna-vs-nano parity run. Luna is better, so the GPT-6 default stands.** Setup: `validate_phase1.py --model …` with the LLM on, the step 3a split and `MAPPER_CONFIG`. The 1,179 rows that the baseline left for the LLM (54.5%; new wording, mostly the all-32-codes prompt) went to the LLM. All other rows have the same source, code and review flag as the baseline.
    - **gpt-6-luna:** 1,179 of 1,179 LLM rows answered, 0 failed. **LLM rows 59.5% correct** (the emb/CE top-1 on the same rows was 19.7%). Holdout accuracy 74.3%, macro-F1 0.648. 874,773 input / 154,876 output tokens ≈ **$0.165**. 17 min, about 3 of them LLM.
    - **gpt-5.4-nano-2026-03-17:** **332 of 1,179 LLM calls failed with `APIConnectionError`** (`llm-failed`, 261 of them in the first quarter of the batch: a connection burst, not content). The run took 47 min with retries. ≈ $0.20 for 847 answered rows (≈ $0.28 extrapolated to 1,179).
    - **Paired on the 847 rows both answered: Luna 58.6%, nano 54.9%.** Luna alone is right on 85 rows, nano alone on 54 (McNemar exact p = 0.011). The models agree on 74.0%. Nano's accuracy on the 332 failed rows is unknown, and they are not a random sample (mostly one early block of the holdout). Bound: over all 1,179 rows Luna is right on 701. Nano is right on 465 of its 847, so it would need 236 of the 332 failed rows (71%, against its 54.9% elsewhere) just to tie. The conclusion holds without a rerun; rerunning nano on only those rows (≈ $0.08) needs a subset runner, because `validate_phase1.py` has no row filter. Per code (paired), Luna is ahead on WRN, MPW and DEL and equal on INF, ERR and IOD. Nano is clearly ahead only on WAD (65.8% vs 34.2%), where Luna often answers UTD.
    - **Calibration:** Luna's self-reported confidence ≥ 0.95 covers 341 rows at 83.6%; below 0.70, 85 rows at 31.8%. Nano rarely reports ≥ 0.95 (52 rows, 82.7%). Every LLM decision stays `needs_review`, so the unreviewed-error rate is unchanged at 0.60%.
    - **The LLM tier is the weak link for new wording (Q2 evidence):** about 40% of LLM answers are wrong. The top confusions are INF→ERR/WRN/ITR/CUS, WRN→DEL/INF/ERR and WAD→UTD, mostly at the INF/WRN/ERR boundary.
    - Saved locally (gitignored): `input_examples/validate_phase1_parity_2026-12-22_<model>.{csv,json,err}`. The JSON of the nano run starts after 330 `LLM Error: Connection error.` lines, which the mapper prints to stdout.
  - **Q0 is complete.** Next roadmap item: Q2 (LLM fallback prompt). Recalibrating `knn_threshold` (Q1 item 4) was gated on Q0 and is now unblocked; it stays an owner decision.
- After Q0, in §3 order, came Q2 (LLM fallback prompt), done 2026-12-23: see the top of this block. Q1 removes the LLM path only for descriptions the history already knows; since Q2, unknown wording gets all 32 definitions and the top-5 history rows instead of the weak all-32-codes prompt.
- Comparison data for acceptance: `input_examples/final_mapping_explained.csv` (the 74-row LLM run of 2026-12-22, explanation export) and its source document `input_examples/TOF.pdf`; both gitignored and local only, so keep them.
- OpenAI key: the shell's `OPENAI_API_KEY` is rejected (401 invalid key); the key in the project's gitignored `.env` works.

**Done: Tier 0 integrity fixes I1–I7**, merged in PR #37 (merge commit 5398cc8, live on Streamlit Cloud):
- I1: plain CSV fixed to `PLAIN_EXPORT_COLUMNS`. Input columns named like an export column get an "(input)" suffix. Step 4 warns which extra columns are not in the import file. Owner decision: warn, keep it a `fix` (nobody relies on a 7th column).
- I2: post-transform validation. I3: failed history load no longer cached. I4: LLM failures reported, fatal-error circuit breaker, 90 s timeout. I5: only 5-of-5 k-NN votes skip review. I6: TLS workaround in `backend/netcompat.py`. I7: content-keyed history cache.
- `scripts/offline_eval.py knn|keywords` reproduces the audit's k-NN and keyword measurements, including the residual rows (`knn`).

**Released as 2.1.1** (PR #39, tag `v2.1.1`, GitHub release published 2026-12-22).

**Real Step-4 run on the branch (2026-12-22):** a trans-o-flex-style status list, 74 rows (SE codes 6–99; probably `input_examples/TOF.pdf`).
- 74/74 rows went to the LLM (`llm-batch`), 0 `llm-failed`. The new client and failure reporting work against the real API. The history cache was rebuilt once.
- **History k-NN decided 0 rows**, although 58/74 descriptions are verbatim in the history and 57 of them carry one unanimous code there. The LLM reproduced the history code in 57/57 (the 58th, "Selbstabholer", is a 1:1 INF/ARR tie). Cost: 74 LLM calls and 74 review flags instead of ~17. Cause: the query/history template mismatch (Q1), confirmed by the probe below; the history loaded, since the LLM cited exact historical examples.
- Cross-encoder candidate scores were 0.00–0.06 on every row, so every row got the all-32-codes prompt (Q2/Q6 confirmed).
- Duplicate keys: event codes 7 and 8 appear twice (PDF pages 3 and 6) and reach the import file (Q7 verification flags).
- The 16 rows without a verbatim history match carry LLM confidence 0.88–0.99 and deserve a domain review, e.g. "Schadensmeldung wegen Beschädigung an Kunde" → WRN, "Ware vernichtet" → UTD (Q4).

**Q1 probe (2026-12-22, $0.0004, 2,942 embedding tokens).** The 74 rows of the run above (`input_examples/final_mapping_explained.csv`), embedded in both templates against the cached history vectors; the production k-NN decision (top-1 ≥ 0.93, weighted 5-NN consensus ≥ 0.60) replayed offline. Top-1 cosine:

| Query template | min / median / max | ≥ 0.93 |
|---|---|---|
| Production (`status code: … reason code: … description: …`) | 0.806 / 0.851 / 0.896 | 0 of 74 |
| History (`Carrier shipment event: Description: …`) | 0.961 / 1.000 / 1.000 | 74 of 74 |

- **The template mismatch fully explains "k-NN decided 0 rows" (Q1 confirmed).** The 57 verbatim descriptions score ≥ 0.999 in the history template.
- **History-template k-NN alone misses the target:** it decides 49 of 74 rows, only 21 of them 5-of-5 (no review); 25 LLM calls remain. It decides only 40 of the 57 verbatim rows, because each verbatim description occurs just **1–2 times** in the history, so 3–4 of the 5 voting neighbours are other events and outvote an exact match (e.g. "Komplette Auslieferung" IOD: consensus 0.22).
- **One wrong k-NN decision:** "Doppelerfassung" is WRN in the history (and from the LLM) but is outvoted to INF at consensus 0.78, which would be accepted.
- **Exact lookup first fixes both:** look up the normalized description in the history; if it is there with one label, take that label; k-NN in the history template runs only on the rest. On this document: the exact lookup decides 57 rows (57/57 equal to history and LLM), k-NN decides 9 of the remaining 17 (9/9 equal to the LLM, 2 of them 5-of-5), **8 LLM calls instead of 74**, no code changes.
- **Limits:** one document from a carrier already in the history (best case); an exact lookup does nothing for an unknown carrier, where k-NN in the history template and its voting dilution apply in full. The LLM's codes are not gold labels, so "equal to the LLM" is agreement, not accuracy.
- **The probe does not calibrate `knn_threshold`; keep 0.93.** Verbatim rows sit at ≥ 0.999, so any cut below that treats them alike; the 16 non-verbatim rows (0.961–0.996) all clear 0.93, so on this document the threshold filters nothing and only the consensus vote decides. History-template scores run closer to 1.0 than production-template scores, so 0.93 is probably more permissive now; whether to move it, and where, needs near-miss wording with gold labels, scored in the production template (Q0).
- The probe script was a session scratch file and is not in the repo.

**Q1** (merged in PR #40, released as v2.2.0):
1. Exact-lookup tier before k-NN: the normalized description (same `normalize_input` as the history texts) found in the history with a single label → that label, new source value `history-exact`, confidence 1.0, not sent to the LLM. **Implemented 2026-12-22** (`tests/test_history_template_knn.py`); `knn_matches` lists the history copies, and exact rows get no description embedding. **Decided 2026-12-22 (re-confirmed after the Q0 measurement and the TOF run, see the status block):** an exact match skips review even with a single history copy (`needs_review=False`); a description with conflicting history labels is not an exact match and goes on to k-NN. Q0 measured it (~90% label agreement on 2-copy descriptions); reviewing single-copy matches was tried and reverted (see the status block). The new `source` value reaches the import file, which only stores it (§6 decision 2, settled).
2. k-NN on a second, description-only query vector in the history template (no history cache rebuild); keep the structured vector for catalog similarity, BM25 and the cross-encoder. `knn_threshold` stays 0.93. **Implemented 2026-12-22** (`tests/test_history_template_knn.py`): the description vector also supplies the LLM's few-shot history examples; rows with a blank description get no history neighbours; one extra embedding call per run, only when the history loaded. Acceptance (step 3) still open.
3. **Offline acceptance passed 2026-12-22** (real history and embeddings, LLM off via `max_llm_rows: 0`): 57 `history-exact`, 9 `history-knn`, 8 `llm-deferred`; 15 review flags; "Doppelerfassung" WRN by exact lookup; all 66 decided rows equal the LLM run. **With the real LLM** (2026-12-22, gpt-5.4-nano, app `MAPPER_CONFIG`, the run CSV's 74 input rows): 57 exact, 9 k-NN, 8 `llm-batch`, 15 review flags; $0.002 LLM (5,886 in / 626 out tokens). 72/74 codes equal the old run; the 2 changes are LLM rows: "Selbstabholer" ARR→INF (history is a 1:1 INF/ARR tie, both defensible) and "Adressüberprüfung" INF→WAD (history says INF; the new few-shot neighbours surfaced "Hold for Address Verification" → WAD).

**Q1b — history encoding (found during acceptance):** 128 of 10,982 history descriptions are mojibake (UTF-8 read as cp1252, e.g. `AdressÃ¼berprÃ¼fung`); a cp1252/latin-1 round trip repairs all 128. 11 TOF rows have their only verbatim history copy in mojibake form, so the exact lookup misses them (these are most of the audit's "16 non-verbatim" rows). On a repaired history the exact lookup decides **68 of 74** rows; all 11 newly exact codes equal the old LLM run, including "Adressüberprüfung" INF. Repair in `_read_history_rows` or in the workbook; it changes the history texts, so the content-keyed cache rebuilds once (~$0.03). **Implemented 2026-12-22** in `_read_history_rows` (`_repair_mojibake`, `tests/test_history_encoding.py`); on the real workbook it changes exactly the 128 garbled rows and none of the 166 correctly encoded non-ASCII rows. `scripts/validate_phase1.py` applies the same repair since Q0 step 3a; `offline_eval.py` uses the repaired history since Q0. **Offline check on the repaired history** (LLM off): 68 `history-exact`, 3 `history-knn`, 3 left for the LLM, **6 review flags**; all 71 decided rows equal the old LLM run; "Adressüberprüfung" is INF by exact lookup. The cache rebuild cost 217,846 embedding tokens (~$0.03). Building the exact index normalizes the ~11k history descriptions on every run (~1 s). Acceptance: re-run the same document → ~57 rows by exact lookup, ~9 by history-template k-NN, ~8 LLM calls; "Doppelerfassung" stays WRN; no code differs from the LLM run of 2026-12-22. Review flags: ~15 of 74 (7 non-unanimous k-NN, 8 LLM) instead of 74; 53 of the 57 exact rows rest on a single history copy.
4. Recalibrating `knn_threshold` (and the consensus rule) is a follow-up gated on Q0.

**Open:**
- Does the downstream import accept duplicate (event code, reason code) pairs?
- I8 (dependency pinning + CI) as its own PR.
- §6 decisions 1–3, 5, 6.

---

## 1. Executive summary

1. **The effective Step-4 pipeline is much simpler than the designed one.** k-NN fires on ~half the rows; for everything else the cross-encoder produces near-zero scores (median sigmoid 0.001, ≥98.7% below the 0.20 "no-signal" cut **[M]**), so practically every non-k-NN row goes to the LLM via the **weakest prompt path**: all 32 codes as bare names, no definitions, every code labelled "similarity: 0%", plus a bogus "gap 0.0%" hint (`mapper.py:416-425, 751-753`). BM25, keyword boost, score fusion and the CE shortlist reach `final_code` on only ~1.3% of LLM rows. **Mapping quality today = k-NN quality + quality of that one weak LLM prompt.**
2. **The biggest quality lever is therefore the LLM fallback prompt** (definitions, strict 32-code enum, neighbours with similarities), not retrieval tuning. Retrieval fixes are *inert* until the prompt/gate is fixed — do them in that order or they will look like failures.
3. **k-NN is the strongest signal but has unreviewed weak bands:** 3-of-5 votes are 74% precise, 4-of-5 votes 80.5% — and the 4-of-5 band is auto-accepted with `needs_review=False` **[P]**. Query and history are embedded with *different templates*, so the 0.93 threshold is uncalibrated for production.
4. **Integrity bugs (confirmed by reproduction):** the "six-column" plain import CSV gets extra columns whenever the input has one (combined-mode LLM `Category`, debug uploads, AI-transform `copy`) — `confidence`/`source` shift right; a failed history load is cached process-wide and silently disables k-NN for all users until reboot; Step-4 LLM failures (bad key, quota, model not enabled) produce `llm-failed` rows with no UI message.
5. **Extraction can't handle real carrier files correctly:** `df.to_string()` + 100k-char cap cuts the DACHSER status sheet entirely; validity matrices (DPDDE) have no correct merge strategy (cross-join invents 81% invalid pairs).
6. **Costs are already low** (a 1,541-row run ≈ $0.33 on gpt-5.4-nano, dominated by the Step-4 fallback **[I]**). The only hard saving is the GPT-6 Luna per-token price (−50% input / −60% output vs nano), which is an owner decision. Several "obvious" savings are traps (see §4).
7. **There is no way to measure any of this.** No CI, no regression gate; the paid evaluator was never baselined. **Build the free eval gate first** — it is the enabler for every other mapping or model change.

---

## 2. Tier 0 — Integrity fixes (no change to correct outputs; do now)

| # | Fix | Evidence | Effort |
|---|-----|----------|--------|
| I1 | **Lock the plain CSV to exactly 6 columns** (`Statuscode, Reasoncode, final_code, Description, confidence, source`, display-renamed). Select explicitly; **raise an English error** if `Statuscode` or `final_code` is missing (don't blank-fill — that would make a broken import look valid). Add an end-to-end contract test (extra input column → still 6 fields, byte snapshot). | `_plain_mapping_csv` drops only `EXPLANATION_COLUMNS` (`app.py:170-172`); `normalize_combined_codes` keeps extra columns (`merger.py:78-79`). Repro: `01;A;IOD;Zugestellt;Delivery;0.391;emb+ce` (7 fields) **[M]**. Contradicts the 2.0.0 changelog promise. | S |
| I2 | **Re-validate after AI transform:** column set must stay exactly {Statuscode, Reasoncode, Description}, Statuscode non-blank; reject plans that rename/copy into new columns. | `merger.py:221-232`, `workflow.py:108-114`; `replace`→blank code and `copy`→new column reproduced **[M]**. | S |
| I3 | **Don't cache history-load failure.** Let transient errors raise out of `@st.cache_resource` (exceptions aren't cached); anchor `HISTORY_FILE` to `Path(__file__)`; warn in Step 4 when history is off. | `mapper.py:225-273` catch-all → `(None, None)` cached; user B with valid key gets 0 embedding calls **[M]**. | S |
| I4 | **Surface Step-4 LLM failures.** Circuit-breaker only for Auth/PermissionDenied/model-NotFound/insufficient_quota (keep already-paid results); BadRequest stays per-row. Explicit client timeout/retries; per-run summary (rows per source, `llm-failed` count + first error). | `mapper.py:443-462, 785-790`; quota error → 3/3 `llm-failed`, no exception **[M]**. SDK default read timeout 600 s. | S |
| I5 | **Only 5-of-5 k-NN votes skip review** (raise `KNN_REVIEW_CONSENSUS`). Touches only `needs_review` (an explanation column) — no mapping or cost change. | 4-of-5 band: 80.5% precision, `needs_review=False` **[P]**; `mapper.py:352, 358-359`. | S |
| I6 | **One SSL-bypass bootstrap** (keep it disabled): today only the `ssl.create_default_context` patch in `app.py` works; the HF `get_session().verify` patch and `HF_HUB_DISABLE_SSL_VERIFY` are dead on hub 1.5 → scripts/eval fail behind the proxy. Use hub's public `set_client_factory`; add a CERT_NONE test. | `mapper.py:14-26` no-op **[M]**; `app.py:5-24`; `conftest.py:9-24`. | S |
| I7 | **Content-hash the history cache key** (sha256 of the exact embedded texts + model + dims) instead of mtime + manual `HIST_FORMAT_VERSION`; atomic writes. A synonym edit today silently desyncs query vs history normalization. | `mapper.py:206-214, 262-266`. | S |
| I8 | **Pin dependencies + add CI.** `requirements.in` → compiled lock (keep the CPU-torch index line and `torch==X+cpu`), pytest to dev reqs; GitHub Actions running `pytest`. Streamlit Cloud currently resolves pandas 3 / openai 3 / sentence-transformers 6 / hub 2 vs. the tested 2.x/5.x/1.x set. | `requirements.txt` has lower bounds only; `.github/workflows` has no test job. | S–M |

---

## 3. Tier 1 — Mapping quality (strict order)

**Q0 — Free eval gate (enabler).** Turn `scripts/offline_eval.py` (k-NN LOO + keyword precision) into a pytest marker / CI gate; slice cached vectors in `validate_phase1.py` instead of re-embedding (`validate_phase1.py:53`), pass the production `MAPPER_CONFIG`, and report per-code P/R, confusion matrix, per-source precision, unreviewed-error rate. One **≈$0.001 probe** embedding ~200 holdout rows in the *production* query template turns the proxy numbers into real ones. Fix the gold-set errors (POSTCH sheet name, DPDDE `Additional_Exception Codes`) and the invalid `TRA` code in `test_mapping_evaluation.py:24`.

**Q1 — Symmetric k-NN embedding.** History is embedded as `Carrier shipment event: Description: <desc>` (`mapper.py:219`), queries as `… status code: X. reason code: Y. description: …` (`:577-589`). Embed a second, description-only query vector in the history template for the k-NN lookup (no cache rebuild; ~20 tokens/row). Then recalibrate `knn_threshold` on the gate. Expected: more rows on the 92–95%-precise path, fewer LLM calls — **size unmeasured** until Q0's probe.

**Q2 — Rewrite the LLM fallback prompt** (`classify_single_row`). Static prefix: all 32 codes **with definitions** (~2.2k tokens) + labelling conventions; strict `json_schema` whose `code` is an **enum of all 32** (not the shortlist — that would remove today's freedom of choice); top-5 history neighbours *with* cosine and code; drop the fake "similarity 0%" / gap lines. Keep one request per row (row-independence invariant, `mapper.py:674-675`). Removes invalid-code `llm-failed` by construction. **Cost note:** per-row input rises ~3× unless prompt caching hits — measure tokens incl. `cached_tokens` in one validate run.

**Q3 — Route weak k-NN bands to the LLM.** Auto-accept only 5-of-5; send 3/5 (74%) and 4/5 (80.5%) **[P]** to the Q2 prompt with the neighbours as evidence; keep `needs_review=True` for LLM decisions. ⚠ Changes `final_code`/`source` for ~13% of rows → downstream data; gate on Q0.

**Q4 — Resolve catalog vs history conventions (domain owner).** The history labels contradict `codes.py`: ETA rows are 29/31 predicted INF; BCK and CND 12/20 → INF; "Ausgang" is labelled HOU (103/105) though the keyword list says DEP; zero correct k-NN firings for ETA/BCK/CND/ARR **[M]**. Decide per code, then add "Use for / Not for" lines to ambiguous codes (ETA/INF, ARR/HIN/HUB, CAS/UTD/ERR, DEP/HOU/ITR, FER/ERR, BCK/BCF). Matters once Q2 actually sends definitions.

**Q5 — Then fix retrieval** (now measurable as shortlist recall@5 that the LLM sees):
- Keyword boost: 30.6% hit-weighted precision; a wrong code boosted ≥ gold on 47.6% of rows; ARR "facility" 970 hits at 0% because `normalize_input` rewrites hub/depot→facility on the query side only (18 keywords unreachable); substring hits like `rts` in "reports", `eta` in "details"; trailing `.` on every last keyword **[M]**. → normalize both sides, word-boundary match, data-driven keyword pruning with a CI precision floor — or drop the boost.
- BM25: field labels alone score ERR 3.77 / INF 2.74 on every row; ERR is the BM25 argmax on 27% of rows vs 6.3% gold share; max-normalization gives the top code a fixed +0.3 **[M]**. → feed only description text; replace max-norm with RRF or a learned fusion.

**Q6 — Decide the cross-encoder's fate by eval.** CE top-1 accuracy 24% / top-10 52% on history rows **[M]**; it's a zero-shot passage-retrieval model scoring short phrases against long bilingual definitions. If the gate shows no loss, remove it → drops torch (~0.6 GB RSS, 20–40 s import, model download) from the deploy. ⚠ **Trap:** do *not* just set `use_multilingual_ce=False` — that revives the dead `emb` path (`mapper.py:707-717`), which auto-accepts on uncalibrated fused scores without any LLM call. Replace with an explicit "all non-k-NN rows → LLM" rule.

**Q7 — Extraction fidelity (garbage in → garbage out).**
- **Excel rendering (high):** `df.to_string()` is 54–75% padding; DACHSER (142k chars) is cut at 100k, and its gold sheet "Status Codes ASL" starts at char 110,597 — it never reaches the LLM **[M]**. Read with `header=None, dtype=str, keep_default_na=False`, drop empty rows/cols, compact TSV with row locators, per-sheet cap with a manifest of truncated sheets. Tokens −20–45% on Excel sources **[M]**; DACHSER fits whole.
- **Validity matrices:** add a "pairs from matrix" Step-3 strategy (default marker `X`; `–`/blank invalid; stop before legend blocks). DPDDE: 319 correct pairs vs 1,683 cross-join (81% invented) or 17 status-only rows **[M]**. Emit exactly the 3 standard columns.
- **PDF:** pypdf `extraction_mode='layout'` resolves the TOF "15 1. Fehlmeldung" SE/Zusatz ambiguity **[M]**; derive cells from header column offsets (don't collapse spaces — that re-loses empty columns).
- **Verification flags ($0):** code not found in source text, duplicate (Status, Reason) keys (TOF has 2 **[M]**), coverage hint — shown in the Step-2 editors, kept out of `df_merged`.
- **Strict schemas** for Steps 1–3 (array-of-arrays rows, not per-row objects, to save output tokens); check `response.status == "incomplete"`. Confirm strict-schema support on GPT-6 first.
- **(L) Deterministic slicing for structured inputs:** the LLM *locates* sheet/header/columns via a schema; code copies the cells verbatim. Removes transcription errors and Step-2 LLM cost for xlsx/csv, introduces locator/cleaning errors → behind a flag until the gold-set comparison passes.

---

## 4. Tier 2 — Cost

Per-run baseline, 1,541-row file, 100% of non-k-NN rows on the all-32 prompt **[I]**: query embeddings $0.008; Step-4 fallback gpt-5.4-nano **$0.315** · gpt-6-luna $0.151 · gpt-5.4-mini $1.17 · gpt-6.2-sol $3.01 · gpt-5.5 $7.81. Steps 1+2 (DPDDE, nano) ≈ $0.01. History cold-start re-embed ≈ $0.03.

| # | Proposal | Saving | Status |
|---|----------|--------|--------|
| C1 | **Default model → cheapest latest-gen tier** (gpt-6-luna) for Steps 3/4, maybe 1/2. Use a per-step `STEP_DEFAULTS` registry instead of `index=0`. | −50% input / −60% output per token (from `PRICING`) | **Owner decision**: matches "always latest", but bde89fe made GPT-6 opt-in deliberately today. Gate on one `validate_phase1` parity run. |
| C2 | Set `reasoning.effort` explicitly per step; capture `cached_tokens` and `reasoning_tokens`; add `cached_input` rates to `PRICING`; test `PRICING ⊇ MODEL_CONFIG` (unknown model silently shows $0 today). | Unknown until measured; makes the cost display honest | S, eval-gated |
| C3 | Compact Excel rendering (Q7). | −20–45% Step 1/2 input on Excel **[M]** | S |
| C4 | Pre-run estimate + confirm for the Step-4 fallback; expose `max_llm_rows` (plumbing exists: least-confident-first + `llm-deferred`). | Prevents surprise bills on large files | M |
| C5 | **Prebuilt history artifact** built once with the owner's key: dedupe to 7,965 unique texts (−27.5%), float32 pre-normalized, `.npy` (`allow_pickle=False`) + parquet + sha256 manifest. Also fixes **non-reproducibility**: re-embedding identical texts differs by up to 0.0096 **[M]**, so k-NN decisions near 0.93 change across cold starts. float32 flips 0–1 of 2,287 decisions **[P]**. | $0.03 + ~22 sequential calls per cold start, no longer charged to a random user | M |
| C6 | Precompute history filtering + normalization once in the cached loader (today: two 90 MB copies + 0.74 s per run). | ~1 s/run, −90–180 MB peak | S, output-neutral in float64 |
| C7 | Document-first, identical-prefix prompts for Steps 1/2 + `prompt_cache_key`. | $0.002–0.05/run | Low; only together with C2 |
| C8 | Deterministic structured extraction (Q7, L). | Step-2 LLM cost → $0 for xlsx/csv | L |

**Rejected / traps:**
- *Multi-row batching of the fallback* (modeled −55%): breaks the row-independence invariant (`mapper.py:674-675`, commit 034fe8d). Only as a separate experiment with an order-shuffle test.
- *Reducing embedding dimensions*: OpenAI bills per token, not per dimension → saves $0 (the "67% reduction" comment at `mapper.py:38` is wrong about API cost).
- *Memoizing LLM results for slider re-runs* (COST-3/REL-9): refuted — the Step-4 controls only render at `current_step == 3`, and nothing returns there without a re-merge. The real gap is the missing **"Change mapping settings" button in Step 4** (go back to step 3 without re-merging); add a content-keyed memo only together with it.
- *Turning the CE off via config* — see Q6.

---

## 5. Tier 3 — Target architecture

**Today:** a 1,054-line Streamlit script holds UI, export, cost and candidate helpers (importing `app` runs the whole UI, 24.7 s **[M]**); `mapper.py` (820 lines) imports streamlit; `backend/__init__` eagerly imports mapper → torch for every backend import; config lives in two diverging places with dead keys (`embedding_dimensions`, `confidence_threshold` never read **[M]**); four copy-pasted OpenAI error ladders; four separate `responses.create(json_object)` call sites; `AsyncOpenAI(api_key=client.api_key)` re-built inside the mapper; stages hand data over as CSV strings parsed and re-serialized several times. **`backend/workflow.py` is the best-designed part** (pure functions over a mapping, revision-based invalidation) — keep that pattern.

**Target** (keep the `backend` package name; re-export shims so imports keep working):

```
backend/
  bootstrap.py   corporate TLS workaround, called first by app/scripts/tests (I6)
  config.py      frozen MapperConfig dataclass, single source, .fingerprint() → cache key + run report; Paths anchored to package
  models.py      ModelSpec registry (id, generation, tier, rates incl. cached), STEP_DEFAULTS, cost math (from app.py)
  llm.py         LLMClient protocol: complete_json(schema=…), acomplete_json, embed → (result, Usage); OpenAI adapter builds sync+async from one settings object; typed errors (Auth/Quota/RateLimited/Unavailable)
  contracts.py   SourceText, Analysis, Extraction (DataFrames, parsed once), CodeTable.validate() (I1/I2), MappingResult(df, usage, report, config_fingerprint)
  export.py      PLAIN_EXPORT_COLUMNS, plain + explanation CSV, formula defusing (from app.py)
  history.py     HistoryIndex artifact load/verify/build (C5, I3, I7)
  mapping/       knn.py · retrieval.py · fallback.py · engine.py (prepare → decide split enables C4)
  pipeline.py    headless runner used by UI, CLI and eval → eval == production
ui/              Streamlit pages per step + errors.py (one user_message(exc))
cli.py           batch/headless runs
```

**Migration (each phase shippable, plain-CSV bytes unchanged for correct inputs):**
1. Extract `export.py` + `models.py` from `app.py` and add the contract test (lands I1 cheaply).
2. `config.py` + `bootstrap.py`; delete dead keys; make `validate_phase1.py` use the same config.
3. `llm.py` adapter; route the 4 call sites through it; one error mapper in the UI; run report (I4).
4. `history.py` artifact (C5/I3/I7); lazy-import torch only where the CE is used.
5. Split `mapper.py` into `mapping/` with prepare/decide; `pipeline.py` + `cli.py`; eval runs the real pipeline.

Benefits are maintainability and measurability, not accuracy: Streamlit-free tests (no `sys.modules` stubbing), production-parity eval, provider swaps as one-file changes.

---

## 6. Decisions only the owner can make

1. ~~**GPT-6 default** (C1): "always latest" vs today's deliberate opt-in.~~ **Decided 2026-12-22:** gpt-6-luna is the default for every step, then terra and sol; GPT-5.x models stay selectable at the bottom, marked outdated. Order in `MODEL_CONFIG` (selectboxes use `index=0`), no `STEP_DEFAULTS` registry. The recommended `validate_phase1` luna-vs-nano parity run was done on 2026-12-22 (Q0 step 3c in the status block): Luna is ahead, 58.6% vs 54.9% on paired LLM rows, p = 0.011.
2. **Downstream contract for `confidence` and `source`:** they are columns of the headerless import. **Settled for `source` 2026-12-22:** the import only stores it and nothing downstream reads it, so new values such as `history-exact` are safe. Q3, a calibrated confidence or an "abstain" outcome change import *data* even with 6 columns — check with the import owner.
3. **Code conventions** (Q4): catalog definitions vs historical labelling, per code.
4. ~~**Extra columns** (I1): strip silently vs warn vs block.~~ **Decided 2026-12-22:** warn in Step 4 and keep the six-column file; nobody relies on a 7th column, so it is a `fix`.
5. **Matrix semantics** (Q7): marker set, footnote asterisks (`02*`).
6. **Gold data location:** `input_examples/` is gitignored, so no gold test can run in CI — commit a redacted fixture or keep those tests local-only (skip if absent).

---

## 7. Smaller items

- Docs drift: `ARCHITECTURE.md:84` ("no hardcoded values remain" — `mapper.py:352-353, 470, 751` are hardcoded), `:130` ("22 tests" — there are 303), stale `.memory/diagrams` references.
- `docs/plans/2026-02-25-unknown-carrier-improvements.md` item 3 says "DEL (Delivered): add POD" — DEL is *Delay*, IOD is *Delivered*; following it would inject wrong keywords.
- History workbook typo `MWP` → `MPW`; 4 rows with codes not in `CODES` are re-filtered every run.
- 133 normalized descriptions carry conflicting labels (606 rows; majority-vote ceiling 98.3%) **[M]** → offline review queue; add a `Carrier` column to enable carrier-grouped evaluation.
- Devcontainer uses Python 3.11, venv is 3.12.
- No `exec`/`eval` anywhere — the AI transform is an allowlisted JSON plan applied atomically (good).

---

## 8. Finding index (id → verdict)

Verdicts from the adversarial pass; duplicates merged as noted.

| Area | Findings (verdict) | Merged into |
|------|--------------------|-------------|
| Integrity | ARCH-1 ✔, REL-1 ◐ · ARCH-2 ✔, REL-2 ✔ · LLM-10 ✔ · REL-3 ◐, ARCH-7 ◐ · ARCH-6 ✔, REL-7 ✔ · REL-6 ◐ · REL-4 ◐, REL-5 ✔ | I1 · I3 · I2 · I4 · I6 · I7 · I8 |
| Mapping | MAP-1 ◐ · MAP-2 ◐, COST-4 ◐ · MAP-5 ◐, DATA-1 ◐, COST-10 ◐ · MAP-6 ◐, DATA-4 ◐ · DATA-3 ◐, DATA-8 ◐ · MAP-3 ◐, DATA-2 ◐, MAP-4 ◐ · MAP-7 ◐ (corrected: history classifier only ~50–55% on residual rows → use as LLM evidence, not as decider) · DATA-5 ◐ · DATA-6 ? · MAP-9 ◐ | Q6 · Q2 · Q1 · Q3/I5 · Q4 · Q5 · Q2 · Q0 · §7 · §5 |
| Extraction | LLM-1 ✔, COST-6 ✔ · LLM-2 ✔ · LLM-3 ◐ · LLM-4 ✔ · LLM-5 ◐ · LLM-6 ✔ · LLM-8 ◐ | Q7 · Q0 |
| Cost | COST-1 ◐, LLM-9 ◐, ARCH-8 ◐, MAP-8 ◐ · COST-5 ✔ · COST-2 ✔ · COST-7 ◐, DATA-7 ◐ · COST-8 ✔, ARCH-9 ✔, REL-8 ◐ · LLM-7 ◐, COST-11 ◐ · COST-9 ◐ · COST-3 ✘, REL-9 ◐ | C1 · C2 · C4 · C5 · C6 · C7 · Q6 · rejected |
| Architecture | ARCH-3 ✔, REL-10 ✔ · ARCH-4 ◐ · ARCH-5 ◐ | §5 |

✔ confirmed · ◐ partly (corrected figures used above) · ? unverifiable · ✘ refuted
