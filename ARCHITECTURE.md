# Architecture

Detailed technical reference for the Eventmapper application. For a quick overview, see [CLAUDE.md](CLAUDE.md).

## 4-Step Workflow

The application follows a sequential pipeline where each step produces data for the next:

1. **Step 0 (Upload)**: Extracts text from PDF/Excel/CSV/TXT files -> produces `raw_text`
2. **Step 1 (Analysis)**: LLM analyzes document structure to identify status/reason code tables -> produces `analysis_res` with table candidates
3. **Step 2 (Extraction)**: LLM extracts data from selected tables -> produces `extraction_res` with CSV strings
4. **Step 3 (Merge)**: Combines and cleans extracted data -> produces `df_merged` DataFrame
5. **Step 4 (Mapping)**: Maps codes to AEB standards -> produces `df_final` DataFrame

## Backend Modules

The `backend/` package contains the core logic, organized by workflow step:

| Module | Step | Responsibility |
|--------|------|----------------|
| `loader.py` | 0 | File ingestion (PDF/Excel/CSV parsing) |
| `analyzer.py` | 1 | LLM-based document structure analysis |
| `extractor.py` | 2 | LLM-based table extraction to CSV |
| `merger.py` | 3 | Data cleaning, merging, and AI-powered transformation |
| `mapper.py` | 4 | Hybrid semantic mapping engine |
| `synonyms.py` | 1-2 | Domain vocabulary for identifying status/reason code columns |

## Hybrid Mapping Strategy (Step 4)

The mapper uses a multi-stage approach:

1. **Exact History Lookup**: a description that, after `normalize_input`, occurs in the history with a single label takes that label (`source` `history-exact`, confidence 1.0, no review, no LLM); conflicting labels fall through to k-NN. History descriptions stored as mojibake (UTF-8 read as cp1252/latin-1) are repaired on load (`_repair_mojibake`).
2. **Historical k-NN Matching**: Similarity lookup in 11k+ historical mappings (`examples/CES_Umschlüsselungseinträge_all.xlsx`). Threshold: 0.93 cosine similarity. The query is the description alone in the history's own template (`_history_texts`), so query and history vectors are comparable; status and reason codes go only into catalog similarity, BM25 and the cross-encoder. Rows without a description get no history neighbours.
3. **Semantic Search**: OpenAI `text-embedding-3-large` embeddings (1024 dims) for similarity scoring
4. **BM25 Lexical Scoring**: `rank-bm25` keyword matching, combined 70% embeddings + 30% BM25
5. **Keyword Boost**: Extracts keywords from AEB code descriptions, boosts scores by 10% per match (capped at 50%)
6. **Cross-Encoder Re-Ranking**: Multilingual model (`mmarco-mMiniLMv2-L12-H384-v1`) re-ranks top-10 candidates
7. **LLM Fallback**: for rows below the confidence threshold, one request per row (`classify_single_row`). The static prefix (`instructions`, built by `build_fallback_prompt`) holds labelling conventions and all 32 codes with the definitions of `MAPPER_CONFIG["llm_definition_set"]` (`backend/code_definitions.py`; default `catalog-no-keywords`), so it is served from the prompt cache after the first request. The per-row input holds the carrier row and its top-5 history neighbours with code and cosine. A strict `json_schema` limits `code` to the 32 catalog codes. The cross-encoder shortlist is not sent; every LLM decision is flagged for review.

Key optimizations:
- **Batch embedding** (500 texts/batch) to reduce API calls
- **Vectorized cosine similarity**: Use one matrix operation for the catalog and bounded blocks for history. Reuse history rankings across retrieval and fallback.
- **Embedding reuse**: Embed repeated query text once per run and reuse public catalog embeddings across Streamlit runs.
- **Fallback request limit**: `max_llm_rows` in `MAPPER_CONFIG` is optional. When provided, the least confident rows receive fallback first, and remaining eligible rows are marked `llm-deferred` for review.
- **Batched cross-encoder**: Shortlisted rows are reranked in bounded batches. An explicit `ce_max_pairs` setting keeps the older workload limit and marks retrieval-only results for review.
- **Disk-cached historical embeddings**: `.npy` + `.pkl` files in `examples/`, keyed by a content hash of the embedding model, dimensions, embedded texts and rows, so the cache rebuilds itself after a workbook, template or normalization change. A failed load is not cached: Step 4 runs without history for that run and warns
- **Streamlit caching** (`@st.cache_resource`) as second-level in-memory cache on top of disk cache
- Bilingual code definitions in `codes.py` with extensive keyword anchors

## State Management

The app uses `st.session_state` to persist data across Streamlit reruns:

- `current_step`: Workflow position (0-4)
- `raw_text`: Extracted document text
- `analysis_res`: Structure analysis results (JSON with table candidates)
- `extraction_res`: Extracted CSV strings (mode-dependent: separate or combined)
- `df_merged`: Cleaned DataFrame ready for mapping
- `df_final`: Final mapped results

Workflow state tracks analysis, extraction, and merge revisions. Changing a source clears its downstream results. Each stage advances `current_step` after its data passes validation, and Step 4 exports the result for the current merge revision.

## Configuration

### Model Selection (`MODEL_CONFIG` in `app.py`)

The UI allows per-step model selection. Step 4 (mapping) is the most expensive due to batch embeddings. The default for every step is `gpt-6-luna`, the cheapest model; `gpt-6.1-terra` and `gpt-6.2-sol` follow. Older GPT-5.x models stay selectable at the bottom of each list, labelled "(outdated)" (`MODEL_CONFIG[...]["outdated"]`).

### Mapper Settings (`MAPPER_CONFIG` in `app.py`)

```python
MAPPER_CONFIG = {
    "use_multilingual_ce": True,      # Multilingual cross-encoder
    "use_bm25": True,                 # BM25 lexical scoring
    "use_keyword_boost": True,        # Keyword boost feature
    "embedding_dimensions": 1024,     # 1024 or 3072
    "knn_threshold": 0.93,            # k-NN direct match threshold
    "confidence_threshold": 0.60,     # LLM fallback threshold
    "top_k_prefilter": 10,            # Top-K candidates for cross-encoder
    "embedding_weight": 0.7,          # Embedding similarity weight
    "bm25_weight": 0.3,              # BM25 lexical weight
    "llm_definition_set": "catalog-no-keywords",  # LLM fallback definitions (backend/code_definitions.py)
}
```

Passed from `app.py` to `run_mapping_step4(config=MAPPER_CONFIG)`. All thresholds, weights, and feature flags are read from this config inside the mapper — no hardcoded values remain in the matching logic.

## SSL/Proxy Workaround

`backend/netcompat.py` disables TLS verification for corporate proxies. Importing `backend` applies it, so the app, the scripts and the tests all run with it. It makes `ssl.create_default_context` return unverified contexts, which the httpx clients of OpenAI and Hugging Face use. `tests/test_tls_workaround.py` checks both in a fresh interpreter, so a dependency bump that bypasses the patch fails the tests. `requests` (JSON URL input) builds its own context and keeps verifying.

**Do not remove** unless testing in an environment with proper SSL certificates.

### JSON URL input

Set `EVENTMAPPER_JSON_URLS` to a space-separated list of exact HTTPS URLs on trusted endpoints. Use the final URL after redirects. Users can upload JSON files for other sources. On a corporate proxy, set `EVENTMAPPER_URL_CA_BUNDLE` to the trusted CA bundle for URL ingestion.

## Data Files

| File | Purpose |
|------|---------|
| `codes.py` | 32 AEB event codes with bilingual descriptions and `Keywords:` sections |
| `examples/CES_Umschlüsselungseinträge_all.xlsx` | 11k+ historical mappings for k-NN matching |
| `backend/synonyms.py` | Domain vocabulary lists (`STATUS_SYNONYMS`, `REASON_SYNONYMS_*`) |

## Common Patterns

### Adding a New Synonym
Edit `backend/synonyms.py` and add to the appropriate list. The analyzer uses them in LLM prompts automatically.

### Extending AEB Codes
Add entries to `codes.py`:
```python
("CODE", "Short Name / DE Name",
 "English description with use cases. "
 "Deutsche Beschreibung. "
 "Keywords: en, de, keywords, for, matching.")
```
Keywords significantly improve semantic matching accuracy.

### Modifying Mapping Logic
Entry point: `run_mapping_step4()` in `backend/mapper.py`. Adjust `CROSS_ENCODER_MODEL_NAME`, `EMB_MODEL`, or `EMB_DIMENSIONS` constants at the top of the file.

## Testing

```bash
# Run all tests (~420 tests, ~25s; the eval gate is skipped)
pytest tests/ -v

# Offline eval gate on the real history (free, ~20s; needs the examples/history_* cache)
pytest -m eval
python scripts/offline_eval.py pipeline   # the report behind the gate (see scripts/README.md)

# Run integration tests only
pytest tests/test_integration_phase1.py -v -m integration

# Inspect the evaluation split without provider calls
python scripts/validate_phase1.py --prepare-only

# Real mapper on the held-out rows, LLM off (requires OPENAI_API_KEY; ~15 min CPU, ~1 cent)
python scripts/validate_phase1.py --max-llm-rows 0

# Same, with LLM fallback (costs real tokens)
python scripts/validate_phase1.py
```

The bundled history workbook supports a normalized-description holdout. For carrier-level evaluation, pass a labeled workbook with explicit carrier identity using `--data workbook.xlsx --group-column Carrier`. The evaluator builds the retrieval index from the training split and removes normalized descriptions shared with the holdout from that index. Embeddings come from the history cache where the text matches, so only the structured query template and the catalog are embedded; LLM rows are the real cost (`--max-llm-rows 0` defers them). Details: `scripts/README.md`.

### Debug Mode
Sidebar -> "Test: Mapping direkt" allows direct CSV/Excel upload to skip to Step 3. Useful for iterating on mapping logic without re-running extraction.

## Visual Diagrams

Maintained in `.memory/diagrams/`:
- [Folder Structure](.memory/diagrams/structure.md) - Project directory layout
- [Data Flow](.memory/diagrams/logic.md) - Complete workflow with API interactions
- [Component Relationships](.memory/diagrams/components.md) - Module dependencies
- [UI Workflow](.memory/diagrams/api.md) - Session state management and UI flow
