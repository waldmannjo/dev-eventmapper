# Schritt 4: Mapping
# Mapping der extrahierten Daten auf Standard-Codes.

import asyncio
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
from openai import AsyncOpenAI
# Fix for corporate proxy SSL issues when downloading models
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# Patch huggingface_hub session to disable SSL verification
import huggingface_hub.utils._http as _hf_http
_original_get_session = _hf_http.get_session
def _patched_get_session():
    session = _original_get_session()
    session.verify = False
    return session
_hf_http.get_session = _patched_get_session

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sentence_transformers import CrossEncoder
import streamlit as st  # For model caching

from codes import CODES  # Importiert codes.py aus dem Hauptverzeichnis
from rank_bm25 import BM25Okapi
from backend.synonyms import CONTENT_NORMALIZATION

# Konfiguration
EMB_MODEL = "text-embedding-3-large" # Konsistent bleiben
EMB_DIMENSIONS = 1024  # Reduced from 3072 for cost savings (67% reduction)
# LOW_CONF_THRESHOLD = 0.60
CROSS_ENCODER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
HISTORY_FILE = "examples/CES_Umschlüsselungseinträge_all.xlsx"

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def normalize_input(text):
    """Normalize carrier text before embedding/BM25.

    Performs:
    - Timestamp removal (e.g. '2026-02-17 14:30:00' or '2026-02-17T14:30')
    - Tracking ID removal (long mixed alphanumeric sequences ≥10 chars with ≥1 digit)
    - Lowercasing
    - Synonym / abbreviation expansion via CONTENT_NORMALIZATION
    """
    # Remove timestamps before lowercasing so 'T' separator is matched correctly
    text = re.sub(r'\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}(:\d{2})?', '', text)
    # Remove tracking IDs: long alphanumeric tokens (≥10 chars) that contain at
    # least one digit — avoids stripping plain German words like 'sortierzentrum'
    text = re.sub(r'\b(?=[A-Z0-9]*\d)[A-Z0-9]{10,}\b', '', text, flags=re.IGNORECASE)
    text = text.lower()
    # Apply synonym / abbreviation mapping using word-boundary regex to prevent
    # substring corruption (e.g. "avis" inside "aviso", "lager" inside "Verlagerung").
    # Longer keys are tried first so e.g. "aviso" matches before "avis".
    for abbrev in sorted(CONTENT_NORMALIZATION, key=len, reverse=True):
        expansion = CONTENT_NORMALIZATION[abbrev]
        # Abbreviations ending in '.' can't use \b (period is not a word char),
        # so use a negative lookbehind to avoid matching mid-word.
        if abbrev.endswith('.'):
            pattern = r'(?<!\w)' + re.escape(abbrev)
        else:
            pattern = r'\b' + re.escape(abbrev) + r'\b'
        text = re.sub(pattern, expansion, text)
    return text.strip()

def tokenize_for_bm25(text):
    """Tokenize text for BM25, expanding German compound words into subword parts.

    Splits on whitespace first, then extracts alphabetic parts from each token
    using a regex that handles umlauts (ä, ö, ü, ß).  When a token contains
    multiple parts (i.e. it was a compound or hyphenated word), both the
    individual parts *and* the original token are retained so that exact-match
    and subword-match queries both work.

    Example:
        "Zustellhindernis" -> ["zustellhindernis"]   (single part, no expansion)
        "Paket-Annahme"    -> ["paket", "annahme", "paket-annahme"]
    """
    tokens = text.lower().split()
    expanded = []
    for t in tokens:
        parts = re.findall(r'[a-zäöüß]+', t)
        expanded.extend(parts)
        if len(parts) > 1:
            expanded.append(t)
    return expanded

# NOTE: Changing tokenize_for_bm25 requires a server restart to invalidate this cache
@st.cache_resource
def build_bm25_index():
    """Builds a BM25 index from AEB code descriptions."""
    corpus = []
    for code in CODES:
        text = f"{code[1]} {code[2]}"
        tokens = tokenize_for_bm25(text)
        corpus.append(tokens)
    return BM25Okapi(corpus)

def get_bm25_scores(bm25_index, query_text):
    """Computes BM25 scores for a query against all codes."""
    query_tokens = tokenize_for_bm25(query_text)
    scores = bm25_index.get_scores(query_tokens)
    return scores

def extract_keywords_from_code(code_tuple):
    """Extracts keywords from AEB code description."""
    long_desc = code_tuple[2]
    if "Keywords:" in long_desc:
        keywords_section = long_desc.split("Keywords:")[-1]
        keywords = [kw.strip().lower() for kw in keywords_section.split(",")]
        return [kw for kw in keywords if kw]
    return []

def get_keyword_boost(input_text, code_keywords):
    """Calculates boost score based on keyword matches. Returns 0.0 to 0.5."""
    if not code_keywords:
        return 0.0
    input_lower = input_text.lower()
    matches = sum(1 for kw in code_keywords if kw in input_lower)
    boost = min(matches * 0.1, 0.5)
    return boost

@st.cache_resource
def load_cross_encoder():
    return CrossEncoder(CROSS_ENCODER_MODEL_NAME)

def embed_texts(client, texts, batch_size=500, dimensions=None):
    """Generates embeddings for a list of texts in batches.
    Returns (embeddings: np.ndarray, raw_usage: dict)."""
    if not texts:
        return np.array([]), {"input_tokens": 0, "output_tokens": 0, "model": EMB_MODEL}

    if dimensions is None:
        dimensions = EMB_DIMENSIONS

    all_embeddings = []
    total_prompt_tokens = 0
    total = len(texts)

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        try:
            api_params = {"model": EMB_MODEL, "input": batch}
            if dimensions:
                api_params["dimensions"] = dimensions

            resp = client.embeddings.create(**api_params)
            batch_embeddings = [e.embedding for e in resp.data]
            all_embeddings.extend(batch_embeddings)
            total_prompt_tokens += resp.usage.prompt_tokens

        except Exception as e:
            print(f"Embedding Error in batch {i}-{i+len(batch)}: {e}")
            raise e

    raw_usage = {
        "input_tokens": total_prompt_tokens,
        "output_tokens": 0,
        "model": EMB_MODEL,
    }
    return np.array(all_embeddings), raw_usage

def _embed_unique_queries(client, texts):
    unique = list(dict.fromkeys(texts))
    vectors, usage = embed_texts(client, unique)
    if len(unique) == len(texts):
        return vectors, usage
    positions = {text: i for i, text in enumerate(unique)}
    return vectors[[positions[text] for text in texts]], usage


CACHE_DIR = os.path.join(os.path.dirname(HISTORY_FILE))
CACHE_EMBEDDINGS = os.path.join(CACHE_DIR, "history_embeddings.npy")
CACHE_DF = os.path.join(CACHE_DIR, "history_df.pkl")
CACHE_META = os.path.join(CACHE_DIR, "history_cache_meta.json")

def _compute_history_cache_hash():
    """Compute a version hash from EMB_DIMENSIONS, EMB_MODEL, and history file stats."""
    if not os.path.exists(HISTORY_FILE):
        return None
    stat = os.stat(HISTORY_FILE)
    # HIST_FORMAT_VERSION must be bumped whenever the history embedding format changes
    HIST_FORMAT_VERSION = "v2-carrier-prefix"
    key = f"{EMB_MODEL}:{EMB_DIMENSIONS}:{HIST_FORMAT_VERSION}:{stat.st_mtime}:{stat.st_size}"
    return hashlib.sha256(key.encode()).hexdigest()

def embed_history_rows(client, rows):
    """Use the production history prompt for an explicitly selected set of rows."""
    texts = [
        f"Carrier shipment event: Description: {normalize_input(str(desc))}"
        for desc in rows["Description"]
    ]
    return embed_texts(client, texts, batch_size=500)


@st.cache_resource
def load_history_examples(_client):
    """Loads historical mappings and computes their embeddings once.
    Uses a disk cache (.npy + .pkl) to avoid re-embedding 11k+ texts on cold start."""
    if not os.path.exists(HISTORY_FILE):
        return None, None

    try:
        current_hash = _compute_history_cache_hash()

        # Try loading from disk cache
        if (os.path.exists(CACHE_EMBEDDINGS) and os.path.exists(CACHE_DF)
                and os.path.exists(CACHE_META)):
            with open(CACHE_META, "r") as f:
                meta = json.load(f)
            if meta.get("hash") == current_hash:
                hist_vecs = np.load(CACHE_EMBEDDINGS)
                df_hist = pd.read_pickle(CACHE_DF)
                if not df_hist.empty and len(hist_vecs) == len(df_hist):
                    return df_hist, hist_vecs

        # Cache miss — compute from scratch
        df_hist = pd.read_excel(HISTORY_FILE)
        req_cols = ['Description', 'AEB Event Code']
        if not all(c in df_hist.columns for c in req_cols):
            return None, None

        df_hist = df_hist.dropna(subset=['Description', 'AEB Event Code'])

        if df_hist.empty:
            return None, None

        hist_vecs, _ = embed_history_rows(_client, df_hist)

        # Save to disk cache
        try:
            np.save(CACHE_EMBEDDINGS, hist_vecs)
            df_hist.to_pickle(CACHE_DF)
            with open(CACHE_META, "w") as f:
                json.dump({"hash": current_hash}, f)
        except Exception as e:
            print(f"Cache save warning: {e}")

        return df_hist, hist_vecs
    except Exception as e:
        print(f"History Loading Error: {e}")
        return None, None

def _rank_history_rows(query_vectors, history_vectors, limit, knn_threshold, block_size=128):
    """Search in bounded blocks and keep only the neighbors needed by callers."""
    if history_vectors is None or len(history_vectors) == 0:
        return None

    # Match sklearn cosine similarity's common floating-point dtype before normalization.
    dtype = np.float32 if query_vectors.dtype == history_vectors.dtype == np.float32 else np.float64
    history_transposed = normalize(history_vectors.astype(dtype, copy=False)).T
    query_unit = normalize(query_vectors.astype(dtype, copy=False))
    neighbors = []
    for start in range(0, len(query_unit), block_size):
        block = query_unit[start:start + block_size]
        block_scores = block @ history_transposed
        for vector, scores in zip(block, block_scores):
            ordered = np.argsort(scores)[::-1]
            boundary = scores[ordered[:limit + 1]]
            # Keep the existing single-row calculation when floating point differences
            # could change a tie or move the best neighbor across the k-NN threshold.
            tolerance = 100 * np.finfo(scores.dtype).eps
            if np.any(np.abs(np.diff(boundary)) <= tolerance) or abs(boundary[0] - knn_threshold) <= tolerance:
                scores = (vector.reshape(1, -1) @ history_transposed).ravel()
                ordered = np.argsort(scores)[::-1]
            positions = ordered[:limit].copy()
            neighbors.append((positions, scores[positions]))
    return neighbors


def _historical_matches(df_hist, ranking, top_k):
    positions, scores = ranking
    return [
        {"input": row["Description"], "mapped_code": row["AEB Event Code"], "score": score}
        for row, score in zip(df_hist.iloc[positions[:top_k]].to_dict("records"), scores[:top_k])
    ]


def get_similar_historical_entries(query_vec, df_hist, hist_vecs, top_k=3):
    """
    Finds the most similar historical examples for a query vector.
    Returns a list of dicts: [{'input': str, 'mapped_code': str, 'score': float}, ...]
    """
    if df_hist is None or hist_vecs is None or len(hist_vecs) == 0:
        return []
    
    # Compute cosine similarity
    # query_vec is (dim,), hist_vecs is (N, dim)
    sims = cosine_similarity(query_vec.reshape(1, -1), hist_vecs).ravel()

    # Top K indices
    top_indices = np.argsort(sims)[-top_k:][::-1]
    
    return _historical_matches(df_hist, (top_indices, sims[top_indices]), top_k)



def find_contrastive_example(query_vec, df_hist, hist_vecs, top_candidate_code, top_k=20):
    """
    Find a historical example that is similar to the query but mapped to a different code.
    Returns a dict {'input': str, 'mapped_code': str} or None.
    """
    if df_hist is None or hist_vecs is None or len(hist_vecs) == 0:
        return None

    sims = cosine_similarity(query_vec.reshape(1, -1), hist_vecs).ravel()
    top_indices = np.argsort(sims)[-top_k:][::-1]

    for idx in top_indices:
        row = df_hist.iloc[idx]
        if row['AEB Event Code'] != top_candidate_code:
            return {
                "input": row['Description'],
                "mapped_code": row['AEB Event Code'],
            }
    return None


# needs_review thresholds (plan change 3). Guesses taken from the existing prompt
# annotation, not measured.
KNN_REVIEW_CONSENSUS = 0.80
CE_REVIEW_GAP = 0.05


def _needs_review(source, confidence, candidates):
    """Per-source review rule; raw confidence is not comparable across sources."""
    if source == "history-knn":
        return confidence < KNN_REVIEW_CONSENSUS
    if source == "emb+ce":
        return len(candidates) > 1 and candidates[0]["score"] - candidates[1]["score"] < CE_REVIEW_GAP
    # "llm-batch": LLM self-reported confidence does not separate good from bad
    # mappings, so every LLM decision is reviewed. "emb" (cross-encoder skipped)
    # and "llm-failed" likewise.
    return True


def _format_candidates(candidates):
    return "\n".join(f"{c['code']} {c['score']:.2f}" for c in candidates)


def _format_knn_matches(matches):
    return "\n".join(f"{m['mapped_code']} {m['score']:.2f} {m['input']}" for m in matches)


def _parse_llm_reasoning(value):
    """Return the LLM's reasoning as text (JSON for non-text values), or None if absent."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _apply_llm_result(df, idx, result):
    """Write one LLM result into its row; an invalid response keeps the pre-LLM code."""
    new_code = result["code"] if result else None
    if new_code and any(c[0] == new_code for c in CODES):
        df.at[idx, "final_code"] = new_code
        df.at[idx, "confidence"] = result["confidence"]
        df.at[idx, "source"] = "llm-batch"
        df.at[idx, "reasoning"] = result["reasoning"] or ""
    else:
        df.at[idx, "source"] = "llm-failed"


def _parse_llm_confidence(value):
    """Return the LLM's self-reported confidence as a float in [0, 1], or None if invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return float(value)

async def classify_single_row(async_client, row_text, candidates, hist_str, model_name, semaphore):
    async with semaphore:
        cand_str = "\n".join([
            f"- {c['code']} ({c['desc']}) — similarity: {c['score']:.0%}"
            for c in candidates
        ])
        if len(candidates) >= 2:
            gap = candidates[0]['score'] - candidates[1]['score']
            if gap < 0.05:
                cand_str += f"\n\nNote: Top candidates are very close in score (gap: {gap:.1%}). Pay close attention to semantic differences."
        
        system_prompt = "You are a mapping expert. Select the most appropriate code from the suggestions. Use the historical examples as guidance for the mapping style."

        user_prompt = f"""
        Map this input to a standard code.

        Input: "{row_text}"

        Suggestions (based on similarity):
        {cand_str}
        {hist_str}

        Respond in JSON format: {{ "code": "CODE", "confidence": 0.0-1.0, "reasoning": "Brief justification" }}
        "confidence" is your own certainty that "code" is correct.
        """
        
        try:
            resp = await async_client.responses.create(
                model=model_name,
                instructions=system_prompt,
                input=user_prompt,
                text={"format": {"type": "json_object"}}
            )
            res = json.loads(resp.output_text)
            raw_usage = {
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "model": model_name,
            }
            result = {
                "code": res.get("code"),
                "confidence": _parse_llm_confidence(res.get("confidence")),
                "reasoning": _parse_llm_reasoning(res.get("reasoning")),
            }
            return result, raw_usage
        except Exception as e:
            print(f"LLM Error: {e}")
            return None, {"input_tokens": 0, "output_tokens": 0, "model": model_name}

async def run_llm_batch_async(api_key, tasks_data, model_name, progress_callback=None):
    """
    tasks_data: List of dicts { 'index': int, 'text': str, 'candidates': list, 'hist_str': str }
    """
    import time as _time
    async_client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(15) # Max 15 concurrent requests

    total = len(tasks_data)
    completed = 0
    start_time = _time.monotonic()
    
    async def wrapped_classify(item):
        nonlocal completed
        result, raw_usage = await classify_single_row(
            async_client,
            item['text'],
            item['candidates'],
            item['hist_str'],
            model_name,
            semaphore
        )
        completed += 1
        if progress_callback:
            elapsed = _time.monotonic() - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (total - completed) / rate if rate > 0 else 0
            p = 0.7 + (0.29 * (completed / total))
            progress_callback(
                p,
                f"LLM Batch: {completed}/{total} rows "
                f"({rate:.1f} rows/s, ETA {eta:.0f}s)..."
            )
        return result, raw_usage

    tasks = []
    for item in tasks_data:
        tasks.append(wrapped_classify(item))

    pair_results = await asyncio.gather(*tasks)

    results = [result for result, _ in pair_results]
    total_input = sum(u["input_tokens"] for _, u in pair_results)
    total_output = sum(u["output_tokens"] for _, u in pair_results)
    aggregated_usage = {
        "input_tokens": total_input,
        "output_tokens": total_output,
        "model": model_name,
    }
    return results, aggregated_usage

def run_mapping_step4(client, df, model_name, threshold: float = 0.60, progress_callback=None, config=None, *, history=None):
    if df.empty: return df, {"step4_embed": {"input_tokens": 0, "output_tokens": 0, "model": EMB_MODEL}, "step4_llm": None}

    # Merge config with defaults
    default_config = {
        "use_multilingual_ce": True,
        "use_bm25": True,
        "use_keyword_boost": True,
        "embedding_dimensions": EMB_DIMENSIONS,
        "knn_threshold": 0.93,
        "confidence_threshold": 0.60,
        "top_k_prefilter": 10,
        "embedding_weight": 0.7,
        "bm25_weight": 0.3,
    }
    if config:
        default_config.update(config)
    cfg = default_config

    knn_threshold = cfg["knn_threshold"]
    top_k_prefilter = cfg["top_k_prefilter"]
    emb_weight = cfg["embedding_weight"]
    bm25_weight = cfg["bm25_weight"]
    use_bm25 = cfg["use_bm25"]
    use_keyword_boost = cfg["use_keyword_boost"]

    if progress_callback: progress_callback(0.05, "Loading resources & embeddings...")

    # Ressourcen laden
    ce_model = load_cross_encoder()
    df_hist, hist_vecs = load_history_examples(client) if history is None else history

    # Find text column
    if "Description" not in df.columns:
        df["Description"] = df.iloc[:, -1]

    # 1. Embed Standard Codes
    code_texts = [f"Definition eines internen Sendungsstatus: {c[1]}. Details: {c[2]}" for c in CODES]
    code_vecs, _embed_usage_codes = embed_texts(client, code_texts)
    total_embed_input = _embed_usage_codes["input_tokens"]

    # 1.5. Build BM25 index
    if progress_callback: progress_callback(0.08, "Building BM25 index...")
    bm25_index = build_bm25_index()

    # 2. Embed Input (Enhanced Context)
    input_texts = []
    raw_input_texts_for_ce = []

    for _, row in df.iterrows():
        parts = []
        if "Statuscode" in df.columns:
            parts.append(f"Status code: {row['Statuscode']}")
        if "Reasoncode" in df.columns:
            parts.append(f"Reason code: {row['Reasoncode']}")
        parts.append(f"Description: {row['Description']}")

        combined_text = ". ".join(parts)
        normalized_text = normalize_input(combined_text)

        # NOTE: Changing this template requires deleting the embedding cache
        input_texts.append(f"Carrier shipment event: {normalized_text}")
        raw_input_texts_for_ce.append(normalized_text)

    q_vecs, _embed_usage_queries = _embed_unique_queries(client, input_texts)
    total_embed_input += _embed_usage_queries["input_tokens"]

    # 3. Vectorized cosine similarity (all queries vs all codes at once)
    all_sims = cosine_similarity(q_vecs, code_vecs)  # (N, 32)

    pred_codes = []
    conf_scores = []
    sources = []
    knn_matches_list = [""] * len(q_vecs)
    top_candidates_list = []

    knn_voting_k = cfg.get("knn_voting_k", 5)
    knn_consensus_threshold = cfg.get("knn_consensus_threshold", 0.60)
    history_rankings = _rank_history_rows(q_vecs, hist_vecs, max(20, knn_voting_k), knn_threshold)

    # Phase 1: k-NN check + collect CE pairs for non-kNN rows
    non_knn_rows = []  # (row_index_in_df, i_in_q_vecs)
    all_ce_pairs = []  # all cross-encoder pairs across all non-kNN rows
    ce_pair_counts = []  # how many CE pairs per non-kNN row
    top_k_indices_per_row = []  # top_k indices for each non-kNN row

    total_items = len(q_vecs)
    for i in range(total_items):
        if progress_callback:
            prog = 0.1 + (0.3 * (i / total_items))
            progress_callback(prog, f"Pre-filtering row {i+1}/{total_items}")

        # --- A. k-NN Check (History) with top-5 weighted voting ---
        knn_match_found = False
        if history_rankings is not None:
            hist_matches = _historical_matches(df_hist, history_rankings[i], knn_voting_k)
            if hist_matches and hist_matches[0]['score'] >= knn_threshold:
                # Weighted voting: sum similarity scores per code
                votes = {}
                for match in hist_matches:
                    code = match['mapped_code']
                    votes[code] = votes.get(code, 0.0) + match['score']

                best_code = max(votes, key=votes.get)
                total_weight = sum(votes.values())
                consensus = votes[best_code] / total_weight

                if consensus >= knn_consensus_threshold:
                    pred_codes.append(best_code)
                    conf_scores.append(float(consensus))
                    sources.append("history-knn")
                    top_candidates_list.append([])
                    knn_matches_list[i] = _format_knn_matches(hist_matches)
                    knn_match_found = True

        if knn_match_found:
            continue

        # --- B. Pre-filter with combined scores ---
        sims = all_sims[i]

        if use_bm25:
            bm25_scores = get_bm25_scores(bm25_index, raw_input_texts_for_ce[i])
            bm25_max = bm25_scores.max()
            bm25_normalized = bm25_scores / (bm25_max + 1e-10) if bm25_max > 0 else bm25_scores
            combined_scores = emb_weight * sims + bm25_weight * bm25_normalized
        else:
            combined_scores = sims.copy()

        if use_keyword_boost:
            for idx in range(len(combined_scores)):
                code_keywords = extract_keywords_from_code(CODES[idx])
                keyword_boost = get_keyword_boost(raw_input_texts_for_ce[i], code_keywords)
                combined_scores[idx] *= (1 + keyword_boost)

        top_k_idx = np.argsort(combined_scores)[-top_k_prefilter:][::-1]

        # Collect CE pairs for batched prediction
        ce_pairs_for_row = []
        for idx in top_k_idx:
            code_desc = f"{CODES[idx][1]}. {CODES[idx][2]}"
            ce_pairs_for_row.append([raw_input_texts_for_ce[i], code_desc])

        all_ce_pairs.extend(ce_pairs_for_row)
        ce_pair_counts.append(len(ce_pairs_for_row))
        top_k_indices_per_row.append(top_k_idx)
        non_knn_rows.append(i)

        # Placeholders — will be filled in phase 2
        pred_codes.append(None)
        conf_scores.append(None)
        sources.append(None)
        top_candidates_list.append(None)

    # Phase 2: Batched cross-encoder prediction
    ce_max_pairs = cfg.get("ce_max_pairs", 10000)
    total_pairs = len(all_ce_pairs)
    ce_skipped = total_pairs > ce_max_pairs

    if all_ce_pairs and not ce_skipped:
        # Batch CE predictions in chunks to avoid OOM/segfault on large inputs
        CE_BATCH_SIZE = 2048
        n_chunks = max(1, (total_pairs + CE_BATCH_SIZE - 1) // CE_BATCH_SIZE)
        if progress_callback:
            progress_callback(0.45, f"Cross-Encoder Re-Ranking ({total_pairs} pairs, {n_chunks} batches)...")
        if total_pairs <= CE_BATCH_SIZE:
            all_ce_scores = ce_model.predict(all_ce_pairs)
        else:
            import time as _time
            score_chunks = []
            ce_start = _time.monotonic()
            pairs_done = 0
            for chunk_idx, j in enumerate(range(0, total_pairs, CE_BATCH_SIZE)):
                chunk = all_ce_pairs[j:j + CE_BATCH_SIZE]
                score_chunks.append(ce_model.predict(chunk))
                pairs_done += len(chunk)
                if progress_callback:
                    prog = 0.45 + 0.20 * ((chunk_idx + 1) / n_chunks)
                    elapsed = _time.monotonic() - ce_start
                    rate = pairs_done / elapsed if elapsed > 0 else 0
                    eta = (total_pairs - pairs_done) / rate if rate > 0 else 0
                    progress_callback(
                        prog,
                        f"Cross-Encoder Re-Ranking — Batch {chunk_idx + 1}/{n_chunks} "
                        f"({pairs_done}/{total_pairs} pairs, {rate:.0f} pairs/s, ETA {eta:.0f}s)"
                    )
            all_ce_scores = np.concatenate(score_chunks)

        # Unpack batched results back to per-row scores
        offset = 0
        for row_idx_in_loop, i in enumerate(non_knn_rows):
            count = ce_pair_counts[row_idx_in_loop]
            ce_scores = all_ce_scores[offset:offset + count]
            top_k_idx = top_k_indices_per_row[row_idx_in_loop]
            offset += count

            sorted_indices_in_top_k = np.argsort(ce_scores)[::-1]

            reranked_indices = [top_k_idx[j] for j in sorted_indices_in_top_k]
            reranked_scores = [ce_scores[j] for j in sorted_indices_in_top_k]

            best_idx = reranked_indices[0]
            best_score = reranked_scores[0]
            second_best_score = reranked_scores[1] if len(reranked_scores) > 1 else -10.0

            gap = max(sigmoid(best_score) - sigmoid(second_best_score), 0.0)
            conf = sigmoid(best_score) * (0.5 + 0.5 * min(gap / 0.15, 1.0))

            pred_codes[i] = CODES[best_idx][0]
            conf_scores[i] = conf
            sources[i] = "emb+ce"

            candidates = []
            for j in range(min(3, len(reranked_indices))):
                r_idx = reranked_indices[j]
                candidates.append({
                    "code": CODES[r_idx][0],
                    "desc": CODES[r_idx][1],
                    "score": float(sigmoid(reranked_scores[j]))
                })
            top_candidates_list[i] = candidates

    elif all_ce_pairs and ce_skipped:
        # CE skipped: too many pairs — use embedding+BM25 score directly
        if progress_callback:
            progress_callback(0.65, f"Cross-Encoder skipped ({total_pairs} pairs > limit {ce_max_pairs}) — using embedding score...")
        offset = 0
        for row_idx_in_loop, i in enumerate(non_knn_rows):
            count = ce_pair_counts[row_idx_in_loop]
            top_k_idx = top_k_indices_per_row[row_idx_in_loop]
            offset += count

            best_idx = top_k_idx[0]
            best_sim = float(all_sims[i][best_idx])
            second_sim = float(all_sims[i][top_k_idx[1]]) if len(top_k_idx) > 1 else 0.0
            gap = max(best_sim - second_sim, 0.0)
            conf = best_sim * (0.5 + 0.5 * min(gap / 0.15, 1.0))

            pred_codes[i] = CODES[best_idx][0]
            conf_scores[i] = conf
            sources[i] = "emb"

            candidates = []
            for j in range(min(3, len(top_k_idx))):
                r_idx = top_k_idx[j]
                candidates.append({
                    "code": CODES[r_idx][0],
                    "desc": CODES[r_idx][1],
                    "score": float(all_sims[i][r_idx])
                })
            top_candidates_list[i] = candidates

    df["final_code"] = pred_codes
    # float64: CE scores are float32, which would store an LLM's 0.70 as 0.6999999
    df["confidence"] = np.asarray(conf_scores, dtype=np.float64)
    df["source"] = sources
    df["candidates"] = [_format_candidates(c) for c in top_candidates_list]
    df["knn_matches"] = knn_matches_list
    df["reasoning"] = ""
    
    # 4. LLM Fallback (Async Batch Processing)
    unsure_mask = (df["confidence"] < threshold) & (df["source"] != "history-knn")
    unsure_indices = df[unsure_mask].index
    total_unsure = len(unsure_indices)

    llm_usage = None
    if total_unsure > 0:
        if progress_callback: progress_callback(0.7, f"Starting LLM batch processing for {total_unsure} rows...")
        
        # Prepare data for batch processing
        tasks_data = []
        for i, idx in enumerate(unsure_indices):
            row_text = df.at[idx, 'Description']
            pos_idx = df.index.get_loc(idx)
            candidates = top_candidates_list[pos_idx]

            # For unknown carriers the CE has no signal — pass all 32 codes so the LLM
            # isn't forced to choose from a bad shortlist.
            CE_NO_SIGNAL_THRESHOLD = 0.20
            if not candidates or candidates[0]['score'] < CE_NO_SIGNAL_THRESHOLD:
                candidates = [{"code": c[0], "desc": c[1], "score": 0.0} for c in CODES]

            # Few-Shot Context
            neighbors = _historical_matches(df_hist, history_rankings[pos_idx], 20) if history_rankings is not None else []
            hist_examples = neighbors[:3]
            
            hist_str = ""
            if hist_examples:
                hist_lines = [f"- Input '{ex['input']}' was mapped to '{ex['mapped_code']}'" for ex in hist_examples]
                hist_str = "\nHistorical examples (for reference):\n" + "\n".join(hist_lines)

            # Contrastive example: similar input mapped to a different code
            top_candidate_code = candidates[0]['code'] if candidates else None
            if top_candidate_code:
                contrastive = next((neighbor for neighbor in neighbors if neighbor["mapped_code"] != top_candidate_code), None)
                if contrastive:
                    hist_str += (
                        f"\n\nNote — similar input with different result:"
                        f"\n- Input '{contrastive['input']}' was mapped to '{contrastive['mapped_code']}'"
                        f" (NOT to {top_candidate_code})"
                    )
            
            tasks_data.append({
                'index': idx, # Store original DF index
                'text': row_text,
                'candidates': candidates,
                'hist_str': hist_str
            })
            
        # Run Async Batch
        results = None
        try:
            # Extract API Key safely
            api_key = client.api_key
            results, llm_usage = asyncio.run(run_llm_batch_async(api_key, tasks_data, model_name, progress_callback))
        except Exception as e:
            print(f"Async Batch Error: {e}")
            df.loc[unsure_indices, "source"] = "llm-failed"

        # Process Results: one row per guard, so a bad result fails only its own row
        llm_cols = ["final_code", "confidence", "source", "reasoning"]
        for i, result in enumerate(results or []):
            idx = tasks_data[i]['index']
            before = {col: df.at[idx, col] for col in llm_cols}
            try:
                _apply_llm_result(df, idx, result)
            except Exception as e:
                print(f"LLM Result Error (row {idx}): {e}")
                for col, value in before.items():
                    df.at[idx, col] = value
                df.at[idx, "source"] = "llm-failed"

    
    df["needs_review"] = [
        _needs_review(src, conf, cands)
        for src, conf, cands in zip(df["source"], df["confidence"], top_candidates_list)
    ]

    if progress_callback: progress_callback(1.0, "Done!")
    step4_usage = {
        "step4_embed": {
            "input_tokens": total_embed_input,
            "output_tokens": 0,
            "model": EMB_MODEL,
        },
        "step4_llm": llm_usage,
    }
    return df, step4_usage