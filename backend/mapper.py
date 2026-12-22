# Schritt 4: Mapping
# Mapping der extrahierten Daten auf Standard-Codes.

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from openai import AsyncOpenAI, AuthenticationError, NotFoundError, PermissionDeniedError, RateLimitError
# TLS verification for model downloads is handled by backend/netcompat.py.
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sentence_transformers import CrossEncoder
import streamlit as st  # For model caching

from codes import CODES
from rank_bm25 import BM25Okapi
from backend.synonyms import CONTENT_NORMALIZATION

# Konfiguration
EMB_MODEL = "text-embedding-3-large" # Konsistent bleiben
EMB_DIMENSIONS = 1024  # Reduced from 3072 for cost savings (67% reduction)
# LOW_CONF_THRESHOLD = 0.60
CROSS_ENCODER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# Anchored to the repo so the history loads regardless of the working directory.
HISTORY_FILE = str(Path(__file__).resolve().parent.parent / "examples" / "CES_Umschlüsselungseinträge_all.xlsx")
_CODE_DEFINITIONS = {code: details for code, _, details in CODES}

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

@st.cache_resource
def _catalog_cache():
    return {}, Lock()


def _get_catalog_embeddings(client, texts, *, cache=False):
    if not cache:
        return embed_texts(client, texts)
    store, lock = _catalog_cache()
    key = (EMB_MODEL, EMB_DIMENSIONS, tuple(texts))
    with lock:
        if key in store:
            return store[key], {"input_tokens": 0, "output_tokens": 0, "model": EMB_MODEL}
        vectors, usage = embed_texts(client, texts)
        store[key] = vectors
        return vectors, usage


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

def _history_texts(rows):
    # NOTE: the cache key hashes these texts, so a template or normalization change rebuilds the cache.
    return [f"Carrier shipment event: Description: {normalize_input(str(desc))}" for desc in rows["Description"]]


def _compute_history_cache_hash(df_hist, texts):
    """Key the disk cache on what is cached: model, dimensions, embedded texts and the rows (labels)."""
    digest = hashlib.sha256(f"{EMB_MODEL}:{EMB_DIMENSIONS}\n".encode())
    for text in texts:
        digest.update(text.encode("utf-8") + b"\0")
    digest.update(pd.util.hash_pandas_object(df_hist, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def embed_history_rows(client, rows):
    """Use the production history prompt for an explicitly selected set of rows."""
    return embed_texts(client, _history_texts(rows), batch_size=500)


def _repair_mojibake(text):
    """Undo UTF-8 text that was decoded as cp1252 or latin-1 ("Ã¼" -> "ü").

    Correctly encoded non-ASCII text is not valid UTF-8 once re-encoded, so it
    fails the round trip and is returned unchanged.
    """
    if not isinstance(text, str) or text.isascii():
        return text
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
    return text


def _read_history_rows():
    df_hist = pd.read_excel(HISTORY_FILE)
    if not all(c in df_hist.columns for c in ("Description", "AEB Event Code")):
        return None
    df_hist = df_hist.dropna(subset=["Description", "AEB Event Code"])
    # ~1% of the workbook's descriptions are mojibake (audit Q1b); the exact lookup
    # and the history embeddings need the carrier's real wording.
    df_hist = df_hist.assign(Description=df_hist["Description"].map(_repair_mojibake))
    return None if df_hist.empty else df_hist


def _write_atomically(path, write):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


@st.cache_resource
def load_history_examples(_client, _record_usage=None):
    """Loads historical mappings and computes their embeddings once.
    Uses a disk cache (.npy + meta) to avoid re-embedding 11k+ texts on cold start;
    the cache is valid while its content hash matches the workbook and the embedding text.

    Errors propagate: st.cache_resource does not cache exceptions, so a failed
    load (e.g. a rate-limited embedding call) is retried on the next run instead
    of disabling history for every session until a restart."""
    if not os.path.exists(HISTORY_FILE):
        return None, None

    df_hist = _read_history_rows()
    if df_hist is None:
        return None, None
    texts = _history_texts(df_hist)
    current_hash = _compute_history_cache_hash(df_hist, texts)

    if os.path.exists(CACHE_EMBEDDINGS) and os.path.exists(CACHE_META):
        with open(CACHE_META, "r") as f:
            meta = json.load(f)
        if meta.get("hash") == current_hash:
            hist_vecs = np.load(CACHE_EMBEDDINGS, allow_pickle=False)
            if len(hist_vecs) == len(df_hist):
                return df_hist, hist_vecs

    hist_vecs, usage = embed_texts(_client, texts, batch_size=500)
    if _record_usage is not None:
        _record_usage(usage)

    # Meta last: an interrupted write leaves no meta that matches partial files.
    try:
        _write_atomically(CACHE_EMBEDDINGS, lambda f: np.save(f, hist_vecs))
        _write_atomically(CACHE_DF, df_hist.to_pickle)  # read by scripts/offline_eval.py
        _write_atomically(CACHE_META, lambda f: f.write(json.dumps({"hash": current_hash, "rows": len(df_hist)}).encode()))
    except Exception as e:
        print(f"Cache save warning: {e}")

    return df_hist, hist_vecs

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


def _exact_history_matches(df_hist):
    """Normalized description -> its history rows, for descriptions with a single label."""
    keys = [normalize_input(str(desc)) for desc in df_hist["Description"]]
    groups = {}
    for key, desc, code in zip(keys, df_hist["Description"], df_hist["AEB Event Code"]):
        groups.setdefault(key, []).append({"input": desc, "mapped_code": code, "score": 1.0})
    return {
        key: rows for key, rows in groups.items()
        if key and len({row["mapped_code"] for row in rows}) == 1
    }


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


# needs_review thresholds (plan change 3). A k-NN match skips review only when all
# neighbours agree: offline leave-one-out on unseen descriptions (scripts/offline_eval.py knn)
# measured 3-of-5 votes at ~74% and 4-of-5 at ~80% precision, unanimous at ~97%.
# CE_REVIEW_GAP is a guess from the existing prompt annotation, not measured.
KNN_REVIEW_CONSENSUS = 1.0
CE_REVIEW_GAP = 0.05


def _needs_review(source, confidence, candidates):
    """Per-source review rule; raw confidence is not comparable across sources."""
    # Decided 2026-12-22: an exact history match skips review even on a single
    # history copy. Reviewing single-copy matches was tried and reverted: on TOF.pdf
    # it flagged 69 of 72 rows, because a known carrier's re-import rests on one
    # history copy per description (audit Q0).
    if source == "history-exact":
        return False
    if source == "history-knn":
        return confidence < KNN_REVIEW_CONSENSUS - 1e-9
    if source == "emb+ce":
        return len(candidates) > 1 and candidates[0]["score"] - candidates[1]["score"] < CE_REVIEW_GAP
    # "llm-batch": LLM self-reported confidence does not separate good from bad
    # mappings, so every LLM decision is reviewed. "emb" (cross-encoder skipped)
    # and "llm-failed" likewise.
    return True


def _mapping_candidates(indices, scores):
    return [
        {"code": CODES[idx][0], "desc": CODES[idx][1], "score": float(score)}
        for idx, score in zip(indices[:3], scores[:3])
    ]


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
    if isinstance(new_code, str) and new_code in _CODE_DEFINITIONS:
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

# Per-request timeout (seconds) for the LLM fallback; the SDK default read timeout is 600 s.
LLM_TIMEOUT_SECONDS = 90.0
LLM_MAX_RETRIES = 3


class LLMRunHealth:
    """Failures seen by one Step-4 fallback run. A fatal error stops calls that have not started."""

    def __init__(self):
        self.fatal = None
        self.first_error = None

    @staticmethod
    def is_fatal(error):
        """Errors that every remaining call would hit too: bad key, no access, unknown model, no quota."""
        if isinstance(error, (AuthenticationError, PermissionDeniedError, NotFoundError)):
            return True
        return isinstance(error, RateLimitError) and (
            getattr(error, "code", None) == "insufficient_quota" or "insufficient_quota" in str(error)
        )

    def record(self, error):
        message = f"{type(error).__name__}: {error}"
        if self.first_error is None:
            self.first_error = message
        if self.fatal is None and self.is_fatal(error):
            self.fatal = message

    @property
    def error(self):
        return self.fatal or self.first_error


NEIGHBOUR_HEADING = "Most similar history rows (code | cosine | description):"
MAX_PROMPT_NEIGHBOURS = 5

_FALLBACK_ROLE = (
    "You map logistics carrier status events to AEB event codes.\n"
    "Each request gives one carrier event (status code, reason code and description, as far as known) "
    "and the most similar rows from this company's mapping history. "
    "Choose the single AEB event code from the catalog below that fits the carrier event best."
)
_FALLBACK_CONVENTIONS = (
    "Conventions:\n"
    "- Map the event the carrier reports, not what may happen next.\n"
    "- The history rows show how this company labels similar events. Weigh them by their cosine "
    "similarity (close rows are strong evidence, distant rows weak evidence).\n"
    "- The catalog definitions describe what each code means."
)
_FALLBACK_OUTPUT = (
    "Answer with: reasoning (one or two sentences), code (one catalog code), and confidence "
    "(your own certainty from 0 to 1 that the code is correct)."
)


def build_fallback_prompt(row_text, neighbours, definitions):
    """Return (instructions, input_text) for one LLM fallback request.

    `instructions` holds only static text (conventions and all catalog codes with their
    definitions), so it is identical for every row of a run and can be served from the
    provider's prompt cache. `input_text` holds the row and its top history neighbours."""
    labels = {code: short for code, short, _ in CODES}
    catalog = "\n".join(f"- {code} ({labels[code]}): {text}" for code, text in definitions.items())
    instructions = f"{_FALLBACK_ROLE}\n\n{_FALLBACK_CONVENTIONS}\n\nCatalog:\n{catalog}\n\n{_FALLBACK_OUTPUT}"

    top = sorted(neighbours, key=lambda m: m["score"], reverse=True)[:MAX_PROMPT_NEIGHBOURS]
    if top:
        lines = "\n".join(
            f"- {m['mapped_code']} | {m['score']:.2f} | {' '.join(str(m['input']).split())}" for m in top
        )
        history = f"{NEIGHBOUR_HEADING}\n{lines}"
    else:
        history = "Most similar history rows: none found."
    return instructions, f"Carrier event to map:\n{row_text}\n\n{history}"


async def classify_single_row(async_client, row_text, candidates, hist_str, model_name, semaphore, health=None):
    async with semaphore:
        if health is not None and health.fatal:
            return None, {"input_tokens": 0, "output_tokens": 0, "model": model_name}
        cand_str = "\n".join([
            f"- {c['code']} ({c['desc']}) — similarity: {c['score']:.0%}"
            for c in candidates
        ])
        definitions = "\n".join(
            f"- {candidate['code']}: {_CODE_DEFINITIONS[candidate['code']]}"
            for candidate in candidates if candidate["code"] in _CODE_DEFINITIONS
        ) if len(candidates) <= 3 else ""
        if definitions:
            cand_str += f"\n\nCatalog definitions:\n{definitions}"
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
        
        raw_usage = {"input_tokens": 0, "output_tokens": 0, "model": model_name}
        try:
            resp = await async_client.responses.create(
                model=model_name,
                instructions=system_prompt,
                input=user_prompt,
                text={"format": {"type": "json_object"}}
            )
            if resp.usage is not None:
                raw_usage["input_tokens"] = resp.usage.input_tokens
                raw_usage["output_tokens"] = resp.usage.output_tokens
            res = json.loads(resp.output_text)
            result = {
                "code": res.get("code"),
                "confidence": _parse_llm_confidence(res.get("confidence")),
                "reasoning": _parse_llm_reasoning(res.get("reasoning")),
            }
            return result, raw_usage
        except Exception as e:
            print(f"LLM Error: {e}")
            if health is not None:
                health.record(e)
            return None, raw_usage

async def run_llm_batch_async(api_key, tasks_data, model_name, progress_callback=None, health=None):
    """
    tasks_data: List of dicts { 'index': int, 'text': str, 'candidates': list, 'hist_str': str }
    """
    import time as _time
    async_client = AsyncOpenAI(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_MAX_RETRIES)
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
            semaphore,
            health,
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

    original_index = df.index
    df = df.reset_index(drop=True).copy()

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

    max_llm_rows = cfg.get("max_llm_rows")
    if max_llm_rows is not None and (type(max_llm_rows) is not int or max_llm_rows < 0):
        raise ValueError("The LLM request limit must be a non-negative integer.")

    knn_threshold = cfg["knn_threshold"]
    top_k_prefilter = cfg["top_k_prefilter"]
    emb_weight = cfg["embedding_weight"]
    bm25_weight = cfg["bm25_weight"]
    use_bm25 = cfg["use_bm25"]
    use_keyword_boost = cfg["use_keyword_boost"]

    if progress_callback: progress_callback(0.05, "Loading resources & embeddings...")

    # Ressourcen laden
    history_usage = []
    history_error = None
    if history is None:
        try:
            df_hist, hist_vecs = load_history_examples(client, history_usage.append)
        except Exception as e:
            print(f"History Loading Error: {e}")
            df_hist, hist_vecs = None, None
            history_error = f"{type(e).__name__}: {e}"
    else:
        df_hist, hist_vecs = history
    if df_hist is not None and hist_vecs is not None:
        supported = df_hist["AEB Event Code"].isin(_CODE_DEFINITIONS)
        if not supported.all():
            df_hist = df_hist.loc[supported]
            hist_vecs = hist_vecs[supported.to_numpy()]

    # Find text column
    if "Description" not in df.columns:
        df["Description"] = df.iloc[:, -1]

    # 1. Embed Standard Codes
    code_texts = [f"Definition eines internen Sendungsstatus: {c[1]}. Details: {c[2]}" for c in CODES]
    code_vecs, _embed_usage_codes = _get_catalog_embeddings(client, code_texts, cache=cfg.get("cache_catalog_embeddings", False))
    total_embed_input = _embed_usage_codes["input_tokens"] + sum(u["input_tokens"] for u in history_usage)

    # 1.5. Build BM25 index
    if progress_callback: progress_callback(0.08, "Building BM25 index...")
    bm25_index = build_bm25_index()

    # 2. Embed Input (Enhanced Context)
    input_texts = []
    structured_inputs = []
    raw_input_texts_for_ce = []

    for _, row in df.iterrows():
        parts = []
        for name, label in (("Statuscode", "Status code"), ("Reasoncode", "Reason code"), ("Description", "Description")):
            if name in row:
                value = row[name] if pd.notna(row[name]) else ""
                parts.append(f"{label}: {value}")

        combined_text = ". ".join(parts)
        structured_inputs.append(combined_text)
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
    # History neighbours (k-NN vote, few-shot examples) come from a description-only
    # query in the history's own template: the structured template kept every top-1
    # cosine below knn_threshold (audit Q1). Rows without a description get no neighbours.
    # A description found verbatim in the history with a single label takes that
    # label (history-exact) and is neither ranked nor sent to the LLM.
    history_rankings = [None] * len(q_vecs)
    exact_matches = [None] * len(q_vecs)
    if hist_vecs is not None and len(hist_vecs) > 0:
        # Judge "blank" after normalization: a tracking-ID- or timestamp-only
        # description normalizes to "" and would query the bare template.
        keys = [normalize_input(str(d)) if pd.notna(d) else "" for d in df["Description"]]
        has_description = [key != "" for key in keys]
        exact_index = _exact_history_matches(df_hist)
        exact_matches = [exact_index.get(key) if key else None for key in keys]
        to_rank = [keep and exact is None for keep, exact in zip(has_description, exact_matches)]
        described = df.loc[to_rank]
        if not described.empty:
            desc_vecs, _embed_usage_descriptions = _embed_unique_queries(client, _history_texts(described))
            total_embed_input += _embed_usage_descriptions["input_tokens"]
            rankings = iter(_rank_history_rows(desc_vecs, hist_vecs, max(20, knn_voting_k), knn_threshold))
            history_rankings = [next(rankings) if keep else None for keep in to_rank]

    # Phase 1: k-NN check + collect CE pairs for non-kNN rows
    non_knn_rows = []
    top_k_indices_per_row = []
    top_k_scores_per_row = []

    total_items = len(q_vecs)
    for i in range(total_items):
        if progress_callback:
            prog = 0.1 + (0.3 * (i / total_items))
            progress_callback(prog, f"Pre-filtering row {i+1}/{total_items}")

        if exact_matches[i]:
            pred_codes.append(exact_matches[i][0]["mapped_code"])
            conf_scores.append(1.0)
            sources.append("history-exact")
            top_candidates_list.append([])
            knn_matches_list[i] = _format_knn_matches(exact_matches[i][:knn_voting_k])
            continue

        # --- A. k-NN Check (History) with top-5 weighted voting ---
        knn_match_found = False
        if history_rankings[i] is not None:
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

        top_k_indices_per_row.append(top_k_idx)
        top_k_scores_per_row.append(combined_scores[top_k_idx])
        non_knn_rows.append(i)

        # Placeholders — will be filled in phase 2
        pred_codes.append(None)
        conf_scores.append(None)
        sources.append(None)
        top_candidates_list.append(None)

    # Phase 2: Rerank whole rows in bounded batches so unrelated rows do not
    # change the decision path for an event.
    ce_max_pairs = cfg.get("ce_max_pairs")
    pair_count = len(top_k_indices_per_row[0]) if non_knn_rows else 0
    ce_limit_reached = ce_max_pairs is not None and pair_count * len(non_knn_rows) > ce_max_pairs
    if non_knn_rows and cfg["use_multilingual_ce"] and not ce_limit_reached:
        ce_model = load_cross_encoder()
        code_texts_for_ce = [f"{name}. {details}" for _, name, details in CODES]
        rows_per_batch = max(1, cfg.get("ce_batch_pairs", 2048) // pair_count)
        for start in range(0, len(non_knn_rows), rows_per_batch):
            row_positions = non_knn_rows[start:start + rows_per_batch]
            shortlisted = top_k_indices_per_row[start:start + rows_per_batch]
            if progress_callback:
                progress_callback(
                    0.45 + 0.2 * (start / len(non_knn_rows)),
                    f"Cross-Encoder re-ranking rows {start + 1}–{start + len(row_positions)} of {len(non_knn_rows)}",
                )
            pairs = [
                [raw_input_texts_for_ce[position], code_texts_for_ce[code_idx]]
                for position, indices in zip(row_positions, shortlisted)
                for code_idx in indices
            ]
            scores_by_row = ce_model.predict(pairs).reshape(len(row_positions), pair_count)
            for position, indices, ce_scores in zip(row_positions, shortlisted, scores_by_row):
                rank = np.argsort(ce_scores)[::-1]
                sorted_scores = sigmoid(ce_scores[rank])
                runner_up = sorted_scores[1] if len(sorted_scores) > 1 else sigmoid(-10.0)
                gap = max(sorted_scores[0] - runner_up, 0.0)
                pred_codes[position] = CODES[indices[rank[0]]][0]
                conf_scores[position] = sorted_scores[0] * (0.5 + 0.5 * min(gap / 0.15, 1.0))
                sources[position] = "emb+ce"
                top_candidates_list[position] = _mapping_candidates(indices[rank], sorted_scores)

    elif non_knn_rows:
        if progress_callback:
            reason = "configured pair limit reached" if ce_limit_reached else "disabled"
            progress_callback(0.65, f"Cross-Encoder {reason}. Using combined retrieval scores...")
        for position, indices, scores in zip(non_knn_rows, top_k_indices_per_row, top_k_scores_per_row):
            runner_up = scores[1] if len(scores) > 1 else 0.0
            gap = max(scores[0] - runner_up, 0.0)
            pred_codes[position] = CODES[indices[0]][0]
            conf_scores[position] = float(np.clip(scores[0] * (0.5 + 0.5 * min(gap / 0.15, 1.0)), 0.0, 1.0))
            sources[position] = "emb"
            top_candidates_list[position] = _mapping_candidates(indices, scores)

    df["final_code"] = pred_codes
    # float64: CE scores are float32, which would store an LLM's 0.70 as 0.6999999
    df["confidence"] = np.asarray(conf_scores, dtype=np.float64)
    df["source"] = sources
    df["candidates"] = [_format_candidates(c) for c in top_candidates_list]
    df["knn_matches"] = knn_matches_list
    df["reasoning"] = ""
    
    # 4. LLM Fallback (Async Batch Processing)
    unsure_mask = (df["confidence"] < threshold) & ~df["source"].isin(["history-knn", "history-exact"])
    unsure_indices = df.index[unsure_mask]
    if max_llm_rows is not None and len(unsure_indices) > max_llm_rows:
        prioritized = df.loc[unsure_indices, "confidence"].sort_values(kind="stable").index
        deferred = prioritized[max_llm_rows:]
        df.loc[deferred, "source"] = "llm-deferred"
        df.loc[deferred, "reasoning"] = "Fallback was deferred by the run's request limit."
        unsure_indices = prioritized[:max_llm_rows]
    total_unsure = len(unsure_indices)

    llm_usage = None
    health = LLMRunHealth()
    if total_unsure > 0:
        if progress_callback: progress_callback(0.7, f"Starting LLM batch processing for {total_unsure} rows...")
        
        # Prepare data for batch processing
        tasks_data = []
        for i, idx in enumerate(unsure_indices):
            pos_idx = df.index.get_loc(idx)
            row_text = structured_inputs[pos_idx]
            candidates = top_candidates_list[pos_idx]

            # For unknown carriers the CE has no signal — pass all 32 codes so the LLM
            # isn't forced to choose from a bad shortlist.
            CE_NO_SIGNAL_THRESHOLD = 0.20
            if not candidates or candidates[0]['score'] < CE_NO_SIGNAL_THRESHOLD:
                candidates = [{"code": c[0], "desc": c[1], "score": 0.0} for c in CODES]

            # Few-Shot Context
            neighbors = _historical_matches(df_hist, history_rankings[pos_idx], 20) if history_rankings[pos_idx] is not None else []
            hist_examples = neighbors[:3]
            
            hist_str = ""
            if hist_examples:
                hist_lines = [f"- Input '{ex['input']}' was mapped to '{ex['mapped_code']}'" for ex in hist_examples]
                hist_str = "\nHistorical examples (for reference):\n" + "\n".join(hist_lines)

            # Contrastive example: similar input mapped to a different code
            top_candidate_code = candidates[0]['code'] if candidates and len(candidates) <= 3 else None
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
            results, llm_usage = asyncio.run(run_llm_batch_async(api_key, tasks_data, model_name, progress_callback, health))
        except Exception as e:
            print(f"Async Batch Error: {e}")
            health.record(e)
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
    df.attrs["mapping_report"] = {
        "history_rows": 0 if df_hist is None or hist_vecs is None else len(df_hist),
        "history_error": history_error,
        "llm_rows": total_unsure,
        "llm_failed": int((df.loc[unsure_indices, "source"] == "llm-failed").sum()),
        "llm_error": health.error,
    }
    df.index = original_index
    return df, step4_usage