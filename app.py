import os
import re
from dotenv import load_dotenv
load_dotenv()
# Corporate proxy: TLS verification off before any HTTP client exists (backend/netcompat.py).
from backend.netcompat import apply_corporate_tls_workaround
apply_corporate_tls_workaround()

import streamlit as st
import pandas as pd
from openai import OpenAI, AuthenticationError, RateLimitError, APIConnectionError, APIStatusError
import backend as logic  # <-- Our new backend module
from backend import workflow
from backend.mapper import HISTORY_FILE, CACHE_EMBEDDINGS, CACHE_DF, CACHE_META
from backend.loader import MAX_TEXT_CHARS

VERSION = "2.4.0"

# Newest first. The top key must equal VERSION (tests/test_release.py).
CHANGELOG = {
    "2.4.0": [
        "Better AI mapping for event texts the history does not know: the AI fallback in Step 4 now sees every AEB event code with its definition and the five most similar historical mappings, and can only answer with a valid AEB code. On a held-out test it chose the right code for 64% of these rows instead of 59%, at about a quarter less cost, because the repeated part of each request comes from OpenAI's prompt cache. The cost panel now prices those cached tokens at their lower rate.",
    ],
    "2.3.0": [
        "GPT-6 Luna is now the default model in every step, followed by GPT-6.1 Terra and GPT-6.2 Sol. Luna costs half of the previous default, GPT-5.4 nano, per input token and 60% less per output token. The GPT-5.x models stay selectable at the bottom of each model list, marked (outdated).",
    ],
    "2.2.0": [
        "Step 4 takes the code straight from the mapping history when a description is already there with a single code: source history-exact, no review flag, no LLM call. On a 74-row test document, LLM calls dropped from 74 to 3 and review flags from 74 to 6.",
        "History matching (k-NN) compares the description the way the history stores it, so it decides rows again. The LLM's historical examples come from the same match.",
        "History descriptions with garbled umlauts and accents (e.g. \"AdressÃ¼berprÃ¼fung\") are repaired on load, so they match again. The first mapping run after the update re-embeds the history once.",
    ],
    "2.1.1": [
        "Download Mapping always writes exactly six columns, even when the input has more. Step 4 names the columns left out of the import file; they stay in the table and in Download with explanation. An input column named like an export column gets an (input) suffix.",
        "Step 4 warns when history matching was unavailable or the LLM fallback failed for some rows, with the first error. A bad key, missing model access or exhausted quota stops the remaining LLM calls instead of failing every row.",
        "A failed history load no longer switches off history matching for all users until a restart, and history matches follow edits to the history file and normalization rules.",
        "History matches are flagged for review unless all five nearest neighbours agree.",
        "Step 3 rejects AI transformations that would remove a required column, remove every row or leave a blank status code, and applies none of their changes.",
    ],
    "2.1.0": [
        "GPT-6.1 Terra is available as an optional model for extraction and mapping.",
    ],
    "2.0.0": [
        "When status and reason codes come from separate lists, Step 3 defaults to Status only. Choose Pair every status with every reason when every combination is valid.",
        "JSON URL import requires exact, trusted HTTPS URLs in the space-separated `EVENTMAPPER_JSON_URLS` setting. Upload a JSON file if a URL is unavailable. Deployments with a custom certificate authority can set `EVENTMAPPER_URL_CA_BUNDLE`.",
        "In Step 3, preview and undo AI-assisted transformations. Use Preview removing spaces from status codes to turn 27 01 into 2701 without an AI call.",
        "Leading zeros and blank reason codes are preserved on import. Store codes with leading zeros as text in Excel.",
        "Changing source data or earlier selections clears outdated mapping results. Download Mapping still produces six semicolon-separated columns without a header row.",
        "Mapping reuses embeddings, batches history lookups, and includes more row context when asking the model for a decision. The sidebar totals estimated costs across mapping runs in the session.",
        "GPT-6 Luna and GPT-6.2 Sol are available as optional models.",
    ],
    "1.1.0": [
        '"Download with explanation" in Step 4 — CSV with headers plus review flag, candidates, history matches and LLM reasoning per row; the plain download is unchanged',
        "Step 4 table shows why each code was chosen: needs_review, candidates, knn_matches and reasoning columns",
        "LLM-mapped rows show the model's own confidence; failed LLM calls are marked llm-failed instead of passing as confident results",
    ],
    "1.0.0": [
        "First stable release — no functional changes since 0.6.0",
        "Version numbers now follow a fixed rule: major = breaking change to the mapping output (e.g. CSV format), minor = new feature, patch = fix",
    ],
    "0.6.0": [
        "Carrier identcode at upload — final CSV is named final_mapping_<IDENTCODE>.csv",
        "Multiple file upload in the documentation step",
        "Step 4 columns renamed and reordered; final CSV exported without header row",
        "English UI texts in Step 2 buttons and Step 4 progress messages",
        "Hardened XML parsing and upload size limit",
    ],
    "0.5.1": [
        "Updated OpenAI models to the GPT-5.4/5.5 lineup",
        "JSON and XML file upload",
        "Load JSON from a URL in the upload step",
        "Additional instructions for the structure analysis (Step 1)",
        "Include checkboxes, select all/none and move buttons for Step 1 candidates",
        "AI-assisted data transformation in Step 2",
    ],
    "0.5.0": [
        "Cost transparency — sidebar shows token usage and estimated USD cost per step",
    ],
    "0.4.0": [
        "Save to History button — append confirmed LLM mappings to history for future k-NN use",
        "k-NN threshold slider — tune history match strictness per document (0.80–0.99)",
        "Full 31-code fallback for unknown carriers when cross-encoder has no signal",
        "Expanded AEB code keywords (IOD, CAS, ERR, HIN, WRN) with international carrier terms",
    ],
    "0.3.0": [
        "Responses API migration (OpenAI)",
        "Batched cross-encoder predictions",
        "Vectorized cosine similarity",
        "Persistent embedding disk cache",
        "MAPPER_CONFIG wired into pipeline",
        "Auto-detect CSV separator",
    ],
    "0.2.0": [
        "BM25 lexical scoring",
        "Keyword boost for AEB codes",
        "Multilingual cross-encoder",
        "Reduced embedding dimensions (1024)",
    ],
    "0.1.0": [
        "Initial release",
        "Hybrid mapping pipeline (k-NN + Bi-Encoder + Cross-Encoder + LLM)",
        "Document analysis & extraction",
    ],
}

st.set_page_config(page_title="Eventmapper", layout="wide")
st.title("Eventmapper")

# --- CONFIGURATION ---
# Configuration of available models with description and cost. Order matters: every
# model selectbox uses index=0, so the first key is the default. Older generations
# stay selectable at the bottom, marked outdated.
MODEL_CONFIG = {
    "gpt-6-luna": {"desc": "Efficient model for focused extraction and mapping tasks", "cost": "Input: $0.10, Output: $0.50"},
    "gpt-6.1-terra": {"desc": "Mid-priced model for extraction and mapping", "cost": "Input: $1, Output: $5"},
    "gpt-6.2-sol": {"desc": "General-purpose model for complex extraction and mapping", "cost": "Input: $2, Output: $10"},
    "gpt-5.4-nano-2026-03-17": {"desc": "Cheapest GPT-5.4-class model for simple, high-volume tasks", "cost": "Input: $0.2, Output: $1.25", "outdated": True},
    "gpt-5.4-mini-2026-03-17": {"desc": "Strongest mini model for coding, computer use, and subagents", "cost": "Input: $0.75, Output: $4.5", "outdated": True},
    "gpt-5.4-2026-03-05": {"desc": "Affordable model for coding and professional work", "cost": "Input: $2.5, Output: $15", "outdated": True},
    "gpt-5.5-2026-04-23": {"desc": "Flagship model for coding and agentic tasks with configurable reasoning effort.", "cost": "Input: $5, Output: $30", "outdated": True},
}

# Standard short-context rates per 1M tokens. GPT-6 rates checked on 2026-12-21; gpt-6-luna's
# cached_input rate on 2026-12-22. Models without cached_input charge cached tokens at the input rate.
PRICING = {
    "gpt-5.4-nano-2026-03-17": {"input": 0.20,  "output": 1.25},
    "gpt-5.4-mini-2026-03-17": {"input": 0.75,  "output": 4.50},
    "gpt-5.4-2026-03-05":      {"input": 2.50,  "output": 15.00},
    "gpt-5.5-2026-04-23":      {"input": 5.00,  "output": 30.00},
    "gpt-6-luna":             {"input": 0.10,  "output": 0.50, "cached_input": 0.01},
    "gpt-6.1-terra":          {"input": 1.00,  "output": 5.00},
    "gpt-6.2-sol":            {"input": 2.00,  "output": 10.00},
    "text-embedding-3-large":  {"input": 0.13,  "output": 0.00},
}


def _make_usage(input_tokens: int, output_tokens: int, model: str, cached_input_tokens: int = 0) -> dict:
    """Compute a UsageDict from raw token counts and model name.

    `cached_input_tokens` is the part of `input_tokens` served from the prompt cache.
    It is charged at the model's verified `cached_input` rate; a model without one
    charges it at the full input rate. Cache writes are not priced separately."""
    rates = PRICING.get(model, {"input": 0.0, "output": 0.0})
    cached_rate = rates.get("cached_input", rates["input"])
    uncached = input_tokens - cached_input_tokens
    cost = (uncached * rates["input"] + cached_input_tokens * cached_rate
            + output_tokens * rates["output"]) / 1_000_000
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cost_usd": cost,
        "model": model,
    }


def _add_step_cost(costs, step, raw_usage):
    charge = _make_usage(**raw_usage)
    previous = costs.get(step)
    if previous:
        for field in ("input_tokens", "output_tokens", "cached_input_tokens", "cost_usd"):
            charge[field] += previous.get(field, 0)
    costs[step] = charge


def _format_tokens(n: int) -> str:
    """Format token count with 'k' suffix above 999."""
    if n > 999:
        return f"{n / 1000:.1f}k"
    return str(n)


def _final_mapping_filename(identcode) -> str:
    """Build the download name for the final mapping, e.g. final_mapping_LAPOSTE_FR.csv."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", (identcode or "").strip()).strip("_").upper()
    return f"final_mapping_{safe}.csv" if safe else "final_mapping.csv"


# Step-4 columns only shown in the UI and the explanation export; the plain export keeps its column set.
EXPLANATION_COLUMNS = ["needs_review", "reasoning", "candidates", "knn_matches"]

_DISPLAY_RENAME = {
    "Statuscode": "Event code",
    "Reasoncode": "Reason code",
    "final_code": "AEB event code",
    "Description": "Event description",
}
# The downstream import reads these six columns, headerless, in this order. Never change them.
PLAIN_EXPORT_COLUMNS = ["Event code", "Reason code", "AEB event code", "Event description", "confidence", "source"]


def _final_display_frame(df_final):
    """Step-4 table for display and the explanation export: import columns first, extras kept.

    An extra input column that already carries a display name (e.g. a re-uploaded explanation
    file's "AEB event code") is suffixed so it cannot be taken for the mapped column."""
    preferred = list(_DISPLAY_RENAME)
    extras = [c for c in df_final.columns if c not in preferred]
    taken = set(_DISPLAY_RENAME.values())
    rename = dict(_DISPLAY_RENAME)
    rename.update({c: f"{c} (input)" for c in extras if c in taken})
    ordered = [c for c in preferred if c in df_final.columns] + extras
    return df_final[ordered].rename(columns=rename)


def _mapping_report_warnings(report) -> list[str]:
    """English warnings for a Step-4 run that silently lost a mapping signal."""
    if not report:
        return []
    warnings = []
    if report.get("history_rows") == 0:
        reason = f" ({report['history_error']})" if report.get("history_error") else ""
        warnings.append(
            f"History matching was unavailable for this run{reason}. Every row was mapped without "
            "historical matches, so review the result before importing."
        )
    if report.get("llm_failed"):
        reason = f" ({report['llm_error']})" if report.get("llm_error") else " (no valid code in the answer)"
        warnings.append(
            f"The LLM fallback failed for {report['llm_failed']} of {report['llm_rows']} rows{reason}. "
            "Those rows keep the pre-LLM code with source llm-failed; review them before importing."
        )
    return warnings


def _columns_not_in_import(df_display) -> list[str]:
    """Extra input columns the plain import file leaves out (explanation columns are expected)."""
    return [c for c in df_display.columns if c not in PLAIN_EXPORT_COLUMNS and c not in EXPLANATION_COLUMNS]


def _plain_mapping_csv(df_display) -> bytes:
    missing = [c for c in PLAIN_EXPORT_COLUMNS if c not in df_display.columns]
    if missing:
        raise ValueError(f"The mapping cannot be exported for import: missing column(s) {', '.join(missing)}.")
    duplicated = [c for c in PLAIN_EXPORT_COLUMNS if list(df_display.columns).count(c) > 1]
    if duplicated:
        raise ValueError(f"The mapping cannot be exported for import: duplicate column(s) {', '.join(duplicated)}.")
    plain = df_display[PLAIN_EXPORT_COLUMNS]
    return plain.to_csv(index=False, header=False, sep=";").encode("utf-8")


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
# A formula character after a separator inside a cell: Excel on a "," locale starts a new
# cell there, so "Zustellung,=1+1" would split into a formula cell. Quotes and spaces in
# between ('Zustellung,"=1+1') do not stop it.
_FORMULA_AFTER_SEPARATOR = re.compile(r'([,;\t\r\n][\s"]*)([=+\-@])')


def _defuse_formula(v):
    if not isinstance(v, str):
        return v
    v = _FORMULA_AFTER_SEPARATOR.sub(r"\1'\2", v)
    starts_formula = v.startswith(_FORMULA_PREFIXES) or v.lstrip(' "').startswith(_FORMULA_PREFIXES)
    return "'" + v if starts_formula else v


def _explanation_csv(df_display) -> bytes:
    # This file is opened in Excel: defuse text cells (and headers) that Excel would run as a
    # formula (carrier texts, LLM output). Every column, whatever its dtype. The plain import
    # export is left as is.
    safe = df_display.astype(object).map(_defuse_formula)
    safe.columns = [_defuse_formula(c) for c in safe.columns]
    # utf-8-sig: Excel needs the BOM to read umlauts in carrier texts
    return safe.to_csv(index=False, header=True, sep=";").encode("utf-8-sig")


def _explanation_mapping_filename(identcode) -> str:
    return _final_mapping_filename(identcode).replace(".csv", "_explained.csv")


def _candidates_to_df(candidates):
    """Convert list of candidate dicts to a DataFrame for st.data_editor."""
    rows = [
        {
            "_select": False,
            "_include": True,
            "name": c["name"],
            "description": c.get("description", ""),
            "context": c.get("context", ""),
        }
        for c in candidates
    ]
    if rows:
        return pd.DataFrame(rows)
    empty = pd.DataFrame(columns=["_select", "_include", "name", "description", "context"])
    empty["_select"] = empty["_select"].astype(bool)
    empty["_include"] = empty["_include"].astype(bool)
    return empty


# Mapper Configuration (Phase 1 improvements)
MAPPER_CONFIG = {
    "use_multilingual_ce": True,
    "use_bm25": True,
    "use_keyword_boost": True,
    "embedding_dimensions": 1024,
    "knn_threshold": 0.93,
    "knn_voting_k": 5,
    "knn_consensus_threshold": 0.60,
    "confidence_threshold": 0.60,
    "top_k_prefilter": 10,
    "embedding_weight": 0.7,
    "bm25_weight": 0.3,
    "ce_batch_pairs": 2048,
    "cache_catalog_embeddings": True,
    "llm_definition_set": "catalog-no-keywords",  # = code_definitions.DEFAULT_DEFINITION_SET (Q2 A/B winner)
}

# Save-to-History is off until history ingestion has a review step: LLM self-reported
# confidence does not separate good from bad mappings well enough to gate history writes.
SAVE_TO_HISTORY_ENABLED = False

def format_model_option(model_key):
    info = MODEL_CONFIG.get(model_key, {})
    desc = info.get("desc", "")
    cost = info.get("cost", "")
    label = f"{model_key} (outdated)" if info.get("outdated") else model_key
    return f"{label} | {desc} | {cost}"

# --- Sidebar ---
with st.sidebar:
    api_key = st.text_input("OpenAI API Key", type="password")
    if api_key:
        client = OpenAI(api_key=api_key)
    else:
        st.warning("Please enter your API Key.")
        st.stop()

    if st.button("🔄 Reset Process", help="Clears all stored data and resets the workflow to the upload step."):
        new_upload_key = st.session_state.get("upload_key", 0) + 1
        st.session_state.clear()
        st.session_state.upload_key = new_upload_key
        st.rerun()

    if st.session_state.get("costs"):
        st.sidebar.markdown("---")
        st.sidebar.markdown("**💰 Session Cost**")

        step_labels = {
            "step1_analysis":   "Step 1 – Analysis",
            "step2_extraction": "Step 2 – Extraction",
            "step3_transform":  "Step 3 – Transform",
            "step4_embed":      "Step 4 – Embeddings",
            "step4_llm":        "Step 4 – LLM Fallback",
        }

        total_cost = 0.0
        for key, label in step_labels.items():
            usage = st.session_state.costs.get(key)
            if usage is None:
                continue
            total_cost += usage["cost_usd"]
            in_tok = _format_tokens(usage["input_tokens"])
            out_tok = _format_tokens(usage["output_tokens"])
            if usage["output_tokens"] == 0:
                tok_str = f"↑{in_tok}"
            else:
                tok_str = f"↑{in_tok} ↓{out_tok}"
            st.sidebar.markdown(f"**{label}** `${usage['cost_usd']:.4f}`  \n`{tok_str} tokens`")

        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**Total** `${total_cost:.4f}`")

    # --- DEBUG / TEST MODE ---
    with st.sidebar:
        st.markdown("---")
        with st.expander("🛠️ Test: Direct Mapping"):
            st.caption("Upload a CSV or Excel file to start at Step 3. Store Excel identifiers with leading zeroes as text.")
            debug_file = st.file_uploader("Load file", type=["csv", "xlsx"], key="debug_upl")
            if debug_file and st.button("🚀 Load directly"):
                try:
                    file_type = "csv" if debug_file.name.lower().endswith(".csv") else "excel"
                    df_d = logic.preview_csv_string(debug_file, file_type=file_type)
                    if df_d.empty:
                        raise ValueError("The uploaded table contains no rows.")
                    df_d = logic.normalize_combined_codes(df_d, require_reason=False)
                    workflow.set_source(
                        st.session_state, "DEBUG", "direct",
                        ("direct", workflow.file_identity([debug_file])),
                    )
                    workflow.record_merged(st.session_state, df_d.copy())
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    st.markdown("---")
    st.caption(f"Eventmapper v{VERSION}")

    with st.popover("What's new?"):
        versions = list(CHANGELOG.items())
        latest_ver, latest_items = versions[0]
        st.markdown(f"**v{latest_ver}**")
        for item in latest_items:
            st.markdown(f"- {item}")
        if len(versions) > 1:
            with st.expander("Older versions"):
                for ver, items in versions[1:]:
                    st.markdown(f"**v{ver}**")
                    for item in items:
                        st.markdown(f"- {item}")

# --- State Initialization ---
if "current_step" not in st.session_state:
    st.session_state.current_step = 0

if "raw_text" not in st.session_state: st.session_state.raw_text = ""
if "raw_text_source" not in st.session_state: st.session_state.raw_text_source = ""
if "upload_key" not in st.session_state: st.session_state.upload_key = 0
if "upload_sig" not in st.session_state: st.session_state.upload_sig = ()
if "analysis_res" not in st.session_state: st.session_state.analysis_res = {}
if "extraction_res" not in st.session_state: st.session_state.extraction_res = {}
if "df_merged" not in st.session_state: st.session_state.df_merged = pd.DataFrame()
if "df_final" not in st.session_state: st.session_state.df_final = pd.DataFrame()
if "show_save_confirm" not in st.session_state: st.session_state.show_save_confirm = False
if "df_status_edit" not in st.session_state: st.session_state.df_status_edit = pd.DataFrame()
if "df_reasons_edit" not in st.session_state: st.session_state.df_reasons_edit = pd.DataFrame()
if "costs" not in st.session_state: st.session_state.costs = {}
workflow.initialize(st.session_state)
if st.session_state.current_step == 4 and not workflow.final_is_current(st.session_state):
    st.session_state.current_step = 0 if st.session_state.df_merged.empty else 3

# =========================================================
# CARRIER DOCUMENTATION UPLOAD
# =========================================================
st.header("Carrier documentation upload")

st.text_input(
    "Carrier identcode (optional)",
    placeholder="e.g. LAPOSTE_FR",
    help="Appended to the final CSV name: final_mapping_<Identcode>.csv",
    key="carrier_identcode",
)

_tab_file, _tab_url = st.tabs(["📄 Upload File", "🔗 Enter URL"])

with _tab_file:
    uploaded_files = st.file_uploader("Upload file", type=["pdf", "xlsx", "csv", "txt", "json", "xml"], accept_multiple_files=True, key=f"file_uploader_{st.session_state.upload_key}")
    # Content hashes catch replacements that retain a filename and size.  Source changes always
    # invalidate derived work, even if the user is currently viewing a later step.
    upload_sig = workflow.file_identity(uploaded_files)
    if uploaded_files and upload_sig != st.session_state.upload_sig:
        with st.spinner("Reading files..."):
            try:
                text = logic.extract_text_from_files(uploaded_files)
            except ValueError as e:
                workflow.clear_source(st.session_state)
                st.session_state.upload_error = str(e)
            else:
                st.session_state.pop("upload_error", None)
                workflow.set_source(st.session_state, text, "file", ("file", upload_sig))
                st.success(f"Text extracted from {len(uploaded_files)} file(s) ({len(text)} characters).")
            st.session_state.upload_sig = upload_sig
    elif not uploaded_files:
        st.session_state.pop("upload_error", None)
        st.session_state.upload_sig = ()
        if st.session_state.raw_text_source == "file":
            workflow.clear_source(st.session_state)
            st.rerun()
    if st.session_state.get("upload_error"):
        st.error(st.session_state.upload_error)

with _tab_url:
    _url_enabled = bool(os.environ.get("EVENTMAPPER_JSON_URLS", "").split())
    if _url_enabled:
        st.caption("Use a configured HTTPS JSON endpoint.")
    else:
        st.info("URL ingestion requires a configured HTTPS endpoint. You can upload the JSON file instead.")
    _url_input = st.text_input("Configured JSON URL", disabled=not _url_enabled)
    if st.button("Load URL", disabled=not _url_enabled):
        if not _url_input.strip():
            st.error("Please enter a URL.")
        else:
            with st.spinner("Fetching JSON from URL..."):
                try:
                    text = logic.fetch_text_from_url(_url_input.strip())
                    workflow.set_source(
                        st.session_state, text, "url",
                        ("url", _url_input.strip(), text),
                    )
                    st.session_state.pop("upload_error", None)
                    st.success(f"JSON loaded ({len(text)} characters).")
                except Exception as e:
                    st.error(f"Failed to load URL: {e}")

if st.session_state.raw_text:
    if len(st.session_state.raw_text) >= MAX_TEXT_CHARS:
        st.warning(f"The source reached the {MAX_TEXT_CHARS:,}-character limit. Check coverage or split it into smaller runs.")
    if st.session_state.current_step == 0:
        model_step1 = st.selectbox(
            "Select model for structural analysis:",
            options=MODEL_CONFIG.keys(),
            format_func=format_model_option,
            index=0,
            key="model_step1"
        )
        with st.expander("⚙️ Advanced Options (Step 1)"):
            st.text_area(
                "Additional Instructions for Analysis",
                placeholder="e.g. Ignore Table 3. Focus only on EDIFACT scan codes.",
                height=100,
                key="step1_extra_instructions",
            )
        if st.button("Continue to Step 1: Start Structural Analysis"):
            with st.spinner("Analyzing structure..."):
                try:
                    res, raw_usage = logic.analyze_structure_step1(
                        client,
                        st.session_state.raw_text,
                        model_name=model_step1,
                        extra_instructions=st.session_state.get("step1_extra_instructions", ""),
                    )
                    workflow.record_analysis(st.session_state, res)
                    st.session_state.stat_candidates_df = _candidates_to_df(res.get("status_candidates", []))
                    st.session_state.reas_candidates_df = _candidates_to_df(res.get("reason_candidates", []))
                    if st.session_state.stat_candidates_df.empty and "Statuscode" in res:
                        fallback_name = res["Statuscode"].get("Bezeichnung_im_Dokument", "Default")
                        st.session_state.stat_candidates_df = _candidates_to_df(
                            [{"name": fallback_name, "description": "Automatically detected"}]
                        )
                    _add_step_cost(st.session_state.costs, "step1_analysis", raw_usage)
                    st.rerun()
                except AuthenticationError:
                    st.error("Invalid OpenAI API key. Please check your key and try again.")
                except RateLimitError as e:
                    msg = str(e)
                    if "insufficient_quota" in msg:
                        st.error("Your OpenAI account has exceeded its quota. Please check your plan and billing at platform.openai.com.")
                    else:
                        st.error("OpenAI rate limit reached. Please wait a moment and try again.")
                except APIConnectionError:
                    st.error("Could not connect to OpenAI. Please check your network connection.")
                except APIStatusError as e:
                    st.error(f"OpenAI API error {e.status_code}: {e.message}")
                except ValueError as e:
                    st.error(f"Structural analysis returned invalid data: {e}")

# =========================================================
# STEP 1: ANALYSIS RESULT
# =========================================================
if st.session_state.current_step >= 1 and st.session_state.analysis_res:
    st.divider()
    st.header("Step 1: Source Selection")

    # Guard: initialize candidate dfs if missing (e.g. session from before this feature)
    if "stat_candidates_df" not in st.session_state:
        res = st.session_state.analysis_res
        _stat = res.get("status_candidates", [])
        if not _stat and "Statuscode" in res:
            _stat = [{"name": res["Statuscode"].get("Bezeichnung_im_Dokument", "Default"), "description": "Automatically detected"}]
        st.session_state.stat_candidates_df = _candidates_to_df(_stat)
        st.session_state.reas_candidates_df = _candidates_to_df(res.get("reason_candidates", []))

    edited_stat = st.session_state.stat_candidates_df
    edited_reas = st.session_state.reas_candidates_df

    col1, col2 = st.columns(2)

    # 2. UI for status codes
    with col1:
        st.subheader("Status Code Sources")
        if not st.session_state.stat_candidates_df.empty:
            edited_stat = st.data_editor(
                st.session_state.stat_candidates_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "_select": st.column_config.CheckboxColumn("Move", default=False),
                    "_include": st.column_config.CheckboxColumn("Include", default=True),
                },
                key=f"stat_candidates_editor_{st.session_state.workflow_analysis_revision}",
            )
            if st.button("Move to Reason \u2192", key="move_to_reason"):
                sel = edited_stat["_select"].astype(bool)
                to_move = edited_stat[sel].drop(columns=["_select"])
                if to_move.empty:
                    st.warning("No rows selected.")
                    st.stop()
                remaining = edited_stat[~sel].drop(columns=["_select"])
                if remaining.empty:
                    st.error("At least one status source must remain.")
                    st.stop()
                remaining.insert(0, "_select", False)
                to_move_with_sel = to_move.copy()
                to_move_with_sel.insert(0, "_select", False)
                current_reas = st.session_state.reas_candidates_df.copy()
                st.session_state.stat_candidates_df = remaining.reset_index(drop=True)
                st.session_state.reas_candidates_df = pd.concat(
                    [current_reas, to_move_with_sel], ignore_index=True
                )
                st.rerun()
            col_all, col_none = st.columns([1, 1])
            with col_all:
                if st.button("☑ All", key="stat_select_all"):
                    st.session_state.stat_candidates_df["_include"] = True
                    st.rerun()
            with col_none:
                if st.button("☐ None", key="stat_select_none"):
                    st.session_state.stat_candidates_df["_include"] = False
                    st.rerun()
        else:
            st.warning("No status tables found.")

    # 3. UI for reason codes
    with col2:
        st.subheader("Reason Code Sources")
        if not st.session_state.reas_candidates_df.empty:
            edited_reas = st.data_editor(
                st.session_state.reas_candidates_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "_select": st.column_config.CheckboxColumn("Move", default=False),
                    "_include": st.column_config.CheckboxColumn("Include", default=True),
                },
                key=f"reas_candidates_editor_{st.session_state.workflow_analysis_revision}",
            )
            if st.button("\u2190 Move to Status", key="move_to_status"):
                sel = edited_reas["_select"].astype(bool)
                to_move = edited_reas[sel].drop(columns=["_select"])
                if to_move.empty:
                    st.warning("No rows selected.")
                    st.stop()
                remaining = edited_reas[~sel].drop(columns=["_select"])
                remaining.insert(0, "_select", False)
                to_move_with_sel = to_move.copy()
                to_move_with_sel.insert(0, "_select", False)
                current_stat = st.session_state.stat_candidates_df.copy()
                st.session_state.reas_candidates_df = remaining.reset_index(drop=True)
                st.session_state.stat_candidates_df = pd.concat(
                    [current_stat, to_move_with_sel], ignore_index=True
                )
                st.rerun()
            col_all, col_none = st.columns([1, 1])
            with col_all:
                if st.button("☑ All", key="reas_select_all"):
                    st.session_state.reas_candidates_df["_include"] = True
                    st.rerun()
            with col_none:
                if st.button("☐ None", key="reas_select_none"):
                    st.session_state.reas_candidates_df["_include"] = False
                    st.rerun()
        else:
            st.info("No reason codes found.")

    selected_stats = edited_stat[edited_stat["_include"]]["name"].tolist()
    selected_reas = edited_reas[edited_reas["_include"]]["name"].tolist()

    if st.session_state.current_step == 1:
        # Button checks whether a selection was made
        model_step2 = st.selectbox(
            "Select model for extraction:",
            options=MODEL_CONFIG.keys(),
            format_func=format_model_option,
            index=0,
            key="model_step2"
        )
        col_back, col_next = st.columns([1, 3])
        with col_back:
            if st.button("🔙 Repeat Analysis"):
                workflow.invalidate_from(st.session_state, 1)
                st.session_state.current_step = 0
                st.rerun()
        with col_next:
            if st.button("Continue to Step 2: Extract with Selection"):
                if not selected_stats:
                    st.error("Please select at least one source for status codes.")
                else:
                    with st.spinner(f"Extracting data from {len(selected_stats)} sources..."):
                        # Pass the lists to Step 2
                        try:
                            ext_res, raw_usage = logic.extract_data_step2(
                                client,
                                st.session_state.raw_text,
                                selected_stats,
                                selected_reas,
                                model_name=model_step2
                            )
                            workflow.record_extraction(st.session_state, ext_res)
                            _add_step_cost(st.session_state.costs, "step2_extraction", raw_usage)
                            st.rerun()
                        except AuthenticationError:
                            st.error("Invalid OpenAI API key. Please check your key and try again.")
                        except RateLimitError as e:
                            msg = str(e)
                            if "insufficient_quota" in msg:
                                st.error("Your OpenAI account has exceeded its quota. Please check your plan and billing at platform.openai.com.")
                            else:
                                st.error("OpenAI rate limit reached. Please wait a moment and try again.")
                        except APIConnectionError:
                            st.error("Could not connect to OpenAI. Please check your network connection.")
                        except APIStatusError as e:
                            st.error(f"OpenAI API error {e.status_code}: {e.message}")
                        except ValueError as e:
                            st.error(f"Extraction returned invalid structured data: {e}")

# =========================================================
# STEP 2: EXTRACTION INTERMEDIATE RESULT
# =========================================================
if st.session_state.current_step >= 2 and st.session_state.extraction_res:
    st.divider()
    st.header("Step 2: Extracted Raw Data")

    mode = st.session_state.extraction_res.get("mode", "unknown")
    st.info(f"Detected mode: **{mode}**")
    step2_error = None
    separate_strategy = "status_only"

    if mode == "separate":
        # Editors are bound to the extraction revision. This preserves edits on ordinary
        # reruns, while a fresh extraction cannot inherit tables from an older result.
        if not workflow.step2_edits_are_current(st.session_state):
            try:
                df_s_raw = logic.normalize_code_list(
                    logic.preview_csv_string(st.session_state.extraction_res.get("status_csv")), "status",
                )
                df_r_raw = logic.normalize_code_list(
                    logic.preview_csv_string(st.session_state.extraction_res.get("reasons_csv")), "reason",
                )
            except ValueError as e:
                step2_error = str(e)
                df_s_raw = pd.DataFrame(columns=["Code", "Description"])
                df_r_raw = df_s_raw.copy()
            df_s_raw.insert(0, "_select", False)
            df_r_raw.insert(0, "_select", False)
            if step2_error is None:
                workflow.record_step2_edits(st.session_state, df_s_raw, df_r_raw)
        status_editor_data = st.session_state.df_status_edit if step2_error is None else df_s_raw
        reason_editor_data = st.session_state.df_reasons_edit if step2_error is None else df_r_raw

        _step2_editor_revision = st.session_state.workflow_extraction_revision

        col_a, col_b = st.columns(2)

        with col_a:
            st.caption(f"Status codes ({len(status_editor_data)} rows)")
            edited_status = st.data_editor(
                status_editor_data,
                key=f"status_editor_{_step2_editor_revision}",
                use_container_width=True,
                height=250,
                column_config={
                    "_select": st.column_config.CheckboxColumn("Move", default=False)
                },
            )
            if st.button("Move to Reason \u2192", key=f"move_status_to_reason_{_step2_editor_revision}"):
                sel = edited_status["_select"].astype(bool)
                to_move = edited_status[sel].drop(columns=["_select"])
                if to_move.empty:
                    st.warning("No rows selected.")
                    st.stop()
                remaining = edited_status[~sel].drop(columns=["_select"])
                if remaining.empty:
                    st.error("Status table must not be empty.")
                else:
                    remaining.insert(0, "_select", False)
                    to_move_with_sel = to_move.copy()
                    to_move_with_sel.insert(0, "_select", False)
                    current_reasons = st.session_state.df_reasons_edit.copy()
                    workflow.record_step2_edits(
                        st.session_state,
                        remaining.reset_index(drop=True),
                        pd.concat([current_reasons, to_move_with_sel], ignore_index=True),
                    )
                    st.rerun()

        with col_b:
            st.caption(f"Reason codes ({len(reason_editor_data)} rows)")
            edited_reasons = st.data_editor(
                reason_editor_data,
                key=f"reasons_editor_{_step2_editor_revision}",
                use_container_width=True,
                height=250,
                column_config={
                    "_select": st.column_config.CheckboxColumn("Move", default=False)
                },
            )
            if st.button("\u2190 Move to Status", key=f"move_reason_to_status_{_step2_editor_revision}"):
                sel = edited_reasons["_select"].astype(bool)
                to_move = edited_reasons[sel].drop(columns=["_select"])
                if to_move.empty:
                    st.warning("No rows selected.")
                    st.stop()
                remaining = edited_reasons[~sel].drop(columns=["_select"])
                remaining.insert(0, "_select", False)
                to_move_with_sel = to_move.copy()
                to_move_with_sel.insert(0, "_select", False)
                current_status = st.session_state.df_status_edit.copy()
                workflow.record_step2_edits(
                    st.session_state,
                    pd.concat([current_status, to_move_with_sel], ignore_index=True),
                    remaining.reset_index(drop=True),
                )
                st.rerun()
        if not edited_reasons.empty and st.session_state.current_step == 2 and step2_error is None:
            separate_strategy = st.radio(
                "How should the separate code lists be combined?",
                options=["status_only", "cross_join"],
                format_func=lambda value: "Status only" if value == "status_only" else "Pair every status with every reason",
                help="Pair every status with every reason only when each combination is valid.",
                key=f"separate_merge_strategy_{_step2_editor_revision}",
            )
            if separate_strategy == "cross_join":
                pair_count = len(edited_status) * len(edited_reasons)
                st.warning(f"This creates {pair_count:,} status and reason combinations.")
            else:
                st.caption("The reason list remains visible here and is omitted from the merged mapping.")
    else:
        st.caption("Combined list (preview)")
        try:
            df_c = logic.preview_csv_string(st.session_state.extraction_res.get("combined_csv"))
            if not df_c.empty:
                df_c = logic.normalize_combined_codes(df_c)
        except ValueError as e:
            step2_error = str(e)
        else:
            st.dataframe(df_c, height=200)

    if step2_error:
        st.error(f"Extracted data needs correction before merging: {step2_error}")

    if st.session_state.current_step == 2:
        col_back, col_next = st.columns([1, 3])
        with col_back:
            if st.button("🔙 Change Selection"):
                workflow.invalidate_from(st.session_state, 2)
                st.session_state.current_step = 1
                st.rerun()
        with col_next:
            if st.button("Continue to Step 3: Merge & Formatting", disabled=bool(step2_error)):
                with st.spinner("Merging data..."):
                    ext_res = dict(st.session_state.extraction_res)
                    if ext_res.get("mode") == "separate":
                        # Use the data_editor return value: edits made immediately before
                        # Continue must not be lost to the previous rerun's session value.
                        workflow.record_step2_edits(st.session_state, edited_status, edited_reasons)
                        status_clean = edited_status.drop(
                            columns=["_select"], errors="ignore"
                        )
                        reasons_clean = edited_reasons.drop(
                            columns=["_select"], errors="ignore"
                        )
                        ext_res["status_csv"] = status_clean.to_csv(index=False, sep=";")
                        ext_res["reasons_csv"] = reasons_clean.to_csv(index=False, sep=";")
                        ext_res["separate_strategy"] = separate_strategy
                    try:
                        df_m = logic.merge_data_step3(ext_res)
                        if df_m.empty:
                            raise ValueError("No status rows were extracted from the selected sources.")
                    except ValueError as e:
                        st.error(f"Input validation failed: {e}")
                    else:
                        workflow.record_merged(st.session_state, df_m)
                        st.rerun()

# =========================================================
# STEP 3: MERGE RESULT
# =========================================================
if st.session_state.current_step >= 3:
    st.divider()
    st.header("Step 3: Data Preparation")

    if st.session_state.df_merged.empty:
        st.error("No data available.")
    else:
        # --- A. DISPLAY ---
        st.subheader("Current Data")
        st.dataframe(st.session_state.df_merged.head(), width='stretch')
        st.caption(f"Total rows: {len(st.session_state.df_merged)}")

        # --- B. AI TRANSFORMATION ---
        with st.expander("🛠️ Transform Data (AI Assistant)", expanded=False):
            merged = st.session_state.df_merged
            preview_space_removal = st.button(
                "Preview removing spaces from status codes",
                disabled="Statuscode" not in merged,
                help="Removes spaces anywhere in the status code. No AI call is needed.",
            )

            # Example suggestions for the user
            example_prompt = "Append reason code to status code. If reason is empty, use '00', otherwise use reason."
            user_instruction = st.text_input("Instruction:", placeholder=example_prompt)

            model_step3_trans = st.selectbox(
                "Select model for transformation:",
                options=MODEL_CONFIG.keys(),
                format_func=format_model_option,
                index=0,
                key="model_step3_trans"
            )

            preview_with_ai = st.button("✨ Preview transformation", disabled=not user_instruction.strip())
            if preview_space_removal or preview_with_ai:
                st.session_state.pop("df_merged_transform_preview", None)
                st.session_state.pop("df_merged_transform_preview_source", None)
                new_df = None
                if preview_space_removal:
                    status_codes = merged["Statuscode"].astype("string")
                    cleaned_codes = status_codes.str.replace(" ", "", regex=False)
                    if cleaned_codes.equals(status_codes):
                        st.info("The status codes contain no spaces to remove.")
                    else:
                        new_df = merged.assign(Statuscode=cleaned_codes)
                else:
                    with st.spinner("AI is preparing a safe transformation preview..."):
                        try:
                            new_df, raw_usage = logic.apply_ai_transformation(
                                client,
                                merged,
                                user_instruction,
                                model_name=model_step3_trans
                            )
                            _add_step_cost(st.session_state.costs, "step3_transform", raw_usage)
                            if new_df.equals(merged):
                                st.warning("The preview contains no changes.")
                                new_df = None
                        except logic.TransformationError as e:
                            _add_step_cost(st.session_state.costs, "step3_transform", e.usage)
                            st.error(f"Transformation was not applied: {e}")
                        except AuthenticationError:
                            st.error("Invalid OpenAI API key. Please check your key and try again.")
                        except RateLimitError as e:
                            msg = str(e)
                            if "insufficient_quota" in msg:
                                st.error("Your OpenAI account has exceeded its quota. Please check your plan and billing at platform.openai.com.")
                            else:
                                st.error("OpenAI rate limit reached. Please wait a moment and try again.")
                        except APIConnectionError:
                            st.error("Could not connect to OpenAI. Please check your network connection.")
                        except APIStatusError as e:
                            st.error(f"OpenAI API error {e.status_code}: {e.message}")

                if new_df is not None:
                    st.session_state.df_merged_transform_preview = new_df
                    st.session_state.df_merged_transform_preview_source = st.session_state.workflow_merged_revision

            if "df_merged_transform_preview" in st.session_state:
                st.caption(f"Transformation preview ({len(st.session_state.df_merged_transform_preview)} rows total)")
                st.dataframe(st.session_state.df_merged_transform_preview.head(), width='stretch')
                col_apply, col_discard = st.columns(2)
                with col_apply:
                    if st.button("✅ Apply preview"):
                        if st.session_state.df_merged_transform_preview_source == st.session_state.workflow_merged_revision:
                            workflow.record_transformed(st.session_state, st.session_state.df_merged_transform_preview)
                            st.success("Transformation applied!")
                            st.rerun()
                        else:
                            st.warning("The data changed since this preview. Create a new preview before applying it.")
                with col_discard:
                    if st.button("Discard preview"):
                        del st.session_state.df_merged_transform_preview
                        del st.session_state.df_merged_transform_preview_source
                        st.rerun()

            if st.button("↩️ Undo Last Change"):
                if workflow.undo_transform(st.session_state):
                    st.success("Undone.")
                    st.rerun()

        # --- Download Button for Merge File ---
        csv_merged = st.session_state.df_merged.to_csv(index=False, sep=";").encode('utf-8')

        col_dl, col_next = st.columns([1, 2])

        with col_dl:
            st.download_button(
                label="💾 Download Merge Data",
                data=csv_merged,
                file_name="merged_codes_step3.csv",
                mime="text/csv"
            )

        with col_next:
            if st.session_state.current_step == 3:
                st.markdown("#### Mapping Configuration")
                model_step4 = st.selectbox(
                    "Select model for mapping:",
                    options=MODEL_CONFIG.keys(),
                    format_func=format_model_option,
                    index=0,
                    key="model_step4"
                )

                threshold = st.slider(
                    "LLM Threshold (Confidence Threshold)",
                    min_value=0.0, max_value=1.0, value=0.6, step=0.05,
                    help="Rows below this threshold are eligible for LLM fallback. Raising it can increase cost."
                )
                st.caption(
                    "LLM fallback can suggest a different mapping for rows below this threshold. Review its suggestions before importing."
                )

                knn_threshold = st.slider(
                    "k-NN Threshold (History Match)",
                    min_value=0.80, max_value=0.99,
                    value=float(MAPPER_CONFIG["knn_threshold"]),
                    step=0.01,
                    help="Lower threshold = more history matches, higher risk of incorrect matches. Default: 0.93."
                )
                st.caption(
                    "How similar must an event text be to a historical mapping to be applied directly (without LLM). "
                    "Higher value = stricter, only very precise matches. Lower value = more history matches, but higher risk of incorrect transfers."
                )

                if st.button("Continue to Step 4: Start AI Mapping", type="primary"):
                    prog_bar = st.progress(0)
                    status_text = st.empty()

                    def update_progress(p, text):
                        prog_bar.progress(p)
                        status_text.text(text)

                    try:
                        df_fin, step4_usage = logic.run_mapping_step4(
                            client,
                            st.session_state.df_merged,
                            model_name=model_step4,
                            threshold=threshold,
                            progress_callback=update_progress,
                            config={**MAPPER_CONFIG, "knn_threshold": knn_threshold}
                        )
                        workflow.record_final(st.session_state, df_fin)
                        for key, raw in step4_usage.items():
                            if raw:
                                _add_step_cost(st.session_state.costs, key, raw)
                        st.rerun()
                    except AuthenticationError:
                        st.error("Invalid OpenAI API key. Please check your key and try again.")
                    except RateLimitError as e:
                        msg = str(e)
                        if "insufficient_quota" in msg:
                            st.error("Your OpenAI account has exceeded its quota. Please check your plan and billing at platform.openai.com.")
                        else:
                            st.error("OpenAI rate limit reached. Please wait a moment and try again.")
                    except APIConnectionError:
                        st.error("Could not connect to OpenAI. Please check your network connection.")
                    except APIStatusError as e:
                        st.error(f"OpenAI API error {e.status_code}: {e.message}")

# =========================================================
# STEP 4: FINAL RESULT
# =========================================================
if st.session_state.current_step >= 4 and workflow.final_is_current(st.session_state):
    st.divider()
    st.header("✅ Step 4: Final Mapping")

    for _warning in _mapping_report_warnings(st.session_state.df_final.attrs.get("mapping_report")):
        st.warning(_warning)
    df_final_display = _final_display_frame(st.session_state.df_final)

    st.dataframe(df_final_display, width="stretch")

    _not_in_import = _columns_not_in_import(df_final_display)
    if _not_in_import:
        st.warning(
            f"Not in the import file: {', '.join(_not_in_import)}. Download Mapping keeps its six columns; "
            "these columns are still in the table and in Download with explanation."
        )

    try:
        csv_data = _plain_mapping_csv(df_final_display)
    except ValueError as e:
        st.error(str(e))
    else:
        st.download_button("💾 Download Mapping", csv_data, _final_mapping_filename(st.session_state.get("carrier_identcode")), "text/csv")
    st.download_button(
        "🔍 Download with explanation",
        _explanation_csv(df_final_display),
        _explanation_mapping_filename(st.session_state.get("carrier_identcode")),
        "text/csv",
        help="With headers and the review columns (needs_review, candidates, knn_matches, reasoning). "
             "Not for import: use Download Mapping for that.",
    )

    # --- Save to History ---
    if SAVE_TO_HISTORY_ENABLED and not st.session_state.df_final.empty and "source" in st.session_state.df_final.columns:
        SAVE_CONF_THRESHOLD = 0.70
        llm_mask = (
            (st.session_state.df_final["source"] == "llm-batch") &
            (st.session_state.df_final["confidence"] >= SAVE_CONF_THRESHOLD)
        )
        df_save_candidates = st.session_state.df_final[llm_mask]

        if len(df_save_candidates) > 0:
            st.markdown("---")
            st.markdown(
                f"**{len(df_save_candidates)} LLM mappings** with confidence ≥ {SAVE_CONF_THRESHOLD:.0%} "
                "can be saved to history (improves future k-NN matches)."
            )

            if not st.session_state.show_save_confirm:
                if st.button("📥 Save to History"):
                    st.session_state.show_save_confirm = True
                    st.rerun()
            else:
                preview_cols = [c for c in ["Description", "final_code", "confidence"] if c in df_save_candidates.columns]
                st.caption("Preview (max. 10 rows):")
                st.dataframe(df_save_candidates[preview_cols].head(10))
                st.caption(f"Total: {len(df_save_candidates)} rows will be appended to history.")

                col_yes, col_no = st.columns([1, 1])
                with col_yes:
                    if st.button("✅ Confirm and Save", type="primary"):
                        try:
                            desc_col = "Description" if "Description" in df_save_candidates.columns else df_save_candidates.columns[0]
                            rows_to_add = pd.DataFrame({
                                "Description": df_save_candidates[desc_col].values,
                                "AEB Event Code": df_save_candidates["final_code"].values,
                            })
                            df_hist_existing = pd.read_excel(HISTORY_FILE)
                            df_hist_updated = pd.concat([df_hist_existing, rows_to_add], ignore_index=True)
                            df_hist_updated.to_excel(HISTORY_FILE, index=False)

                            for cf in [CACHE_EMBEDDINGS, CACHE_DF, CACHE_META]:
                                if os.path.exists(cf):
                                    os.remove(cf)
                            st.cache_resource.clear()

                            st.session_state.show_save_confirm = False
                            st.success(f"✅ {len(rows_to_add)} rows saved. Cache will be regenerated on the next run.")
                        except Exception as e:
                            st.error(f"Error saving: {e}")
                with col_no:
                    if st.button("❌ Cancel"):
                        st.session_state.show_save_confirm = False
                        st.rerun()
