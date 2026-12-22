"""Q1 step 2: history k-NN queries in the history's own template.

The history is embedded as "Carrier shipment event: Description: <desc>" (`_history_texts`),
while the structured query carries status and reason codes. On a real 74-row run that
mismatch kept every top-1 cosine below 0.93, so k-NN decided 0 rows
(docs/plans/2026-12-21-architecture-audit.md, Q1 probe). k-NN and the few-shot history
examples therefore use a second, description-only vector built with `_history_texts`;
catalog similarity, BM25 and the cross-encoder keep the structured text.
"""
import json
import zlib
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import pandas as pd

import backend.mapper as mapper_module
from backend.mapper import run_mapping_step4
from codes import CODES

DIM = 64
HIST_DIRECTION = np.eye(DIM)[0]
DESCRIPTION = "Zustellung erfolgt"


def _history_text(description):
    return mapper_module._history_texts(pd.DataFrame({"Description": [description]}))[0]


def _seeded(text):
    return np.random.default_rng(zlib.crc32(text.encode("utf-8"))).random(DIM)


def _fake_embed(hits, calls):
    """Texts in `hits` embed onto HIST_DIRECTION; everything else gets a seeded random vector."""
    def embed(client, texts, batch_size=500, dimensions=None):
        calls.append(list(texts))
        vecs = np.array([HIST_DIRECTION if t in hits else _seeded(t) for t in texts])
        return vecs, {"input_tokens": len(texts), "output_tokens": 0, "model": "fake-emb"}
    return embed


def _history(codes, sims):
    df_hist = pd.DataFrame({
        "Description": [f"hist input {i}" for i in range(len(codes))],
        "AEB Event Code": codes,
    })
    vecs = []
    for s in sims:
        v = np.zeros(DIM)
        v[0], v[1] = s, np.sqrt(max(1.0 - s * s, 0.0))
        vecs.append(v)
    return df_hist, np.array(vecs)


def _run(descriptions, *, history, hits, llm_create=None, threshold=0.0):
    df = pd.DataFrame({
        "Statuscode": [str(10 + i) for i in range(len(descriptions))],
        "Reasoncode": ["A"] * len(descriptions),
        "Description": descriptions,
    })
    calls = []
    ce_queries = []

    def predict(pairs):
        ce_queries.extend(q for q, _ in pairs)
        return np.full(len(pairs), -5.0, dtype=np.float32)  # float32 like the real CrossEncoder

    mock_bm25 = Mock()
    mock_bm25.get_scores.return_value = np.linspace(0.0, 1.0, len(CODES))
    async_client = Mock()
    async_client.responses.create = llm_create or AsyncMock(side_effect=TimeoutError("no llm"))

    with patch.object(mapper_module, "embed_texts", side_effect=_fake_embed(hits, calls)), \
         patch.object(mapper_module, "load_cross_encoder", return_value=Mock(predict=predict)), \
         patch.object(mapper_module, "build_bm25_index", return_value=mock_bm25), \
         patch.object(mapper_module, "AsyncOpenAI", Mock(return_value=async_client)):
        out, usage = run_mapping_step4(
            Mock(api_key="test-key"), df, model_name="gpt-test",
            threshold=threshold, history=history,
        )
    return out, usage, calls, ce_queries


def test_knn_matches_on_the_description_in_the_history_template():
    # Only the description-only text in the history template lands on the history;
    # the structured text (with status and reason code) does not.
    history = _history(["DEL"] * 5, [1.0] * 5)
    df, _, _, _ = _run([DESCRIPTION], history=history, hits={_history_text(DESCRIPTION)})

    assert df.loc[0, "source"] == "history-knn"
    assert df.loc[0, "final_code"] == "DEL"
    assert df.loc[0, "needs_review"] == False


def test_structured_text_is_not_used_for_knn():
    history = _history(["DEL"] * 5, [1.0] * 5)
    structured = "Carrier shipment event: " + mapper_module.normalize_input(
        f"Status code: 10. Reason code: A. Description: {DESCRIPTION}")
    df, _, _, _ = _run([DESCRIPTION], history=history, hits={structured})

    assert df.loc[0, "source"] != "history-knn"


def test_cross_encoder_still_scores_the_structured_text():
    history = _history(["DEL"] * 5, [0.5] * 5)  # far below knn_threshold: row goes to the CE
    _, _, _, ce_queries = _run([DESCRIPTION], history=history, hits=set())

    assert ce_queries
    assert all("status code: 10" in q and "reason code: a" in q for q in ce_queries)


def test_llm_few_shot_examples_come_from_the_description_vector():
    # Description neighbours at 0.90: below knn_threshold, so the row goes to the LLM.
    # Distractor rows sit exactly on the structured query's vector; the prompt's
    # historical examples must be the description's neighbours, not the distractors.
    near_hist, near_vecs = _history(["DEL"] * 3, [0.90] * 3)
    structured = "Carrier shipment event: " + mapper_module.normalize_input(
        f"Status code: 10. Reason code: A. Description: {DESCRIPTION}")
    distractors = pd.DataFrame({"Description": [f"distractor {i}" for i in range(3)],
                                "AEB Event Code": ["ARR"] * 3})
    history = (pd.concat([near_hist, distractors], ignore_index=True),
               np.vstack([near_vecs, np.tile(_seeded(structured), (3, 1))]))
    llm = AsyncMock(side_effect=TimeoutError("no llm"))
    _run([DESCRIPTION], history=history, hits={_history_text(DESCRIPTION)},
         llm_create=llm, threshold=1.01)

    examples = llm.call_args.kwargs["input"].split("Historical examples")[1]
    assert examples.count("Input 'hist input") == 3
    assert "distractor" not in examples


def test_blank_description_gets_no_knn_decision():
    # Without a description the history-template query is an empty template;
    # it must not decide a row however close it lands.
    history = _history(["DEL"] * 5, [1.0] * 5)
    df, _, _, _ = _run([""], history=history, hits={_history_text("")})

    assert df.loc[0, "source"] != "history-knn"


def test_description_embedding_tokens_are_counted():
    history = _history(["DEL"] * 5, [1.0] * 5)
    _, usage, calls, _ = _run([DESCRIPTION, "Ware beschädigt"], history=history,
                              hits={_history_text(DESCRIPTION)})

    assert usage["step4_embed"]["input_tokens"] == sum(len(c) for c in calls)
    assert [_history_text(DESCRIPTION), _history_text("Ware beschädigt")] in calls


def test_no_history_means_no_description_embedding():
    _, _, calls, _ = _run([DESCRIPTION], history=(None, None), hits=set())

    assert not any(_history_text(DESCRIPTION) in c for c in calls)


# --- Q1 step 1: exact lookup before k-NN ------------------------------------
# A description found verbatim (after normalize_input) in the history with a single
# label takes that label: source "history-exact", confidence 1.0, no LLM. It skips
# review only with 2+ agreeing history copies: descriptions with exactly two copies
# carry different codes ~10% of the time (audit Q0, offline_eval.py pipeline).
# Conflicting history labels are not an exact match; the row goes on to k-NN.

def _history_with(descriptions, codes):
    """History rows with the given descriptions, all far from HIST_DIRECTION."""
    df_hist, vecs = _history(codes, [0.0] * len(codes))
    df_hist["Description"] = descriptions
    return df_hist, vecs


def test_exact_description_takes_the_history_label():
    history = _history_with(["Zustellung erfolgt", "Ware beschädigt"], ["DEL", "WRN"])
    df, _, _, _ = _run([DESCRIPTION], history=history, hits=set())

    assert df.loc[0, "source"] == "history-exact"
    assert df.loc[0, "final_code"] == "DEL"
    assert df.loc[0, "confidence"] == 1.0


def test_single_copy_exact_match_needs_review():
    history = _history_with(["Zustellung erfolgt", "Ware beschädigt"], ["DEL", "WRN"])
    df, _, _, _ = _run([DESCRIPTION], history=history, hits=set())

    assert df.loc[0, "source"] == "history-exact"
    assert df.loc[0, "needs_review"] == True


def test_exact_match_with_two_agreeing_copies_skips_review():
    history = _history_with(["Zustellung erfolgt", "zustellung ERFOLGT", "Ware beschädigt"], ["DEL", "DEL", "WRN"])
    df, _, _, _ = _run([DESCRIPTION, "Ware beschädigt"], history=history, hits=set())

    assert df["source"].tolist() == ["history-exact", "history-exact"]
    assert df["needs_review"].tolist() == [False, True]


def test_exact_match_compares_normalized_descriptions():
    history = _history_with(["Zustellung erfolgt"], ["DEL"])
    df, _, _, _ = _run(["  ZUSTELLUNG Erfolgt "], history=history, hits=set())

    assert df.loc[0, "source"] == "history-exact"


def test_conflicting_history_labels_fall_through_to_knn():
    history = _history_with(["Zustellung erfolgt"] * 2, ["DEL", "IOD"])
    knn_history = _history(["IOD"] * 5, [1.0] * 5)
    history = (pd.concat([history[0], knn_history[0]], ignore_index=True),
               np.vstack([history[1], knn_history[1]]))
    df, _, _, _ = _run([DESCRIPTION], history=history, hits={_history_text(DESCRIPTION)})

    assert df.loc[0, "source"] == "history-knn"
    assert df.loc[0, "final_code"] == "IOD"


def test_exact_match_is_never_sent_to_the_llm():
    # threshold above 1.0 sends every other row to the LLM
    history = _history_with(["Zustellung erfolgt"], ["DEL"])
    llm = AsyncMock(side_effect=TimeoutError("no llm"))
    df, _, _, _ = _run([DESCRIPTION], history=history, hits=set(), llm_create=llm, threshold=1.01)

    assert llm.call_count == 0
    assert df.loc[0, "source"] == "history-exact"


def test_exact_match_rows_are_not_embedded_for_knn():
    history = _history_with(["Zustellung erfolgt"], ["DEL"])
    _, _, calls, _ = _run([DESCRIPTION, "Ware beschädigt"], history=history, hits=set())

    embedded = [t for c in calls for t in c]
    assert _history_text(DESCRIPTION) not in embedded
    assert _history_text("Ware beschädigt") in embedded


def test_exact_match_lists_its_history_copies():
    history = _history_with(["Zustellung erfolgt", "Zustellung erfolgt", "Ware beschädigt"],
                            ["DEL", "DEL", "WRN"])
    df, _, _, _ = _run([DESCRIPTION], history=history, hits=set())

    assert df.loc[0, "knn_matches"] == "DEL 1.00 Zustellung erfolgt\nDEL 1.00 Zustellung erfolgt"


def test_blank_description_never_matches_exactly():
    history = _history_with([""], ["DEL"])
    df, _, _, _ = _run([""], history=history, hits=set())

    assert df.loc[0, "source"] != "history-exact"


def test_description_that_normalizes_to_empty_gets_no_knn_decision():
    # normalize_input strips tracking IDs and timestamps, so this description is
    # empty after normalization and would query the bare template.
    history = _history(["DEL"] * 5, [1.0] * 5)
    df, _, calls, _ = _run(["1234567890AB"], history=history, hits={_history_text("")})

    assert df.loc[0, "source"] != "history-knn"
    assert _history_text("") not in [t for c in calls for t in c]


@pytest.mark.parametrize("infer_string", [False, True])
def test_mixed_rows_keep_their_own_history_decision(infer_string):
    # Exact, k-NN, blank, NaN and unmatched rows in one frame: each row's history
    # ranking must stay aligned with its own position.
    exact_hist = _history_with(["Exakt eins", "Exakt zwei"], ["IOD", "WRN"])
    knn_hist = _history(["DEL"] * 5, [1.0] * 5)
    history = (pd.concat([exact_hist[0], knn_hist[0]], ignore_index=True),
               np.vstack([exact_hist[1], knn_hist[1]]))
    rows = ["", "Exakt eins", "Knn hit", np.nan, "Other", "exakt zwei", "Knn hit"]
    with pd.option_context("future.infer_string", infer_string):
        df, _, _, _ = _run(rows, history=history, hits={_history_text("Knn hit")})

    assert df["source"].tolist()[1:3] + df["source"].tolist()[5:] == [
        "history-exact", "history-knn", "history-exact", "history-knn"]
    assert df["final_code"].tolist()[1:3] + df["final_code"].tolist()[5:] == ["IOD", "DEL", "WRN", "DEL"]
    assert not set(df["source"].iloc[[0, 3, 4]]) & {"history-exact", "history-knn"}
