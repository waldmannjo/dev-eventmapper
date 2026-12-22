"""
The plain "Download Mapping" CSV feeds a downstream import: exactly six
headerless ';' columns in a fixed order (Event code, Reason code, AEB event
code, Event description, confidence, source), whatever else the input carried.
"""
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd
import pytest

import backend.mapper as mapper_module
from app import _columns_not_in_import, _final_display_frame, _plain_mapping_csv
from backend.mapper import run_mapping_step4
from backend.merger import merge_data_step3
from codes import CODES


def _df_final(**extra):
    df = pd.DataFrame({
        "Statuscode": ["01"], "Reasoncode": ["A"], "Description": ["Zugestellt"],
        "final_code": ["IOD"], "confidence": [0.9], "source": ["emb+ce"],
        "candidates": ["IOD 0.90"], "knn_matches": [""], "reasoning": [""], "needs_review": [False],
    })
    for column, value in extra.items():
        df[column] = [value]
    return df


def _plain(df_final):
    return _plain_mapping_csv(_final_display_frame(df_final)).decode("utf-8")


def test_plain_csv_has_the_six_import_columns():
    assert _plain(_df_final()) == "01;A;IOD;Zugestellt;0.9;emb+ce\n"


def test_plain_csv_drops_extra_input_columns():
    # e.g. an LLM-added "Category" in combined extraction, or a debug upload's "Remarks"
    assert _plain(_df_final(Category="Delivery", Remarks="x")) == "01;A;IOD;Zugestellt;0.9;emb+ce\n"


def test_plain_csv_column_order_does_not_follow_input_order():
    df = _df_final()
    df = df[list(reversed(df.columns))]

    assert _plain(df) == "01;A;IOD;Zugestellt;0.9;emb+ce\n"


@pytest.mark.parametrize("missing", ["Statuscode", "Reasoncode", "final_code", "Description", "confidence", "source"])
def test_plain_csv_refuses_a_table_without_an_import_column(missing):
    # A shifted or blank column would import silently; refusing is visible.
    with pytest.raises(ValueError, match="cannot be exported"):
        _plain(_df_final().drop(columns=[missing]))


def test_display_frame_keeps_extra_columns_for_review():
    display = _final_display_frame(_df_final(Category="Delivery"))

    assert list(display.columns[:4]) == ["Event code", "Reason code", "AEB event code", "Event description"]
    assert "Category" in display.columns


def test_extra_column_from_combined_extraction_stays_out_of_the_import_file():
    merged = merge_data_step3({
        "mode": "combined",
        "combined_csv": "Statuscode;Reasoncode;Description;Category\n01;A;Zugestellt;Delivery",
    })
    assert "Category" in merged.columns  # precondition: the merge keeps it

    def fake_embed(client, texts, batch_size=500, dimensions=None):
        rng = np.random.default_rng(0)
        return rng.random((len(texts), 16)), {"input_tokens": 0, "output_tokens": 0, "model": "fake"}

    ce = Mock(predict=lambda pairs: np.array([3.0] + [-5.0] * (len(pairs) - 1), dtype=np.float32))
    bm25 = Mock()
    bm25.get_scores.return_value = np.linspace(0.0, 1.0, len(CODES))
    with patch.object(mapper_module, "embed_texts", side_effect=fake_embed), \
         patch.object(mapper_module, "load_history_examples", return_value=(None, None)), \
         patch.object(mapper_module, "load_cross_encoder", return_value=ce), \
         patch.object(mapper_module, "build_bm25_index", return_value=bm25), \
         patch.object(mapper_module, "AsyncOpenAI", Mock(return_value=Mock(responses=Mock(create=AsyncMock())))):
        df_final, _ = run_mapping_step4(Mock(api_key="k"), merged, model_name="gpt-test", threshold=0.0)

    fields = _plain(df_final).rstrip("\n").split(";")
    assert len(fields) == 6
    assert fields[:2] == ["01", "A"] and fields[3] == "Zugestellt" and fields[5] == "emb+ce"


def test_input_column_named_like_an_export_column_does_not_duplicate_it():
    # e.g. a previous "Download with explanation" re-uploaded through Direct Mapping
    df = _df_final(**{"AEB event code": "ARR", "Event code": "99"})

    assert _plain(df) == "01;A;IOD;Zugestellt;0.9;emb+ce\n"
    assert "AEB event code (input)" in _final_display_frame(df).columns


def test_reuploaded_explanation_file_maps_to_six_columns():
    merged = merge_data_step3({
        "mode": "combined",
        "combined_csv": "Event code;Reason code;AEB event code;Event description;confidence;source\n"
                        "01;A;ARR;Zugestellt;0.5;emb+ce",
    })
    df = merged.assign(final_code="IOD", confidence=0.9, source="llm-batch")

    assert _plain(df) == "01;A;IOD;Zugestellt;0.9;llm-batch\n"


def test_plain_csv_refuses_duplicated_import_columns():
    display = _final_display_frame(_df_final())
    display.insert(1, "Event code", ["99"], allow_duplicates=True)

    with pytest.raises(ValueError, match="duplicate column"):
        _plain_mapping_csv(display)


def test_columns_not_in_import_names_extra_input_columns_only():
    display = _final_display_frame(_df_final(Category="Delivery", **{"AEB event code": "ARR"}))

    assert _columns_not_in_import(display) == ["Category", "AEB event code (input)"]


def test_columns_not_in_import_is_empty_for_a_standard_result():
    assert _columns_not_in_import(_final_display_frame(_df_final())) == []
