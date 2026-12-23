"""Q2: the Step-4 LLM fallback prompt (static definitions prefix, per-row history rows)."""
from backend.code_definitions import get_definitions
from backend.mapper import NEIGHBOUR_HEADING, build_fallback_prompt
from codes import CODES

DEFS = get_definitions("catalog")


def n(code, score, text):
    return {"input": text, "mapped_code": code, "score": score}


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
    assert "Keywords:" in with_kw
    assert "Keywords:" not in without_kw


def test_input_has_row_and_top5_neighbours_sorted_with_code_and_cosine():
    neighbours = [n("INF", 0.80 + i / 100, f"hist {i}") for i in range(7)]
    _, text = build_fallback_prompt("Status code: 0. Reason code: A. Description: row", neighbours, DEFS)
    assert "Status code: 0. Reason code: A. Description: row" in text
    lines = text.split(NEIGHBOUR_HEADING)[1].strip().splitlines()
    assert lines == [f"- INF | {0.80 + i / 100:.2f} | hist {i}" for i in (6, 5, 4, 3, 2)]


def test_no_neighbours_says_none_found():
    _, text = build_fallback_prompt("r", [], DEFS)
    assert "Most similar history rows: none found." in text
    assert NEIGHBOUR_HEADING not in text


def test_neighbour_text_stays_on_one_line_and_intact():
    _, text = build_fallback_prompt("r", [n("DAM", 0.91, 'Ware  "beschädigt"\nbeim Empfänger')], DEFS)
    assert '- DAM | 0.91 | Ware "beschädigt" beim Empfänger' in text


def test_no_fake_similarity_lines():
    instructions, text = build_fallback_prompt("r", [n("DEL", 0.9, "a")], DEFS)
    assert "similarity:" not in instructions + text


# --- classify_single_row: strict schema, cached tokens, unusable answers -------------

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest

from backend.mapper import FALLBACK_RESPONSE_FORMAT, classify_single_row


def _resp(payload, cached=None, status="completed"):
    details = None if cached is None else Mock(cached_tokens=cached)
    return Mock(output_text=json.dumps(payload), status=status,
                usage=Mock(input_tokens=100, output_tokens=20, input_tokens_details=details))


def _classify(resp):
    client = Mock()
    client.responses.create = AsyncMock(return_value=resp)
    out = asyncio.run(classify_single_row(client, "row", [], DEFS, "gpt-6-luna", asyncio.Semaphore(1)))
    return out, client.responses.create.call_args.kwargs


ANSWER = {"reasoning": "r", "code": "DEL", "confidence": 0.9}


def test_request_uses_strict_schema_with_all_32_codes_reasoning_first():
    (result, _), kwargs = _classify(_resp(ANSWER, cached=0))
    fmt = kwargs["text"]["format"]
    assert fmt is FALLBACK_RESPONSE_FORMAT
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert fmt["schema"]["properties"]["code"]["enum"] == [c for c, _, _ in CODES]
    assert list(fmt["schema"]["properties"]) == ["reasoning", "code", "confidence"]
    assert fmt["schema"]["required"] == ["reasoning", "code", "confidence"]
    assert fmt["schema"]["additionalProperties"] is False
    instructions, text = build_fallback_prompt("row", [], DEFS)
    assert kwargs["instructions"] == instructions and kwargs["input"] == text
    assert result == {"code": "DEL", "confidence": 0.9, "reasoning": "r"}


def test_cached_tokens_are_reported():
    (_, usage), _ = _classify(_resp(ANSWER, cached=64))
    assert usage == {"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 64, "model": "gpt-6-luna"}


def test_missing_token_details_count_as_zero_cached():
    (_, usage), _ = _classify(_resp(ANSWER))
    assert usage["cached_input_tokens"] == 0


def test_non_integer_cached_tokens_count_as_zero():
    resp = _resp(ANSWER)
    resp.usage = Mock(input_tokens=100, output_tokens=20)  # auto-attributes are Mocks
    (_, usage), _ = _classify(resp)
    assert usage["cached_input_tokens"] == 0


def test_incomplete_response_is_no_decision():
    (result, usage), _ = _classify(_resp(ANSWER, cached=0, status="incomplete"))
    assert result is None
    assert usage["input_tokens"] == 100


def test_unknown_definition_set_fails_before_any_spend():
    from backend.mapper import run_mapping_step4
    client = Mock()
    df = pd.DataFrame({"Statuscode": ["1"], "Reasoncode": [""], "Description": ["x"]})
    with pytest.raises(ValueError, match="catalog-no-keywords"):
        run_mapping_step4(client, df, "gpt-6-luna", config={"llm_definition_set": "catlog"})
    client.embeddings.create.assert_not_called()


def test_incomplete_response_logs_its_reason(capsys):
    resp = _resp(ANSWER, cached=0, status="incomplete")
    resp.incomplete_details = Mock(reason="max_output_tokens")
    _classify(resp)
    assert "LLM Error: incomplete response (max_output_tokens)" in capsys.readouterr().out
