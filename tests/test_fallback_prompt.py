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
