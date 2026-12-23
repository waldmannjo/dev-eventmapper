"""Q2: the LLM fallback's definition sets are derived from the catalog and swappable."""
import pytest

from backend.code_definitions import DEFINITION_SETS, get_definitions
from codes import CODES

CODE_ORDER = [code for code, _, _ in CODES]


def test_every_set_covers_all_32_codes_in_catalog_order():
    assert set(DEFINITION_SETS) == {"catalog", "catalog-no-keywords"}
    assert len(CODE_ORDER) == 32
    for definitions in DEFINITION_SETS.values():
        assert list(definitions) == CODE_ORDER


def test_catalog_is_the_codes_long_text_verbatim():
    assert DEFINITION_SETS["catalog"] == {code: long for code, _, long in CODES}


def test_every_catalog_entry_has_exactly_one_keywords_tail():
    assert all(text.count("Keywords:") == 1 for text in DEFINITION_SETS["catalog"].values())


def test_no_keywords_set_strips_the_tail_and_keeps_the_rest():
    for code, text in DEFINITION_SETS["catalog-no-keywords"].items():
        assert text and text == text.strip()
        assert "Keywords:" not in text
        assert DEFINITION_SETS["catalog"][code].startswith(text)


def test_get_definitions_returns_the_named_set():
    assert get_definitions("catalog-no-keywords") == DEFINITION_SETS["catalog-no-keywords"]


def test_unknown_set_names_the_valid_ones():
    with pytest.raises(ValueError, match="catalog-no-keywords"):
        get_definitions("catlog")


def test_default_set_is_the_q2_ab_winner_everywhere():
    # Q2 A/B 2026-12-22: catalog-no-keywords was the only arm that met all four rules.
    from backend.code_definitions import DEFAULT_DEFINITION_SET
    from scripts.offline_eval import app_mapper_config
    assert DEFAULT_DEFINITION_SET == "catalog-no-keywords"
    assert app_mapper_config()["llm_definition_set"] == DEFAULT_DEFINITION_SET
