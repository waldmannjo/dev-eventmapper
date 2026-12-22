"""Q1b: history descriptions stored as mojibake (UTF-8 bytes decoded as cp1252/latin-1).

128 of ~11k history descriptions read like "AdressÃ¼berprÃ¼fung", so the exact lookup
missed carriers' verbatim wording (docs/plans/2026-12-21-architecture-audit.md, Q1b).
`_read_history_rows` repairs them; correctly encoded text must pass through unchanged.
"""
from unittest.mock import patch

import pandas as pd
import pytest

import backend.mapper as mapper_module


def _read(descriptions):
    rows = pd.DataFrame({"Description": descriptions, "AEB Event Code": ["INF"] * len(descriptions)})
    with patch.object(mapper_module.pd, "read_excel", return_value=rows):
        return mapper_module._read_history_rows()["Description"].tolist()


@pytest.mark.parametrize("stored, expected", [
    ("AdressÃ¼berprÃ¼fung", "Adressüberprüfung"),
    ("DÃ©part du centre expÃ©diteur - Handed over", "Départ du centre expéditeur - Handed over"),
    # "€" and "™" exist in cp1252 only, so latin-1 alone cannot repair this one
    ("informÃ© de lâ€™expÃ©dition", "informé de l’expédition"),
], ids=["german", "french", "cp1252-only"])
def test_mojibake_descriptions_are_repaired(stored, expected):
    assert _read([stored]) == [expected]


@pytest.mark.parametrize("text", [
    "Zustellung erfolgt",
    "Ware beschädigt",
    "Straße unbekannt",
    "Départ du centre",
    "Lieferung – verspätet",
], ids=["ascii", "umlaut", "eszett", "accent", "en-dash"])
def test_correct_descriptions_are_unchanged(text):
    assert _read([text]) == [text]


def test_unrepairable_text_is_kept_as_is():
    # Mojibake mixed with a correctly encoded "ü" is not valid UTF-8 once re-encoded.
    text = "Ã¼ber und über"
    assert _read([text]) == [text]


def test_exact_lookup_finds_a_repaired_history_description():
    rows = pd.DataFrame({"Description": ["AdressÃ¼berprÃ¼fung"], "AEB Event Code": ["INF"]})
    with patch.object(mapper_module.pd, "read_excel", return_value=rows):
        df_hist = mapper_module._read_history_rows()
    index = mapper_module._exact_history_matches(df_hist)

    assert index[mapper_module.normalize_input("Adressüberprüfung")][0]["mapped_code"] == "INF"
