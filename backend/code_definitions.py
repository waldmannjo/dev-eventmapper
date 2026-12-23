"""Code definitions the Step-4 LLM fallback sends, as named, swappable sets.

Every set maps each of the 32 catalog codes to its definition, in `CODES` order.
The sets are derived from `codes.CODES` so they cannot drift from the catalog;
`CODES` itself stays untouched because the keyword boost and the catalog
embeddings read it. Audit item Q4 adds further sets here (e.g. catalog text plus
"Use for / Not for" lines) so they can be measured against these.
"""
from codes import CODES

_KEYWORDS_MARKER = "Keywords:"

DEFINITION_SETS = {
    "catalog": {code: long for code, _, long in CODES},
    "catalog-no-keywords": {code: long.split(_KEYWORDS_MARKER)[0].strip() for code, _, long in CODES},
}


# Chosen by the Q2 A/B (2026-12-22, audit): the only arm that met all four acceptance
# rules. app.py's MAPPER_CONFIG must name the same set (it stays a literal there,
# because scripts parse MAPPER_CONFIG from app.py with ast.literal_eval).
DEFAULT_DEFINITION_SET = "catalog-no-keywords"


def get_definitions(name):
    """Return the definition set called `name`; raise ValueError for an unknown name."""
    try:
        return DEFINITION_SETS[name]
    except (KeyError, TypeError):
        valid = ", ".join(DEFINITION_SETS)
        raise ValueError(f"Unknown definition set '{name}'. Valid: {valid}") from None
