"""Offline eval gate (audit Q0): free regression floors on the Step-4 signals.

Runs scripts/offline_eval.py on the real history: no OpenAI calls, ~25 s.
Opt-in: `pytest -m eval` (a plain `pytest tests/` reports these as skipped).
Skips when the history cache in examples/ is missing or stale.

Floors are the values measured on 2026-12-22 (10,978 supported history rows,
k-NN 0.93 / k 5 / consensus 0.60, single-copy exact matches reviewed) minus a
small slack, not targets. A change that
moves a metric past its floor must either be fixed or come with new floors and a
note in docs/plans/2026-12-21-architecture-audit.md saying why.
"""
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.eval

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "offline_eval.py"


@pytest.fixture(scope="module")
def offline_eval():
    spec = importlib.util.spec_from_file_location("offline_eval", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pipeline(offline_eval):
    problem = offline_eval.cache_problem()
    if problem:
        pytest.skip(problem)
    df, vectors, normalized = offline_eval.load_history()
    return offline_eval.pipeline_metrics(df, vectors, normalized, offline_eval.production_knn_config())


@pytest.fixture(scope="module")
def keywords(offline_eval):
    return offline_eval.keyword_metrics()


# (scenario, metric, floor or ceiling, measured 2026-12-22)
PIPELINE_FLOORS = [
    ("seen", "decided_rate", 0.69, 0.708),
    ("seen", "exact_precision", 0.95, 0.961),
    # Label consistency of 2-copy descriptions; these exact matches are reviewed.
    ("seen", "exact_single_copy_precision", 0.89, 0.901),
    ("seen", "exact_unreviewed_precision", 0.975, 0.981),
    ("seen", "knn_unreviewed_precision", 0.98, 0.986),
    ("seen", "unreviewed_rate", 0.51, 0.525),
    ("seen", "unreviewed_precision", 0.975, 0.984),
    ("unseen", "decided_rate", 0.47, 0.491),
    ("unseen", "knn_precision", 0.905, 0.917),
    ("unseen", "knn_unreviewed_precision", 0.965, 0.973),
]
PIPELINE_CEILINGS = [
    ("seen", "unreviewed_error_rate", 0.010, 0.0086),
    ("unseen", "unreviewed_error_rate", 0.012, 0.0097),
]


def test_gate_uses_production_knn_config(pipeline):
    assert pipeline["config"] == {"threshold": 0.93, "k": 5, "consensus": 0.60}, (
        "MAPPER_CONFIG k-NN settings changed: re-measure and update the floors in this file"
    )


@pytest.mark.parametrize("scenario, metric, floor, measured", PIPELINE_FLOORS)
def test_pipeline_floor(pipeline, scenario, metric, floor, measured):
    assert pipeline[scenario][metric] >= floor, f"{scenario} {metric}: measured {measured} on 2026-12-22"


@pytest.mark.parametrize("scenario, metric, ceiling, measured", PIPELINE_CEILINGS)
def test_pipeline_ceiling(pipeline, scenario, metric, ceiling, measured):
    assert pipeline[scenario][metric] <= ceiling, f"{scenario} {metric}: measured {measured} on 2026-12-22"


# Keyword boost and BM25 are known to be weak (audit Q5); these bounds only stop them
# getting worse until Q5 replaces or prunes them.
def test_keyword_precision_does_not_drop(keywords):
    assert keywords["keyword_precision"] >= 0.29  # 0.306


def test_wrong_keyword_boost_does_not_grow(keywords):
    assert keywords["wrong_ge_gold_rate"] <= 0.49  # 0.476


def test_no_new_unreachable_keywords(keywords):
    assert keywords["dead_keyword_count"] <= 18, keywords["dead_keywords"]


def test_bm25_err_bias_does_not_grow(keywords):
    assert keywords["bm25_err_argmax_rate"] <= 0.285  # 0.271
