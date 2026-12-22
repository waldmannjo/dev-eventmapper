"""
History k-NN must not switch off silently: a failed history load is not cached
for later runs, the history path does not depend on the working directory, and
a run without history says so.
"""
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd
import pytest

import backend.mapper as mapper_module
from backend import workflow
from backend.mapper import run_mapping_step4
from codes import CODES


@pytest.fixture
def tmp_history(tmp_path, monkeypatch):
    xlsx = tmp_path / "history.xlsx"
    pd.DataFrame({"Description": ["Zugestellt", "Im Depot"], "AEB Event Code": ["IOD", "ARR"]}).to_excel(xlsx, index=False)
    monkeypatch.setattr(mapper_module, "HISTORY_FILE", str(xlsx))
    for name in ("CACHE_EMBEDDINGS", "CACHE_DF", "CACHE_META"):
        monkeypatch.setattr(mapper_module, name, str(tmp_path / os.path.basename(getattr(mapper_module, name))))
    mapper_module.load_history_examples.clear()
    yield
    mapper_module.load_history_examples.clear()


def _embedding_client(fail=False):
    calls = []

    def create(model, input, dimensions=None):
        calls.append(list(input))
        if fail:
            raise RuntimeError("429 rate limited")
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input],
            usage=SimpleNamespace(prompt_tokens=len(input)),
        )
    return SimpleNamespace(embeddings=SimpleNamespace(create=create), calls=calls)


def _load_fresh_process(client):
    """Load as a new server process would: in-memory cache empty, disk cache kept."""
    mapper_module.load_history_examples.clear()
    return mapper_module.load_history_examples(client)


def test_unchanged_history_is_loaded_from_disk_cache(tmp_history):
    _load_fresh_process(_embedding_client())
    client = _embedding_client()

    df_hist, vectors = _load_fresh_process(client)

    assert client.calls == []
    assert df_hist["AEB Event Code"].tolist() == ["IOD", "ARR"] and len(vectors) == 2


def test_touching_the_history_file_keeps_the_cache(tmp_history):
    _load_fresh_process(_embedding_client())
    os.utime(mapper_module.HISTORY_FILE, (1_000_000_000, 1_000_000_000))
    client = _embedding_client()

    _load_fresh_process(client)

    assert client.calls == []


def test_normalization_change_rebuilds_the_cache(tmp_history, monkeypatch):
    _load_fresh_process(_embedding_client())
    monkeypatch.setitem(mapper_module.CONTENT_NORMALIZATION, "zugestellt", "delivered")
    client = _embedding_client()

    _load_fresh_process(client)

    assert client.calls and "delivered" in client.calls[0][0]


def test_relabelled_history_row_is_not_served_from_cache(tmp_history):
    _load_fresh_process(_embedding_client())
    pd.DataFrame({"Description": ["Zugestellt", "Im Depot"], "AEB Event Code": ["IOD", "HIN"]}).to_excel(
        mapper_module.HISTORY_FILE, index=False)

    df_hist, _ = _load_fresh_process(_embedding_client())

    assert df_hist["AEB Event Code"].tolist() == ["IOD", "HIN"]


def test_failed_history_load_is_retried_on_the_next_run(tmp_history):
    with pytest.raises(RuntimeError):
        mapper_module.load_history_examples(_embedding_client(fail=True))

    df_hist, vectors = mapper_module.load_history_examples(_embedding_client())

    assert len(df_hist) == 2 and len(vectors) == 2


def test_history_file_does_not_depend_on_working_directory():
    assert os.path.isabs(mapper_module.HISTORY_FILE)
    assert os.path.exists(mapper_module.HISTORY_FILE)


def _run(load_history):
    def fake_embed(client, texts, batch_size=500, dimensions=None):
        return np.random.default_rng(0).random((len(texts), 16)), {"input_tokens": 0, "output_tokens": 0, "model": "fake"}

    ce = Mock(predict=lambda pairs: np.array([3.0] + [-5.0] * (len(pairs) - 1), dtype=np.float32))
    bm25 = Mock()
    bm25.get_scores.return_value = np.linspace(0.0, 1.0, len(CODES))
    df = pd.DataFrame({"Statuscode": ["01"], "Reasoncode": [""], "Description": ["Zugestellt"]})
    with patch.object(mapper_module, "embed_texts", side_effect=fake_embed), \
         patch.object(mapper_module, "load_history_examples", load_history), \
         patch.object(mapper_module, "load_cross_encoder", return_value=ce), \
         patch.object(mapper_module, "build_bm25_index", return_value=bm25), \
         patch.object(mapper_module, "AsyncOpenAI", Mock(return_value=Mock(responses=Mock(create=AsyncMock())))):
        out, _ = run_mapping_step4(Mock(api_key="k"), df, model_name="gpt-test", threshold=0.0)
    return out


def test_mapping_continues_without_history_and_reports_why():
    out = _run(Mock(side_effect=RuntimeError("429 rate limited")))

    report = out.attrs["mapping_report"]
    assert report["history_rows"] == 0
    assert "429 rate limited" in report["history_error"]
    assert out.loc[0, "source"] == "emb+ce"


def test_mapping_report_counts_history_rows():
    history = (pd.DataFrame({"Description": ["x"], "AEB Event Code": ["IOD"]}), np.ones((1, 16)))

    report = _run(Mock(return_value=history)).attrs["mapping_report"]

    assert report["history_rows"] == 1
    assert report["history_error"] is None


def test_step4_warns_when_history_was_unavailable(real_streamlit):
    df_final = pd.DataFrame({
        "Statuscode": ["01"], "Reasoncode": [""], "Description": ["Zugestellt"], "final_code": ["IOD"],
        "confidence": [0.9], "source": ["emb+ce"], "needs_review": [True],
    })
    df_final.attrs["mapping_report"] = {"history_rows": 0, "history_error": "RuntimeError: 429",
                                        "llm_rows": 0, "llm_failed": 0, "llm_error": None}
    at = real_streamlit.from_file("app.py", default_timeout=60)
    state = {}
    workflow.record_final(state, df_final)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    at.sidebar.text_input[0].input("sk-dummy").run()

    assert not at.exception
    assert any("History matching was unavailable" in w.value for w in at.warning)
