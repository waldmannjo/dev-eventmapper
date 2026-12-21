from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from backend.mapper import (
    _embed_unique_queries, _rank_history_rows, get_similar_historical_entries,
)


def test_history_blocks_keep_legacy_order_and_scores_for_duplicates_and_thresholds():
    rng = np.random.default_rng(42)
    history = rng.random((30, 8))
    history[2] = history[0]
    query = np.vstack((history[:2], np.zeros((1, 8)), rng.random((2, 8))))
    rows = pd.DataFrame({"Description": list(map(str, range(len(history)))), "AEB Event Code": ["ARR"] * len(history)})

    index = _rank_history_rows(query, history, limit=20, knn_threshold=0.93, block_size=2)
    for vector, (positions, scores) in zip(query, index):
        expected = get_similar_historical_entries(vector, rows, history, top_k=20)
        assert positions.tolist() == [int(x["input"]) for x in expected]
        np.testing.assert_allclose(scores, [x["score"] for x in expected], atol=1e-12)


def test_unique_queries_restore_duplicate_rows_and_charge_unique_usage():
    usage = {"input_tokens": 9, "output_tokens": 0, "model": "test"}
    client = Mock()
    with patch("backend.mapper.embed_texts", return_value=(np.array([[1.0, 0.0], [0.0, 1.0]]), usage)) as embed:
        expanded, charged = _embed_unique_queries(client, ["a", "b", "a"])
    embed.assert_called_once_with(client, ["a", "b"])
    np.testing.assert_array_equal(expanded, [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert charged == usage
