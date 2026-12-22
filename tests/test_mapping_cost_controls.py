import asyncio
from threading import Lock
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from backend.code_definitions import get_definitions
from backend.mapper import _get_catalog_embeddings, classify_single_row


def test_catalog_embeddings_are_charged_once_for_same_definitions():
    vectors = np.array([[1.0, 0.0]])
    usage = {"input_tokens": 9, "output_tokens": 0, "model": "text-embedding-3-large"}
    client = Mock()
    with patch("backend.mapper._catalog_cache", return_value=({}, Lock())), \
         patch("backend.mapper.embed_texts", return_value=(vectors, usage)) as embed:
        _, cold = _get_catalog_embeddings(client, ["definition A"], cache=True)
        warm_vectors, warm = _get_catalog_embeddings(client, ["definition A"], cache=True)
        _, updated = _get_catalog_embeddings(client, ["definition B"], cache=True)
    assert embed.call_count == 2
    np.testing.assert_array_equal(warm_vectors, vectors)
    assert cold == updated == usage
    assert warm["input_tokens"] == 0


def test_invalid_fallback_response_keeps_reported_token_usage():
    response = Mock(output_text="invalid JSON", status="completed",
                    usage=Mock(input_tokens=42, output_tokens=7, input_tokens_details=None))
    client = Mock()
    client.responses.create = AsyncMock(return_value=response)
    decision, usage = asyncio.run(
        classify_single_row(client, "input", [], get_definitions("catalog"), "test", asyncio.Semaphore(1)))
    assert decision is None
    assert usage == {"input_tokens": 42, "output_tokens": 7, "cached_input_tokens": 0, "model": "test"}
