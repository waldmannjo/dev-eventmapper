import importlib
import sys
import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock

# Same corporate-proxy TLS workaround as the app (backend/netcompat.py)
from backend.netcompat import apply_corporate_tls_workaround
apply_corporate_tls_workaround()

@pytest.fixture
def sample_df():
    """Sample DataFrame mimicking extracted carrier data."""
    return pd.DataFrame({
        'Statuscode': ['01', '02', '03'],
        'Reasoncode': ['A', 'B', 'C'],
        'Description': [
            'Package arrived at depot',
            'Delivery attempted but customer absent',
            'Customs clearance in progress'
        ]
    })

@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    client = Mock()
    client.api_key = "test-key"

    # Mock embeddings.create
    mock_embedding = Mock()
    mock_embedding.embedding = np.random.rand(3072).tolist()

    mock_response = Mock()
    mock_response.data = [mock_embedding] * 3

    mock_usage = Mock()
    mock_usage.prompt_tokens = 30
    mock_usage.total_tokens = 30
    mock_response.usage = mock_usage

    client.embeddings.create.return_value = mock_response
    return client

@pytest.fixture
def codes_sample():
    """Sample of AEB codes for testing."""
    return [
        ("ARR", "Arrival", "Shipment arrived at facility. Keywords: arrival, depot, scan."),
        ("CAS", "Consignee Absence", "Customer not home. Keywords: absent, not available."),
        ("CUS", "Customs", "In customs clearance. Keywords: customs, zoll, clearance.")
    ]


@pytest.fixture
def real_streamlit():
    """test_cost_tracking.py replaces `streamlit` in sys.modules with a stub for the
    rest of the session; swap the real package back in for the duration of this test."""
    saved = {k: v for k, v in sys.modules.items() if k == "streamlit" or k.startswith("streamlit.")}
    stubbed = "streamlit" in sys.modules and getattr(sys.modules["streamlit"], "__file__", None) is None
    if stubbed:
        for k in saved:
            del sys.modules[k]
    yield importlib.import_module("streamlit.testing.v1").AppTest
    if stubbed:
        for k in [k for k in sys.modules if k == "streamlit" or k.startswith("streamlit.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def pytest_collection_modifyitems(config, items):
    """The offline eval gate (marker `eval`) is slow; run it only when `-m` names it."""
    if "eval" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="offline eval gate: run with `pytest -m eval`")
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip)
