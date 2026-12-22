"""
Step-4 LLM fallback failures must be visible: a fatal provider error (bad key,
no permission, unknown model, exhausted quota) stops further calls, every
failed row is counted in the run report, and Step 4 warns about them.
"""
import asyncio
import json
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pandas as pd
import pytest
from openai import APITimeoutError, AuthenticationError, RateLimitError

import backend.mapper as mapper_module
from app import _mapping_report_warnings
from backend.mapper import run_mapping_step4
from codes import CODES

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def _auth_error():
    return AuthenticationError("Incorrect API key provided", response=httpx.Response(401, request=_REQUEST), body=None)


def _quota_error():
    return RateLimitError(
        "You exceeded your current quota", response=httpx.Response(429, request=_REQUEST),
        body={"code": "insufficient_quota"},
    )


def _ok(code="IOD"):
    return Mock(output_text=json.dumps({"code": code, "confidence": 0.8, "reasoning": "r"}),
                usage=Mock(input_tokens=10, output_tokens=5))


def _run(rows, create):
    def fake_embed(client, texts, batch_size=500, dimensions=None):
        return np.random.default_rng(0).random((len(texts), 16)), {"input_tokens": 0, "output_tokens": 0, "model": "fake"}

    ce = Mock(predict=lambda pairs: np.full(len(pairs), -5.0, dtype=np.float32))
    bm25 = Mock()
    bm25.get_scores.return_value = np.linspace(0.0, 1.0, len(CODES))
    async_openai = Mock(return_value=Mock(responses=Mock(create=create)))
    df = pd.DataFrame({
        "Statuscode": [str(i) for i in range(rows)], "Reasoncode": [""] * rows,
        "Description": [f"event {i}" for i in range(rows)],
    })
    with patch.object(mapper_module, "embed_texts", side_effect=fake_embed), \
         patch.object(mapper_module, "load_history_examples", return_value=(None, None)), \
         patch.object(mapper_module, "load_cross_encoder", return_value=ce), \
         patch.object(mapper_module, "build_bm25_index", return_value=bm25), \
         patch.object(mapper_module, "AsyncOpenAI", async_openai):
        out, _ = run_mapping_step4(Mock(api_key="k"), df, model_name="gpt-test", threshold=1.0)
    return out, async_openai


def _counting(effect):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        n = len(calls)
        await asyncio.sleep(0)
        return effect(n)
    return create, calls


def test_fatal_error_stops_further_llm_calls():
    def raise_auth(_):
        raise _auth_error()
    create, calls = _counting(raise_auth)

    out, _ = _run(40, create)

    assert len(calls) <= 15  # only the first concurrent wave reaches the provider
    assert (out["source"] == "llm-failed").all()


def test_report_counts_failed_rows_and_names_the_fatal_error():
    def raise_quota(_):
        raise _quota_error()
    create, _ = _counting(raise_quota)

    report = _run(3, create)[0].attrs["mapping_report"]

    assert report["llm_rows"] == 3
    assert report["llm_failed"] == 3
    assert "RateLimitError" in report["llm_error"] and "quota" in report["llm_error"]


def test_transient_error_fails_only_its_row():
    def flaky(n):
        if n == 1:
            raise APITimeoutError(request=_REQUEST)
        return _ok()
    create, calls = _counting(flaky)

    out, _ = _run(3, create)
    report = out.attrs["mapping_report"]

    assert len(calls) == 3
    assert (out["source"] == "llm-batch").sum() == 2
    assert report["llm_failed"] == 1
    assert "APITimeoutError" in report["llm_error"]


def test_invalid_code_answer_is_counted_as_failed():
    create, _ = _counting(lambda n: _ok(code="NOPE"))

    report = _run(2, create)[0].attrs["mapping_report"]

    assert report["llm_failed"] == 2


def test_successful_run_reports_no_llm_failures():
    create, _ = _counting(lambda n: _ok())

    report = _run(2, create)[0].attrs["mapping_report"]

    assert report["llm_rows"] == 2 and report["llm_failed"] == 0 and report["llm_error"] is None


def test_llm_client_has_an_explicit_timeout():
    create, _ = _counting(lambda n: _ok())

    _, async_openai = _run(1, create)

    assert async_openai.call_args.kwargs["timeout"] <= 120


def test_step4_warns_about_failed_llm_rows():
    warnings = _mapping_report_warnings({
        "history_rows": 10, "history_error": None,
        "llm_rows": 4, "llm_failed": 3, "llm_error": "AuthenticationError: Incorrect API key provided",
    })

    assert len(warnings) == 1
    assert "3 of 4" in warnings[0] and "AuthenticationError" in warnings[0] and "llm-failed" in warnings[0]
