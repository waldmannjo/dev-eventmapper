"""Corporate-proxy TLS workaround: certificate verification is disabled on purpose.

The proxy re-signs TLS traffic with a certificate the runtime does not trust, so
OpenAI calls and Hugging Face model downloads fail with verification on. Do not
remove (see CLAUDE.md). Applied once by importing `backend`, so the app, the
scripts and the tests all run with the same settings.

Mechanism: `ssl.create_default_context` returns unverified contexts. httpx (used
by openai and huggingface_hub) builds its contexts through it, which
tests/test_tls_workaround.py checks. `requests` (URL import) builds its own
context and keeps verifying, optionally against EVENTMAPPER_URL_CA_BUNDLE.
"""
import os
import ssl

_original_create_default_context = ssl.create_default_context


def _no_verify_ssl_context(*args, **kwargs):
    ctx = _original_create_default_context(*args, **kwargs)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def apply_corporate_tls_workaround() -> None:
    os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
    os.environ["CURL_CA_BUNDLE"] = ""
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    ssl.create_default_context = _no_verify_ssl_context

    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
