"""
The corporate-proxy workaround (TLS verification off, see CLAUDE.md) must hold
for anything that imports the backend: the app, scripts and tests. Checked in a
fresh interpreter so import order inside the test session cannot mask it.
"""
import json
import os
import ssl
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PROBE = """
import json, ssl
import backend
from huggingface_hub.utils._http import default_client_factory
hub_client = default_client_factory()
print(json.dumps({
    "default_context": int(ssl.create_default_context().verify_mode),
    "hub_client": int(hub_client._transport._pool._ssl_context.verify_mode),
}))
"""


def test_importing_backend_disables_verification_for_default_and_hub_clients():
    env = {k: v for k, v in os.environ.items() if k not in {"CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"}}
    env["HF_HUB_OFFLINE"] = "1"
    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=300, check=True)

    modes = json.loads(out.stdout.strip().splitlines()[-1])

    assert modes == {"default_context": int(ssl.CERT_NONE), "hub_client": int(ssl.CERT_NONE)}


def test_workaround_is_idempotent():
    from backend.netcompat import apply_corporate_tls_workaround

    apply_corporate_tls_workaround()
    patched = ssl.create_default_context
    apply_corporate_tls_workaround()

    assert ssl.create_default_context is patched
