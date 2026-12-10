import io
import json
import os
from urllib.parse import urlsplit
import requests
import pandas as pd
from defusedxml.minidom import parseString as _xml_parse  # hardened: forbids entity expansion / external entities

_MAX_TEXT_CHARS = 100_000
_MAX_JSON_BYTES = 2_000_000

def _extract_one(uploaded_file) -> str:
    """Reads raw text from a single file (no length cap applied)."""
    filename = uploaded_file.name
    text = ""

    try:
        if filename.endswith('.pdf'):
            from pypdf import PdfReader
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
                
        elif filename.endswith('.xlsx'):
            # sheet_name=None reads ALL sheets into a dictionary
            # Key = sheet name, Value = DataFrame
            dfs = pd.read_excel(uploaded_file, sheet_name=None)

            for sheet_name, df in dfs.items():
                # Add a clear marker so the AI can identify the sheet
                text += f"\n--- WORKSHEET: {sheet_name} ---\n"
                text += df.to_string() + "\n"
                
        elif filename.endswith(('.csv', '.txt')):
            stringio = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
            text = stringio.read()

        elif filename.endswith('.json'):
            raw = uploaded_file.getvalue().decode("utf-8")
            data = json.loads(raw)
            text = json.dumps(data, indent=2, ensure_ascii=False)

        elif filename.endswith('.xml'):
            raw = uploaded_file.getvalue()
            dom = _xml_parse(raw)
            lines = dom.toprettyxml(indent="  ").splitlines()
            text = "\n".join(l for l in lines if not l.strip().startswith("<?xml version"))

    except Exception as e:
        return f"Error reading file: {e}"

    return text


def extract_text_from_file(uploaded_file):
    """Reads text from PDF, XLSX, CSV, TXT, JSON, XML. For Excel, reads ALL sheets."""
    return _extract_one(uploaded_file)[:_MAX_TEXT_CHARS]


def extract_text_from_files(uploaded_files) -> str:
    """Reads and concatenates text from multiple files.

    Each file's text is prefixed with a '--- FILE: <name> ---' marker so the
    LLM can tell them apart. A single file is returned without a marker, i.e.
    identical to extract_text_from_file. The combined text is capped at
    _MAX_TEXT_CHARS total (not per file).
    """
    if not uploaded_files:
        return ""
    if len(uploaded_files) == 1:
        return extract_text_from_file(uploaded_files[0])

    parts, total = [], 0
    for f in uploaded_files:
        if total >= _MAX_TEXT_CHARS:
            break  # budget already met; don't parse the remaining files
        part = f"--- FILE: {f.name} ---\n{_extract_one(f)}"
        total += len(part) + (2 if parts else 0)  # "\n\n" joins all but the first part
        parts.append(part)
    return "\n\n".join(parts)[:_MAX_TEXT_CHARS]


def fetch_text_from_url(url: str) -> str:
    """Fetch JSON from a deployment-configured HTTPS endpoint."""
    allowed_urls = os.environ.get("EVENTMAPPER_JSON_URLS", "").split()
    if url not in allowed_urls:
        raise ValueError("Choose a configured JSON URL or upload the JSON file instead.")

    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
        or "\\" in url
        or any(ord(char) < 33 or ord(char) == 127 for char in url)
    ):
        raise ValueError("Configure a direct HTTPS URL without credentials or a fragment.")

    ca_bundle = os.environ.get("EVENTMAPPER_URL_CA_BUNDLE") or True
    with requests.get(url, verify=ca_bundle, timeout=(5, 15), allow_redirects=False, stream=True) as response:
        if 300 <= response.status_code < 400:
            raise ValueError("The JSON endpoint returned a redirect. Configure the destination URL directly.")
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_content(chunk_size=65_536):
            if len(body) + len(chunk) > _MAX_JSON_BYTES:
                raise ValueError("The JSON response is too large. Upload a smaller file instead.")
            body.extend(chunk)

    data = json.loads(body)
    return json.dumps(data, indent=2, ensure_ascii=False)[:_MAX_TEXT_CHARS]
