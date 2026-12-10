import json
from unittest.mock import patch, MagicMock

import pytest
import requests

from backend.loader import fetch_text_from_url

_URL = "https://example.com/api.json"


@pytest.fixture(autouse=True)
def allowed_url(monkeypatch):
    monkeypatch.setenv("EVENTMAPPER_JSON_URLS", _URL)
    monkeypatch.delenv("EVENTMAPPER_URL_CA_BUNDLE", raising=False)


def _response(body=b"", status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.iter_content.return_value = iter([body])
    resp.__enter__.return_value = resp
    return resp


def test_fetch_returns_pretty_json_with_verified_tls():
    resp = _response(json.dumps({"status": "DELIVERED", "label": "Delivered"}).encode())
    with patch("backend.loader.requests.get", return_value=resp) as get:
        result = fetch_text_from_url(_URL)
    assert '"status": "DELIVERED"' in result
    assert '"label": "Delivered"' in result
    assert get.call_args.kwargs["verify"] is True
    assert get.call_args.kwargs["allow_redirects"] is False
    assert get.call_args.kwargs["stream"] is True
    resp.__exit__.assert_called_once()


def test_fetch_rejects_unconfigured_destinations(monkeypatch):
    with patch("backend.loader.requests.get") as get:
        with pytest.raises(ValueError, match="configured"):
            fetch_text_from_url("https://example.net/api.json")
        monkeypatch.delenv("EVENTMAPPER_JSON_URLS")
        with pytest.raises(ValueError, match="configured"):
            fetch_text_from_url(_URL)
    get.assert_not_called()


def test_fetch_rejects_non_https(monkeypatch):
    url = "http://example.com/api.json"
    monkeypatch.setenv("EVENTMAPPER_JSON_URLS", url)
    with patch("backend.loader.requests.get") as get:
        with pytest.raises(ValueError, match="HTTPS"):
            fetch_text_from_url(url)
    get.assert_not_called()


def test_fetch_rejects_redirect_without_reading_response():
    resp = _response(status=302)
    with patch("backend.loader.requests.get", return_value=resp):
        with pytest.raises(ValueError, match="redirect"):
            fetch_text_from_url(_URL)
    resp.iter_content.assert_not_called()


def test_fetch_passes_dedicated_proxy_ca(monkeypatch):
    monkeypatch.setenv("EVENTMAPPER_URL_CA_BUNDLE", "/etc/company/ca.pem")
    with patch("backend.loader.requests.get", return_value=_response(b"{}")) as get:
        fetch_text_from_url(_URL)
    assert get.call_args.kwargs["verify"] == "/etc/company/ca.pem"


def test_fetch_truncates_to_100k():
    body = json.dumps({"key": "x" * 200_000}).encode()
    with patch("backend.loader.requests.get", return_value=_response(body)):
        assert len(fetch_text_from_url(_URL)) == 100_000


def test_fetch_rejects_oversize_response():
    with patch("backend.loader.requests.get", return_value=_response(b"x" * 2_500_000)):
        with pytest.raises(ValueError, match="too large"):
            fetch_text_from_url(_URL)


def test_fetch_raises_on_http_error():
    resp = _response(status=404)
    resp.raise_for_status.side_effect = requests.HTTPError("404")
    with patch("backend.loader.requests.get", return_value=resp):
        with pytest.raises(requests.HTTPError):
            fetch_text_from_url(_URL)


def test_fetch_raises_on_invalid_json():
    with patch("backend.loader.requests.get", return_value=_response(b"invalid")):
        with pytest.raises(ValueError):
            fetch_text_from_url(_URL)
