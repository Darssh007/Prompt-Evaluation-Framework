import io
import json
import urllib.error

import pytest

from app_core import llm
from app_core.llm import LLMClient, LLMConfig


def test_mock_mode_works_without_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient()  # automatic mode
    assert client.mock_mode
    resp = client.generate("What is photosynthesis?")
    assert resp.ok and resp.mock and resp.text and resp.elapsed > 0


def test_mock_is_deterministic_and_style_sensitive(mock_client):
    q = "Why is the sky blue?"
    assert mock_client.generate(q).text == mock_client.generate(q).text
    steps = mock_client.generate(f"Explain step by step in numbered points.\n\nQuestion: {q}").text
    brief = mock_client.generate(f"Answer in one or two sentences.\n\nQuestion: {q}").text
    assert "1." in steps and len(brief) < len(steps)


def test_placeholder_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    assert LLMClient().mock_mode


def test_forced_live_mode_without_key_reports_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    resp = LLMClient(LLMConfig(mock_mode=False)).generate("hi")
    assert not resp.ok and "GROQ_API_KEY" in resp.error


def test_config_validation():
    with pytest.raises(ValueError):
        LLMConfig(temperature=5)
    with pytest.raises(ValueError):
        LLMConfig(max_tokens=1)


def _http_error(code, headers=None):
    body = io.BytesIO(json.dumps({"error": {"message": "boom"}}).encode())
    return urllib.error.HTTPError("http://x", code, "err", headers or {}, body)


class _Ok:
    def __init__(self, text="hello"):
        self.payload = json.dumps({"choices": [{"message": {"content": text}}]}).encode()

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    sleeps = []
    return LLMClient(LLMConfig(mock_mode=False, max_retries=2), sleep=sleeps.append), sleeps


def test_live_success_and_request_shape(monkeypatch, live):
    client, _ = live
    seen = {}

    def fake(req, timeout=None):
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return _Ok("answer")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    resp = client.generate("question", system_prompt="sys")
    assert resp.ok and resp.text == "answer" and not resp.mock
    assert seen["auth"] == "Bearer gsk_test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_rate_limit_is_retried_then_succeeds(monkeypatch, live):
    client, sleeps = live
    calls = iter([_http_error(429, {"retry-after": "1"}), _Ok("ok")])

    def fake(req, timeout=None):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    resp = client.generate("q")
    assert resp.ok and resp.retries == 1 and sleeps == [1.0]


def test_rate_limit_exhausted_returns_error(monkeypatch, live):
    client, sleeps = live
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(_http_error(429)))
    resp = client.generate("q")
    assert not resp.ok and "Rate limit" in resp.error and len(sleeps) == 2


def test_auth_error_is_not_retried(monkeypatch, live):
    client, sleeps = live
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(_http_error(401)))
    resp = client.generate("q")
    assert "rejected the API key" in resp.error and sleeps == []


def test_network_error_and_bad_json_and_empty_content(monkeypatch, live):
    client, _ = live
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("down")))
    assert "Could not reach Groq" in client.generate("q").error
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: _Ok(""))
    assert "empty response" in client.generate("q").error


def test_list_models_falls_back(monkeypatch, live):
    client, _ = live
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert client.list_models() == llm.SUGGESTED_MODELS
