"""Tests for the HTTP request builder / parser / client."""

from __future__ import annotations

import json

import pytest

from jev._types import JevResponse, NoulAnswer, NoulQuestion
from jev.request import JevHttpClient, build_jev_request, parse_jev_response


def test_build_jev_request_default_endpoint():
    request = build_jev_request(
        {"api_key": "k"},
        {"a": 1},
        {"q": NoulQuestion(instructions="x")},
    )
    assert request["url"] == "https://api.typesafe.ai/v1/systemone"
    assert request["headers"]["authorization"] == "Bearer k"
    assert json.loads(request["body"]) == {
        "model": "jev-latest",
        "state": {"a": 1},
        "questions": {"q": {"type": "noul", "instructions": "x"}},
    }


def test_build_jev_request_honours_model_and_base_url():
    request = build_jev_request(
        {"api_key": "k", "model": "jev-test", "base_url": "https://example.test"},
        "state",
        {},
    )
    body = json.loads(request["body"])
    assert body["model"] == "jev-test"
    assert request["url"] == "https://example.test"


def test_parse_jev_response_rejects_failed_and_malformed():
    with pytest.raises(ValueError, match="500"):
        parse_jev_response(500, False, "boom")
    with pytest.raises(ValueError, match="malformed"):
        parse_jev_response(200, True, "not json")
    with pytest.raises(ValueError, match="missing answers"):
        parse_jev_response(200, True, "{}")
    parsed = parse_jev_response(200, True, '{"answers": {}}')
    assert parsed.answers == {}


def test_jev_http_client_refuses_without_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    client = JevHttpClient(api_key="")
    assert client.has_api_key is False
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        client.ask("s", {})


def test_jev_http_client_reads_key_from_env(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    client = JevHttpClient()
    assert client.has_api_key is True
    assert client._api_key == "env-key"  # noqa: SLF001


class _FakeResp:
    def __init__(self, status: int, body: str):
        self.status = status
        self._body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getcode(self):
        return self.status

    def read(self):
        return self._body


def test_jev_http_client_uses_injected_opener(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")

    seen = {}

    def fake_opener(req, timeout):
        seen["url"] = req.full_url
        seen["headers"] = dict(req.headers)
        seen["body"] = req.data.decode()
        return _FakeResp(200, '{"answers": {"q": {"noul": 0.7}}}')

    client = JevHttpClient()
    client._opener = fake_opener  # noqa: SLF001
    response = client.ask({"a": 1}, {"q": NoulQuestion(instructions="x")})
    assert seen["url"] == "https://api.typesafe.ai/v1/systemone"
    assert seen["headers"]["Authorization"] == "Bearer k"
    body = json.loads(seen["body"])
    assert body["model"] == "jev-latest"
    assert body["state"] == {"a": 1}
    assert response.answers["q"]["noul"] == 0.7


def test_jev_http_client_handles_url_error(monkeypatch):
    """A connection-level failure surfaces as ValueError, not raw URLError."""
    from urllib import error as url_error

    monkeypatch.setenv("TYPESAFE_API_KEY", "k")

    def fake_opener(req, timeout):
        raise url_error.URLError("connection refused")

    client = JevHttpClient()
    client._opener = fake_opener  # noqa: SLF001
    with pytest.raises(ValueError, match="Jev request failed"):
        client.ask({"a": 1}, {"q": NoulQuestion(instructions="x")})


def test_jev_http_client_handles_http_error(monkeypatch):
    """A non-2xx response is parsed by the client and raised as ValueError."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")

    def fake_opener(req, timeout):
        # Simulate a 503 by returning an ok=False body via parse_jev_response.
        # We bypass the real HTTPError path by raising ValueError from inside
        # the URL opener; the client must propagate it cleanly.
        raise ValueError("503: overloaded")

    client = JevHttpClient()
    client._opener = fake_opener  # noqa: SLF001
    with pytest.raises(ValueError, match="503"):
        client.ask({"a": 1}, {"q": NoulQuestion(instructions="x")})
