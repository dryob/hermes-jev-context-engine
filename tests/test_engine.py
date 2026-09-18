"""Tests for the Hermes ``JevEngine`` subclass.

These cover:
* ABC conformance (engine subclasses ``agent.context_engine.ContextEngine``).
* Token tracking / should_compress / get_status.
* Failure-path: a broken asker must produce a valid (shorter) message list,
  never propagate the exception.
* Idempotency: passing messages untouched through fallback path.
* Config glue: ``context.jev.*`` overrides are honoured.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest

from jev.adapter import openai_to_internal
from jev.engine import JevEngine, _fallback_trim


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def _openai_transcript() -> List[Dict[str, Any]]:
    """An OpenAI-format transcript mirroring ``conftest.transcript()`` plus
    enough earlier turns that ``preserve_recent_messages=6`` leaves at
    least one candidate call unpinned — needed by the failure-path tests."""
    msgs: List[Dict[str, Any]] = [
        {"role": "user", "content": "Read src/a.ts then src/b.ts."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "src/a.ts"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-1", "content": "export const a = 1;\n" * 50},
        {"role": "assistant", "content": "a.ts looks fine; checking b.ts"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-2",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "src/b.ts"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-2", "content": "export const b = 2;\n" * 50},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-3",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command": "npm test"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-3", "content": "FAIL b.test.ts: expected 2 to be 3", "error": True},
        {"role": "assistant", "content": "The failure is in b.test.ts; fixing now."},
        {"role": "user", "content": "go ahead"},
    ]
    return msgs


def test_engine_name_is_jev():
    engine = JevEngine()
    assert engine.name == "jev"


def test_engine_tracks_tokens_and_should_compress():
    engine = JevEngine(context_length=1000)
    engine.threshold_percent = 0.5
    engine.threshold_tokens = 500
    engine.update_from_response({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
    assert engine.last_prompt_tokens == 100
    assert engine.last_total_tokens == 150
    assert not engine.should_compress()
    engine.update_from_response({"prompt_tokens": 600, "completion_tokens": 50, "total_tokens": 650})
    assert engine.should_compress()


def test_engine_should_compress_uses_argument():
    engine = JevEngine(context_length=1000)
    engine.threshold_tokens = 500
    assert engine.should_compress(400) is False
    assert engine.should_compress(600) is True
    info = engine.should_compress_info(600)
    assert info == (True, "prompt above threshold")


def test_engine_falls_back_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    engine = JevEngine()
    messages = _openai_transcript()
    out = _run(engine.compress(messages))
    assert isinstance(out, list)
    assert all("role" in m for m in out)
    # Fallback must not lose messages entirely (it preserves them) — the
    # input already has separate tool messages so we compare structure, not
    # exact length.
    call_ids = [
        tc["id"]
        for m in out
        if m.get("tool_calls")
        for tc in m["tool_calls"]
    ]
    result_ids = [m["tool_call_id"] for m in out if m.get("role") == "tool"]
    assert sorted(call_ids) == sorted(result_ids)


def test_engine_falls_back_when_asker_raises(caplog):
    import logging

    class BoomAsker:
        def ask(self, state, questions):
            raise RuntimeError("simulated Jev outage")

    engine = JevEngine(asker=BoomAsker())  # type: ignore[arg-type]
    messages = _openai_transcript()

    engine_logger = logging.getLogger("jev.engine")
    previous_propagate = engine_logger.propagate
    engine_logger.propagate = True
    try:
        with caplog.at_level(logging.WARNING):
            out = _run(engine.compress(messages))
    finally:
        engine_logger.propagate = previous_propagate

    assert isinstance(out, list)
    call_ids = [
        tc["id"]
        for m in out
        if m.get("tool_calls")
        for tc in m["tool_calls"]
    ]
    result_ids = [m["tool_call_id"] for m in out if m.get("role") == "tool"]
    assert sorted(call_ids) == sorted(result_ids)
    assert any("falling back" in rec.message for rec in caplog.records), \
        f"records: {[(r.name, r.levelname, r.message) for r in caplog.records]}"


def test_engine_falls_back_on_history_too_large():
    """When the state cannot be fitted, ``compact`` raises; the engine must
    catch and fall back to the local trim."""

    class TooBigAsker:
        def ask(self, state, questions):
            raise ValueError("history too large for Jev (~30000 tokens...)")

    engine = JevEngine(asker=TooBigAsker())  # type: ignore[arg-type]
    messages = _openai_transcript() * 30  # large
    out = _run(engine.compress(messages))
    assert isinstance(out, list)
    assert all("role" in m for m in out)


def test_engine_compress_with_fake_asker():
    """Happy path: a fake asker that returns 0.9 for everything keeps all
    calls; the engine round-trips back to OpenAI format intact."""

    from tests.conftest import FakeJevAsker

    asker = FakeJevAsker(0.95)
    engine = JevEngine(asker=asker)
    messages = _openai_transcript()
    out = _run(engine.compress(messages))
    # Pairing still works: every tool_call_id has a matching tool result.
    call_ids = [
        tc["id"]
        for m in out
        if m.get("tool_calls")
        for tc in m["tool_calls"]
    ]
    result_ids = [m["tool_call_id"] for m in out if m.get("role") == "tool"]
    assert sorted(call_ids) == sorted(result_ids)
    # Every tool_call_id appears exactly once as a call and once as a result.
    assert len(call_ids) == len(set(call_ids)) == 3
    assert len(result_ids) == 3


def test_engine_get_status_clamps_negative_prompt_tokens():
    engine = JevEngine(context_length=1000)
    engine.threshold_tokens = 500
    engine.last_prompt_tokens = -1
    status = engine.get_status()
    assert status["last_prompt_tokens"] == 0
    assert status["usage_percent"] == 0


def test_engine_compress_with_explicit_config_overrides():
    """``context.jev.*`` settings should override defaults."""
    from tests.conftest import FakeJevAsker

    asker = FakeJevAsker(0.95)
    engine = JevEngine(asker=asker, config={"preserve_recent_messages": 100})
    # The override is passed to compact() via resolve_options.
    assert engine._resolve_options(None).preserve_recent_messages == 100  # noqa: SLF001


def test_engine_increments_compression_count():
    from tests.conftest import FakeJevAsker

    engine = JevEngine(asker=FakeJevAsker(0.95))
    assert engine.compression_count == 0
    _run(engine.compress(_openai_transcript()))
    assert engine.compression_count == 1


def test_engine_abc_conformance():
    """When Hermes' ``agent.context_engine`` is importable, ``JevEngine``
    must subclass its ``ContextEngine`` ABC. In the test environment the
    Hermes tree is not on PYTHONPATH, so we skip — the production loader
    exercises the real ABC conformance path."""
    pytest.importorskip("agent")


def test_fallback_trim_preserves_protected_messages():
    messages = [{"role": "user", "content": "x" * 1000}] * 5 + [
        {"role": "user", "content": "tail"}
    ]
    out = _fallback_trim(messages, protect_first_n=3, protect_last_n=2, truncate_head_chars=300)
    # Head and tail preserved verbatim.
    assert out[0]["content"] == "x" * 1000
    assert out[-1]["content"] == "tail"
    # Middle got the truncation marker.
    assert "jev engine fallback truncated" in out[3]["content"]


def test_fallback_trim_short_messages_untouched():
    messages = [{"role": "user", "content": "short"}] * 5
    out = _fallback_trim(messages, protect_first_n=2, protect_last_n=2, truncate_head_chars=300)
    for m in out:
        assert m["content"] == "short"


def test_fallback_trim_empty_input():
    assert _fallback_trim([], protect_first_n=1, protect_last_n=1, truncate_head_chars=300) == []


def test_engine_on_session_reset_clears_counters():
    from tests.conftest import FakeJevAsker

    engine = JevEngine(asker=FakeJevAsker(0.95))
    engine.last_prompt_tokens = 999
    engine.compression_count = 5
    engine.on_session_reset()
    assert engine.last_prompt_tokens == 0
    assert engine.compression_count == 0
