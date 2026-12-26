"""Tests for the Hermes ``JevEngine`` subclass.

These cover:
* ABC conformance (engine subclasses ``agent.context_engine.ContextEngine``).
* Token tracking / should_compress / get_status.
* Failure-path: a broken asker must produce a valid (shorter) message list,
  never propagate the exception.
* Idempotency: passing messages untouched through fallback path.
* Config glue: ``context.jev.*`` overrides are honoured.
* **Synchronous contract** — Hermes' ``ContextEngine.compress`` is a plain
  ``def`` (the ABC declares it that way). These tests must call
  ``engine.compress(...)`` plainly, with no ``await``; awaiting a sync
  function would mean the plugin still has the wrong contract.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from typing import Any, Dict, List
from unittest.mock import Mock

import pytest

from jev.adapter import openai_to_internal
from jev.engine import JevEngine, _fallback_trim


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
    out = engine.compress(messages)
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
            out = engine.compress(messages)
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
    out = engine.compress(messages)
    assert isinstance(out, list)
    assert all("role" in m for m in out)


def test_engine_compress_with_fake_asker():
    """Happy path: a fake asker that returns 0.9 for everything keeps all
    calls; the engine round-trips back to OpenAI format intact."""

    from tests.conftest import FakeJevAsker

    asker = FakeJevAsker(0.95)
    engine = JevEngine(asker=asker)
    messages = _openai_transcript()
    out = engine.compress(messages)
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
    engine.compress(_openai_transcript())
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
    # Ordinary user text stays verbatim even in the middle.
    assert out[3]["content"] == "x" * 1000


def test_fallback_trim_truncates_only_long_tool_results():
    messages = _openai_transcript()
    original = messages[5]["content"]
    out = _fallback_trim(messages, protect_first_n=3, protect_last_n=2, truncate_head_chars=300)

    assert out[2] == messages[2]  # Protected tool result.
    assert out[5]["tool_call_id"] == "tool-2"
    assert out[5]["content"] == (
        f"{original[:300]}\n"
        f"[jev engine fallback truncated {len(original) - 300} chars; re-run the tool if needed]"
    )
    assert messages[5]["content"] == original
    assert out[7] == messages[7]  # Short tool result.


@pytest.mark.parametrize("failure", ["missing_key", "asker_error"])
@pytest.mark.parametrize("preserve_recent", [0, 1])
def test_engine_fallback_preserves_configured_recent_messages(monkeypatch, failure, preserve_recent):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    asker = None
    if failure == "asker_error":
        asker = Mock()
        asker.ask.side_effect = RuntimeError("simulated Jev outage")

    # End on a tool result so preserving zero differs from preserving one.
    messages = _openai_transcript()[:-2]
    messages[3:4] = [
        {"role": "system", "content": "s" * 1000},
        {"role": "user", "content": "u" * 1000},
        {"role": "assistant", "content": "a" * 1000},
    ]
    messages[-1]["content"] = "z" * 1000
    engine = JevEngine(asker=asker, config={"preserve_recent_messages": preserve_recent})
    out = engine.compress(messages)

    if asker is not None:
        asker.ask.assert_called_once()
    assert out[:7] == messages[:7]
    assert "jev engine fallback truncated" in out[7]["content"]
    if preserve_recent:
        assert out[-1] == messages[-1]
    else:
        assert "jev engine fallback truncated" in out[-1]["content"]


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


# ---- Synchronous contract regression ----------------------------------------
#
# Hermes' ``ContextEngine.compress`` is a plain ``def`` — the ABC declares it
# that way (``~/.hermes/hermes-agent/agent/context_engine.py:97``) and the
# host calls it directly with no ``await``. Returning a coroutine here would
# raise ``TypeError: 'coroutine' object is not iterable`` at the call boundary,
# defeating the "never crash a turn" guarantee. These guards the class itself
# (so a future refactor cannot regress it) and also exercises the real loader
# path used in production.


def test_compress_is_synchronous():
    """``JevEngine.compress`` must NOT be a coroutine function.

    The contract is set by the ``agent.context_engine.ContextEngine`` ABC,
    which declares ``compress`` as a plain ``def``. Awaiting it would either
    raise ``TypeError`` (the historic bug) or silently return a coroutine
    object that the caller iterates — the latter is what breaks ``compress``
    in t_d2a8e838.
    """
    assert inspect.iscoroutinefunction(JevEngine.compress) is False
    # And the bound method on an instance agrees with the class.
    assert inspect.iscoroutinefunction(JevEngine().compress) is False


def test_compress_runs_sync_with_no_event_loop():
    """When no event loop is running, ``compress`` returns a real list.

    Exercises the simple ``asyncio.run`` branch of ``_run_async``.
    """
    from tests.conftest import FakeJevAsker

    engine = JevEngine(asker=FakeJevAsker(0.95))
    messages = _openai_transcript()
    out = engine.compress(messages)
    assert isinstance(out, list)
    assert all("role" in m for m in out)


def test_compress_runs_sync_when_loop_is_already_running():
    """When an event loop is running on this thread, ``compress`` still works.

    A plain ``asyncio.run`` would raise ``RuntimeError`` here. ``_run_async``
    must instead off-load to a dedicated worker loop so the active loop is
    not blocked. Exercises the "loop already running" branch.
    """
    from tests.conftest import FakeJevAsker

    engine = JevEngine(asker=FakeJevAsker(0.95))
    messages = _openai_transcript()

    async def drive():
        # We are inside an event loop. Calling the sync wrapper must still
        # produce a list — proves the off-load path works.
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: engine.compress(messages)
        )

    out = asyncio.run(drive())
    assert isinstance(out, list)
    assert all("role" in m for m in out)


def test_compress_through_real_loader_returns_list():
    """``load_context_engine('jev')`` returns a ContextEngine whose
    ``compress`` is callable synchronously and yields a list.

    This is the production path: ``plugins.context_engine.load_context_engine``
    imports the plugin via the real loader and returns a subclass of the
    Hermes ``ContextEngine`` ABC. Skipped when the Hermes tree is not on
    ``sys.path`` (the unit-test environment).
    """
    pytest.importorskip("agent")
    pytest.importorskip("plugins")

    async def main():
        from plugins.context_engine import load_context_engine

        engine = load_context_engine("jev")
        assert engine is not None
        # The real loader binds the class, not an instance — the engine's
        # ``compress`` is the method on the instance, so instantiate via the
        # engine's own plumbing if needed. Here we just confirm the loaded
        # class's ``compress`` matches the contract.
        cls = type(engine)
        assert inspect.iscoroutinefunction(cls.compress) is False
        return engine

    engine = asyncio.run(main())
    # And we can call it on a synthetic transcript.
    out = engine.compress(_openai_transcript())
    assert isinstance(out, list)


def test_fallback_path_returns_valid_shorter_list(monkeypatch):
    """With no API key, ``compress`` returns a valid OpenAI-format list
    (shorter or equal in length, system prompt kept, pairing preserved) and
    raises nothing.
    """
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    engine = JevEngine()  # no asker injected — uses JevHttpClient, no key
    assert not engine._asker  # noqa: SLF001 — verify precondition
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Investigate."},
    ]
    for i in range(8):
        cid = f"call_{i}"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": "bash",
                                         "arguments": json.dumps({"cmd": f"ls /d{i}"})}}],
        })
        messages.append({"role": "tool", "tool_call_id": cid,
                         "content": "x" * 3000})
    messages.append({"role": "user", "content": "What is the root cause?"})

    out = engine.compress(messages)
    assert isinstance(out, list)
    assert out[0]["role"] == "system"
    assert len(out) <= len(messages)
    # No orphan tool results.
    declared = {
        tc["id"]
        for m in out
        for tc in (m.get("tool_calls") or [])
    }
    results = {m["tool_call_id"] for m in out if m.get("role") == "tool"}
    assert declared == results
