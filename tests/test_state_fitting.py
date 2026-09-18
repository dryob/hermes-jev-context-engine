"""Tests for tool-call collection and staged state fitting.

Mirrors ``fast-jev-compaction/tests/fast-jev-compaction.test.ts`` for the
``tool call collection`` and ``state fitting`` describes.
"""

from __future__ import annotations

import json

import pytest

from .conftest import (
    FILE_A,
    _call,
    _msg,
    _result,
    collect_tool_calls,
    estimate_tokens,
    fit_state,
    is_pinned,
    resolve_options,
    transcript,
)
from jev.state import _to_jsonable

FIT_OPTIONS = resolve_options(
    {
        "max_state_tokens": 25_000,
        "max_request_tokens": 30_000,
        "preserve_recent_messages": 0,
        "keep_threshold": 0.5,
        "truncate_head_chars": 300,
        "goal": "fix the test",
    }
)


def _fit(msgs, calls, **overrides):
    return fit_state(msgs, calls, resolve_options({**FIT_OPTIONS.__dict__, **overrides}))


def test_is_pinned():
    assert is_pinned(0, 10, 6) is True
    assert is_pinned(1, 10, 6) is False
    assert is_pinned(3, 10, 6) is False
    assert is_pinned(4, 10, 6) is True
    assert is_pinned(9, 10, 6) is True


def test_collect_tool_calls_pairs_and_pins():
    calls = collect_tool_calls(transcript(), 3)
    assert [(c.id, c.tool, c.call_index, c.result_index, c.pinned) for c in calls] == [
        ("t1", "Read", 1, 2, False),
        ("t2", "Read", 4, 5, False),
        ("t3", "Bash", 6, 7, True),
    ]
    assert calls[2].is_error is True
    assert calls[0].result_chars == len(FILE_A)


def test_collect_tool_calls_ignores_calls_without_results():
    msgs = [_msg("user", "hi"), _call("x", "Read", {}, "")]
    assert collect_tool_calls(msgs, 0) == []


def test_fit_state_full_stage_includes_all_entries():
    msgs = transcript()
    out = _fit(msgs, collect_tool_calls(msgs, 0))
    assert out.stage == "full"
    payload = json.dumps(_to_jsonable(out.state), ensure_ascii=False)
    # Tool output is replaced by a short note; original file content is absent.
    assert "export const a = 1;" not in payload
    assert "Never edit anything under src/generated" in payload
    assert "go ahead" in payload
    # Only entries with content survive.
    assert [entry.i for entry in out.state.history] == [0, 1, 3, 4, 6, 8, 9]
    call = out.state.history[1].tool_calls[0]
    assert call.result == f"ok, {len(FILE_A)} chars (omitted)"
    assert out.state.history[4].tool_calls[0].result.startswith("error, ")


def test_goal_from_messages_picks_latest_user_prompts():
    out = _fit(transcript(), [], goal="")
    assert "Fix the failing test" in out.state.goal
    assert "go ahead" in out.state.goal


def test_fit_state_truncates_inputs_before_text():
    msgs = [
        _msg("user", "start"),
        _call("w", "Write", {"file_path": "x.ts", "content": "x" * 5000}, "ok"),
        _result("w", "ok"),
        _msg("assistant", "written"),
    ]
    out = _fit(msgs, collect_tool_calls(msgs, 0), max_state_tokens=300)
    assert out.stage == "inputs<=200"
    assert out.tokens <= 300
    assert out.state.history[0].text == "start"
    assert len(out.state.history[1].tool_calls[0].input) <= 200


def test_fit_state_compacts_old_calls_then_merges():
    msgs = [_msg("user", "start")]
    for i in range(40):
        msgs.append(_call(f"c{i}", "Read", {"file_path": f"/repo/src/module-{i}.ts"}, "x"))
        msgs.append(_result(f"c{i}", "x"))
    msgs.append(_msg("assistant", "done"))

    calls = collect_tool_calls(msgs, 1)
    full = _fit(msgs, calls, preserve_recent_messages=1)

    compacted = _fit(
        msgs,
        calls,
        preserve_recent_messages=1,
        max_state_tokens=int(full.tokens * 0.8),
    )
    assert compacted.stage == "old calls compacted"
    assert compacted.tokens <= int(full.tokens * 0.8)
    assert compacted.tokens >= estimate_tokens(json.dumps(_to_jsonable(compacted.state), ensure_ascii=False))
    assert compacted.state.history[1].tool_calls[0] == "t1 Read file_path=/repo/src/module-0.ts -> ok 1ch"
    assert compacted.state.history[-1].text == "done"

    merged = _fit(
        msgs,
        calls,
        preserve_recent_messages=1,
        max_state_tokens=int(full.tokens * 0.45),
    )
    assert merged.stage == "old calls merged"
    assert merged.tokens <= int(full.tokens * 0.45)
    assert len(merged.state.history) == 3
    assert len(merged.state.history[1].tool_calls) == 40
    assert merged.state.history[1].tool_calls[39].startswith("t40 Read ")
    assert merged.state.history[0].text == "start"
    assert merged.state.history[2].text == "done"


def test_fit_state_abridges_then_collapses_old_messages():
    def long(n):
        return f"{n} " + "lorem ipsum " * 300

    msgs = [
        _msg("user", long(0)),
        _msg("assistant", long(1)),
        _msg("user", long(2)),
        _msg("assistant", long(3)),
        _msg("user", "latest"),
    ]

    abridged = _fit(msgs, [], max_state_tokens=1800, preserve_recent_messages=1)
    assert abridged.stage == "texts abridged"
    assert abridged.tokens <= 1800
    assert "chars omitted" in abridged.state.history[1].text
    assert abridged.state.history[0].text == long(0)
    assert abridged.state.history[4].text == "latest"

    collapsed = _fit(msgs, [], max_state_tokens=420, preserve_recent_messages=1)
    assert collapsed.stage == "old messages collapsed"
    assert collapsed.tokens <= 420
    assert collapsed.state.history[1].text.startswith("[... ") and "chars omitted" in collapsed.state.history[1].text
    assert "lorem" in collapsed.state.history[0].text
    assert collapsed.state.history[4].text == "latest"


def test_fit_state_throws_when_history_cannot_fit():
    msgs = [_msg("user", "a" * 2000), _msg("assistant", "b")]
    with pytest.raises(ValueError, match="too large"):
        _fit(msgs, [], max_state_tokens=50)
