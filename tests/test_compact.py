"""Tests for question batching, decision logic, applyDecisions and the full
``compact`` driver. Mirrors upstream ``fast-jev-compaction.test.ts``.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from .conftest import (
    CallAnswer,
    FILE_A,
    FILE_B,
    FakeJevAsker,
    JevAsker,
    JevResponse,
    Message,
    ToolCall,
    _call,
    _msg,
    _result,
    apply_decisions,
    batch_calls,
    collect_tool_calls,
    decide_call,
    questions_for,
    resolve_options,
    transcript,
)
from jev.compact import compact, reduction_ratio


def _make_calls(n: int) -> list[ToolCall]:
    return [
        ToolCall(
            id=f"t{i + 1}",
            tool_use_id=f"tool-{i + 1}",
            tool="Read",
            input={},
            call_index=i * 2 + 1,
            result_index=i * 2 + 2,
            result_chars=100,
            is_error=False,
            pinned=False,
        )
        for i in range(n)
    ]


# ---- batch_calls ----------------------------------------------------------


def test_batch_calls_one_request_when_fits():
    calls = _make_calls(10)
    options = resolve_options({"max_request_tokens": 30_000})
    assert len(batch_calls(calls, 1_000, options)) == 1


def test_batch_calls_splits_when_state_is_large():
    calls = _make_calls(10)
    options = resolve_options({"max_request_tokens": 30_000})
    batches = batch_calls(calls, 29_600, options)
    assert len(batches) > 1
    assert [c.id for batch in batches for c in batch] == [c.id for c in calls]


def test_batch_calls_raises_when_no_room():
    calls = _make_calls(10)
    options = resolve_options({"max_request_tokens": 30_000})
    with pytest.raises(ValueError, match="no room"):
        batch_calls(calls, 29_990, options)


# ---- decide_call ----------------------------------------------------------


def test_decide_call_three_branches():
    opts = resolve_options({"keep_threshold": 0.5})
    unpinned = ToolCall(
        id="t1", tool_use_id="tool-1", tool="Read", input={},
        call_index=0, result_index=1, result_chars=10, is_error=False, pinned=False,
    )
    assert decide_call(unpinned, CallAnswer(0.9, 0.7), opts).action == "keep"
    assert decide_call(unpinned, CallAnswer(0.9, 0.2), opts).action == "drop_result"
    assert decide_call(unpinned, CallAnswer(0.1, 0.2), opts).action == "drop_call"
    pinned = ToolCall(**{**unpinned.__dict__, "pinned": True})
    decision = decide_call(pinned, CallAnswer(0.0, 0.0), opts)
    assert decision.action == "keep" and decision.reason == "pinned"


# ---- apply_decisions ------------------------------------------------------


def test_apply_decisions_drops_calls_and_truncates_results():
    messages = transcript()
    messages[4].tool_uses[0].text = "x" * 2000
    messages[5].tool_results[0].text = "x" * 2000
    calls = collect_tool_calls(messages, 0)
    opts = resolve_options({"keep_threshold": 0.5})
    decisions = [
        decide_call(calls[0], CallAnswer(0.1, 0.1), opts),
        decide_call(calls[1], CallAnswer(0.9, 0.1), opts),
        decide_call(calls[2], CallAnswer(0.9, 0.9), opts),
    ]
    kept, _kept_idx = apply_decisions(messages, decisions, calls, 300)

    def label(m):
        if m.text:
            return m.text
        if m.tool_uses:
            return m.tool_uses[0].tool_use_id
        if m.tool_results:
            return m.tool_results[0].tool_use_id
        return ""

    assert [label(m) for m in kept] == [
        "Never edit anything under src/generated. Fix the failing test.",
        "a.ts looks fine; checking b.ts",
        "tool-2",
        "tool-2",
        "tool-3",
        "tool-3",
        "The failure is in b.test.ts; fixing now.",
        "go ahead",
    ]
    assert kept[0] is messages[0]
    assert kept[2] is not messages[4]
    assert kept[2].tool_uses[0].text.startswith("x" * 300)
    assert "fast-jev-compaction truncated 1700 chars" in kept[2].tool_uses[0].text
    assert kept[3].tool_results[0].text.startswith("x" * 300)
    assert "fast-jev-compaction truncated 1700 chars" in kept[3].tool_results[0].text
    assert kept[4] is messages[6]
    assert "expected 2 to be 3" in kept[5].tool_results[0].text

    # Short results: the unchanged path returns the same object.
    short_messages = transcript()
    short_messages[4].tool_uses[0].text = "y" * 100
    short_messages[5].tool_results[0].text = "y" * 100
    short_kept, _ = apply_decisions(short_messages, decisions, calls, 300)
    assert short_kept[2] is short_messages[4]
    assert short_kept[3] is short_messages[5]


def test_apply_decisions_truncate_head_chars_includes_zero():
    messages = transcript()
    calls = collect_tool_calls(messages, 0)
    decisions = [decide_call(calls[0], CallAnswer(0.9, 0.1), resolve_options())]
    original = messages[2].tool_results[0].text
    total = len(original)

    kept, _ = apply_decisions(messages, decisions, calls, 50)
    assert kept[2].tool_results[0].text == (
        f"{original[:50]}\n[fast-jev-compaction truncated {total - 50} chars of this tool result; re-run the tool if needed]"
    )
    assert kept[1].tool_uses[0].text == kept[2].tool_results[0].text

    no_head, _ = apply_decisions(messages, decisions, calls, 0)
    assert no_head[2].tool_results[0].text == (
        f"[fast-jev-compaction truncated {total} chars of this tool result; re-run the tool if needed]"
    )


# ---- compact (end-to-end with fake asker) ---------------------------------


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def test_compact_resends_state_and_merges_answers():
    seen = []
    messages = transcript()
    state_tokens = collect_tool_calls(messages, 1)
    # Build fitted state via the upstream primitive to derive the budget.
    from jev.state import fit_state

    fitted = fit_state(messages, state_tokens, resolve_options({"preserve_recent_messages": 1, "goal": ""}))
    asker = FakeJevAsker(
        lambda name: 0.9 if name.startswith("call_") else 0.1,
        seen,
    )
    result = _run(
        compact(
            messages,
            asker,
            {
                "preserve_recent_messages": 1,
                "max_request_tokens": fitted.tokens + 150,
            },
        )
    )
    assert result.stats.requests == len(seen)
    assert len(seen) > 1
    assert sorted(q for r in seen for q in r["question_names"]) == [
        "call_t1",
        "call_t2",
        "call_t3",
        "result_t1",
        "result_t2",
        "result_t3",
    ]
    # Same state object passed in every batch (the JSON serialisation is
    # byte-identical because no fitting mutation happens between batches).
    from jev.state import _to_jsonable as _tj
    assert len({json.dumps(_tj(r["state"]), ensure_ascii=False) for r in seen}) == 1
    assert [d.action for d in result.decisions] == ["drop_result", "drop_result", "drop_result"]
    assert len(result.messages) == len(messages)
    assert result.stats.results_dropped == 3
    assert result.stats.kept == 0
    assert result.stats.calls_dropped == 0
    assert result.stats.pinned == 0
    # At least one message was reduced (truncated result body).
    assert reduction_ratio(result) > 0


def test_compact_keeps_everything_without_calling_jev_when_no_candidates():
    seen = []
    messages = [_msg("user", "hello"), _msg("assistant", "hi")]
    result = _run(compact(messages, FakeJevAsker(0.0, seen)))
    assert seen == []
    assert result.stats.requests == 0
    assert result.stats.state_stage == ""
    assert result.stats.calls == 0
    assert result.messages == messages


def test_compact_reports_tiny_reduction_when_jev_keeps_everything():
    result = _run(
        compact(transcript(), FakeJevAsker(0.95), {"preserve_recent_messages": 1})
    )
    assert all(d.action == "keep" for d in result.decisions)
    assert reduction_ratio(result) == 0


class _MalformedAnswer:
    """Answer with the noul field but missing the canonical ``type`` — the
    guard in ``_noul_answer`` accepts only ``dict``-shaped answers with a
    valid finite ``noul``. The class below fakes a dict-like but is missing
    the ``type`` discriminator — the test confirms the parser still raises."""

    def __init__(self):
        self.noul = 0.5


class _MalformedResponse(JevResponse):
    """JevResponse-shaped (so the asker passes the type check) but with
    answers whose entries are not dict-shaped, tripping the noul parser."""

    def __init__(self):
        super().__init__(model=None, answers={"call_t1": _MalformedAnswer()}, usage=None)


class _BrokenAsker(JevAsker):
    """Returns a JevResponse whose answers are not valid dicts."""

    def ask(self, state, questions):
        return _MalformedResponse()


def test_compact_rejects_malformed_answers():
    with pytest.raises(ValueError, match="Invalid Jev answer"):
        _run(compact(transcript(), _BrokenAsker(), {"preserve_recent_messages": 1}))
