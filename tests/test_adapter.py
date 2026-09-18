"""Tests for the OpenAI <-> internal message adapter.

Exercises both directions, including the pairing rules that protect against
orphan tool results.
"""

from __future__ import annotations

import pytest

from .conftest import FILE_A, FILE_B, Message, ToolUse, ToolResult, internal_to_openai, openai_to_internal, transcript


def _tool_call(call_id: str, name: str, args) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def test_openai_round_trip_preserves_pairing():
    openai = [
        {"role": "user", "content": "what is a?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("c1", "Read", '{"file_path": "src/a.ts"}'),
                _tool_call("c2", "Bash", '{"command": "ls"}'),
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": FILE_A},
        {"role": "tool", "tool_call_id": "c2", "content": "a.ts b.ts"},
        {"role": "assistant", "content": "a is module a"},
    ]
    internal = openai_to_internal(openai)
    # Each tool message becomes its own internal user message with a single
    # tool_result (upstream primitive pairs by tool_use_id).
    assert internal[0].role == "user" and internal[0].text == "what is a?"
    assert internal[1].role == "assistant"
    assert [u.tool_use_id for u in internal[1].tool_uses] == ["c1", "c2"]
    assert internal[2].role == "user" and internal[2].tool_results[0].tool_use_id == "c1"
    assert internal[3].role == "user" and internal[3].tool_results[0].tool_use_id == "c2"
    assert internal[4].role == "assistant" and internal[4].text == "a is module a"

    # Reverse: tool_calls must come back as one assistant message, and results
    # as separate tool messages with matching ids (one per call).
    back = internal_to_openai(internal)
    assert back[1]["tool_calls"][0]["id"] == "c1"
    assert back[1]["tool_calls"][1]["id"] == "c2"
    tool_ids = [m["tool_call_id"] for m in back if m["role"] == "tool"]
    assert sorted(tool_ids) == ["c1", "c2"]


def test_internal_round_trip_preserves_pairing():
    internal = transcript()
    back = internal_to_openai(internal)
    # Re-parse the round-tripped messages. OpenAI emits a separate ``tool``
    # message per tool result, so length differs; check structural invariants
    # instead: every call still pairs with a result carrying the same id, and
    # every assistant/user text survives intact.
    parsed = openai_to_internal(back)

    def collect_calls(msgs):
        return [u.tool_use_id for m in msgs for u in m.tool_uses]

    def collect_results(msgs):
        return [r.tool_use_id for m in msgs for r in (m.tool_results or [])]

    assert collect_calls(internal) == collect_calls(parsed)
    assert sorted(collect_results(internal)) == sorted(collect_results(parsed))

    # Every user/assistant text is preserved (or empty).
    original_texts = [(m.role, m.text) for m in internal]
    parsed_texts = [(m.role, m.text) for m in parsed if m.text]
    for (role, text) in original_texts:
        if text:
            assert (role, text) in parsed_texts


def test_orphan_result_is_dropped(caplog):
    openai = [
        {"role": "user", "content": "orphan result below"},
        {"role": "tool", "tool_call_id": "ghost", "content": "should be dropped"},
    ]
    with caplog.at_level("WARNING"):
        internal = openai_to_internal(openai)
    # Only the user prompt survives.
    assert len(internal) == 1
    assert internal[0].role == "user" and internal[0].text == "orphan result below"
    assert any("orphan tool result" in rec.message for rec in caplog.records)


def test_structured_content_is_flattened():
    openai = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "first part"},
                {"type": "text", "text": "second part"},
            ],
        }
    ]
    internal = openai_to_internal(openai)
    assert internal[0].text == "first part\nsecond part"


def test_multiple_calls_single_assistant_message():
    openai = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("c1", "Read", '{"file_path": "a.ts"}'),
                _tool_call("c2", "Read", '{"file_path": "b.ts"}'),
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": FILE_A},
        {"role": "tool", "tool_call_id": "c2", "content": FILE_B},
    ]
    internal = openai_to_internal(openai)
    # Both tool_calls land on the SAME assistant message (the call emits
    # both at once); the following tool messages pair back 1-1 to user
    # messages — one tool_result each.
    assert internal[0].role == "assistant"
    assert len(internal[0].tool_uses) == 2
    assert {u.tool_use_id for u in internal[0].tool_uses} == {"c1", "c2"}
    tool_results = [(m.tool_results[0].tool_use_id, m.tool_results[0].text)
                    for m in internal if m.tool_results]
    assert tool_results == [("c1", FILE_A), ("c2", FILE_B)]
