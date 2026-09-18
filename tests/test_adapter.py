"""Tests for the OpenAI <-> internal message adapter.

Exercises both directions, including the pairing rules that protect against
orphan tool results, and the cache-/alternation-safety invariants:

* system messages pass through untouched (never re-role as ``user``)
* tool carriers don't emit a synthetic ``{"role": "user"}`` between
  an assistant message and its tool result
* round-trip identity: a transcript with no compaction yields an output
  whose role sequence equals the input
"""

from __future__ import annotations

import pytest

from .conftest import FILE_A, FILE_B, Message, ToolUse, ToolResult, internal_to_openai, openai_to_internal, transcript


def _to_internal(openai):
    """Unpack the ``openai_to_internal`` 3-tuple.

    Most tests only care about the internal list; a helper keeps the
    individual call sites tidy.
    """
    internal, _idx_map, _pass_through = openai_to_internal(openai)
    return internal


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
    internal = _to_internal(openai)
    # Each tool message becomes its own internal user message with a single
    # tool_result (upstream primitive pairs by tool_use_id).
    assert internal[0].role == "user" and internal[0].text == "what is a?"
    assert internal[1].role == "assistant"
    assert [u.tool_use_id for u in internal[1].tool_uses] == ["c1", "c2"]
    assert internal[2].role == "user" and internal[2].tool_results[0].tool_use_id == "c1"
    assert internal[3].role == "user" and internal[3].tool_results[0].tool_use_id == "c2"
    assert internal[4].role == "assistant" and internal[4].text == "a is module a"

    # Reverse: tool_calls must come back as one assistant message, and results
    # as separate tool messages with matching ids (one per call). NO spurious
    # ``role: "user"`` between assistant and its tool results.
    back = internal_to_openai(internal)
    assert back[1]["tool_calls"][0]["id"] == "c1"
    assert back[1]["tool_calls"][1]["id"] == "c2"
    # Adjacency: tool message right after its assistant call, no user.
    assert back[1]["role"] == "assistant"
    assert back[2]["role"] == "tool"
    assert back[3]["role"] == "tool"
    assert back[4]["role"] == "assistant"
    tool_ids = [m["tool_call_id"] for m in back if m["role"] == "tool"]
    assert sorted(tool_ids) == ["c1", "c2"]


def test_internal_round_trip_preserves_pairing():
    internal = transcript()
    back = internal_to_openai(internal)
    # Re-parse the round-tripped messages. OpenAI emits a separate ``tool``
    # message per tool result, so length differs; check structural invariants
    # instead: every call still pairs with a result carrying the same id, and
    # every assistant/user text survives intact.
    parsed = _to_internal(back)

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
        internal = _to_internal(openai)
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
    internal = _to_internal(openai)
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
    internal = _to_internal(openai)
    # Both tool_calls land on the SAME assistant message (the call emits
    # both at once); the following tool messages pair back 1-1 to user
    # messages — one tool_result each.
    assert internal[0].role == "assistant"
    assert len(internal[0].tool_uses) == 2
    assert {u.tool_use_id for u in internal[0].tool_uses} == {"c1", "c2"}
    tool_results = [(m.tool_results[0].tool_use_id, m.tool_results[0].text)
                    for m in internal if m.tool_results]
    assert tool_results == [("c1", FILE_A), ("c2", FILE_B)]


# ---- Cache- and alternation-safety invariants -----------------------------


def test_system_message_is_passed_through_not_re_role():
    """The adapter must NOT convert ``role: "system"`` into ``role: "user"``.

    Per Hermes' AGENTS.md, the system prompt is byte-stable for the life of
    a conversation. Rewriting it as a user turn would invalidate the
    provider's prompt-cache prefix and (in this case) silently rewrite the
    first user-visible turn into something the agent never authored.
    """
    system_msg = {"role": "system", "content": "You are a helpful assistant."}
    internal, _idx_map, pass_through = openai_to_internal([system_msg])
    # Internal transcript has NO entries for system (it's not a compaction
    # candidate).
    assert internal == []
    # Pass-through carries the original raw dict, byte-identical.
    assert len(pass_through) == 1
    assert pass_through[0][0] == 0  # input index
    assert pass_through[0][1] == system_msg


def test_round_trip_preserves_role_sequence():
    """For a transcript with no compaction applied, ``internal_to_openai``
    on an ``openai_to_internal`` output must return the same role sequence
    as the input — including system messages at the front and tool messages
    without spurious user carriers in between.
    """
    from jev.adapter import emit_compacted

    openai = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Investigate the failing browser test."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("c1", "Bash", '{"command": "ls"}')],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "a.ts b.ts"},
        {"role": "assistant", "content": "checked, both fine"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("c2", "Bash", '{"command": "npm test"}')],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "FAIL: expected 2 to be 3"},
        {"role": "user", "content": "So what is the root cause?"},
    ]
    internal, idx_map, pass_through = openai_to_internal(openai)
    # No compaction: pretend every kept message survives with same identity.
    out = emit_compacted(internal, idx_map, pass_through, total_input_size=len(openai))
    out_roles = [m["role"] for m in out]
    in_roles = [m["role"] for m in openai]
    assert out_roles == in_roles, (out_roles, in_roles)


def test_no_synthetic_user_between_assistant_and_tool():
    """``internal_to_openai`` must NEVER emit a ``role: "user"`` row whose
    only purpose is to carry tool results. That would inject a synthetic
    user message between the assistant call and its tool result, breaking
    strict role alternation.

    This is the regression test for the second half of the adapter bug:
    user messages with empty text and tool_results used to emit both a
    ``role: "user"`` entry AND the tool entries; only the tool entries
    should be emitted.
    """
    # Build a transcript like openai_to_internal would produce: a tool
    # carrier is an internal user message with empty text + tool_results.
    carrier = Message(
        role="user",
        text="",
        tool_uses=[],
        tool_results=[ToolResult(tool_use_id="c1", text="hello", is_error=False)],
    )
    internal = [
        Message(role="user", text="do something"),
        Message(
            role="assistant",
            text="",
            tool_uses=[ToolUse(tool_use_id="c1", tool="Bash", input={"cmd": "ls"})],
            tool_results=[],
        ),
        carrier,
    ]
    out = internal_to_openai(internal)
    roles = [m["role"] for m in out]
    # Expect: user, assistant, tool — NO ``user`` row for the carrier.
    assert roles == ["user", "assistant", "tool"], roles
    # Adjacency check: assistant is immediately followed by tool, no user.
    for i, m in enumerate(out):
        if m["role"] == "assistant":
            assert i + 1 < len(out)
            assert out[i + 1]["role"] == "tool", (
                f"role-alternation violation at index {i}: assistant followed by {out[i + 1]['role']!r}"
            )


def test_system_message_round_trips_byte_identical():
    """``emit_compacted`` re-emits the original system message object —
    same dict, same content — never re-roles it.

    Combined with ``openai_to_internal`` passing system to ``pass_through``
    rather than the internal list, this is what protects the byte-stable
    system-prompt invariant.
    """
    from jev.adapter import emit_compacted

    system_msg = {"role": "system", "content": "You are a helpful assistant."}
    user_msg = {"role": "user", "content": "hi"}
    internal, idx_map, pass_through = openai_to_internal([system_msg, user_msg])
    out = emit_compacted(internal, idx_map, pass_through, total_input_size=2)
    assert len(out) == 2
    # The system message object is preserved byte-identical (not a copy with
    # role rewritten to user). We check by content equality + role — this is
    # the surface contract callers rely on.
    assert out[0] == system_msg
    assert out[0]["role"] == "system"
    assert out[1] == user_msg
    assert out[1]["role"] == "user"


def test_unknown_role_is_passed_through_not_rewritten_as_user():
    """The adapter must NOT fold unknown roles into ``role: "user"``.

    The Hermes turn loop only emits user/assistant/tool/system rows, so an
    unknown role arriving here is an upstream change worth surfacing. The
    old code silently re-roled it as ``user``, which would (a) break the
    role-alternation invariant and (b) hide the bug upstream.
    """
    weird = {"role": "developer", "content": "you are a developer"}
    internal, _idx, pass_through = openai_to_internal([weird])
    assert internal == []
    assert len(pass_through) == 1
    assert pass_through[0][1] == weird


def test_adapter_never_synthesizes_a_user_message():
    """Comprehensive guard: across every supported input shape, the adapter
    must NEVER emit a ``role: "user"`` message that wasn't in the input.

    The only legitimate ``role: "user"`` outputs are the ones whose
    ``content`` came from a real user turn in the input — not the empty
    carriers the old adapter used to inject between assistant and tool.
    """
    from jev.adapter import emit_compacted

    openai = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("c1", "Bash", '{"cmd": "x"}')],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "assistant", "content": "ack"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("c2", "Bash", '{"cmd": "y"}')],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "done"},
        {"role": "user", "content": "u2"},
    ]
    internal, idx_map, pass_through = openai_to_internal(openai)
    out = emit_compacted(internal, idx_map, pass_through, total_input_size=len(openai))

    # Identify which output roles are ``user``.
    user_out_indices = [i for i, m in enumerate(out) if m["role"] == "user"]
    user_out_contents = [out[i].get("content", "") for i in user_out_indices]
    # The only ``user`` contents we ever produced are the ones that came in.
    expected_user_contents = [m["content"] for m in openai if m["role"] == "user"]
    assert user_out_contents == expected_user_contents
    # And none of them sit between an assistant and a tool.
    for i, m in enumerate(out):
        if m["role"] == "tool" and i > 0 and out[i - 1]["role"] == "assistant":
            # OK: assistant -> tool adjacency preserved.
            pass
        if m["role"] == "user" and i > 0 and out[i - 1]["role"] == "assistant":
            pytest.fail(
                f"synthetic user between assistant and its tool result at output index {i}: {out[i - 1]!r} -> {m!r}"
            )