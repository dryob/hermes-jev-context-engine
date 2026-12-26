"""Lossless successful compression through the public engine entry point."""

from copy import deepcopy

from jev.engine import JevEngine

from .conftest import FakeJevAsker


def _call(call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "lookup",
            "arguments": f'{{\n  "item" : "{call_id}"  }}\n',
            "extra": {"format": "original"},
        },
        "provider_id": f"provider-{call_id}",
    }


def test_no_candidates_preserves_structured_messages_and_pinned_pair():
    messages = [
        {"role": "system", "content": "start"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe", "annotations": []},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ],
            "name": "example",
        },
        {"role": "assistant", "content": None, "tool_calls": [_call("pinned")]},
        {"role": "tool", "tool_call_id": "pinned", "content": None, "is_error": False},
        {"role": "assistant", "content": "done", "tool_calls": [], "metadata": {"n": 1}},
    ]
    original = deepcopy(messages)
    seen = []
    engine = JevEngine(asker=FakeJevAsker(0.0, seen))

    out = engine.compress(messages)

    assert engine.compression_count == 1
    assert seen == []
    assert messages == original
    assert out == original


def test_keep_all_preserves_original_call_and_result_fields():
    messages = [
        {"role": "user", "content": "look up"},
        {"role": "assistant", "tool_calls": [_call("a")], "reasoning_content": "plan"},
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": [{"type": "output_text", "text": "ok", "annotations": ["a"]}],
            "name": "lookup",
            "is_error": True,
            "metadata": {"attempt": 2},
        },
        {"role": "assistant", "content": None, "tool_calls": None},
    ]
    original = deepcopy(messages)
    seen = []
    engine = JevEngine(asker=FakeJevAsker(1.0, seen), config={"preserve_recent_messages": 0})

    out = engine.compress(messages)

    assert engine.compression_count == 1
    assert [request["question_names"] for request in seen] == [["call_t1", "result_t1"]]
    assert messages == original
    assert out == original


def test_partial_decisions_only_remove_selected_pair_and_truncate_long_result():
    calls = [_call(name) for name in ("drop", "keep", "long", "short")]
    head = "x" * 300
    messages = [
        {"role": "system", "content": "start"},
        {"role": "user", "content": [{"type": "text", "text": "compare"}], "name": "u"},
        {"role": "assistant", "content": None, "tool_calls": calls, "metadata": {"n": 2}},
        {"role": "tool", "tool_call_id": "drop", "content": "discard this"},
        {"role": "system", "content": "middle", "extra": [1]},
        {
            "role": "tool",
            "tool_call_id": "long",
            "content": [{"type": "text", "text": head + "discard" * 100}],
            "is_error": True,
            "metadata": {"status": "failed"},
        },
        {"role": "tool", "tool_call_id": "keep", "content": ["keep"], "name": "lookup"},
        {"role": "tool", "tool_call_id": "short", "content": ["short"], "error": False},
        {"role": "system", "content": "end"},
    ]
    original = deepcopy(messages)
    expected = deepcopy(messages)
    del expected[2]["tool_calls"][0]
    expected[5]["content"] = (
        head + "\n[fast-jev-compaction truncated 700 chars of this tool result (error); "
        "re-run the tool if needed]"
    )
    del expected[3]
    seen = []
    positive = {"call_t2", "result_t2", "call_t3", "call_t4"}
    engine = JevEngine(
        asker=FakeJevAsker(lambda name: name in positive, seen),
        config={"preserve_recent_messages": 0},
    )

    out = engine.compress(messages)

    assert engine.compression_count == 1
    assert {name for req in seen for name in req["question_names"]} == {
        f"{kind}_t{i}" for i in range(1, 5) for kind in ("call", "result")
    }
    assert messages == original
    assert out == expected


def test_dropping_last_call_keeps_assistant_content_and_excludes_orphans():
    messages = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "keep this", "extra": True}],
            "tool_calls": [_call("a")],
            "name": "example",
        },
        {"role": "tool", "tool_call_id": "a", "content": "removed"},
        {"role": "developer", "content": "between"},
        {"role": "assistant", "content": None, "tool_calls": [_call("b")]},
        {"role": "tool", "tool_call_id": "b", "content": "removed too"},
        {"role": "tool", "tool_call_id": "missing", "content": "orphan"},
        {"role": "system", "content": "end"},
    ]
    original = deepcopy(messages)
    engine = JevEngine(asker=FakeJevAsker(0.0), config={"preserve_recent_messages": 0})

    out = engine.compress(messages)

    assert engine.compression_count == 1
    assert messages == original
    expected_assistant = dict(original[1])
    del expected_assistant["tool_calls"]
    assert out == [original[0], expected_assistant, original[3], original[7]]


def test_dropping_the_only_call_keeps_nontext_parts_without_any_tool_result():
    messages = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": "about:blank"}}],
            "tool_calls": [_call("a")],
            "metadata": {"n": 1},
        },
        {"role": "tool", "tool_call_id": "a", "content": "discard"},
        {"role": "system", "content": "end"},
    ]
    original = deepcopy(messages)
    engine = JevEngine(asker=FakeJevAsker(0.0), config={"preserve_recent_messages": 0})
    out = engine.compress(messages)
    assert engine.compression_count == 1
    assert messages == original
    expected = dict(original[1])
    del expected["tool_calls"]
    assert out == [original[0], expected, original[3]]
