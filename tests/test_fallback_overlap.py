"""Regression tests for overlapping protection in the local fallback."""

from copy import deepcopy

import pytest

from jev.engine import JevEngine, _fallback_trim


@pytest.mark.parametrize(
    "size, first, last",
    [
        (0, 3, 6),
        (1, 3, 6),
        (2, 3, 6),
        (7, 3, 6),  # Partial overlap
        (9, 3, 6),  # Exact seam
        (10, 3, 6),  # One unprotected message
        (4, 0, 2),
        (4, 2, 0),
        (4, 0, 0),
    ],
)
def test_fallback_preserves_each_position_once(size, first, last):
    messages = [{"role": "user", "content": f"message {i}"} for i in range(size)]
    original = deepcopy(messages)

    once = _fallback_trim(messages, first, last, truncate_head_chars=300)
    assert once == original
    assert messages == original

    twice = _fallback_trim(once, first, last, truncate_head_chars=300)
    assert twice == original
    assert once == original


def test_repeated_engine_fallback_keeps_tool_pairs_in_order(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    engine = JevEngine()
    messages = []
    for call_id in ("call-a", "call-b"):
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": "echo", "arguments": "{}"},
        }
        messages.extend([
            {"role": "user", "content": "Repeat"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call_id, "content": call_id * 200},
            {"role": "assistant", "content": "Done"},
        ])
    original = deepcopy(messages)

    # The first result is in both the first three and the last six messages.
    once = engine.compress(messages)
    call_ids = [c["id"] for m in once for c in m.get("tool_calls", [])]
    result_ids = [m["tool_call_id"] for m in once if m["role"] == "tool"]
    assert call_ids == result_ids == ["call-a", "call-b"]
    assert once == original
    assert messages == original

    twice = engine.compress(once)
    assert twice == original
    assert once == original
