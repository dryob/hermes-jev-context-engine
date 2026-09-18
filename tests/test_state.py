"""Tests for the token estimator and option resolution.

Mirrors ``fast-jev-compaction/tests/fast-jev-compaction.test.ts``.
"""

from __future__ import annotations

import json

from .conftest import estimate_tokens, resolve_options


def test_options_default():
    assert resolve_options() == resolve_options(
        {
            "keep_threshold": 0.5,
            "preserve_recent_messages": 6,
            "max_state_tokens": 25_000,
            "max_request_tokens": 30_000,
            "truncate_head_chars": 300,
            "goal": "",
        }
    )


def test_options_ignore_non_finite():
    # NaN / non-numeric / negative inputs must collapse to defaults / 0.
    out = resolve_options(
        {
            "keep_threshold": float("nan"),
            "preserve_recent_messages": 2.7,
            "truncate_head_chars": -1.2,
        }
    )
    assert out.keep_threshold == 0.5
    assert out.preserve_recent_messages == 2
    assert out.truncate_head_chars == 0


def test_estimate_tokens_basic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") == 2
    # ``internationalization`` is 20 letters -> 1 + floor((20 - 1) / 6) = 4.
    assert estimate_tokens("internationalization") == 4
    # 8 digits -> 8 / 2 = 4.
    assert estimate_tokens("12345678") == 4


def test_estimate_tokens_json_never_undercounts_badly():
    payload = json.dumps(
        {"file_path": "/Users/x/src/a.ts", "old_string": "a = 1;", "n": 42}
    )
    # Upstream assertion: estimate_tokens(json) >= ceil(len(json) / 3).
    assert estimate_tokens(payload) >= (len(payload) + 2) // 3
