"""Shared fixtures for the jev engine tests.

Tests are intentionally hermetic: no network, no paid API, no Hermes tree on
PYTHONPATH. We mirror upstream's ``tests/`` shape so each ported primitive has
a matching test that exercises the same behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the in-tree package importable without an install step.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jev._types import (  # noqa: E402
    CallAnswer,
    JevAsker,
    JevQuestion,
    JevQuestions,
    JevResponse,
    JevState,
    Message,
    NoulQuestion,
    ToolCall,
    ToolResult,
    ToolUse,
)
from jev.adapter import emit_compacted, internal_to_openai, openai_to_internal  # noqa: E402
from jev.compact import (  # noqa: E402
    apply_decisions,
    batch_calls,
    decide_call,
    questions_for,
    resolve_options,
)
from jev.engine import JevEngine, _fallback_trim  # noqa: E402
from jev.request import JevHttpClient, build_jev_request, parse_jev_response  # noqa: E402
from jev.state import (  # noqa: E402
    INPUT_CHARS,
    collect_tool_calls,
    estimate_tokens,
    fit_state,
    goal_from_messages,
    is_pinned,
)


__all__ = [
    "CallAnswer",
    "INPUT_CHARS",
    "JevAsker",
    "JevEngine",
    "JevHttpClient",
    "JevQuestion",
    "JevQuestions",
    "JevResponse",
    "JevState",
    "Message",
    "NoulQuestion",
    "ToolCall",
    "ToolResult",
    "ToolUse",
    "_fallback_trim",
    "apply_decisions",
    "batch_calls",
    "build_jev_request",
    "collect_tool_calls",
    "decide_call",
    "emit_compacted",
    "estimate_tokens",
    "fit_state",
    "goal_from_messages",
    "internal_to_openai",
    "is_pinned",
    "openai_to_internal",
    "parse_jev_response",
    "pytest",
    "questions_for",
    "resolve_options",
]


# ---- Synthetic transcript helpers -------------------------------------------


FILE_A = "export const a = 1;\n" * 50
FILE_B = "export const b = 2;\n" * 50


def _msg(role: str, text: str, **extra) -> Message:
    kwargs = {"tool_uses": []}
    kwargs.update(extra)
    return Message(role=role, text=text, **kwargs)  # type: ignore[arg-type]


def _call(call_id: str, tool: str, input: dict, text: str = "") -> Message:
    return _msg(
        "assistant",
        "",
        tool_uses=[ToolUse(tool_use_id=call_id, tool=tool, input=input, text=text)],
    )


def _result(call_id: str, text: str, is_error: bool = False) -> Message:
    return _msg(
        "user",
        "",
        tool_results=[ToolResult(tool_use_id=call_id, text=text, is_error=is_error)],
    )


def transcript() -> list[Message]:
    return [
        _msg("user", "Never edit anything under src/generated. Fix the failing test."),
        _call("tool-1", "Read", {"file_path": "src/a.ts"}, FILE_A),
        _result("tool-1", FILE_A),
        _msg("assistant", "a.ts looks fine; checking b.ts"),
        _call("tool-2", "Read", {"file_path": "src/b.ts"}, FILE_B),
        _result("tool-2", FILE_B),
        _call("tool-3", "Bash", {"command": "npm test"}, "FAIL b.test.ts"),
        _result("tool-3", "FAIL b.test.ts: expected 2 to be 3", is_error=True),
        _msg("assistant", "The failure is in b.test.ts; fixing now."),
        _msg("user", "go ahead"),
    ]


# ---- Fake asker -------------------------------------------------------------


class _NoulAnswerShim(dict):
    """Tiny stand-in: a dict so the parser's ``isinstance(answer, dict)``
    check passes, with the noul field set the same way the real ``NoulAnswer``
    dataclass would expose it."""

    def __init__(self, noul: float):
        super().__init__(noul=noul, type="noul")


class FakeJevAsker(JevAsker):
    """Returns a fixed noul value for every question, captures each request."""

    def __init__(self, value, seen: list | None = None):
        self._value = value
        self._seen = seen if seen is not None else []

    def ask(self, state: JevState, questions: JevQuestions) -> JevResponse:
        self._seen.append({"state": state, "question_names": sorted(questions.keys())})
        answers = {name: _NoulAnswerShim(self._noul_for(name)) for name in questions}
        return JevResponse(model="fake-jev-latest", answers=answers)  # type: ignore[arg-type]

    def _noul_for(self, name: str) -> float:
        if callable(self._value):
            return float(self._value(name))
        return float(self._value)


# ---- Pytest plugin: async support without pytest-asyncio --------------------


def pytest_collectstart(collector):
    """Make the test session async-aware without pytest-asyncio."""
