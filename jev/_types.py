"""Internal types and helpers shared by the upstream-style primitives.

These mirror ``fast-jev-compaction``'s ``src/types.ts`` faithfully. The Hermes
``ContextEngine`` subclass lives in ``engine.py`` and consumes these via the
adapter in ``adapter.py`` (which translates the OpenAI-format messages Hermes
passes to ``compress()`` into this internal shape and back).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Dict, List, Literal, Optional, Tuple, Union

# -- Roles and message shape (internal) ----------------------------------------


Role = Literal["user", "assistant"]


@dataclass
class ToolUse:
    """A tool_use block attached to an assistant message.

    Mirrors Claude Code's shape: the engine never reads ``text``/``isError``
    itself — they describe the *outcome* if the transcript has already attached
    them, but our adapter fills in ``text`` from the paired tool result.
    """

    tool_use_id: str
    tool: str
    input: Dict[str, Any]
    text: str = ""
    is_error: bool = False


@dataclass
class ToolResult:
    """A tool_result block attached to a user message."""

    tool_use_id: str
    text: str
    is_error: bool = False


@dataclass
class Message:
    """One internal transcript message — Claude Code's subset."""

    role: Role
    text: str
    tool_uses: List[ToolUse] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)


# -- Tool-call pairing ---------------------------------------------------------


@dataclass
class ToolCall:
    """A tool call paired with its result by ``tool_use_id``."""

    id: str  # short id used in Jev state and question names: ``t1``, ``t2`` …
    tool_use_id: str
    tool: str
    input: Dict[str, Any]
    call_index: int  # message index holding the tool_use block
    result_index: int  # message index holding the tool_result block
    result_chars: int
    is_error: bool
    pinned: bool  # in the first or the newest preserved messages


@dataclass
class CallAnswer:
    keep_call: float  # P(call still matters)
    keep_result: float  # P(full result still needs to stay verbatim)


CallAction = Literal["keep", "drop_result", "drop_call"]
CallReason = Literal["pinned", "kept", "result_dropped", "call_dropped"]


@dataclass
class CallDecision:
    id: str
    tool: str
    keep_call: float
    keep_result: float
    action: CallAction
    reason: CallReason


# -- State, options, result ---------------------------------------------------


@dataclass
class HistoryToolCall:
    id: str
    tool: str
    input: str  # JSON string
    result: str  # short note, e.g. "ok, 4213 chars (omitted)"


@dataclass
class HistoryEntry:
    i: int  # original message index
    role: Role
    text: str
    # Either structured per-call, or one compact line per call once the state
    # has to shrink — same union as the upstream.
    tool_calls: Optional[Union[List[HistoryToolCall], List[str]]] = None


@dataclass
class CompactionState:
    context: str
    goal: str
    history: List[HistoryEntry]


@dataclass
class FittedState:
    state: CompactionState
    tokens: int
    stage: str  # which fitting stage produced the state, for diagnostics


@dataclass
class ResolvedCompactOptions:
    goal: str
    keep_threshold: float
    preserve_recent_messages: int
    max_state_tokens: int
    max_request_tokens: int
    truncate_head_chars: int


@dataclass
class CompactStats:
    messages_before: int
    messages_after: int
    chars_before: int
    chars_after: int
    calls: int
    kept: int
    results_dropped: int
    calls_dropped: int
    pinned: int
    state_tokens: int
    state_stage: str  # '' when no request was made
    requests: int
    ms: int


@dataclass
class CompactResult:
    messages: List[Message]
    decisions: List[CallDecision]
    stats: CompactStats
    # Original input index for each kept ``messages[i]``. The adapter uses
    # this to splice system / unknown-role messages back in at the right
    # position when re-emitting OpenAI-format output. Empty list when the
    # caller did not provide an input mapping.
    input_idx_map: List[int] = field(default_factory=list)


# -- Jev questions / answers / asker ------------------------------------------


@dataclass
class NoulQuestion:
    type: Literal["noul"] = "noul"
    instructions: str = ""


@dataclass
class ChoiceQuestion:
    type: Literal["choice"] = "choice"
    instructions: str = ""
    criteria: Dict[str, Optional[str]] = field(default_factory=dict)


@dataclass
class ScoreQuestion:
    type: Literal["score"] = "score"
    instructions: str = ""
    criteria: List[str] = field(default_factory=list)


JevQuestion = Union[NoulQuestion, ChoiceQuestion, ScoreQuestion]
JevQuestions = Dict[str, JevQuestion]
JevState = Any  # anything JSON-serialisable; Jev accepts str | object


@dataclass
class NoulAnswer:
    noul: float
    type: Optional[str] = None


@dataclass
class ChoiceAnswer:
    choice: str
    confidence: float
    probabilities: Dict[str, float]
    type: Optional[str] = None


@dataclass
class ScoreAnswer:
    score: int
    confidence: float
    probabilities: Dict[str, float]
    type: Optional[str] = None


JevAnswer = Union[NoulAnswer, ChoiceAnswer, ScoreAnswer]


@dataclass
class JevResponse:
    model: Optional[str] = None
    answers: Dict[str, JevAnswer] = field(default_factory=dict)
    usage: Optional[Dict[str, Any]] = None


class JevAsker:
    """Anything that can answer Jev questions — HTTP client or a test fake."""

    def ask(
        self, state: JevState, questions: JevQuestions
    ) -> "Union[JevResponse, Awaitable[JevResponse]]":
        raise NotImplementedError
