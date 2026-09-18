"""Port of fast-jev-compaction's ``src/compact.ts`` (decisions, batching, the
high-level ``compact`` driver). Behaviour is intentionally 1-1 with the
upstream TypeScript.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ._types import (
    CallAction,
    CallAnswer,
    CallDecision,
    CallReason,
    CompactResult,
    CompactStats,
    CompactionState,
    JevAsker,
    JevQuestion,
    JevQuestions,
    JevResponse,
    Message,
    NoulQuestion,
    ResolvedCompactOptions,
    ToolCall,
    ToolResult,
    ToolUse,
)
from .state import _to_jsonable, estimate_tokens

logger = logging.getLogger(__name__)


# Defaults inherited from upstream; overridable via config.yaml under
# ``context.jev.*`` (see engine.py).
DEFAULT_KEEP_THRESHOLD = 0.5
DEFAULT_PRESERVE_RECENT_MESSAGES = 6
DEFAULT_MAX_STATE_TOKENS = 25_000
DEFAULT_MAX_REQUEST_TOKENS = 30_000
DEFAULT_TRUNCATE_HEAD_CHARS = 300

# Tokens the request envelope (model, key names) adds around state and questions.
REQUEST_OVERHEAD_TOKENS = 20


def resolve_options(options: Optional[Mapping[str, Any]] = None) -> ResolvedCompactOptions:
    """Fill defaults; coerce numeric inputs to finite, sane values."""
    opts = dict(options or {})

    def finite(key: str, fallback: float) -> float:
        value = opts.get(key, fallback)
        if isinstance(value, bool):
            return fallback
        if isinstance(value, (int, float)) and value == value:  # NaN check
            return float(value)
        return fallback

    keep_threshold = finite("keep_threshold", DEFAULT_KEEP_THRESHOLD)
    preserve_recent = max(
        0, int(finite("preserve_recent_messages", DEFAULT_PRESERVE_RECENT_MESSAGES))
    )
    max_state = max(1, int(finite("max_state_tokens", DEFAULT_MAX_STATE_TOKENS)))
    max_request = max(1, int(finite("max_request_tokens", DEFAULT_MAX_REQUEST_TOKENS)))
    truncate_head = max(0, int(finite("truncate_head_chars", DEFAULT_TRUNCATE_HEAD_CHARS)))

    goal_raw = opts.get("goal", "")
    goal = str(goal_raw) if goal_raw is not None else ""

    return ResolvedCompactOptions(
        goal=goal,
        keep_threshold=keep_threshold,
        preserve_recent_messages=preserve_recent,
        max_state_tokens=max_state,
        max_request_tokens=max_request,
        truncate_head_chars=truncate_head,
    )


def questions_for(call: ToolCall) -> JevQuestions:
    """Two ``noul`` questions per call: keep the call, keep its full result."""
    return {
        f"call_{call.id}": NoulQuestion(
            instructions=(
                f"Tool call {call.id} ({call.tool}) should stay in the history: "
                "knowing this call was made, with its input, still matters for "
                "what the assistant does next"
            )
        ),
        f"result_{call.id}": NoulQuestion(
            instructions=(
                f"The full output of tool call {call.id} ({call.tool}, "
                f"{call.result_chars} chars) should stay in the history verbatim: "
                "the assistant still needs its contents and re-running the tool "
                "would not do"
            )
        ),
    }


def batch_calls(
    calls: Sequence[ToolCall],
    state_tokens: int,
    options: ResolvedCompactOptions,
) -> List[List[ToolCall]]:
    """Split candidate calls into batches whose questions fit one request."""
    budget = options.max_request_tokens - state_tokens - REQUEST_OVERHEAD_TOKENS
    batches: List[List[ToolCall]] = []
    current: List[ToolCall] = []
    current_tokens = 0
    for call in calls:
        tokens = estimate_tokens(json.dumps(_to_jsonable(questions_for(call)), ensure_ascii=False))
        if current and current_tokens + tokens > budget:
            batches.append(current)
            current = []
            current_tokens = 0
        if not current and tokens > budget:
            raise ValueError(
                f"state leaves no room for questions (~{state_tokens} of "
                f"{options.max_request_tokens} tokens)"
            )
        current.append(call)
        current_tokens += tokens
    if current:
        batches.append(current)
    return batches


def decide_call(
    call: ToolCall,
    answer: CallAnswer,
    options: ResolvedCompactOptions,
) -> CallDecision:
    """Three branches: pinned -> keep; result kept -> keep; call kept -> drop_result; else drop_call."""
    base: CallDecision = CallDecision(
        id=call.id,
        tool=call.tool,
        keep_call=answer.keep_call,
        keep_result=answer.keep_result,
        action="keep",
        reason="kept",
    )
    if call.pinned:
        base.action = "keep"
        base.reason = "pinned"
        return base
    if answer.keep_result >= options.keep_threshold:
        base.action = "keep"
        base.reason = "kept"
        return base
    if answer.keep_call >= options.keep_threshold:
        base.action = "drop_result"
        base.reason = "result_dropped"
        return base
    base.action = "drop_call"
    base.reason = "call_dropped"
    return base


def _truncated_result_text(text: str, is_error: bool, head_chars: int) -> str:
    """Build the placeholder a dropped result / truncated call output is replaced with.

    Used for both the ``tool_use.text`` field (when its result was dropped but
    the call itself was kept) and the ``tool_result.text`` field — the
    upstream primitive uses one string for both so the caller can grep them
    with the same pattern.
    """
    if len(text) <= head_chars + 120:
        return text
    head = f"{text[:head_chars]}\n" if head_chars > 0 else ""
    error_note = " (error)" if is_error else ""
    return (
        f"{head}[fast-jev-compaction truncated {len(text) - head_chars} chars "
        f"of this tool result{error_note}; re-run the tool if needed]"
    )


def _noul_answer(response: JevResponse, name: str) -> float:
    """Pull the noul probability for one question; raise on malformed answers."""
    answer = response.answers.get(name)
    if not answer or not isinstance(answer, dict):
        raise ValueError(f"Invalid Jev answer for {name}")
    noul = answer.get("noul")
    if not isinstance(noul, (int, float)) or noul != noul:  # NaN check
        raise ValueError(f"Invalid Jev answer for {name}")
    return float(noul)


async def _ask_batch(
    asker: JevAsker,
    state: CompactionState,
    batch: Sequence[ToolCall],
) -> Dict[str, CallAnswer]:
    """Send one batch of questions and parse the answers.

    ``asker.ask`` may be sync or async; this helper normalises both.
    """
    questions: JevQuestions = {}
    for call in batch:
        questions.update(questions_for(call))
    raw = asker.ask(state, questions)
    if hasattr(raw, "__await__"):
        response: JevResponse = await raw  # type: ignore[misc]
    elif isinstance(raw, JevResponse):
        response = raw
    else:
        raise TypeError(f"asker.ask returned unsupported type: {type(raw).__name__}")
    return {
        call.id: CallAnswer(
            keep_call=_noul_answer(response, f"call_{call.id}"),
            keep_result=_noul_answer(response, f"result_{call.id}"),
        )
        for call in batch
    }


def apply_decisions(
    messages: Sequence[Message],
    decisions: Sequence[CallDecision],
    calls: Sequence[ToolCall],
    head_chars: int,
    input_idx_map: Optional[Sequence[int]] = None,
) -> Tuple[List[Message], List[int]]:
    """Rebuild the conversation from the decisions.

    A dropped call disappears together with its result; a dropped result keeps
    a bounded head and a note. Messages that lose all their content are
    removed; untouched messages are returned as the same objects they came in.

    Returns ``(kept, kept_input_idx_map)``. ``kept_input_idx_map[i]`` is the
    original input index that ``kept[i]`` came from, useful for splicing
    system / pass-through messages back into the OpenAI-format output. The
    map is empty when ``input_idx_map`` is not supplied.
    """
    by_id = {call.id: call for call in calls}
    actions: Dict[str, CallAction] = {}
    for decision in decisions:
        call = by_id.get(decision.id)
        if call and decision.action != "keep":
            actions[call.tool_use_id] = decision.action

    kept: List[Message] = []
    kept_idx_map: List[int] = []
    # Pre-build a lookup so we can resolve ``message`` -> input idx in O(1).
    # ``input_idx_map`` is parallel to ``messages`` when supplied; otherwise
    # we leave ``kept_idx_map`` empty and the caller knows to splice without
    # a map.
    if input_idx_map is not None:
        msg_to_idx = {id(m): idx for m, idx in zip(messages, input_idx_map)}
    else:
        msg_to_idx = {}

    def _idx(msg: Message) -> int:
        return msg_to_idx.get(id(msg), -1)

    for message in messages:
        touched = any(tool.tool_use_id in actions for tool in message.tool_uses) or any(
            result.tool_use_id in actions for result in (message.tool_results or [])
        )
        if not touched:
            kept.append(message)
            if input_idx_map is not None:
                kept_idx_map.append(_idx(message))
            continue

        tool_uses: List[ToolUse] = []
        for tool in message.tool_uses:
            action = actions.get(tool.tool_use_id)
            if action == "drop_call":
                continue
            if action == "drop_result":
                new_text = _truncated_result_text(tool.text or "", tool.is_error, head_chars)
                if new_text == (tool.text or ""):
                    tool_uses.append(tool)
                else:
                    new_use = ToolUse(
                        tool_use_id=tool.tool_use_id,
                        tool=tool.tool,
                        input=tool.input,
                        text=new_text,
                    )
                    if tool.is_error:
                        new_use.is_error = True
                    tool_uses.append(new_use)
            else:
                tool_uses.append(tool)

        tool_results: List[ToolResult] = []
        for result in message.tool_results or []:
            action = actions.get(result.tool_use_id)
            if action == "drop_call":
                continue
            if action == "drop_result":
                new_text = _truncated_result_text(result.text, result.is_error, head_chars)
                if new_text == result.text:
                    tool_results.append(result)
                else:
                    new_result = ToolResult(
                        tool_use_id=result.tool_use_id,
                        text=new_text,
                        is_error=result.is_error,
                    )
                    tool_results.append(new_result)
            else:
                tool_results.append(result)

        # Fast path: if nothing on this message changed at all, return the
        # exact same object (object-identity matters — callers compare ``is``).
        unchanged_uses = all(
            new is orig for new, orig in zip(tool_uses, message.tool_uses)
        ) and len(tool_uses) == len(message.tool_uses)
        unchanged_results = all(
            new is orig
            for new, orig in zip(tool_results, message.tool_results or [])
        ) and len(tool_results) == len(message.tool_results or [])
        if unchanged_uses and unchanged_results:
            kept.append(message)
            if input_idx_map is not None:
                kept_idx_map.append(_idx(message))
            continue

        if not message.text.strip() and not tool_uses and not tool_results:
            continue

        rebuilt = Message(
            role=message.role,
            text=message.text,
            tool_uses=tool_uses,
            tool_results=tool_results,
        )
        kept.append(rebuilt)
        if input_idx_map is not None:
            kept_idx_map.append(_idx(message))

    return kept, kept_idx_map


def message_chars(message: Message) -> int:
    """Characters of text + tool input + tool output a message holds."""
    total = len(message.text)
    for tool in message.tool_uses:
        try:
            total += len(json.dumps(tool.input))
        except (TypeError, ValueError):
            total += 20
    for result in message.tool_results or []:
        total += len(result.text)
    return total


def reduction_ratio(result: CompactResult) -> float:
    if result.stats.chars_before == 0:
        return 0.0
    return (result.stats.chars_before - result.stats.chars_after) / result.stats.chars_before


def _count(decisions: Sequence[CallDecision], reason: CallReason) -> int:
    return sum(1 for d in decisions if d.reason == reason)


async def compact(
    messages: Sequence[Message],
    asker: JevAsker,
    options: Optional[Mapping[str, Any]] = None,
    input_idx_map: Optional[Sequence[int]] = None,
) -> CompactResult:
    """Compact a transcript by asking Jev about every non-pinned tool call.

    Throws when Jev fails or the history cannot be fitted — the caller decides
    whether to fall back (the engine always does).

    ``input_idx_map`` (optional) is parallel to ``messages``: it ``[i]`` is the
    original input index that ``messages[i]`` came from. When provided, the
    returned ``CompactResult.input_idx_map`` carries the same mapping for the
    kept messages, so the engine can splice system / pass-through rows back
    in at their original positions when re-emitting OpenAI format. Pass
    ``None`` for the simple "no splice" path (legacy callers, tests).
    """
    started = time.monotonic()
    resolved = resolve_options(options)
    calls = collect_tool_calls_inline(messages, resolved.preserve_recent_messages)
    candidates = [c for c in calls if not c.pinned]
    chars_before = sum(message_chars(m) for m in messages)

    fitted: Tuple[int, str] = (0, "")
    batches: List[List[ToolCall]] = []
    answers: Dict[str, CallAnswer] = {}
    if candidates:
        from .state import collect_tool_calls as _collect, fit_state as _fit

        # Recompute calls through the canonical helper; we already have them
        # but reusing ensures parity with the fitting pipeline.
        _ = _collect  # noqa: F841 — kept for parity / future callers
        state = _fit(messages, calls, resolved)
        fitted = (state.tokens, state.stage)
        batches = batch_calls(candidates, state.tokens, resolved)
        results = []
        for batch in batches:
            results.append(await _ask_batch(asker, state.state, batch))
        for mapping in results:
            answers.update(mapping)

    decisions = [
        decide_call(call, answers.get(call.id) or CallAnswer(keep_call=1.0, keep_result=1.0), resolved)
        for call in calls
    ]
    kept, kept_idx_map = apply_decisions(
        messages, decisions, calls, resolved.truncate_head_chars,
        input_idx_map=input_idx_map,
    )
    return CompactResult(
        messages=kept,
        decisions=decisions,
        stats=CompactStats(
            messages_before=len(messages),
            messages_after=len(kept),
            chars_before=chars_before,
            chars_after=sum(message_chars(m) for m in kept),
            calls=len(calls),
            kept=_count(decisions, "kept"),
            results_dropped=_count(decisions, "result_dropped"),
            calls_dropped=_count(decisions, "call_dropped"),
            pinned=_count(decisions, "pinned"),
            state_tokens=fitted[0],
            state_stage=fitted[1],
            requests=len(batches),
            ms=int((time.monotonic() - started) * 1000),
        ),
        input_idx_map=list(kept_idx_map),
    )


def collect_tool_calls_inline(
    messages: Sequence[Message], preserve_recent_messages: int
) -> List[ToolCall]:
    """Convenience wrapper around ``state.collect_tool_calls`` for the driver."""
    from .state import collect_tool_calls

    return collect_tool_calls(messages, preserve_recent_messages)
