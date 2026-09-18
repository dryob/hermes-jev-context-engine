"""Port of fast-jev-compaction's ``src/state.ts`` (token estimation, tool-call
collection, staged state fitting). Behaviour is intentionally 1-1 with the
upstream TypeScript; any deviation would make us a different algorithm.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

from ._types import (
    CompactionState,
    FittedState,
    HistoryEntry,
    HistoryToolCall,
    Message,
    ResolvedCompactOptions,
    ToolCall,
    ToolResult,
)

STATE_CONTEXT = (
    "A coding assistant conversation is being compacted to free context. `history` is the whole "
    "conversation so far, oldest first; tool outputs are replaced by a short `result` note and long "
    "texts may be abridged. Each question asks whether one tool call, or the full output of that "
    "call, still needs to stay in the history verbatim. Whatever is not kept is deleted permanently, "
    "but the assistant can always re-run a tool or re-read a file."
)

# Successive caps on the serialised tool input included per call.
INPUT_CHARS: Tuple[int, int, int] = (1000, 200, 60)
TEXT_HEAD = 400
TEXT_TAIL = 150

_TOKEN_PIECES = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")
_WHITESPACE_RUN = re.compile(r"\s+")


def _to_jsonable(obj):
    """Recursive dataclass -> dict for ``json.dumps``.

    Mirrors TypeScript's ``JSON.stringify`` behaviour: ``undefined``/``None``
    fields are omitted, dataclasses become their field dict.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _to_jsonable(v) for k, v in obj.__dict__.items() if v is not None}
    return str(obj)


def estimate_tokens(text: str) -> int:
    """Estimate tokens without a tokenizer.

    A word costs one token per six letters, a digit half a token, any other
    symbol nine tenths. Calibrated against the usage Jev reports for real
    transcripts (lands 2-18% above the true count); a plain characters-per-
    token ratio undercounts JSON-heavy states by up to 40%.
    """
    tokens = 0.0
    for piece in _TOKEN_PIECES.findall(text):
        first = ord(piece[0])
        if 48 <= first <= 57:  # digit
            tokens += len(piece) / 2
        elif (65 <= first <= 90) or (97 <= first <= 122):  # letter
            tokens += 1 + (len(piece) - 1) // 6
        else:
            tokens += 0.9
    # Match upstream's ``Math.ceil`` exactly.
    if tokens == int(tokens):
        return int(tokens)
    return int(tokens) + 1


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: max(0, limit - 1)]}…"


def _abridge(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail + 40:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}"


def is_pinned(index: int, total: int, preserve_recent_messages: int) -> bool:
    """First message and the last ``preserve_recent_messages`` are pinned."""
    return index == 0 or index >= total - preserve_recent_messages


def collect_tool_calls(
    messages: Sequence[Message], preserve_recent_messages: int
) -> List[ToolCall]:
    """Pair every tool_use with its tool_result by ``tool_use_id``.

    Calls without a result are not candidates — there is nothing to drop yet.
    """
    results: Dict[str, Tuple[int, ToolResult]] = {}
    for index, message in enumerate(messages):
        for result in message.tool_results or []:
            results[result.tool_use_id] = (index, result)

    calls: List[ToolCall] = []
    total = len(messages)
    for call_index, message in enumerate(messages):
        for tool in message.tool_uses:
            found = results.get(tool.tool_use_id)
            if found is None:
                continue
            result_index, result = found
            calls.append(
                ToolCall(
                    id=f"t{len(calls) + 1}",
                    tool_use_id=tool.tool_use_id,
                    tool=tool.tool,
                    input=tool.input,
                    call_index=call_index,
                    result_index=result_index,
                    result_chars=len(result.text),
                    is_error=result.is_error,
                    pinned=is_pinned(call_index, total, preserve_recent_messages)
                    or is_pinned(result_index, total, preserve_recent_messages),
                )
            )
    return calls


def _input_text(input_obj: Dict[str, Any], limit: int) -> str:
    try:
        json_str = json.dumps(input_obj)
    except (TypeError, ValueError):
        json_str = "[unserializable input]"
    return truncate(json_str, limit)


def _result_note(call: ToolCall) -> str:
    return f"{'error' if call.is_error else 'ok'}, {call.result_chars} chars (omitted)"


def _compact_call(call: ToolCall) -> str:
    parts: List[str] = []
    for key, value in call.input.items():
        text = value if isinstance(value, str) else _input_text({key: value}, 200)
        parts.append(f"{key}={_WHITESPACE_RUN.sub(' ', text)}")
    input_summary = " ".join(parts)
    return (
        f"{call.id} {call.tool} {truncate(input_summary, INPUT_CHARS[2])} -> "
        f"{'error' if call.is_error else 'ok'} {call.result_chars}ch"
    )


def _foldable(entry: HistoryEntry) -> bool:
    return (
        len(entry.text) == 0
        and isinstance(entry.tool_calls, list)
        and len(entry.tool_calls) > 0
        and isinstance(entry.tool_calls[0], str)
    )


def _merge_call_runs(
    history: Sequence[HistoryEntry], pinned: Callable[[HistoryEntry], bool]
) -> List[HistoryEntry]:
    """Folds adjacent call-only entries into one entry each (run-length encoding).

    The envelope (role, ``i``, ``text``) is paid once per run; the per-call
    lines keep their ids. Pinned entries never fold.
    """
    merged: List[HistoryEntry] = []
    for entry in history:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and not pinned(previous)
            and not pinned(entry)
            and _foldable(previous)
            and _foldable(entry)
            and previous.role == entry.role
        ):
            # ``_foldable`` guarantees both are List[str] — cast keeps Pyright quiet.
            merged_calls: List[str] = list(previous.tool_calls or []) + list(entry.tool_calls or [])  # type: ignore[list-item]
            previous.tool_calls = merged_calls
            continue
        merged.append(
            HistoryEntry(
                i=entry.i,
                role=entry.role,
                text=entry.text,
                tool_calls=list(entry.tool_calls) if entry.tool_calls else None,
            )
        )
    return merged


def _calls_by_message(calls: Sequence[ToolCall]) -> Dict[int, List[ToolCall]]:
    by_message: Dict[int, List[ToolCall]] = {}
    for call in calls:
        by_message.setdefault(call.call_index, []).append(call)
    return by_message


def _history_entries(
    messages: Sequence[Message], calls: Sequence[ToolCall], input_chars: int
) -> List[HistoryEntry]:
    by_message = _calls_by_message(calls)
    entries: List[HistoryEntry] = []
    for i, message in enumerate(messages):
        tool_calls = [
            HistoryToolCall(
                id=call.id,
                tool=call.tool,
                input=_input_text(call.input, input_chars),
                result=_result_note(call),
            )
            for call in by_message.get(i, [])
        ]
        if not message.text.strip() and not tool_calls:
            continue
        entry = HistoryEntry(i=i, role=message.role, text=message.text)
        if tool_calls:
            entry.tool_calls = tool_calls
        entries.append(entry)
    return entries


def goal_from_messages(messages: Sequence[Message]) -> str:
    """Default goal: the last three user prompts (excluding tool-only messages)."""
    relevant = [
        m
        for m in messages
        if m.role == "user" and m.text.strip() and not (m.tool_results or [])
    ]
    return "\n".join(truncate(m.text, 500) for m in relevant[-3:])


def fit_state(
    messages: Sequence[Message],
    calls: Sequence[ToolCall],
    options: ResolvedCompactOptions,
) -> FittedState:
    """Build the Jev state and shrink it in stages until it fits ``max_state_tokens``.

    Stages, in order: ``full`` -> ``inputs<=200`` -> ``inputs<=60`` ->
    ``texts abridged`` -> ``old messages collapsed`` -> ``old calls compacted`` ->
    ``old messages left out`` -> ``old calls merged``. Throws when even the last
    stage is too big — the engine catches that and falls back.
    """
    goal = options.goal or goal_from_messages(messages)

    def state_of(history: List[HistoryEntry]) -> CompactionState:
        return CompactionState(context=STATE_CONTEXT, goal=goal, history=history)

    def entry_tokens(entry: HistoryEntry) -> int:
        return estimate_tokens(json.dumps(_to_jsonable(entry), ensure_ascii=False)) + 1

    base_tokens = estimate_tokens(json.dumps(_to_jsonable(state_of([])), ensure_ascii=False))

    def fitted(history: List[HistoryEntry], tokens: int, stage: str) -> FittedState:
        return FittedState(state=state_of(history), tokens=tokens, stage=stage)

    history: List[HistoryEntry] = []
    per_entry: List[int] = []
    tokens = 0

    def rebuild(input_chars: int) -> None:
        nonlocal history, per_entry, tokens
        history = _history_entries(messages, calls, input_chars)
        per_entry = [entry_tokens(e) for e in history]
        tokens = base_tokens + sum(per_entry)

    def fits() -> bool:
        return tokens <= options.max_state_tokens

    def shrink(index: int, change: Callable[[HistoryEntry], None]) -> None:
        nonlocal tokens
        entry = history[index]
        if entry is None:
            return
        change(entry)
        now = entry_tokens(entry)
        tokens += now - (per_entry[index] if index < len(per_entry) else 0)
        per_entry[index] = now

    rebuild(INPUT_CHARS[0])
    if fits():
        return fitted(history, tokens, "full")

    for limit in INPUT_CHARS[1:]:
        rebuild(limit)
        if fits():
            return fitted(history, tokens, f"inputs<={limit}")

    def pinned_predicate(entry: HistoryEntry) -> bool:
        return is_pinned(entry.i, len(messages), options.preserve_recent_messages)

    indices = list(range(len(history)))
    order = [i for i in indices if not pinned_predicate(history[i])] + [
        i for i in indices if pinned_predicate(history[i])
    ]

    for index in order:
        entry = history[index]
        if len(entry.text) <= TEXT_HEAD + TEXT_TAIL + 40:
            continue
        shrink(
            index,
            lambda e, i=index: setattr(e, "text", _abridge(e.text, TEXT_HEAD, TEXT_TAIL)),
        )
        if fits():
            return fitted(history, tokens, "texts abridged")

    for index in order:
        entry = history[index]
        if pinned_predicate(entry) or not entry.text:
            continue
        original = messages[entry.i].text if entry.i < len(messages) else entry.text
        original_len = len(original)
        shrink(
            index,
            lambda e, n=original_len: setattr(e, "text", f"[... {n} chars omitted ...]"),
        )
        if fits():
            return fitted(history, tokens, "old messages collapsed")

    by_message = _calls_by_message(calls)
    for index in order:
        entry = history[index]
        own = by_message.get(entry.i)
        if pinned_predicate(entry) or not own:
            continue
        shrink(
            index,
            lambda e, o=own: setattr(e, "tool_calls", [_compact_call(c) for c in o]),
        )
        if fits():
            return fitted(history, tokens, "old calls compacted")

    left: Set[int] = set()
    for index in order:
        entry = history[index]
        if pinned_predicate(entry) or entry.tool_calls:
            continue
        left.add(index)
        tokens -= per_entry[index]
        if fits():
            return fitted(
                [h for i, h in enumerate(history) if i not in left],
                tokens,
                "old messages left out",
            )

    history = _merge_call_runs(
        [h for i, h in enumerate(history) if i not in left], pinned_predicate
    )
    per_entry = [entry_tokens(e) for e in history]
    tokens = base_tokens + sum(per_entry)
    if fits():
        return fitted(history, tokens, "old calls merged")

    raise ValueError(
        f"history too large for Jev (~{tokens} tokens after truncation, "
        f"limit {options.max_state_tokens})"
    )
