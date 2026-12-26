"""Bidirectional adapter between Hermes OpenAI-format messages and the upstream
internal ``Message`` shape.

The upstream ``Message`` is Claude Code's subset: assistant messages carry
``toolUses`` (one per tool call in that turn), and the matching tool outputs
appear as ``toolResults`` on the *next* user message. Hermes' ``compress``
receives OpenAI-format messages: assistant messages carry ``tool_calls`` (each
with ``id``), and results arrive as separate ``{"role": "tool",
"tool_call_id": ...}`` messages. This module translates both ways.

A tool result must **never** survive without its call — that produces a
provider 400 — and ``adapter.py`` enforces that invariant on both directions.

Cache- and alternation-safety
----------------------------
Per ``~/.hermes/hermes-agent/AGENTS.md``:

* The system prompt is byte-stable for the life of a conversation. The adapter
  therefore never re-roles a ``system`` message into something else — they are
  stripped from the internal transcript (the engine is not allowed to mutate
  the system prompt) and re-emitted verbatim at their original input
  position via ``pass_through``.
* Strict role alternation: no two same-role messages in a row, and never a
  synthetic user message injected mid-loop. The adapter does NOT emit a
  ``role: "user"`` entry to "carry" tool results — a user message that exists
  only to hold ``tool_results`` is purely an internal carrier and produces
  ``role: "tool"`` entries directly.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._types import Message, Role, ToolResult, ToolUse

logger = logging.getLogger(__name__)


# Pass-through record: (original_input_index, raw_openai_dict). The engine
# splices these back into the output at the same positions they occupied in
# the input, byte-identical.
PassThrough = Tuple[int, Dict[str, Any]]


# ---- OpenAI -> internal ------------------------------------------------------


def _content_to_text(content: Any) -> str:
    """OpenAI ``content`` may be a string or a list of typed parts."""
    if content is None:
        # A call-only assistant has no text left if its last call is dropped.
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in ("text", "output_text"):
                    parts.append(str(part.get("text", "")))
                elif "text" in part:
                    parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def openai_to_internal(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Message], List[int], List[PassThrough]]:
    """Translate Hermes' OpenAI-format list into the upstream ``Message`` list.

    Returns ``(internal, input_idx_map, pass_through)``:

    * ``internal[i]`` — the i-th internal message (always ``role in
      {"user", "assistant"}``; tool-result carriers are user messages with
      ``tool_results`` and empty text).
    * ``input_idx_map[i]`` — the original input index that ``internal[i]``
      came from. Used by the engine to re-emit system / unknown messages
      at their original positions.
    * ``pass_through`` — list of ``(input_idx, raw_dict)`` for system and
      unknown-role messages that must be re-emitted verbatim. The engine
      splices these back into the output unchanged.

    Pairing rule: an assistant ``tool_calls[i].id`` is paired with the next
    ``{"role": "tool", "tool_call_id": ...}`` message whose ``tool_call_id``
    matches. Tool results that arrive *before* their call (malformed input) or
    whose call was already dropped are dropped with a warning, since leaving
    them in would orphan a result from its call (provider 400 risk).
    """
    out: List[Message] = []
    input_idx_map: List[int] = []
    pass_through: List[PassThrough] = []
    pending_call_ids: Dict[str, Dict[str, Any]] = {}

    for input_idx, raw in enumerate(messages):
        if not isinstance(raw, dict):
            continue
        role = raw.get("role")
        if role == "system":
            # The system prompt is byte-stable for the life of a conversation
            # (Hermes' AGENTS.md). The engine never sees the system prompt
            # via compress() — but if a transcript does carry one through, we
            # MUST preserve it verbatim. Strip from internal transcript and
            # remember to re-emit at the original input position.
            pass_through.append((input_idx, dict(raw)))
            continue
        if role == "user" or role == "assistant":
            text = _content_to_text(raw.get("content", ""))
            tool_uses: List[ToolUse] = []
            if role == "assistant":
                for tc in raw.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    call_id = tc.get("id")
                    if not call_id:
                        continue
                    fn = tc.get("function") or {}
                    tool_name = fn.get("name") or tc.get("name") or "tool"
                    raw_input = fn.get("arguments") or tc.get("arguments") or "{}"
                    try:
                        parsed_input = (
                            raw_input if isinstance(raw_input, dict) else json.loads(raw_input)
                        )
                    except (ValueError, TypeError):
                        parsed_input = {"raw": str(raw_input)}
                    tool_uses.append(
                        ToolUse(tool_use_id=call_id, tool=tool_name, input=parsed_input)
                    )
                    pending_call_ids[call_id] = {
                        "tool": tool_name,
                        "input": parsed_input,
                    }
            out.append(
                Message(
                    role=role,
                    text=text,
                    tool_uses=tool_uses,
                    tool_results=[],
                )
            )
            input_idx_map.append(input_idx)
            continue
        if role == "tool":
            call_id = raw.get("tool_call_id")
            if not call_id or call_id not in pending_call_ids:
                # Orphan result: either its call was already compacted out, or
                # the upstream transcript was malformed. Warn and drop — keeping
                # it would later produce a provider 400 (result without call).
                logger.warning(
                    "adapter: dropping orphan tool result (call_id=%r); call missing",
                    call_id,
                )
                continue
            info = pending_call_ids.pop(call_id)
            out.append(
                Message(
                    role="user",
                    text="",
                    tool_uses=[],
                    tool_results=[
                        ToolResult(
                            tool_use_id=call_id,
                            text=_content_to_text(raw.get("content", "")),
                            is_error=bool(raw.get("error") or raw.get("is_error")),
                        )
                    ],
                )
            )
            input_idx_map.append(input_idx)
            continue
        # Unknown role — pass through verbatim, never re-role. The Hermes
        # turn loop only emits user/assistant/tool/system rows; if something
        # else shows up we must NOT silently rewrite it as ``role: "user"``,
        # which would break strict role alternation and the system-prompt
        # caching invariant.
        pass_through.append((input_idx, dict(raw)))

    # Drain any calls that never got a result (e.g. truncated transcript):
    # leave them out of the internal list rather than synthesising empty
    # results — the upstream primitives ignore calls without results anyway.
    if pending_call_ids:
        logger.debug(
            "adapter: %d tool call(s) had no matching result; they are not candidates",
            len(pending_call_ids),
        )

    # Backfill the assistant message that emitted each ``pending_call_ids`` we
    # just emitted a result for: the engine pairs ``ToolUse`` to ``ToolResult``
    # by message index, so the assistant message with tool_uses must come
    # BEFORE the user message that holds the matching tool_results. The code
    # above already does this (assistant pushed first when iterated), but the
    # ordering check below is defensive.
    for idx, msg in enumerate(out):
        if msg.tool_results:
            call_ids = {r.tool_use_id for r in msg.tool_results}
            if idx == 0:
                continue
            for prev in out[:idx]:
                if any(u.tool_use_id in call_ids for u in prev.tool_uses):
                    break
            else:
                # No preceding assistant call — drop the orphan result.
                logger.warning(
                    "adapter: dropping orphan tool_results on message %d (no preceding call)",
                    idx,
                )
                msg.tool_results = []

    return out, input_idx_map, pass_through


# ---- internal -> OpenAI ------------------------------------------------------


def _text_to_openai_content(text: str) -> Any:
    """Return OpenAI content. Plain string; structured parts only when needed."""
    return text


def _tool_use_payload(tool_use: ToolUse) -> Dict[str, Any]:
    return {
        "id": tool_use.tool_use_id,
        "type": "function",
        "function": {
            "name": tool_use.tool,
            "arguments": json.dumps(tool_use.input, ensure_ascii=False),
        },
    }


def _message_payload(msg: Message, original: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if original is None or original.get("role") != msg.role:
        entry = {"role": msg.role, "content": _text_to_openai_content(msg.text)}
        if msg.tool_uses:
            entry["tool_calls"] = [_tool_use_payload(u) for u in msg.tool_uses]
        return entry

    # Compaction only removes calls from a turn. Filter the original calls
    # by ID to retain their argument formatting and provider fields.
    entry = dict(original)
    calls = entry.get("tool_calls")
    if msg.role == "assistant" and calls and len(msg.tool_uses) < len(calls):
        if msg.tool_uses:
            kept_ids = {use.tool_use_id for use in msg.tool_uses}
            entry["tool_calls"] = [
                call for call in calls if isinstance(call, dict) and call.get("id") in kept_ids
            ]
        else:
            del entry["tool_calls"]
    return entry


def _tool_result_payload(
    call_id: str, text: str, is_error: bool, original: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if (
        original is not None
        and original.get("role") == "tool"
        and original.get("tool_call_id") == call_id
    ):
        # Even a drop_result decision can leave a short result unchanged.
        # Compare the same text projection used on input before replacing it.
        entry = dict(original)
        if text != _content_to_text(original.get("content", "")):
            entry["content"] = text
        return entry

    msg: Dict[str, Any] = {
        "role": "tool",
        "tool_call_id": call_id,
        "content": _text_to_openai_content(text),
    }
    if is_error:
        msg["error"] = True
    return msg


def _is_tool_carrier(msg: Message) -> bool:
    """A user message whose only purpose is to hold tool results.

    These exist internally only because the upstream ``Message`` shape models
    tool results as a sibling of the user text. When re-emitting OpenAI
    format, the carrier entry itself must NOT be produced — only the
    ``role: "tool"`` payloads that ride on it. Emitting the empty user entry
    would inject a synthetic user message between the assistant and its tool
    result, breaking strict role alternation.
    """
    return (
        msg.role == "user"
        and not msg.text
        and bool(msg.tool_results)
    )


def _emit_compacted_message(
    msg: Message,
    seen_call_ids: set,
    original: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Emit one internal Message as OpenAI-format row(s), sharing
    ``seen_call_ids`` across calls so that an assistant message declaring a
    call in one invocation makes the matching tool carrier's results
    visible in a later invocation.
    """
    out: List[Dict[str, Any]] = []
    if msg.role in ("user", "assistant"):
        if not _is_tool_carrier(msg):
            out.append(_message_payload(msg, original))
            seen_call_ids.update(u.tool_use_id for u in msg.tool_uses)
        for r in msg.tool_results:
            if r.tool_use_id not in seen_call_ids:
                logger.warning(
                    "adapter: dropping orphan result on internal->openai (call_id=%r)",
                    r.tool_use_id,
                )
                continue
            out.append(_tool_result_payload(r.tool_use_id, r.text, r.is_error, original))
        return out
    # Defensive: an internal Message with an unknown role. Pass through
    # verbatim — never re-role as ``user`` (that was the historical bug).
    return [{"role": msg.role, "content": _text_to_openai_content(msg.text)}]


def internal_to_openai(messages: Sequence[Message]) -> List[Dict[str, Any]]:
    """Translate the upstream ``Message`` list back to Hermes OpenAI-format.

    Emits tool results as separate ``{"role": "tool"}`` messages with
    ``tool_call_id``. A user message whose only payload is ``tool_results``
    (the internal "tool carrier") does NOT produce a ``role: "user"`` entry —
    that would inject a synthetic user message between the assistant call
    and its tool result, breaking strict role alternation.

    This function does NOT splice system / unknown messages back in. Use
    ``emit_compacted`` for the engine's end-to-end output (which carries
    pass-through rows in their original positions). ``internal_to_openai``
    here is the building block for tests and for that splicing helper.
    """
    seen_call_ids: set = set()
    out: List[Dict[str, Any]] = []
    for msg in messages:
        out.extend(_emit_compacted_message(msg, seen_call_ids))
    return out


def emit_compacted(
    kept: Sequence[Message],
    input_idx_map: Sequence[int],
    pass_through: Sequence[PassThrough],
    total_input_size: int,
    *,
    original_messages: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Re-emit OpenAI-format messages from a compacted internal transcript.

    Walks the original input in order, deciding for each input index whether
    to emit a pass-through row (verbatim from the original ``messages`` list)
    or an ``internal_to_openai`` row from the corresponding kept Message.

    Parameters
    ----------
    kept
        Messages that survived compaction, in internal order.
    input_idx_map
        ``kept[i]`` came from the original ``messages[input_idx_map[i]]``.
        Indices are not necessarily contiguous — some messages were dropped
        by compaction — and they ARE sorted in ascending order (compaction
        preserves the relative order of survivors).
    pass_through
        ``(input_idx, raw_dict)`` records for system / unknown-role
        messages, in ascending ``input_idx`` order.
    total_input_size
        Length of the original ``messages`` list. Used to detect the "no
        survivors at the tail" case so pass-through messages there are
        still emitted.
    original_messages
        Original OpenAI rows used to preserve non-text parts and metadata.
        Removed calls and their results are not re-emitted.

    Returns a list whose role sequence is a subsequence of the original
    input's role sequence (pass-through rows match exactly; user /
    assistant / tool rows are the kept survivors in their original
    positions, with tool carriers split into ``tool`` rows only).
    """
    # Build the basic compacted output (no pass-through rows yet). We pair
    # each kept message with its input_idx so we can sort the output by
    # original position.
    seen_call_ids: set = set()
    kept_outputs: List[Tuple[int, List[Dict[str, Any]]]] = []
    for msg, input_idx in zip(kept, input_idx_map):
        original = original_messages[input_idx] if original_messages is not None else None
        rows = _emit_compacted_message(msg, seen_call_ids, original)
        kept_outputs.append((int(input_idx), rows))

    # Sort pass-through by input_idx for stable interleaving.
    pt_sorted = sorted(pass_through, key=lambda rec: rec[0])

    out: List[Dict[str, Any]] = []
    ki = 0  # index into kept_outputs
    pi = 0  # index into pt_sorted

    for input_idx in range(total_input_size):
        # Drain pass-through rows at this position first (a system at idx 5
        # must appear before any kept internal row that also claims idx 5,
        # so the original ordering is preserved exactly).
        while pi < len(pt_sorted) and pt_sorted[pi][0] == input_idx:
            out.append(dict(pt_sorted[pi][1]))
            pi += 1
        # A tool call can be removed from a turn whose remaining content has
        # no text projection (e.g. an image). Keep those parts, not the call.
        if original_messages is not None and (
            ki >= len(kept_outputs) or kept_outputs[ki][0] != input_idx
        ):
            raw = original_messages[input_idx]
            if isinstance(raw, dict) and raw.get("role") == "assistant" and raw.get("tool_calls"):
                parts = raw.get("content")
                if isinstance(parts, list) and any(
                    isinstance(part, dict) and part.get("type") not in ("text", "output_text")
                    for part in parts
                ):
                    entry = dict(raw)
                    del entry["tool_calls"]
                    out.append(entry)
        # Then emit kept internal rows at this position.
        while ki < len(kept_outputs) and kept_outputs[ki][0] == input_idx:
            out.extend(kept_outputs[ki][1])
            ki += 1

    # Anything left over at the tail (input_idx beyond the loop): emit
    # in order — pass-through first, then kept.
    while pi < len(pt_sorted):
        out.append(dict(pt_sorted[pi][1]))
        pi += 1
    while ki < len(kept_outputs):
        out.extend(kept_outputs[ki][1])
        ki += 1

    return out