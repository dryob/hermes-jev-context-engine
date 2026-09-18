"""Bidirectional adapter between Hermes OpenAI-format messages and the upstream
internal ``Message`` shape.

The upstream ``Message`` is Claude Code's subset: assistant messages carry
``toolUses`` (one per tool call in that turn), and the matching tool outputs
appear as ``toolResults`` on the *next* user message. Hermes' ``compress()``
receives OpenAI-format messages: assistant messages carry ``tool_calls`` (each
with ``id``), and results arrive as separate ``{"role": "tool",
"tool_call_id": ...}`` messages. This module translates both ways.

A tool result must **never** survive without its call — that produces a
provider 400 — and ``adapter.py`` enforces that invariant on both directions.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from ._types import Message, Role, ToolResult, ToolUse

logger = logging.getLogger(__name__)


# ---- OpenAI -> internal ------------------------------------------------------


def _content_to_text(content: Any) -> str:
    """OpenAI ``content`` may be a string or a list of typed parts."""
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


def openai_to_internal(messages: List[Dict[str, Any]]) -> List[Message]:
    """Translate Hermes' OpenAI-format list into the upstream ``Message`` list.

    Pairing rule: an assistant ``tool_calls[i].id`` is paired with the next
    ``{"role": "tool", "tool_call_id": ...}`` message whose ``tool_call_id``
    matches. Tool results that arrive *before* their call (malformed input) or
    whose call was already dropped are dropped with a warning, since leaving
    them in would orphan a result from its call (provider 400 risk).
    """
    out: List[Message] = []
    pending_call_ids: Dict[str, Dict[str, Any]] = {}

    for raw in messages:
        if not isinstance(raw, dict):
            continue
        role = raw.get("role")
        if role == "system":
            # The system prompt is the host's concern; the engine never sees
            # it via compress() (run_agent strips it). If it ever arrives, fold
            # it into a leading user message so the transcript still parses.
            out.append(Message(role="user", text=_content_to_text(raw.get("content", ""))))
            continue
        if role == "user" or role == "assistant":
            text = _content_to_text(raw.get("content", ""))
            tool_uses: List[ToolUse] = []
            tool_results: List[ToolResult] = []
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
                    tool_results=tool_results,
                )
            )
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
                    tool_results=[
                        ToolResult(
                            tool_use_id=call_id,
                            text=_content_to_text(raw.get("content", "")),
                            is_error=bool(raw.get("error") or raw.get("is_error")),
                        )
                    ],
                )
            )
            continue
        # Unknown role — fold as a user note so the transcript still parses.
        out.append(Message(role="user", text=str(raw)))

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

    return out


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


def _tool_result_payload(call_id: str, text: str, is_error: bool) -> Dict[str, Any]:
    msg: Dict[str, Any] = {
        "role": "tool",
        "tool_call_id": call_id,
        "content": _text_to_openai_content(text),
    }
    if is_error:
        msg["error"] = True
    return msg


def internal_to_openai(messages: List[Message]) -> List[Dict[str, Any]]:
    """Translate the upstream ``Message`` list back to Hermes OpenAI-format.

    Emits tool results as separate ``{"role": "tool"}`` messages with
    ``tool_call_id``. The engine never emits a result whose ``call_id`` is not
    present on a preceding assistant message (orphans are filtered inside
    ``applyDecisions`` upstream; we re-check defensively here).
    """
    out: List[Dict[str, Any]] = []
    seen_call_ids: set[str] = set()

    for msg in messages:
        if msg.role in ("user", "assistant"):
            entry: Dict[str, Any] = {"role": msg.role, "content": _text_to_openai_content(msg.text)}
            if msg.tool_uses:
                entry["tool_calls"] = [_tool_use_payload(u) for u in msg.tool_uses]
                for u in msg.tool_uses:
                    seen_call_ids.add(u.tool_use_id)
            out.append(entry)
            for r in msg.tool_results:
                if r.tool_use_id not in seen_call_ids:
                    logger.warning(
                        "adapter: dropping orphan result on internal->openai (call_id=%r)",
                        r.tool_use_id,
                    )
                    continue
                out.append(_tool_result_payload(r.tool_use_id, r.text, r.is_error))
            continue
        # Defensive: unknown role folded as user.
        out.append({"role": "user", "content": msg.text})

    return out
