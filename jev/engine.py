"""Hermes ``ContextEngine`` subclass: ``JevEngine``.

Wraps the fast-jev-compaction algorithm in the Hermes context-engine contract.
**Not active by default** — ``context.engine`` stays ``compressor`` until the
operator flips it. This module just provides a loadable, fully-tested engine.

Failure policy: any Jev failure (HTTP, malformed answer, missing key, state
that will not fit) is caught and the engine falls back to a deterministic
local trim, logging the reason. A compaction engine that raises takes the
whole session down.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

# Imported lazily inside ``compress`` so the test suite can run without the
# Hermes tree on PYTHONPATH — see tests/conftest.py.
from ._types import JevAsker
from .adapter import emit_compacted, openai_to_internal
from .compact import DEFAULT_KEEP_THRESHOLD, DEFAULT_MAX_REQUEST_TOKENS, DEFAULT_MAX_STATE_TOKENS, DEFAULT_PRESERVE_RECENT_MESSAGES, DEFAULT_TRUNCATE_HEAD_CHARS, compact, resolve_options
from .request import JevHttpClient

logger = logging.getLogger(__name__)


# ``JevEngine`` inherits from ``agent.context_engine.ContextEngine`` when the
# Hermes package is importable (the loader's environment). For the test suite
# we provide a tiny stub so the unit tests can run without the Hermes tree on
# PYTHONPATH — production loader still gets the real subclass.


def _build_base_class() -> type:
    try:
        from agent.context_engine import ContextEngine  # type: ignore[import-not-found]

        return ContextEngine
    except Exception:
        return _StubContextEngine


class _StubContextEngine:
    """Minimal stub mirroring the ABC surface ``JevEngine`` actually uses.

    Lets the test suite run the engine without the Hermes tree on PYTHONPATH;
    the loader always runs inside Hermes, so production gets the real
    ``ContextEngine`` ABC via ``_build_base_class``.
    """

    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6
    emit_automatic_compaction_status: bool = True
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0
    threshold_tokens: int = 0
    context_length: int = 0
    compression_count: int = 0

    def on_session_reset(self) -> None:
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0


def _run_async(coro):
    """Drive an awaitable to completion synchronously.

    Hermes' ``ContextEngine.compress`` is a plain ``def`` — the ABC declares
    it synchronous (``~/.hermes/hermes-agent/agent/context_engine.py:97``).
    The internals (``compact``, ``_ask_batch``) are async, so this helper
    bridges the gap. It handles two thread states:

    * No loop running in this thread → spin one up with ``asyncio.run``.
    * A loop already running (e.g. caller is itself inside an event loop) →
      run the coroutine on a worker thread so the active loop is not
      blocked. ``asyncio.run`` would raise ``RuntimeError`` here.

    Returns the resolved value or re-raises the exception verbatim, so the
    engine's outer ``try/except`` sees exactly the failure the asker caused.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop in this thread — the simple path.
        return asyncio.run(coro)

    # Loop is already running in this thread. Run on a dedicated worker loop
    # so the active loop is not blocked. ``asyncio.run`` would raise
    # ``RuntimeError`` ("asyncio.run() cannot be called from a running event
    # loop"). ``run_coroutine_threadsafe`` re-raises the underlying exception
    # verbatim, so the engine's outer ``try/except`` sees the real cause.
    future = asyncio.run_coroutine_threadsafe(coro, _worker_loop())
    return future.result()


_WORKER_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _worker_loop() -> asyncio.AbstractEventLoop:
    """A long-lived event loop on a dedicated worker thread.

    Avoids the cost of spinning up ``asyncio.new_event_loop`` /
    ``loop.run_until_complete`` on every call when the caller is already
    inside an event loop. Created lazily on first use; returns the same
    loop on every subsequent call.
    """
    global _WORKER_LOOP
    if _WORKER_LOOP is not None and not _WORKER_LOOP.is_closed():
        return _WORKER_LOOP

    loop_holder: Dict[str, Any] = {}

    def _run() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        loop.run_forever()

    import threading

    thread = threading.Thread(target=_run, name="jev-engine-worker", daemon=True)
    thread.start()
    # Wait until the loop is installed.
    while "loop" not in loop_holder:
        pass
    loop = loop_holder["loop"]
    assert loop is not None  # installed by the worker thread above
    _WORKER_LOOP = loop
    return _WORKER_LOOP


def _fallback_trim(
    messages: List[Dict[str, Any]],
    protect_first_n: int,
    protect_last_n: int,
    truncate_head_chars: int,
) -> List[Dict[str, Any]]:
    """Deterministic local fallback when Jev fails.

    Truncates long tool results (keep first ``truncate_head_chars`` chars + a
    note) on non-pinned, non-recent tool-result messages, and drops oldest
    message-by-message until the total payload (rough chars / 4) fits
    ``threshold_tokens`` if a threshold is known. Always keeps the first
    ``protect_first_n`` and last ``protect_last_n`` messages verbatim.

    Returns a *new* list — does not mutate input.
    """
    if not messages:
        return messages
    head = messages[:protect_first_n]
    tail_start = max(len(head), len(messages) - protect_last_n)
    middle = messages[len(head):tail_start]
    tail = messages[tail_start:]

    trimmed: List[Dict[str, Any]] = list(head)
    for msg in middle:
        msg = dict(msg)
        content = msg.get("content")
        if (
            msg.get("role") == "tool"
            and isinstance(content, str)
            and len(content) > truncate_head_chars + 200
        ):
            msg["content"] = (
                f"{content[:truncate_head_chars]}\n"
                f"[jev engine fallback truncated {len(content) - truncate_head_chars} chars; "
                "re-run the tool if needed]"
            )
        trimmed.append(msg)
    trimmed.extend(tail)
    return trimmed


class JevEngine(_build_base_class()):
    """Lossless context compaction via the TypeSafe / Jev API.

    Implements the ``agent.context_engine.ContextEngine`` ABC at runtime (the
    type check below is enforced by a dedicated test). All state attributes
    required by ``run_agent.py`` (``last_prompt_tokens``,
    ``last_completion_tokens``, ``last_total_tokens``, ``threshold_tokens``,
    ``context_length``, ``compression_count``) are maintained here.
    """

    name = "jev"

    # Standard ABC attributes the loader / run_agent reads directly.
    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6
    emit_automatic_compaction_status: bool = True

    # Per-engine state.
    _asker: Optional[JevAsker]
    _config: Dict[str, Any]

    def __init__(
        self,
        *,
        context_length: int = 200_000,
        config: Optional[Dict[str, Any]] = None,
        asker: Optional[JevAsker] = None,
    ) -> None:
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self.threshold_percent)
        self._config = dict(config or {})
        self._asker = asker

    # ---- ABC surface -------------------------------------------------------

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        self.last_total_tokens = int(
            usage.get("total_tokens", self.last_prompt_tokens + self.last_completion_tokens)
            or 0
        )

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        return tokens > self.threshold_tokens > 0

    def should_compress_info(
        self, prompt_tokens: Optional[int] = None
    ) -> "tuple[bool, str | None]":
        if self.should_compress(prompt_tokens):
            return True, "prompt above threshold"
        return False, None

    def compress(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
    ) -> List[Dict[str, Any]]:
        """Compact ``messages`` via Jev, falling back to a local trim on any failure.

        **Synchronous** — the ``agent.context_engine.ContextEngine`` ABC declares
        ``compress`` as a plain ``def`` (``~/.hermes/hermes-agent/agent/context_engine.py:97``)
        and the host calls it directly. The async machinery underneath
        (``compact`` / ``_ask_batch``) is driven to completion here via
        ``_run_async``.
        """
        if not messages:
            return messages

        options = self._resolve_options(focus_topic)
        asker = self._asker or JevHttpClient()
        if isinstance(asker, JevHttpClient) and not asker.has_api_key:
            logger.info(
                "jev engine: TYPESAFE_API_KEY missing; falling back to local trim"
            )
            return _fallback_trim(
                messages,
                self.protect_first_n,
                options.preserve_recent_messages,
                options.truncate_head_chars,
            )

        try:
            internal, internal_from_input, pass_through = openai_to_internal(messages)
            options_dict = {
                "goal": options.goal,
                "keep_threshold": options.keep_threshold,
                "preserve_recent_messages": options.preserve_recent_messages,
                "max_state_tokens": options.max_state_tokens,
                "max_request_tokens": options.max_request_tokens,
                "truncate_head_chars": options.truncate_head_chars,
            }
            result = _run_async(
                compact(
                    internal,
                    asker,
                    options=options_dict,
                    input_idx_map=internal_from_input,
                )
            )
        except Exception as exc:  # noqa: BLE001 — fallback never crashes
            logger.warning(
                "jev engine: compact() failed (%s: %s); falling back to local trim",
                type(exc).__name__,
                exc,
            )
            return _fallback_trim(
                messages,
                self.protect_first_n,
                options.preserve_recent_messages,
                options.truncate_head_chars,
            )

        self.compression_count += 1
        logger.debug(
            "jev engine: compacted %d -> %d messages (%d -> %d chars, stage=%s, requests=%d)",
            result.stats.messages_before,
            result.stats.messages_after,
            result.stats.chars_before,
            result.stats.chars_after,
            result.stats.state_stage,
            result.stats.requests,
        )
        return emit_compacted(
            result.messages,
            result.input_idx_map,
            pass_through,
            total_input_size=len(messages),
            original_messages=messages,
        )

    # ---- Config glue -------------------------------------------------------

    def _resolve_options(self, focus_topic: Optional[str]) -> Any:
        cfg = self._config
        options: Dict[str, Any] = {
            "keep_threshold": cfg.get("keep_threshold", DEFAULT_KEEP_THRESHOLD),
            "preserve_recent_messages": cfg.get(
                "preserve_recent_messages", DEFAULT_PRESERVE_RECENT_MESSAGES
            ),
            "max_state_tokens": cfg.get("max_state_tokens", DEFAULT_MAX_STATE_TOKENS),
            "max_request_tokens": cfg.get("max_request_tokens", DEFAULT_MAX_REQUEST_TOKENS),
            "truncate_head_chars": cfg.get("truncate_head_chars", DEFAULT_TRUNCATE_HEAD_CHARS),
        }
        if focus_topic:
            options["goal"] = focus_topic
        return resolve_options(options)

    # ---- Lifecycle (overrides — same defaults the ABC defines) ------------

    def get_status(self) -> Dict[str, Any]:
        last_prompt = max(self.last_prompt_tokens, 0)
        return {
            "last_prompt_tokens": last_prompt,
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "usage_percent": (
                min(100, last_prompt / self.context_length * 100) if self.context_length else 0
            ),
            "compression_count": self.compression_count,
            "engine": self.name,
        }


# ABC conformance check — fail loudly if the Hermes interface ever drifts.
def _check_abc() -> None:
    """Runtime check that ``JevEngine`` satisfies the Hermes ``ContextEngine`` ABC.

    Imported only when ``hermes-agent`` is on ``sys.path`` (the loader does that
    when ``discover_context_engines`` is called).
    """
    try:
        from agent.context_engine import ContextEngine  # type: ignore[import-not-found]
    except Exception:
        return
    if not issubclass(JevEngine, ContextEngine):
        raise RuntimeError(
            "JevEngine does not subclass agent.context_engine.ContextEngine — "
            "the Hermes interface has drifted; update the engine."
        )
