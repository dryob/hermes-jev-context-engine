"""Hermes context engine plugin that compacts via the TypeSafe / Jev API.

Port of the MIT-licensed `tamaratran/fast-jev-compaction` (TypeScript, Claude Code
plugin) to Python. Everything kept after a compaction pass stays *verbatim* —
Jev only tells us which tool calls and full tool results to drop or head-truncate.

The engine exposes:

* ``JevEngine`` — the Hermes ``ContextEngine`` subclass the loader picks up.
* ``estimate_tokens`` / ``fit_state`` / ``collect_tool_calls`` / ``decide_call`` /
  ``apply_decisions`` — the upstream primitives, ported verbatim (1-1 with the
  TypeScript algorithm) and re-exposed so tests can target them.
* ``OpenAIAdapter`` — bidirectional translation between Hermes' OpenAI-format
  message list and the upstream internal ``Message`` shape (the main porting
  risk identified in the task spec).

Failure policy: any Jev failure (HTTP, malformed answer, missing key, state that
will not fit) is caught and the engine falls back to a deterministic local
trim, logging the reason. A compaction engine that raises takes the whole
session down.
"""

from __future__ import annotations

from .engine import JevEngine

__all__ = ["JevEngine"]
