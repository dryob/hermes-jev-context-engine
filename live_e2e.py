"""Live end-to-end check against the real Jev API.

Run manually with the real TYPESAFE_API_KEY in env; output is small and
pasteable into the PR body. Verifies:

* HTTP request builds correctly (URL, headers, body).
* Endpoint accepts the request and returns answers.
* Engine's ``compress()`` round-trip produces a valid shorter message list.
* Real token usage is reported.

This script deliberately does *not* mock anything — if the key is wrong or
the API changes, the failure surfaces immediately.

Usage:
    TYPESAFE_API_KEY=... python3 live_e2e.py
"""

from __future__ import annotations

import json
import os
import sys
import time

from jev.adapter import internal_to_openai, openai_to_internal
from jev.compact import compact, reduction_ratio
from jev.engine import JevEngine
from jev.request import JevHttpClient
from jev.state import collect_tool_calls


def _transcript() -> list[dict]:
    """A short transcript that exercises Read + Bash + a successful and an
    erroring call — mirrors the upstream test fixture so the live run is
    comparable."""
    return [
        {"role": "user", "content": "Never edit anything under src/generated. Fix the failing test."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": '{"file_path": "src/a.ts"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-1", "content": "export const a = 1;\n" * 50},
        {"role": "assistant", "content": "a.ts looks fine; checking b.ts"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-2",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": '{"file_path": "src/b.ts"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-2", "content": "export const b = 2;\n" * 50},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-3",
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": '{"command": "npm test"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tool-3", "content": "FAIL b.test.ts: expected 2 to be 3", "error": True},
        {"role": "assistant", "content": "The failure is in b.test.ts; fixing now."},
        {"role": "user", "content": "go ahead"},
    ]


def main() -> int:
    api_key = os.environ.get("TYPESAFE_API_KEY", "")
    if not api_key:
        print("TYPESAFE_API_KEY not set; refusing to run", file=sys.stderr)
        return 1

    print("=" * 70)
    print("LIVE END-TO-END CHECK — Jev context engine")
    print("=" * 70)
    print(f"endpoint:    https://api.typesafe.ai/v1/systemone")
    print(f"model:       jev-latest")
    print(f"key present: {bool(api_key)} (len={len(api_key)})")
    print()

    # 1. Build the internal transcript.
    openai_msgs = _transcript()
    internal, _input_idx_map, _pass_through = openai_to_internal(openai_msgs)
    calls = collect_tool_calls(internal, 6)
    candidates = [c for c in calls if not c.pinned]
    print(f"messages:    {len(internal)}")
    print(f"tool calls:  {len(calls)} ({len(candidates)} unpinned candidates)")
    print()

    # 2. Ask Jev directly first (cheap sanity check, mirrors upstream probe).
    client = JevHttpClient()
    if not client.has_api_key:
        print("client has no API key after construction", file=sys.stderr)
        return 1

    print("--- direct probe ---")
    started = time.monotonic()
    response = client.ask(
        state={"probe": True},
        questions={
            "call_t1": {"type": "noul", "instructions": "probe: does the call still matter?"}
        },
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    print(f"model:       {response.model}")
    print(f"answer:      {response.answers}")
    print(f"usage:       {response.usage}")
    print(f"elapsed_ms:  {elapsed_ms}")
    print()

    # 3. Run the engine end-to-end (compress) on the full transcript.
    print("--- engine.compress() round-trip ---")
    engine = JevEngine(asker=client)
    started = time.monotonic()
    # ``compress`` is a synchronous function (Hermes' ABC declares it that
    # way); the async internals are bridged inside the engine. The script's
    # historic ``asyncio.get_event_loop().run_until_complete`` call was
    # always a no-op awaiting a non-coroutine — drop it and call directly.
    out = engine.compress(openai_msgs)
    elapsed_ms = int((time.monotonic() - started) * 1000)

    print(f"input messages:  {len(openai_msgs)}")
    print(f"output messages: {len(out)}")
    # Structural checks.
    call_ids = sorted(
        tc["id"]
        for m in out
        if m.get("tool_calls")
        for tc in m["tool_calls"]
    )
    result_ids = sorted(
        m["tool_call_id"] for m in out if m.get("role") == "tool"
    )
    print(f"call ids in out:   {call_ids}")
    print(f"result ids in out: {result_ids}")
    print(f"pairing preserved: {call_ids == result_ids}")
    print(f"engine.compress elapsed_ms: {elapsed_ms}")
    print(f"engine.compression_count: {engine.compression_count}")
    print()

    # 4. Show the size delta.
    input_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in openai_msgs)
    output_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in out)
    print(f"chars before:  {input_chars}")
    print(f"chars after:   {output_chars}")
    if input_chars:
        ratio = (input_chars - output_chars) / input_chars * 100
        print(f"reduction:     {ratio:.1f}%")
    print()

    # 5. Print the first 600 chars of the output messages for the PR.
    print("--- first 600 chars of output ---")
    sample = json.dumps(out, ensure_ascii=False, indent=2)
    print(sample[:600])
    if len(sample) > 600:
        print(f"... [{len(sample) - 600} more chars]")
    print()

    # 6. Final verdict.
    print("--- verdict ---")
    if call_ids != result_ids:
        print("FAIL: call/result pairing broken")
        return 1
    if not out:
        print("FAIL: engine produced empty output")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
