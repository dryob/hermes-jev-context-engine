"""Independent verification: does compress() keep OpenAI format valid, and never crash?"""
import sys, os, json
sys.path.insert(0, os.path.expanduser("~/.hermes/hermes-agent"))
sys.path.insert(0, os.path.expanduser("~/projects/hermes-jev-context-engine"))
from plugins.context_engine import load_context_engine

def make_transcript(n_calls=8):
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Investigate the failing browser test."}]
    for i in range(n_calls):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": "bash", "arguments": json.dumps({"command": f"ls /dir{i}"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"output {i}: " + ("x" * 3000)})
    msgs.append({"role": "user", "content": "So what is the root cause?"})
    return msgs

def validate(msgs, label):
    """Every tool message must have a preceding assistant tool_call with that id."""
    declared = set()
    problems = []
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                declared.add(tc["id"])
        if m.get("role") == "tool":
            tid = m.get("tool_call_id")
            if tid not in declared:
                problems.append(f"ORPHAN tool result {tid}")
    # reverse: a declared call with no result is also a provider error in most APIs
    results = {m.get("tool_call_id") for m in msgs if m.get("role") == "tool"}
    for d in declared:
        if d not in results:
            problems.append(f"CALL WITHOUT RESULT {d}")
    print(f"  [{label}] messages={len(msgs)} problems={problems if problems else 'NONE'}")
    return not problems

e = load_context_engine("jev")

print("== 1. system prompt preserved + format valid, FAILING asker (fallback path) ==")
# force the failure path: no network key
saved = os.environ.pop("TYPESAFE_API_KEY", None)
msgs = make_transcript()
validate(msgs, "before")
try:
    out = e.compress(list(msgs), current_tokens=999_999, force=True)
    ok = validate(out, "after-fallback")
    print("  system prompt kept:", out[0].get("role") == "system")
    print("  returned shorter or equal:", len(out) <= len(msgs))
    print("  NO EXCEPTION RAISED: True")
except Exception as ex:
    print("  !! EXCEPTION PROPAGATED:", type(ex).__name__, ex)
finally:
    if saved: os.environ["TYPESAFE_API_KEY"] = saved

print("\n== 2. live path with real key ==")
if os.environ.get("TYPESAFE_API_KEY"):
    msgs2 = make_transcript()
    before_chars = sum(len(json.dumps(m)) for m in msgs2)
    try:
        out2 = e.compress(list(msgs2), current_tokens=999_999, force=True)
        after_chars = sum(len(json.dumps(m)) for m in out2)
        validate(out2, "after-live")
        print(f"  chars {before_chars} -> {after_chars} ({100*(before_chars-after_chars)/before_chars:.1f}% reduction)")
        print("  system prompt kept:", out2[0].get("role") == "system")
        print("  last user msg kept:", any("root cause" in str(m.get("content","")) for m in out2))
    except Exception as ex:
        print("  !! EXCEPTION:", type(ex).__name__, ex)
else:
    print("  (no key in env, skipped)")
