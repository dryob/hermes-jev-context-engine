"""Independent checks the cards did NOT specify: identity, alternation, idempotence."""
import sys, os, json, copy
sys.path.insert(0, os.path.expanduser("~/.hermes/hermes-agent"))
from plugins.context_engine import load_context_engine

def make(n=8):
    m = [{"role":"system","content":"You are a helpful assistant."},
         {"role":"user","content":"Investigate the failing browser test."}]
    for i in range(n):
        cid=f"call_{i}"
        m.append({"role":"assistant","content":"","tool_calls":[{"id":cid,"type":"function","function":{"name":"bash","arguments":json.dumps({"command":f"ls /dir{i}"})}}]})
        m.append({"role":"tool","tool_call_id":cid,"content":f"output {i}: "+("x"*3000)})
    m.append({"role":"user","content":"So what is the root cause?"})
    return m

e = load_context_engine("jev")

print("== A. system message IDENTITY (same object, byte-identical) ==")
msgs = make()
sys_obj = msgs[0]
out = e.compress(list(msgs), current_tokens=999_999, force=True)
print("  same object identity:", out[0] is sys_obj)
print("  byte-identical:", json.dumps(out[0], sort_keys=True) == json.dumps(sys_obj, sort_keys=True))

print("\n== B. strict alternation: no two same-role in a row ==")
roles = [m["role"] for m in out]
dupes = [(i, roles[i]) for i in range(1, len(roles)) if roles[i] == roles[i-1] and roles[i] != "tool"]
print("  roles:", roles)
print("  consecutive same-role (excl tool):", dupes if dupes else "NONE")

print("\n== C. every assistant tool_call is IMMEDIATELY followed by its tool result ==")
bad = []
for i, m in enumerate(out):
    for tc in (m.get("tool_calls") or []):
        nxt = out[i+1] if i+1 < len(out) else None
        if not nxt or nxt.get("role") != "tool" or nxt.get("tool_call_id") != tc["id"]:
            bad.append(tc["id"])
print("  misplaced:", bad if bad else "NONE")

print("\n== D. input list not mutated in place ==")
msgs2 = make()
snapshot = copy.deepcopy(msgs2)
e.compress(msgs2, current_tokens=999_999, force=True)
print("  caller list unchanged:", json.dumps(msgs2, sort_keys=True) == json.dumps(snapshot, sort_keys=True))

print("\n== E. idempotence: compressing an already-compressed list is safe ==")
out2 = e.compress(list(out), current_tokens=999_999, force=True)
print("  second pass ok, messages:", len(out), "->", len(out2))
print("  still has system:", any(m.get("role")=="system" for m in out2))

print("\n== F. tiny transcript (nothing to drop) ==")
tiny = [{"role":"system","content":"sys"},{"role":"user","content":"hi"}]
out3 = e.compress(list(tiny), current_tokens=999_999, force=True)
print("  in", len(tiny), "-> out", len(out3), "| roles:", [m["role"] for m in out3])
