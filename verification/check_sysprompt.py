import sys, os, json
sys.path.insert(0, os.path.expanduser("~/.hermes/hermes-agent"))
from plugins.context_engine import load_context_engine

def make():
    m = [{"role":"system","content":"You are a helpful assistant."},
         {"role":"user","content":"Investigate the failing browser test."}]
    for i in range(8):
        cid=f"call_{i}"
        m.append({"role":"assistant","content":"","tool_calls":[{"id":cid,"type":"function","function":{"name":"bash","arguments":json.dumps({"command":f"ls /dir{i}"})}}]})
        m.append({"role":"tool","tool_call_id":cid,"content":f"output {i}: "+("x"*3000)})
    m.append({"role":"user","content":"So what is the root cause?"})
    return m

e = load_context_engine("jev")
msgs = make()
out = e.compress(list(msgs), current_tokens=999_999, force=True)
print("roles in:  ", [m["role"] for m in msgs])
print("roles out: ", [m["role"] for m in out])
print()
print("system present in output:", any(m.get("role")=="system" for m in out))
print("first out message:", json.dumps(out[0])[:200])
