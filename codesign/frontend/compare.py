"""Imported layer against the hand-written work list, block by block."""
import json
import sys
from collections import Counter

ref = json.load(open(sys.argv[1]))
new = json.load(open(sys.argv[2]))
layer = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ops = [f"{2*layer} dense", f"{2*layer} dense router", f"{2*layer} dense route-ready", f"{2*layer+1} experts {layer}"]
stages = [s for s in ref["stages"] if s["op"] in ops]
a = {b["name"]: b for s in stages for b in s["blocks"]}
b = {x["name"]: x for s in new["stages"] if s["op"].startswith(f"{layer} ") for x in s["blocks"]}
print("blocks: reference", len(a), "imported", len(b), "same name", len(a.keys() & b.keys()))
print("missing", sorted(a.keys() - b.keys())[:6], "extra", sorted(b.keys() - a.keys())[:6])
for field in ("bytes", "kernel", "choice", "pool"):
    wrong = [n for n in a.keys() & b.keys() if a[n].get(field) != b[n].get(field)]
    print(f"{field}: {len(wrong)} differ", Counter((n.split('.')[-3], n.split('.')[-2], a[n].get(field), b[n].get(field)) for n in wrong).most_common(6) if wrong else "")
print("reference block fields absent from import:", sorted({k for x in a.values() for k in x} - {k for x in b.values() for k in x}))
print("reference stage fields absent from import:", sorted({k for s in stages for k in s} - {k for s in new["stages"] for k in s}))
print("pool 'uses' (how often each expert is chosen): in reference", sum("uses" in p for p in ref["pool"]) > 0, "imported", any("uses" in p for p in new["pool"]))
