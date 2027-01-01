"""Join measured or scaled prices onto an imported list (the price part's job), so the planner can run it.

Usage: price.py reference-work.json imported.json out-imported.json out-reference.json
Both outputs hold layer 0 only, with the reference's fixed memory and output head."""
import json
import sys

ref, new = (json.load(open(p)) for p in sys.argv[1:3])
ops = ["0 dense", "0 dense router", "0 dense route-ready", "1 experts 0"]
stages = [s for s in ref["stages"] if s["op"] in ops]
price = {b["name"]: b for s in stages for b in s["blocks"]}
names = {b["name"] for s in new["stages"] for b in s["blocks"]}
assert names == set(price)
found = {s["op"]: s for s in new["stages"]}
imported = {"0 dense": found["0 dense"]["blocks"], "0 dense router": [], "0 dense route-ready": [], "1 experts 0": found["0 experts"]["blocks"]}
merged = []
for s in stages:
    blocks = [dict(b, known_after="0 dense route-ready") if "choice" in b else dict(b) for b in imported[s["op"]]]
    for b in blocks:
        b.update({k: price[b["name"]][k] for k in ("rsp", "cpu", "parallel_cpu_us", "joins") if k in price[b["name"]]})
    merged.append(dict(s, blocks=blocks))
common = dict(ref, choices={"0": ref["choices"]["0"]}, pool=[p for p in ref["pool"] if p["name"] in price or p["name"].startswith("output")])
json.dump(dict(common, stages=merged), open(sys.argv[3], "w"))
json.dump(dict(common, stages=stages), open(sys.argv[4], "w"))
