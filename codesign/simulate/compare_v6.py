#!/usr/bin/env python3
"""compare_v6.py OUTDIR: generated v6 descriptions against the five V6 descriptions behind 917.43 ms. Lists every difference."""
import json, sys, collections
from pathlib import Path
H = Path(__file__).resolve().parent
WORK = H.parents[2] / "work"
D = json.load(open(WORK / "tiny-260m/rerun/input.json"))

def view(stages):
    return [(s["op"], s.get("phase"), [(b["bytes"], b.get("joins", False), b.get("known_at"), b.get("known_after")) for b in s["blocks"]]) for s in stages]

def compare(gen, ref):
    out = collections.Counter()
    a, b = view(gen["stages"]), view(ref["stages"])
    if [x[0] for x in a] != [x[0] for x in b]: out["stage order differs"] += 1
    for x, y in zip(a, b):
        if x[1] != y[1]: out[f"phase of '{y[0].split()[-1]}' stage"] += 1
        if [p[0] for p in x[2]] != [p[0] for p in y[2]]: out["packet bytes or count in a stage"] += 1
        for k, f in ((1, "joins"), (2, "known_at"), (3, "known_after")):
            if [p[k] for p in x[2]] != [p[k] for p in y[2]]: out[f"{f} in a stage"] += 1
    def uses(d):
        named = {bl["pool"] for s in d["stages"] for bl in s["blocks"]}
        p = [q for q in d["pool"] if q["bytes"] != 16 and (q["name"] in named or q["name"].startswith("x ") or ".e" in q["name"])]
        return collections.Counter((q["bytes"], round(q["uses"], 9)) for q in p)
    ua, ub = uses(gen), uses(ref)
    if ua != ub: out[f"pool (bytes, uses) entries only generated {sum((ua-ub).values())}, only reference {sum((ub-ua).values())}"] += 1
    strip = lambda s: [{k: v for k, v in j.items() if k != "work_us"} for j in s[-1]["program"]]
    if strip(gen["stages"]) != strip(ref["stages"]): out["output job graph (ids, bytes, order)"] += 1
    extra = [q for q in ref["pool"] if q["name"] not in {bl["pool"] for s in ref["stages"] for bl in s["blocks"]} and not q["name"].startswith("x ")]
    out[f"reference pool entries no stage reads (not generated): {len(extra)}"] = 1
    n = lambda d: (len(d["stages"]), sum(len(s["blocks"]) for s in d["stages"]), sum(bl["bytes"] for s in d["stages"] for bl in s["blocks"]))
    return dict(generated=n(gen), reference=n(ref), differences=dict(out))

if __name__ == "__main__":
    for name, doc in D["cases"]:
        key = "v6-" + name.split(".")[-1]
        gen = json.loads((Path(sys.argv[1]) / f"{key}.desc.json").read_text())
        print(key, compare(gen, doc))
