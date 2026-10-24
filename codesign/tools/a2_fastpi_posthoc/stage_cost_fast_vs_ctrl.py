"""Post-hoc MEAS-PHYS diagnostic (t64-codesign 2026-10-24): where does the fast ROM spend ~3 ms/token more than control in
the period that is NOT PI-bound? Per decoder stage id (and cache/RSP wait totals), mean over rounds of the summed span
inside token period 2->3, a2f minus a2c. Stage spans ENCLOSE their RSP waits and cache ops, so read the sign/size of the
difference, not the absolute CPU time. Usage: python3 stage_cost_fast_vs_ctrl.py CASE INDEX.jsonl [TOKEN_POSITION=2]"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
T = 46_875
case, index = sys.argv[1], Path(sys.argv[2]); pos = int(sys.argv[3]) if len(sys.argv) > 3 else 2
runs = {"a2f": [], "a2c": []}
for line in index.read_text().splitlines():
    j = json.loads(line); runs[j["label"][:3]].append(j["capture"])
def per(cap):
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"])) for r in csv.DictReader(open(Path(cap) / "trace" / f"{case}.csv"))]
    b = [t for t, ty, _ in rows if ty == "TOKEN_BEG"]; lo, hi = b[pos], b[pos + 1]
    tot = defaultdict(float); open_ = {}; cnt = defaultdict(int)
    for t, ty, a in rows:
        if not lo <= t < hi: continue
        for beg, end, name in (("STAGE_BEG", "STAGE_END", "stage"), ("CACHE_BEG", "CACHE_END", "cache"), ("RSP_WAIT_BEG", "RSP_WAIT_END", "rspwait"),
                                ("FENCE_BEG", "FENCE_END", "fence"), ("ISR_ENTER", "ISR_EXIT", "isr")):
            key = (name, a if name in ("stage", "cache") else 0)
            if ty == beg: open_[key] = t
            elif ty == end and key in open_: tot[key] += (t - open_.pop(key)) / T; cnt[key] += 1
    tot[("wall", 0)] = (hi - lo) / T
    return tot
res = {lab: [per(c) for c in caps] for lab, caps in runs.items()}
keys = sorted({k for v in res.values() for r in v for k in r})
rows = []
for k in keys:
    f = mean(r.get(k, 0) for r in res["a2f"]); c = mean(r.get(k, 0) for r in res["a2c"])
    rows.append((f - c, k, f, c))
print(f"{case} token period {pos}->{pos+1}, mean over rounds a2f({len(res['a2f'])}) vs a2c({len(res['a2c'])}); ms, fast minus ctrl")
for d, k, f, c in sorted(rows, key=lambda x: -abs(x[0]))[:12]:
    print(f"  {k[0]:8s} {k[1]:5d} fast {f:9.3f} ctrl {c:9.3f} diff {d:+8.3f}")
