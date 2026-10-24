"""Post-hoc MEAS-PHYS discriminator (t64-codesign 2026-10-24): is a CPU-only stage slower in the fast ROM because of RDRAM
contention with PI DMA, or because of the build itself? Per STAGE_BEG..STAGE_END instance (tokens 1..3), minus ISR overlap,
against the fraction f of the instance during which a weight PI load is in flight (PI_ISSUE..PI_COMPLETE).
Contention predicts duration rising with f (and control, PI ~100% active, no faster than fast). A build/layout effect predicts
a fast-minus-control gap that is already there at f=0. Usage: python3 stage_vs_pi_overlap.py CASE INDEX.jsonl [STAGE ...]"""
import csv, json, sys
from bisect import bisect_right
from pathlib import Path
from statistics import mean
T = 46_875
case, index = sys.argv[1], Path(sys.argv[2]); stages = [int(x) for x in sys.argv[3:]] or [9, 2, 7, 1]
caps = {"a2f": {}, "a2c": {}}
for line in index.read_text().splitlines():
    j = json.loads(line); caps[j["label"][:3]][j["label"].split("_r")[1]] = j["capture"]

def merge(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
def overlap(merged, starts, a, b):
    i = max(0, bisect_right(starts, a) - 1); tot = 0
    while i < len(merged) and merged[i][0] < b:
        tot += max(0, min(merged[i][1], b) - max(merged[i][0], a)); i += 1
    return tot

def instances(cap):
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"])) for r in csv.DictReader(open(Path(cap) / "trace" / f"{case}.csv"))]
    b = [t for t, ty, _ in rows if ty == "TOKEN_BEG"]; lo, hi = b[1], b[3]
    pi, cur, isr, ci = [], None, [], None
    for t, ty, a in rows:
        if ty == "PI_ISSUE": cur = t
        elif ty == "PI_COMPLETE" and cur is not None: pi.append((cur, t)); cur = None
        elif ty == "ISR_ENTER": ci = t
        elif ty == "ISR_EXIT" and ci is not None: isr.append((ci, t)); ci = None
    pm, im = merge(pi), merge(isr); ps, is_ = [x[0] for x in pm], [x[0] for x in im]
    out, open_ = [], {}
    for t, ty, a in rows:
        if not lo <= t < hi: continue
        if ty == "STAGE_BEG": open_[a] = t
        elif ty == "STAGE_END" and a in open_:
            t0 = open_.pop(a); d = t - t0
            if d <= 0: continue
            io = overlap(im, is_, t0, t); net = d - io
            n = sum(1 for x in out if x[0] == a)
            out.append((a, net / T, overlap(pm, ps, t0, t) / max(d, 1), n))
    return out

def fit(pts):  # least squares dur = a + b*f
    n = len(pts); mx = mean(p[1] for p in pts); my = mean(p[0] for p in pts)
    sxx = sum((p[1] - mx) ** 2 for p in pts)
    b = sum((p[1] - mx) * (p[0] - my) for p in pts) / sxx if sxx else float("nan")
    return my - b * mx, b
res = {lab: {r: instances(c) for r, c in cs.items()} for lab, cs in caps.items()}
print(f"{case}: matched by (round, stage, ordinal) over tokens 1-3; diff = fast - ctrl (ISR time removed), f = share of the fast instance with a weight PI load in flight")
def grp(pairs):
    return (f"{mean(d for d, _ in pairs)*1000:+8.1f}us n={len(pairs):4d}") if pairs else "       -      n=   0"
for st in stages:
    pairs = []   # (diff_ms, f_fast, f_ctrl)
    for r in sorted(set(res["a2f"]) & set(res["a2c"])):
        c = {(a, n): (d, f) for a, d, f, n in res["a2c"][r]}
        for a, d, f, n in res["a2f"][r]:
            if a == st and (a, n) in c: pairs.append((d - c[(a, n)][0], f, c[(a, n)][1]))
    if not pairs: continue
    z = [(d, f) for d, f, _ in pairs if f < 0.02]; o = [(d, f) for d, f, _ in pairs if f > 0.98]; m = [(d, f) for d, f, _ in pairs if 0.02 <= f <= 0.98]
    a_, b_ = fit([(d, f) for d, f, _ in pairs])
    print(f"-- stage {st}: pairs {len(pairs)}, mean f_ctrl {mean(c for _,_,c in pairs):.3f}, mean diff {grp([(d,f) for d,f,_ in pairs])}")
    print(f"   f_fast<0.02 {grp(z)} | mid {grp(m)} | f_fast>0.98 {grp(o)} | fit diff = {a_*1000:+.1f}us + {b_*1000:+.1f}us*f_fast")
