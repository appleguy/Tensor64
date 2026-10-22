"""Per-token fence lateness and stage compute time from x5v6 traces (MEASURED-PHYS traces; ANALYTIC aggregation)."""
import csv, sys, collections
TPS = 46_875_000
def load(p):
    rows = [(int(r["t_ticks"]), r["engine_src"], r["type"], int(r["arg"]), r["detail"]) for r in csv.DictReader(open(p))]
    return rows
def analyze(p, skip_first=1):
    rows = load(p)
    toks = [t for t, s, ty, a, d in rows if ty == "TOKEN_BEG"]
    ends = [t for t, s, ty, a, d in rows if ty == "TOKEN_END"]
    out = collections.defaultdict(float)
    pic = {}
    fbeg = {}
    stage_open = {}
    for t, s, ty, a, d in rows:
        # only tokens >= skip_first
        tok = sum(1 for x in toks if x <= t) - 1
        if tok < skip_first: 
            if ty == "PI_COMPLETE": pic[a] = t
            continue
        if ty == "PI_COMPLETE": pic[a] = t
        elif ty == "FENCE_BEG": fbeg[a] = t
        elif ty == "FENCE_END":
            b = fbeg.pop(a); out["fence_ms"] += (t - b)
            c = pic.get(a)
            if c is not None and c >= b: out["late_after_pi_ms"] += (t - c); out["n_late"] += 1
            elif c is not None: out["fence_pi_done_before_beg"] += 1
            out["n_fence"] += 1
        elif ty == "STAGE_BEG": stage_open[a] = (t, d)
        elif ty == "STAGE_END":
            b, name = stage_open.pop(a, (None, d))
            if b is not None: out["stage:" + (name or str(a))] += (t - b)
        elif ty == "CACHE_END": pass
        elif ty == "ISR_ENTER": out["_isr_b"] = t
        elif ty == "ISR_EXIT": out["isr_ms"] += t - out["_isr_b"]
        elif ty == "RSP_WAIT_BEG": out["_rw"] = t
        elif ty == "RSP_WAIT_END": out["rsp_wait_ms"] += t - out["_rw"]
        elif ty == "CACHE_BEG": out["_cb"] = t
        elif ty == "CACHE_END": out["cache_ms"] += t - out["_cb"]
    ntok = len(toks) - skip_first
    wall = (toks[-1] - toks[skip_first]) / (len(toks) - 1 - skip_first) if len(toks) - 1 > skip_first else None
    res = {k: (v * 1000 / TPS / ntok if k.endswith("_ms") or k.startswith("stage:") else v / ntok) for k, v in out.items() if not k.startswith("_")}
    res["wall_ms_tokbeg"] = wall * 1000 / TPS if wall else None
    return res
a, b = analyze(sys.argv[1]), analyze(sys.argv[2])
keys = sorted(set(a) | set(b), key=lambda k: -abs(b.get(k, 0) - a.get(k, 0)))
print(f"{'per token (tokens 1-3)':40s} {'A':>10s} {'B':>10s} {'B-A':>9s}")
for k in keys:
    x, y = a.get(k, 0) or 0, b.get(k, 0) or 0
    if abs(y - x) > 0.01 or k in ("fence_ms", "n_fence", "late_after_pi_ms", "wall_ms_tokbeg"):
        print(f"{k:40s} {x:10.3f} {y:10.3f} {y - x:+9.3f}")
