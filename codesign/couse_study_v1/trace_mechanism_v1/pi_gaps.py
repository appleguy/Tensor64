"""PI busy/idle per token from x5v6 traces (MEASURED-PHYS trace; ANALYTIC aggregation). Gap = ISSUE(k+1) - COMPLETE(k)."""
import csv, sys, collections
TPS = 46_875_000
def analyze(p):
    rows = [(int(r["t_ticks"]), r["engine_src"], r["type"], int(r["arg"])) for r in csv.DictReader(open(p))]
    toks = [t for t, s, ty, a in rows if ty == "TOKEN_BEG"]
    iss, comp = {}, {}
    sd = []
    for t, s, ty, a in rows:
        if ty == "PI_ISSUE": iss.setdefault(a, t)
        elif ty == "PI_COMPLETE": comp.setdefault(a, t)
        elif ty in ("SD_JOB_BEG", "SD_JOB_END"): sd.append((t, ty))
    ks = sorted(iss)
    lo, hi = toks[1], toks[-1]          # tokens 1..2 complete periods (scorer metric uses TOKEN_BEG periods 1-2)
    busy = idle = 0; gaps = []
    for k0, k1 in zip(ks, ks[1:]):
        if k0 in comp:
            a, b = max(comp[k0], lo), min(iss[k1], hi)
            if b > a: idle += b - a; gaps.append((k1, (iss[k1] - comp[k0]) * 1000 / TPS))
        a, b = max(iss[k0], lo), min(comp.get(k0, iss[k0]), hi)
        if b > a: busy += b - a
    n = len(toks) - 2
    big = sorted(gaps, key=lambda g: -g[1])[:8]
    return busy * 1000 / TPS / n, idle * 1000 / TPS / n, (hi - lo) * 1000 / TPS / n, big
for p in sys.argv[1:]:
    b, i, w, big = analyze(p)
    print(f"{p.split('/')[-3][:32]:32s} PI busy {b:8.3f} idle {i:7.3f} span {w:8.3f} ms/token; largest gaps (k, ms): {[(k, round(g, 3)) for k, g in big]}")
