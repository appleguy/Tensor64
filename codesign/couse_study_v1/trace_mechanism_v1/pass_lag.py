"""Per-pass timeline of token 2 relative to TOKEN_BEG (MEASURED-PHYS traces), A vs B; plus PI completes."""
import csv, sys
TPS = 46_875_000
def tl(p, tok=2):
    rows = [(int(r["t_ticks"]), r["engine_src"], r["type"], int(r["arg"]), r["detail"]) for r in csv.DictReader(open(p))]
    tb = [t for t, s, ty, a, d in rows if ty == "TOKEN_BEG"]
    t0, t1 = tb[tok], tb[tok + 1]
    ev = []
    q = 0; qb = None
    for t, s, ty, a, d in rows:
        if not (t0 <= t < t1): continue
        if ty in ("PASS_BEG", "PASS_END", "PI_COMPLETE", "PI_ISSUE", "SD_JOB_BEG", "SD_JOB_END", "TOKEN_END"):
            ev.append(((t - t0) * 1000 / TPS, f"{ty}:{a}", q))
        if ty == "STAGE_BEG" and d == "quant": qb = t
        if ty == "STAGE_END" and d == "quant" and qb is not None: q += (t - qb) * 1000 / TPS; qb = None
    return ev
A, B = tl(sys.argv[1]), tl(sys.argv[2])
ka = {k: (t, q) for t, k, q in A}; kb = {k: (t, q) for t, k, q in B}
for k in [k for _, k, _ in A]:
    if k in kb:
        print(f"{k:16s} A {ka[k][0]:9.3f} B {kb[k][0]:9.3f} lag {kb[k][0] - ka[k][0]:+8.3f}   quant-cum A {ka[k][1]:7.3f} B {kb[k][1]:7.3f}")
