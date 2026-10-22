import csv, sys, collections
TPS = 46_875_000
def per_pass(p, tok=2):
    rows = [(int(r["t_ticks"]), r["type"], int(r["arg"]), r["detail"]) for r in csv.DictReader(open(p))]
    tb = [t for t, ty, a, d in rows if ty == "TOKEN_BEG"]
    cur = -1; qb = None; out = collections.defaultdict(lambda: [0.0, 0])
    for t, ty, a, d in rows:
        if t < tb[tok] or t >= tb[tok + 1]: continue
        if ty == "PASS_BEG": cur = a
        if ty == "STAGE_BEG" and d == "quant": qb = t
        if ty == "STAGE_END" and d == "quant" and qb is not None:
            out[cur][0] += (t - qb) * 1000 / TPS; out[cur][1] += 1; qb = None
    return out
A, B = per_pass(sys.argv[1]), per_pass(sys.argv[2])
print(" ".join(f"p{p}:{B[p][0] - A[p][0]:+.2f}" for p in sorted(A)))
print("n quant per pass A", [A[p][1] for p in sorted(A)][:6], "B", [B[p][1] for p in sorted(B)][:6])
