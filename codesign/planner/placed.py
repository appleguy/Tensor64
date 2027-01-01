"""Addresses back into the plan: the flow plan's queue order with each load at its CP-SAT address and gated by the exact users below it.
The periodic schedule of the flow plan satisfies every gate, so the replay can only be as fast or faster (max-plus systems are monotone)."""
import copy, sys
import build as B, flow as F, place as P, timing as T, bound as D, shape as S

def rebuild(f, pb, addr, t=2):
    """f: flow plan; pb, addr: its placement problem and the answer. Returns a Plan with addresses and gates, same order."""
    N = len(f.tokens); q = copy.copy(f); where = {}
    for it, a in zip(pb["items"], addr): where[it["name"], it["step"]] = a
    by = {}                                                            # which stay of the object serves this step of a settled token
    for u in f.uses:
        if u.token == t: l = f.loads[u.load]; by[u.obj, u.step] = where.get((u.obj, l.step), where.get((u.obj, -1)))
    last = {}
    for u in f.uses:
        for i in range(u.first, u.load + 1): last[i] = max(last.get(i, -1), u.end)
    regions = []; loads = []; off = {}; start = {}
    for i, l in enumerate(f.loads):
        k = (l.obj, l.token, l.step); a = by[l.obj, l.step] + off.get(k, 0); n = sum(l.lengths); off[k] = off.get(k, 0) + n; e = -1; start[i] = a; keep = []
        for r in regions:                                             # [lo, hi, last use]
            if r[0] < a + n and a < r[1]:
                e = max(e, r[2])
                if r[0] < a: keep.append((r[0], a, r[2]))
                if r[1] > a + n: keep.append((a + n, r[1], r[2]))
            else: keep.append(r)
        assert e < l.need, ("the region is still in use when the load is needed", l, e)
        regions = keep + [(a, a + n, last[i])]; tick, free = f.gate(e); loads.append(l._replace(addr=a, tick=tick, free=free))
    q.loads = loads; q.uses = [u._replace(addr=start[u.first]) for u in f.uses]; q.spare = regions; return q

def best(shape, tokens, slots=68, relax=(0, 2, 4, 6, 8, 10, 12, 14), cuts=(.5, .9), seconds=None, workers=8, log=None, repeat=None, limit=8, frag=(0,), rough=False, **k):
    """The repeating plan for a cycle of tokens. relax: slots withheld from the bound's keep decision, so that memory is left for prefetch."""
    c = len(tokens); lb = None; cand = []; run = tokens * (repeat or (5 if c == 1 else 3))
    for r in relax:
        s = D.solve(shape, tokens, slots - r, **k); lb = lb or s
        for cut in cuts:
            keep = {(g[0], g[1]) for g, v in s["keep"].items() if v > cut}
            for fr in frag:
                p = F.Flow(shape, run, keep, slots, frag=fr, cyclic_len=33 * c, joined=bool(k.get("joined")), aligned=bool(k.get("aligned")))
                m = p.run(); cand.append(((m.ends[-1] - m.ends[-1 - c]) / c, len(cand), p, m, (r, cut, fr)))
    cand.sort(key=lambda x: x[:2])
    if rough: return lb, cand
    for per, _, p, m, how in cand[:limit]:
        if c > 1: raise NotImplementedError
        pb = F.problem(p, m); a = P.solve(pb, seconds, workers)
        if log: log(f"flow {per:.2f} ms, withheld {how}: {a['status']} in {a['seconds']:.1f} s")
        if "addr" in a: q = rebuild(p, pb, a["addr"]); return lb, q, q.run(), dict(flow=per, how=how, status=a["status"], seconds=a["seconds"], tried=len(cand))
    return lb, None, None, None

if __name__ == "__main__":                                            # python placed.py prompt position out.json [seconds] [workers]
    import json, export as X, check as C
    pr, pos, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sec, wk = (float(sys.argv[4]) if len(sys.argv) > 4 else None), (int(sys.argv[5]) if len(sys.argv) > 5 else 8)
    s = S.Shape(); tok = {t["pos"]: t["visits"] for t in S.routes()[pr]}[pos]
    lb, q, m, info = best(s, [tok], relax=range(0, 17, 2), cuts=(.2, .5, .8, .95), frag=(0, 15000, 30000), seconds=sec, workers=wk, limit=30, log=lambda x: print(x, flush=True))
    d = X.export(s, q, m, lb, info, prompt=pr, position=pos); json.dump(d, open(out, "w")); bad = C.check(d, s, tok)
    print("bound %.2f" % lb["period"], "period %.2f" % d["period_ms"], "gap %.2f%%" % d["gap_percent"], [round(b - a, 2) for a, b in zip([0] + m.ends, m.ends)], info); print("\n".join(bad[:20]) or "all checks pass")
