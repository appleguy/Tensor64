"""The joint lower bound: cart time, memory and compute in one linear program over a token that repeats for ever (or over a run of real tokens).

Variables: when each event happens; how much of each kind of load has arrived by each event (A, a fluid); which gaps between two uses an object spends in
memory (x, 0..1); how much memory is released. Constraints: events keep the longest-path distances of graph.py; between two events the bus delivers no
more than the time allows; what a launch reads has arrived; bytes in memory never exceed the pool. Every executable plan with the decoder's order of
work and the core matrices pinned satisfies them all, so the optimum is a lower bound on the period under those two assumptions. Not in the bound:
placement, whole loads, queue order, CPU polls. Its dual prices say what each millisecond, byte and MB/s is worth."""
import numpy as np
from ortools.linear_solver import pywraplp
import cache, graph, shape as S, timing as T
CLS = ("whole", "split", "dense")

def edges(sep, h, span):
    """Non-redundant longest-path distances from event i to events i+1 .. i+span (cyclic run of h events, sep over two runs)."""
    out = []
    for i in range(h):
        J = np.arange(i + 1, min(i + 1 + span, sep.shape[1])); w = sep[i, J]
        for a, j in enumerate(J):
            if not np.isfinite(w[a]): continue
            if a and (w[:a] + sep[J[:a], j]).max() >= w[a] - 1e-9: continue
            out.append((i, int(j), float(w[a])))
    return out

def solve(shape, tokens, slots, mbs=None, per=None, gap=None, joined=False, aligned=False, dur=None, cpu=None, extra=0, span=80, free_cart=False, log=False, frozen=False, pool=None, known=None):
    """Period per token and the choice behind it. joined/aligned: dense matrices in page-long transfers / no expert across a page edge."""
    c = T.calibration(); mbs = mbs or c["mbs"]; ov = ((c["per"] if per is None else per) + (c["gap"] if gap is None else gap)) / 1000; N = len(tokens)
    # known: when the experts of a visit are known (None: always, the clairvoyant bound). n: after n pairs of the visit before it, and for the first visit
    # of a token after the last stem matrix; (n, True): the first visit's are guessed right at any time. Loads before that moment would be bets.
    names, at, sep, _ = graph.evaluate(N + 1, dur=dur and {k: v for k, v in dur.items()}, cpu=cpu); ne = len(names) // (N + 1); h = ne * N
    seq, uses, gaps = cache.windows(shape, tokens, True); n = len(seq); lp = pywraplp.Solver.CreateSolver("GLOP"); inf = lp.infinity()
    cap = (pool or slots * T.SLOT) / 1e6; obj = shape.obj
    def cls(o): return "dense" if obj[o].kind != "expert" else "split" if len(S.transfers(obj[o])) > 1 and not aligned else "whole"
    def cost(o): return obj[o].bytes / mbs / 1000 + ov * (1 if cls(o) == "whole" else len(S.transfers(obj[o], not joined)))
    x = {g: lp.NumVar(0, 0 if frozen else 1, "") for g in gaps if obj[g[0]].kind != "resident"}
    into = {(g[0], g[2] % n): v for g, v in x.items()}; outof = {(g[0], g[1]): v for g, v in x.items()}
    E = [lp.NumVar(-inf, inf, "") for _ in range(h)]; P = lp.NumVar(0, inf, "period"); lp.Add(E[0] == 0)
    for i, j, w in edges(sep, h, span): lp.Add(E[j % h] + (P if j >= h else 0) - E[i] >= w)
    A = {k: [lp.NumVar(0, inf, "") for _ in range(h + 1)] for k in CLS}   # arrived by event i, in objects (experts) or in ms of bus time (dense), from the run's start
    I0 = {k: lp.NumVar(0, inf, "") for k in CLS}; O0 = lp.NumVar(0, inf, ""); XB = obj["A.x0"].bytes / 1e6; xt = {"whole": XB * 1000 / mbs + ov, "split": XB * 1000 / mbs + 2 * ov}
    # dense: bus time per byte differs a little between matrices; the inventory is kept in bytes at the best rate, and the rest is charged where it is used
    dn = {o: obj[o].bytes / 1e6 for o in obj if cls(o) == "dense"}; rate = min(cost(o) / dn[o] for o in dn if obj[o].kind != "resident")
    for k in CLS:
        for i in range(h): lp.Add(A[k][i + 1] >= A[k][i])
        lp.Add(A[k][0] == 0)
    bus = []
    for i in range(h):                                                # interval i: from event i to event i+1; A[i+1] counts what has arrived by its end
        t = (E[i + 1] if i + 1 < h else P) - E[i]
        bus.append(lp.Add(xt["whole"] * (A["whole"][i + 1] - A["whole"][i]) + xt["split"] * (A["split"][i + 1] - A["split"][i]) + rate * (A["dense"][i + 1] - A["dense"][i]) <= (t if not free_cart else 1e6)))
    need = {k: 0 for k in CLS}; released = 0; mem = []; own = 0
    index = {name: i for i, (_, name, _, _) in enumerate(seq[:n // N])}; order = shape.dense_order(); m = n // N; place = {q: i for i, q in enumerate(names)}
    H = K = None
    for i, (t, k, kind, d) in enumerate(names[:h]):
        if kind == "pair": v, r = divmod(d, 16); step = t * m + 11 + v
        elif kind == "adapter": step = t * m + 11 + d; o = f"{S.LAYERS[d % 5]}{d // 5 + 1}.adapter"
        else: step = t * m + (d if d < 11 else d + 15); o = order[d]
        if k == "D":
            if kind != "pair": need["dense"] = need["dense"] + dn[o] * (1 - into[o, step]); lp.Add(A["dense"][i] + I0["dense"] >= need["dense"])
            else:
                ex = [e for e in seq[step][2] if obj[e].kind == "expert"]
                if r == 0:
                    H = sum(into[e, step] for e in ex); K = sum(outof[e, step] for e in ex); before = need["whole"] + need["split"]; rel0 = released
                    if known is not None:
                        ahead, bet = known if isinstance(known, tuple) else (known, False); z = place[t, "C", "pair", 16 * v + ahead - 17] if v else place[t, "C", "dense", 10]
                        if v or not bet: lp.Add(A["whole"][z] + A["split"][z] + I0["whole"] + I0["split"] <= before)
                    for q in ("whole", "split"): need[q] = need[q] + sum(1 - into[e, step] for e in ex if cls(e) == q)
                lp.Add(A["whole"][i] + A["split"][i] + I0["whole"] + I0["split"] >= before + 2 * r + 2 - H)
                if r == 15:
                    for q in ("whole", "split"): lp.Add(A[q][i] + I0[q] >= need[q])
        else:
            if kind != "pair": released = released + dn[o] * (1 - outof[o, step]); rel0 = released
            else: q = lp.NumVar(0, 2 * r + 2, ""); lp.Add(q <= 32 - K); released = rel0 + XB * (q if r < 15 else 32 - K)
        mem.append(lp.Add(O0 + XB * (A["whole"][i + 1] + A["split"][i + 1]) + A["dense"][i + 1] - released <= cap))
    wrap = sum(v * obj[g[0]].bytes / 1e6 for g, v in x.items() if g[2] >= n)
    lp.Add(O0 >= XB * (I0["whole"] + I0["split"]) + I0["dense"] + wrap)
    for q in CLS: lp.Add(A[q][h] == need[q])                          # the run repeats
    lp.Minimize(P); st = lp.Solve(); assert st == 0, st
    val = lambda e: e.solution_value()
    inv = [XB * (val(A["whole"][i]) + val(A["split"][i]) + val(I0["whole"]) + val(I0["split"])) + val(A["dense"][i]) + val(I0["dense"]) for i in range(h)]
    return dict(period=val(P) / N, keep={g: val(v) for g, v in x.items() if val(v) > 1e-6}, events=[val(e) for e in E], names=names[:h], fetched_mb=(XB * (val(A["whole"][h]) + val(A["split"][h])) + val(A["dense"][h])) / N,
                bus_ms=sum(val(A[q][h]) * r for q, r in (("whole", xt["whole"]), ("split", xt["split"]), ("dense", rate))) / N,
                slot_price=-sum(b.dual_value() for b in mem) / N * T.SLOT / 1e6, mem_price=[-b.dual_value() for b in mem], bus_price=[-b.dual_value() for b in bus],
                curves={k: [val(I0[k]) + val(v) for v in A[k]] for k in CLS}, seq=seq, iterations=lp.iterations(), rows=lp.NumConstraints(), cols=lp.NumVariables())
