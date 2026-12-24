"""The plan without foresight: what the decoder can really do, because it learns a visit's experts only one visit ahead.

n1_rsp_ahead forecasts the next visit's experts after 3 of the 16 pairs of the visit before (29 of 32 right, n1_rsp.h); the exact list is there when that
visit's pairs are finished. So here a load waits for its route to be known as well as for its memory; the `miss` lowest-ranked experts of a visit are
known only at the exact time, and as many wrong ones are read for nothing. Which experts stay is decided by rank and pass alone: the chance that an
expert is used again in the layer's next visit, counted on other prompts. Memory is counted, not placed (flow.py)."""
import heapq
import numpy as np
import build as B, flow as F, shape as S, timing as T

def chances(routes):
    """[pass][rank]: how often an expert is used again at the layer's next visit (the next pass; after pass 3, the next token)"""
    a = np.zeros((3, 32)); n = np.zeros((3, 32))
    for r in routes:
        for t, x in enumerate(r):
            for v in range(15):
                if v < 10: q = x["visits"][v + 5]
                elif t + 1 < len(r) and r[t + 1]["pos"] == x["pos"] + 1: q = r[t + 1]["visits"][v - 10]
                else: continue
                q = set(q); a[v // 5] += [i in q for i in x["visits"][v]]; n[v // 5] += 1
    return a / n

class Online(F.Flow):
    """keep: least chance worth a slot, per pass. bet: an expert of the pass before with at least this chance is read again
    without waiting for the forecast; a wrong one is waste. early: {visit: k} dense transfers after the core moved ahead of that visit's experts."""
    def __init__(p, shape, tokens, chance, keep=(.5, .5, 2), slots=68, miss=3, ahead=3, early=None, bet=2, **k):
        p.chance, p.cut, p.miss, p.ahead, p.early, p.bet = chance, keep, miss, ahead, early or {}, bet; p.wasted = p.dropped = 0; p.last = {}; p.floor = -1; super().__init__(shape, tokens, set(), slots, **k)
    def life(p, *a): p.next = {}; p.chainnext = {}; p.chain = {}
    def take(p, n, before):
        e = -1
        while p.free < n:
            if p.back and p.back[0][0] < before: x, m = heapq.heappop(p.back); p.free += m; e = max(e, x); continue
            c = [o for o in p.live if p.live[o].get("score", 9) < 9]; assert c, "nothing left to give up"
            o = min(c, key=lambda o: p.live[o]["score"]); q = p.live.pop(o); p.evicted += 1; heapq.heappush(p.back, (q["last"], p.size(o)))
        p.free -= n; return max(e, p.floor)
    def matrix(p, t, j, o, stay):
        if o in p.live: q = p.live[o]; p.dense[t, j] = q["load"]; p.used(o, t, j if j < 11 else j + 15, B.key_dense(t, j), False)
        else: super().matrix(t, j, o, lambda o: False)
    def ahead_of(p, t, v):
        """coda and head transfers that go before this visit's experts, whole matrices at a time"""
        order = p.shape.dense_order()
        for j in range(11, 11 + p.early.get(v, 0)):
            if order[j] not in p.live: p.fetch(order[j], t, j + 15, B.key_pair(t, 16 * v + 1)); p.live[order[j]]["score"] = 9
    def visit(p, t, v, objs, stay):
        step = 11 + v; first = B.key_pair(t, 16 * v); layer = S.LAYERS[v % 5]; known = B.key_pair(t, 16 * (v - 1) + p.ahead) if v else B.key_dense(t, 9); exact = first if v else known; p.ahead_of(t, v)
        if v >= 5: o = objs[0]; objs = objs[1:]; q = p.fetch(o, t, step, first + 1); p.adapters[t, v] = q["load"]; p.used(o, t, step, first + 1, False)
        ask = set(objs)
        for o in [o for o in p.live if o.startswith(layer + ".x") and o not in ask]: q = p.live.pop(o); p.dropped += 1; heapq.heappush(p.back, (max(q["last"], known), p.size(o)))
        for o in objs:
            if o in p.live: p.live[o]["score"] = 8
        c = p.chance[v // 5]; rank = {o: i for i, o in enumerate(objs)}; keep = {o: c[i] >= p.cut[v // 5] for o, i in rank.items()}; key = lambda o: (keep[o], rank[o])
        have = sorted((o for o in objs if o in p.live), key=key); lack = [o for o in objs if o not in p.live]; late = [o for o in lack if v and rank[o] >= 32 - p.miss]; lack = [o for o in lack if o not in late]; order = []
        # the first pairs come from what is in memory or read first; arrivals that stay go last, as in Plan.visit
        old = p.last.get(v - 5, []) if v >= 5 else []; bets = [o for i, o in enumerate(old) if p.chance[v // 5 - 1][i] >= p.bet and o not in have]; p.last[v] = objs
        lack = [o for o in lack + late if o in bets] + sorted((o for o in lack if o not in bets), key=key); late = [o for o in late if o not in bets]
        wrong = [o for o in bets if o not in ask]
        for o in have + [(o, -1, known) for o in wrong] + lack + [(o, known, exact) for o in (lack + late)[:1] * len(late)] + late:
            k = len(order) // 2; ev = first + k + 1
            if isinstance(o, tuple):                                  # read for nothing: a bet or a forecast that was wrong; its slot is free again when that is known
                x, p.floor, till = o; w = p.take(T.SLOT, max(ev, p.floor + 1)); p.floor = -1; tick, free = p.gate(w); cuts = S.transfers(p.shape.obj[x])
                p.loads.append(B.Load("wrong", t, step, ev, tick, free, 0, tuple(n for _, n in cuts), tuple(c for c, _ in cuts))); heapq.heappush(p.back, (max(till, w), T.SLOT)); p.wasted += 1; continue
            if o not in p.live: p.floor = -1 if o in bets else exact if o in late else known; p.fetch(o, t, step, ev); p.floor = -1
            order.append((o, p.live[o]["load"])); q = p.live[o]; q["last"] = ev; p.uses.append(B.Use(o, t, step, 0, q["first"], ev, q["load"]))
            if keep[o]: q["score"] = c[rank[o]]
            else: p.live.pop(o); heapq.heappush(p.back, (ev, p.size(o)))
        p.members.append(order); p.needs.append([max(order[2 * k][1], order[2 * k + 1][1]) + 1 for k in range(16)])
