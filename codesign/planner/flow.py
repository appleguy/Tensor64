"""Step 1 of the plan: queue order and gates with memory counted, not placed. A load may start when enough bytes have been given back in total.
Step 2 (place.py) finds addresses for the lifetimes that come out of the replay. The difference between the two periods is what fragmentation costs."""
if __package__:
    from . import build as B, timing as T, shape as S
else:
    import build as B, timing as T, shape as S

class Flow(B.Plan):
    """Same walk through the token as Plan; memory is a number. frag: bytes lost per matrix. swaps: {(object, token, step)} kept gaps given up."""
    def __init__(p, shape, tokens, keep, slots, frag=0, **k):
        p.free = slots * T.SLOT; p.back = []; p.frag = frag; super().__init__(shape, tokens, keep, slots, **k)
    def size(p, o): n = p.shape.obj[o].bytes; return T.SLOT if n <= T.SLOT else n + p.frag
    def take(p, n, before):
        import heapq
        e = -1
        while p.free < n:
            if p.back and p.back[0][0] < before: x, m = heapq.heappop(p.back); p.free += m; e = max(e, x); continue
            # nothing comes back in time: give up a kept object that this visit has not pinned, the one whose next use is last
            o = max((o for o in p.live if not p.live[o].get("busy")), key=lambda o: p.next[o]); q = p.live.pop(o); p.evicted += 1; heapq.heappush(p.back, (q["last"], p.size(o)))
        p.free -= n; return e
    def fetch(p, o, t, step, before):
        obj = p.shape.obj[o]; cuts = S.transfers(obj, not p.joined) if not (p.aligned and obj.kind == "expert") else [(obj.pieces[0][0], obj.bytes)]
        first = len(p.loads); size = p.size(o)
        if obj.kind == "dense":
            for i, (c, n) in enumerate(cuts):
                tick, free = p.gate(p.take(n + (p.frag if not i else 0), before)); p.loads.append(B.Load(o, t, step, before, tick, free, 0, (n,), (c,)))
        else: tick, free = p.gate(p.take(size, before)); p.loads.append(B.Load(o, t, step, before, tick, free, 0, tuple(n for _, n in cuts), tuple(c for c, _ in cuts)))
        q = p.live[o] = dict(reg=[0, 0, 0], addr=0, first=first, load=len(p.loads) - 1, last=0); return q
    def used(p, o, t, step, event, stay):
        import heapq
        q = p.live[o]; q["last"] = event; p.uses.append(B.Use(o, t, step, 0, q["first"], event, q["load"]))
        if stay: p.next[o] = p.chainnext.get((o, 33 * t + step), B.INF)
        else: p.live.pop(o); heapq.heappush(p.back, (event, p.size(o)))
    def life(p, shape, tokens, keep, n):
        super().life(shape, tokens, keep, n); p.next = {}; p.chainnext = {}; last = {}
        for (o, j) in sorted(p.chain, key=lambda x: x[1]):
            if o in last: p.chainnext[o, last[o]] = j
            last[o] = j

def problem(p, m, t=2, name=""):
    """Lifetimes of the objects loaded for token t of a settled run, as a placement problem."""
    e = m.ends; period = e[t] - e[t - 1]; t0 = e[t - 1]; bk = B.bookings(p, m); items = {}
    for i, l in enumerate(p.loads):
        if l.token != t: continue
        it = items.setdefault((l.obj, l.step), dict(name=l.obj, step=l.step, expert=p.shape.obj[l.obj].kind != "dense", bytes=p.shape.obj[l.obj].bytes, pieces=[], loads=[]))
        it["pieces"].append([sum(x[1] for x in it["pieces"]), sum(l.lengths), bk[i][2] - t0, bk[i][3] - t0]); it["loads"].append(i)
    again = {l.obj for l in p.loads if l.token == t}
    for o in sorted({l.obj for l in p.loads if l.token < t} - again):
        if any(u.obj == o and u.token == t for u in p.uses):            # never given up: holds its place for the whole period
            n = p.shape.obj[o].bytes; items[o, -1] = dict(name=o, step=-1, expert=p.shape.obj[o].kind != "dense", bytes=n, pieces=[[0, n, 0, period]], loads=[])
    return dict(name=name, period=period, pool=p.slots * T.SLOT, slot=T.SLOT, items=list(items.values()))
