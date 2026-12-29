"""From a keep/fetch choice to an executable plan: queue order, RDRAM addresses, release gates and pair order for a run of tokens.

The cart queue is in order of need (earliest deadline first, optimal for one bus when nothing blocks its head). A load may start when the last user of the
memory below it has finished; that moment is a gate the decoder's loader already knows (ld_item.tick: expert pairs finished, ld_item.need: dense
matrices finished). Inside a visit the experts are a sum of integers, so their order is free: first those in memory that will not be kept, then
those that stay, then the arrivals in order."""
import bisect, random
from collections import namedtuple
if __package__:
    from . import shape as S, timing as T
else:
    import shape as S, timing as T
INF = 1 << 60
Load = namedtuple("Load", "obj token step need tick free addr lengths cards")   # need: event of first use
Use = namedtuple("Use", "obj token step addr first end load")

def key_dense(t, j): return t * 1000 + (j if j < 11 else 300 + j) + 1          # event: dense matrix j of token t is finished
def key_ask(t, j):
    """a load that matrix j needs may wait for any event before this one: what the program has released when it asks for j (timing.skeleton's order)"""
    if not ASKED:
        f = 0
        for o in T.skeleton()[0]:
            if o[0] == "free": f = max(f, o[1])
            elif o[0] == "dense": ASKED.append(f)
    return key_dense(t, j) - 1 + (ASKED[j] >= j > 0)
ASKED = []
def key_pair(t, k): return t * 1000 + 20 + k                                    # event: k pairs of token t are finished (1..240)

class Plan:
    def __init__(p, shape, tokens, keep, slots, joined=False, cyclic_len=None, aligned=False, est=None, top=0, lead=0, pieces=False, booked=(), noise=0, seed=0):
        p.shape, p.tokens, p.slots, p.pool = shape, tokens, slots, slots * T.SLOT; p.loads = []; p.needs = []; p.dense = {}; p.adapters = {}
        p.live = {}; p.regions = []; p.uses = []; p.evicted = 0; p.joined, p.aligned = joined, aligned; p.members = []; p.top, p.lead, p.pieces = top, lead, pieces; p.booked = booked; p.noise = noise; p.rng = random.Random(seed)
        p.est = sorted(est) if est else None; p.estk = [a for a, _ in p.est] if est else None; p.life(shape, tokens, keep, cyclic_len)
        i = 0
        for t, visits in enumerate(tokens):
            for name, objs, _ in shape.steps(visits):
                n = cyclic_len; stay = lambda o: (o, i % n if n else i) in keep
                if name.startswith("visit"): p.visit(t, int(name[5:]), objs, stay)
                else: p.matrix(t, shape.dense_order().index(name), objs[0], stay)
                i += 1

    def life(p, shape, tokens, keep, n):
        """end[object, step number]: key of the last use in the chain of kept gaps that starts at this use."""
        seq = []; uses = {}
        for t, visits in enumerate(tokens):
            for name, objs, _ in shape.steps(visits):
                j = len(seq); m = j % 33; seq.append(t * 1000 + (m + 1 if m < 11 else 20 + 16 * (m - 11) if m < 26 else 285 + m))
                for o in objs: uses.setdefault(o, []).append(j)
        p.chain = {}
        for o, u in uses.items():
            for a in range(len(u) - 1, -1, -1): p.chain[o, u[a]] = p.chain[o, u[a + 1]] if a + 1 < len(u) and (o, u[a] % n if n else u[a]) in keep else seq[u[a]]

    def when(p, before):
        """the event at which the bus reached the load for this use in the plan before this one"""
        if not p.est: return -1
        i = bisect.bisect_right(p.estk, before) - 1; return p.est[max(i, 0)][1] - p.lead + (p.rng.randint(-p.noise, p.noise) if p.noise else 0)

    # memory: regions = [lo, hi, release event, object]; one entry per live or last occupant
    def blockers(p, lo, hi): return [r for r in p.regions if r[0] < hi and lo < r[1]]
    def place(p, o, before, end=0):
        """address whose present users finish first; before: the event at which o itself is needed."""
        n = p.shape.obj[o].bytes; best = None; est = p.when(before); far = end // 1000 > before // 1000 or end % 1000 > 285 > before % 1000; edge = (p.slots - p.top) * T.SLOT
        if n <= T.SLOT: starts = range(0, p.pool - T.SLOT + 1, T.SLOT); room = T.SLOT
        else: starts = sorted({s * T.SLOT for s in range(p.slots)} | {(r[1] + 15) & ~15 for r in p.regions if r[1] - r[0] > T.SLOT}); room = n + 16
        ends = {}
        for a in starts:
            if a + room > p.pool: continue
            b = p.blockers(a, a + room); e = max((r[2] for r in b), default=-1); inf = (sum(before <= r[2] < INF for r in b), sum(r[2] >= INF for r in b))
            clash = sum(est < g < end and lo < a + room and a < hi for lo, hi, g in p.booked) if n <= T.SLOT else 0
            waste = sum((min(r[1], a + room) - max(r[0], a)) * max(r[2], est) for r in b) + (room - sum(min(r[1], a + room) - max(r[0], a) for r in b)) * est if n > T.SLOT else 0
            c = ((inf, waste, a + room > edge, e, a) if p.pieces else (inf, max(e, est), a + room > edge, waste, e, a)) if n > T.SLOT else (inf, max(e, est), clash, (a >= edge) != far if p.top else 0, -e if p.est else e, a)
            if best is None or c < best[0]: best = (c, a, e, b)
        _, a, e, b = best
        if e >= before:                                              # memory is full of things to keep: give up the one used last
            for r in b:
                if r[2] >= INF or r[2] >= before:
                    assert r[3] in p.live, (o, r); q = p.live.pop(r[3]); r[2] = q["last"]; p.evicted += 1
            e = max(r[2] for r in b)
            assert e < before, (o, e, before)
        under = [tuple(r) for r in b]
        for r in b:
            p.regions.remove(r)
            # what sticks out of the new object's range keeps its old release event
            if r[0] < a: p.regions.append([r[0], a, r[2], r[3]])
            if r[1] > a + room: p.regions.append([a + room, r[1], r[2], r[3]])
        reg = [a, a + room, INF, o]; p.regions.append(reg); return a, e, reg, under

    def gate(p, e):
        """release event -> the decoder's two gates: ld_item.tick (pairs finished) and ld_item.need (dense matrices finished)"""
        t0, r = divmod(e, 1000)
        if e < 0: return 0, 0
        return (t0 * 240 + r - 20, 0) if 20 < r <= 260 else (0, t0 * 18 + (r - 300 if r >= 300 else r))

    def fetch(p, o, t, step, before):
        obj = p.shape.obj[o]; cuts = S.transfers(obj, not p.joined) if not (p.aligned and obj.kind == "expert") else [(obj.pieces[0][0], obj.bytes)]
        a, e, reg, under = p.place(o, before, p.chain[o, 33 * t + step]); first = len(p.loads)
        if p.pieces and len(under) > 1 and obj.kind == "dense":        # each transfer waits only for the memory below it
            at = a
            for c, n in cuts:
                tick, free = p.gate(max((r[2] for r in under if r[0] < at + n and at < r[1]), default=-1)); p.loads.append(Load(o, t, step, before, tick, free, at, (n,), (c,))); at += n
        else: tick, free = p.gate(e); p.loads.append(Load(o, t, step, before, tick, free, a, tuple(n for _, n in cuts), tuple(c for c, _ in cuts)))
        q = p.live[o] = dict(reg=reg, addr=a, first=first, load=len(p.loads) - 1, last=0, start=e); return q

    def used(p, o, t, step, event, stay):
        q = p.live[o]; q["last"] = event; p.uses.append(Use(o, t, step, q["addr"], q["first"], event, q["load"]))
        if not stay: q["reg"][2] = event; p.live.pop(o)

    def matrix(p, t, j, o, stay):                                 # matrix j is asked for while the RSP may still read matrix j - 1
        step = j if j < 11 else j + 15; q = p.live.get(o) or p.fetch(o, t, step, key_ask(t, j)); p.dense[t, j] = q["load"]; p.used(o, t, step, key_dense(t, j), stay(o))

    def visit(p, t, v, objs, stay):
        step = 11 + v; first = key_pair(t, 16 * v)
        if v >= 5:
            o = objs[0]; objs = objs[1:]; q = p.live.get(o) or p.fetch(o, t, step, first + 1); p.adapters[t, v] = q["load"]; p.used(o, t, step, first + 1, stay(o))
        have = sorted((o for o in objs if o in p.live), key=lambda o: (stay(o), p.live[o]["load"])); lack = sorted((o for o in objs if o not in p.live), key=lambda o: (stay(o), objs.index(o)))
        order = []; todo = have + lack
        for o in have: p.live[o]["pin"] = True
        while todo:
            o = todo.pop(0); k = len(order) // 2; ev = first + k + 1
            if o not in p.live: p.fetch(o, t, step, ev)              # may evict a kept one that this visit still needs: it is then fetched again
            order.append((o, p.live[o]["load"])); p.used(o, t, step, ev, stay(o))
        p.members.append(order); p.needs.append([max(order[2 * k][1], order[2 * k + 1][1]) + 1 for k in range(16)])

    # execution in tensor64-speed's replay
    def ops(p):
        sk, setup = T.skeleton(); out = [("put", i, sum(l.lengths), l.free, l.tick) for i, l in enumerate(p.loads)] + [("resume",)]; v = -1
        for t in range(len(p.tokens)):
            for o in sk:
                if o[0] == "dense": out.append(("need", p.dense[t, o[1]] + 1))
                elif o[0] == "adapter": out.append(("need", p.adapters[t, o[1]] + 1))
                elif o[0] == "pairs": out.append(("pairfirst", p.needs[15 * t + o[1]][0]))
                elif o[0] == "free": out.append(("free", o[1] + 18 * t))
                else: out.append(o)
        return out, p.needs, list(range(1, 240 * len(p.tokens) + 1)), setup

    def run(p, **over):
        m = T.machine(T.Cart, len(p.tokens), **over); m.split = {i: l.lengths for i, l in enumerate(p.loads)}
        T.speed.replay(*p.ops(), m)
        n = len(p.tokens); m.ends = [next(at for at, f in m.marks if f >= 18 * (t + 1)) for t in range(n)]; return m

def reached(p, m):
    """[(first-use event, event at which its load began)] of a finished run, to steer the next placement."""
    import numpy as np
    pairs = [r[1] for r in m.rsp if r[2] == T.speed.PAIR]; ev = [(x, (i // 240) * 1000 + 21 + i % 240) for i, x in enumerate(pairs)]
    seen = {}
    for a, f in m.marks: seen.setdefault(f, a)
    ev += [(a, key_dense((f - 1) // 18, (f - 1) % 18)) for f, a in seen.items() if f]; ev.sort(); at = [a for a, _ in ev]; begin = {}
    for a, _, i, _ in m.bus: begin.setdefault(i, a)
    out = {}
    for i, l in enumerate(p.loads): k = bisect.bisect_right(at, begin[i]) - 1; out.setdefault(l.need, ev[k][1] if k >= 0 else -1)
    return list(out.items())

def booked(p, est):
    """[(lo, hi, event)]: where the matrices of a finished plan lie and when the bus wanted their memory"""
    e = dict(est); return [(l.addr, l.addr + sum(l.lengths), e[l.need]) for l in p.loads if len(l.obj) > 5 and p.shape.obj[l.obj].kind == "dense"]

def bookings(p, m):
    """(address range, from, to, object): memory is taken from the first byte of a load to the end of its last use."""
    begin = {}; 
    for a, b, i, n in m.bus: begin.setdefault(i, a)
    pairs = [r for r in m.rsp if r[2] == T.speed.PAIR]; last = {}
    done = [next(at for at, f in m.marks if f >= j + 1) for j in range(18 * len(p.tokens))]
    for u in p.uses:
        t, r = divmod(u.end, 1000); at = pairs[t * 240 + r - 21][1] if 20 < r <= 260 else done[t * 18 + (r - 300 if r >= 300 else r) - 1]
        
        for i in range(u.first, u.load + 1): last[i] = max(last.get(i, 0), at)
    return [(l.addr, l.addr + sum(l.lengths), begin[i], last[i], l.obj) for i, l in enumerate(p.loads)]
