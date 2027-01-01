"""Homes and schedule together, for any model whose tokens are ordered uses of stored things. No model names, sizes or machine rates in here.

A Thing has bytes and the memories it may live in. A Use is one block consumed by compute, in program order. Three levels: "ram" (used in place), "cart"
(one bus transfer before each use) and the card (one read, then one transfer). A gate marks uses whose identity is known only after an earlier use.

bound(...)   linear program: no plan in the stated family is faster. Homes may be fractions, reads and transfers are fluids, guesses are perfect.
pack(...)    addresses for things in windows, with alignment and guard bytes.
check(...)   exact test of an emitted plan: homes, addresses against time, arrival before use, one job per device, guesses never trusted.
Times are microseconds, sizes bytes. Author: t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
from dataclasses import dataclass
from collections import defaultdict


@dataclass(frozen=True)
class Thing:
    id: object
    bytes: int
    places: tuple = ("cart",)      # of "ram", "cart", "card". One home; a card home means a read for every token that uses it
    after: object = None           # resident in cart only if this one is (a prefix of a sequential read)
    pad: int = 0                   # guard and alignment bytes that its cart or ram home costs


@dataclass(frozen=True)
class Use:
    thing: object
    compute: float                 # processor time from arrival (and the use before) to the end of the use
    bus: float                     # transfer, its start included
    read: float = 0.0              # least card time for its bytes inside the longest allowed read
    jump: float = 0.0              # extra card time if any later part of the same run has to be read. Put it on the last use of the run
    gate: int | None = None        # index into Token.gates
    warm: bool = True              # False: this token cannot find it resident, whatever its home (first call of the session)
    guess: bool = True             # False: no guess rule in the family reads it before its gate


@dataclass(frozen=True)
class Token:
    uses: tuple
    gates: tuple                   # (index of the use that decides, delay after its end)
    tail: float = 0.0              # processor time after the last use


def bound(things, tokens, ram, cart, landing, buffer=None, fixed_ram=None, fixed_cart=None, solver="highs", seconds=None):
    """Mean token time that no plan beats. ram, cart: bytes to share out. landing: bytes of transfer landing space.
    buffer: largest early-read buffer (its bytes come out of cart), None for free choice, 0 for no early reads.
    Left out, so the bound stays below every real plan: whole reads, page counts, landings of things that may live in ram, wrong guesses, posting delays."""
    from ortools.linear_solver.python import model_builder as mb
    m = mb.Model(); by = {t.id: t for t in things}; R = {}; C = {}
    for t in things:
        if "ram" in t.places and len(t.places) > 1: R[t.id] = m.new_num_var(0, 1, "")
        if "card" in t.places: C[t.id] = m.new_num_var(0, 1, "")
    for k, v in (fixed_ram or {}).items(): m.add(R[k] == v)
    for k, v in (fixed_cart or {}).items(): m.add(C[k] == v)
    for t in things:
        if t.after is not None and t.id in C: m.add(C[t.id] <= C[t.after])
    size = lambda k: by[k].bytes + by[k].pad; B = m.new_num_var(0, cart if buffer is None else buffer, "")
    always = sum(size(t.id) for t in things if t.places == ("cart",))
    if R: m.add(mb.LinearExpr.weighted_sum(list(R.values()), [size(k) for k in R]) <= ram)
    spill = [k for k in R if "card" not in by[k].places]                       # their cart copy goes when they live in ram
    m.add(mb.LinearExpr.weighted_sum(list(C.values()) + [B] + [R[k] for k in spill], [size(k) for k in C] + [1] + [-size(k) for k in spill]) <= cart - always - sum(size(k) for k in spill))
    ends = []
    for tok in tokens:
        n = len(tok.uses); P = [m.new_num_var(0, 1e9, "") for _ in range(n)]; U = [m.new_num_var(0, 1e9, "") for _ in range(n)]; D = None; now = None; early = defaultdict(list); card = []; ck = []; run = []
        for i, u in enumerate(tok.uses):
            t = by[u.thing]; free = t.places == ("ram",); r = R.get(t.id)
            bus = 0 if free else u.bus if r is None else u.bus - u.bus * r
            if i: m.add(P[i] >= P[i - 1] + bus); m.add(U[i] >= U[i - 1] + u.compute)
            else: m.add(P[i] >= bus)
            m.add(U[i] >= P[i] + u.compute)
            if u.gate is None: run = []; continue
            g, lag = tok.gates[u.gate]
            if u.gate != now: now = u.gate; D = None; run = []; m.add(P[i] >= U[g] + lag + bus)
            run.append((i, t.bytes)); live = 0
            for j, z in reversed(run):                                         # the landing of j must be free before i starts
                live += z
                if live > landing: m.add(P[i] - u.bus >= U[j]); break
            c = C.get(t.id) if u.warm else None
            if "card" not in t.places: continue
            e = m.new_num_var(0, 1, "") if u.guess and buffer != 0 else None
            stay = [x for x in (c, e) if x is not None]
            if e is not None: early[now].append((e, t.bytes)); (c is not None and m.add(c + e <= 1))
            w = u.read + u.jump; d = m.new_num_var(0, 1e9, ""); s = mb.LinearExpr.weighted_sum(stay, [w] * len(stay)) if stay else 0
            m.add(d + s >= (D if D is not None else U[g] + lag) + w); m.add(P[i] >= d + u.bus); D = d
            card.append((w, c))
        T = m.new_num_var(0, 1e9, ""); m.add(T >= U[-1] + tok.tail); ends.append(T)
        for v in early.values(): m.add(mb.LinearExpr.weighted_sum([x for x, _ in v] + [B], [z for _, z in v] + [-1]) <= 0)
        some = [(w, c) for w, c in card if c is not None]                      # the card works on one token's reads per token, early ones too
        m.add(mb.LinearExpr.weighted_sum([c for _, c in some] + [T], [w for w, _ in some] + [1]) >= sum(w for w, _ in card))
    m.minimize(mb.LinearExpr.weighted_sum(ends, [1 / len(ends)] * len(ends)))
    s = mb.Solver(solver); (s.set_time_limit_in_seconds(seconds) if seconds else None); st = s.solve(m)
    if st != mb.SolveStatus.OPTIMAL: raise RuntimeError(f"no bound: {st}")
    return dict(us=s.objective_value, tokens=[s.value(t) for t in ends], ram={k: s.value(v) for k, v in R.items()}, cart={k: s.value(v) for k, v in C.items()}, buffer=s.value(B))


def pack(things, windows, align=16, guard=4):
    """Greedy, largest first into the tightest window; every window is filled from its start. Returns {id: address} or the things left over."""
    room = [[a, b] for a, b in windows]; out = {}; left = []
    for k, z in sorted(things, key=lambda x: -x[1]):
        fit = [(b - (a + guard + align - 1) // align * align - z - guard, w) for w, (a, b) in enumerate(room)]; fit = [f for f in fit if f[0] >= 0]
        if not fit: left.append((k, z)); continue
        w = min(fit)[1]; x = (room[w][0] + guard + align - 1) // align * align; out[k] = x; room[w][0] = x + z + guard
    return out, left


def _disjoint(rows, what, eps=1e-6):
    """rows: (address, end, from, to, name). No two may share a byte at one time"""
    rows = sorted(rows); bad = []; live = []
    for a, b, s, e, n in rows:
        live = [q for q in live if q[1] > a]
        bad += [f"{what}: {n} and {q[4]} share bytes at one time" for q in live if q[2] < e - eps and s < q[3] - eps]
        live.append((a, b, s, e, n))
    return bad


def check(plan, eps=1e-6):
    """plan: dict(memory={space: [(from, to, name)]} usable windows, homes=[(space, address, bytes, name)], uses=[dict(name, first, last, gate_time, home)],
    transfers=[dict(name, use, source, bytes, to, start, end, released)], reads=[dict(names, uses, to, bytes, start, end, released, guess)]).
    Optional cpu=dict(chain=[(from, to)] processor taken by the token itself, work=[dict(name, job=("transfers" or "reads", index), us, gate_time, pieces=[(from, to)])]); a transfer's `step` is the
    processor time that starts it. Preparation must fit in free time and end before its job starts.
    A transfer with guess=True may start before the need is known; a wrong one has use None and only takes bus time and its landing.
    Optional initial_landings occupy RDRAM from the cut (time zero) through release.
    released: when the landing bytes may be written again. gate_time: when the need for this use is known. Every violation is returned as text."""
    bad = []; inside = lambda space, a, b: any(x <= a and b <= y for x, y, _ in plan["memory"][space]); big = 1e18
    for s, a, z, n in plan["homes"]:
        if not inside(s, a, a + z): bad.append(f"home of {n} is outside usable {s}")
    cart = [(a, a + z, -big, big, n) for s, a, z, n in plan["homes"] if s == "cart"]; ram = [(a, a + z, -big, big, n) for s, a, z, n in plan["homes"] if s == "ram"]
    cart += [(a, a + z, -big, t, "token before") for a, z, t in plan.get("before", ())]          # bytes the token before still reads, until then
    for r in plan["reads"]:
        if not inside("cart", r["to"], r["to"] + r["bytes"]): bad.append(f"read {r['names'][0]} lands outside usable cart")
        cart.append((r["to"], r["to"] + r["bytes"], r["start"], r["released"], f"read {r['names'][0]}"))
    initial = {}
    for t in plan.get("initial_landings", ()):
        k = t["use"]
        if type(k) is not int or not 0 <= k < len(plan["uses"]) or k in initial:
            bad.append(f"invalid entry landing use {k}")
            continue
        initial[k] = t
        if t["bytes"] <= 0 or not inside("ram", t["to"], t["to"] + t["bytes"]):
            bad.append(f"entry landing of use {k} outside usable ram")
        ram.append((t["to"], t["to"] + t["bytes"], 0, t["released"], f"entry landing {k}"))
    for t in plan["transfers"]:
        if not inside("ram", t["to"], t["to"] + t["bytes"]): bad.append(f"transfer {t['name']} lands outside usable ram")
        ram.append((t["to"], t["to"] + t["bytes"], t["start"], t["released"], f"transfer {t['name']}"))
    bad += _disjoint(cart, "cart") + _disjoint(ram, "ram")
    for what, rows in (("card", plan["reads"]), ("bus", plan["transfers"]), ("compute", [dict(start=u["first"], end=u["last"], name=u["name"]) for u in plan["uses"]])):
        rows = sorted(rows, key=lambda r: (r["start"], r["end"]))
        bad += [f"{what}: two jobs at {y['start']:.1f}" for x, y in zip(rows, rows[1:]) if y["start"] < x["end"] - eps]
    here = {(s, n): (a, a + z) for s, a, z, n in plan["homes"]}; came = {t["use"]: t for t in plan["transfers"]}; landed = {}
    for r in plan["reads"]:
        at = r["to"]
        for j, (n, u, z) in enumerate(zip(r["names"], r["uses"], r["sizes"])):
            start = r["to"] + r["offsets"][j] if "offsets" in r else at
            if start < at or start + z > r["to"] + r["bytes"]:
                bad.append(f"read member {n} outside its ordered byte range")
            if u is not None: landed[u] = (r, start, z, n)
            at = start + z
        if at > r["to"] + r["bytes"]: bad.append(f"read {r['names'][0]} is longer than its space")
        if not r["guess"] and any(plan["uses"][u]["gate_time"] > r["start"] + eps for u in r["uses"] if u is not None): bad.append(f"read {r['names'][0]} starts before its need is known")
    for k, u in enumerate(plan["uses"]):
        if u["last"] < u["first"] - eps: bad.append(f"use {k} ends before it starts")
        if u["first"] < u["gate_time"] - eps: bad.append(f"use {k} before its gate")
        t = came.get(k)
        if k in initial:
            seed = initial[k]
            if (t is not None or seed["name"] != u["name"] or u["first"] < -eps
                    or ("cart",u["name"]) not in here
                    or ("ram",u["name"]) in here or ("program",u["name"]) in here):
                bad.append(f"invalid entry landing for use {k}")
            if seed["released"] < u["last"] - eps:
                bad.append(f"entry landing of use {k} is given away before its last use")
            continue
        if ("ram", u["name"]) in here or ("program", u["name"]) in here: continue      # used in place
        if t is None: bad.append(f"use {k} of {u['name']} has no transfer"); continue
        if t["name"] != u["name"]: bad.append(f"use {k} gets the wrong block")
        if t["end"] > u["first"] + eps: bad.append(f"use {k} of {u['name']} before its transfer ends")
        if t["released"] < u["last"] - eps: bad.append(f"landing of use {k} is given away before its last use")
        if t["start"] < u["gate_time"] - eps and not t.get("guess"): bad.append(f"transfer {k} before its gate")
        h = here.get(("cart", u["name"]))
        if h and t["source"] == h[0]: 
            if t["bytes"] > h[1] - h[0]: bad.append(f"transfer {k} reads past its home")
            continue
        r = landed.get(k)
        if r is None: bad.append(f"use {k} of {u['name']} is in no memory: no home, no read"); continue
        r, at, z, n = r
        if n != u["name"] or t["source"] != at or t["bytes"] != z: bad.append(f"transfer {k} takes its bytes from the wrong place")
        if r["end"] > t["start"] + eps: bad.append(f"transfer {k} starts before its read has landed")
        if r["released"] < t["end"] - eps: bad.append(f"space of read {n} is given away before its transfer ends")
    c = plan.get("cpu")
    if c:                                                       # preparation of reads and transfers: one processor, shared with the chain and with the step that starts each transfer
        rows = sorted([(a, b, "chain") for a, b in c["chain"]]); mine = sorted((a, b, w["name"]) for w in c["work"] for a, b in w["pieces"]); steps = sorted((t["start"] - t.get("step", 0.), t["start"], "start step") for t in plan["transfers"])
        bad += [f"processor: {x[2]} and {y[2]} at {y[0]:.1f}" for x, y in zip(mine, mine[1:]) if y[0] < x[1] - eps]
        for other in (rows, steps):
            j = 0
            for a, b, n in mine:
                while j < len(other) and other[j][1] <= a + eps: j += 1
                if j < len(other) and other[j][0] < b - eps: bad.append(f"processor: {n} during {other[j][2]} at {a:.1f}")
        for w in c["work"]:
            kind, k = w["job"]; job = plan[kind][k]; got = sum(b - a for a, b in w["pieces"])
            if abs(got - w["us"]) > 1e-3: bad.append(f"preparation {w['name']} has {got:.1f} of {w['us']:.1f} us")
            if w["pieces"] and min(a for a, _ in w["pieces"]) < w["gate_time"] - eps: bad.append(f"preparation {w['name']} before its gate")
            if w["pieces"] and max(b for _, b in w["pieces"]) > job["start"] - job.get("step", 0.) + eps: bad.append(f"preparation {w['name']} ends after its job starts")
            u = [job["use"]] if kind == "transfers" else () if job["guess"] else job["uses"]
            if any(plan["uses"][x]["gate_time"] > w["gate_time"] + eps for x in u if x is not None): bad.append(f"preparation {w['name']} claims too early a gate")
        done = {w["job"] for w in c["work"]}; bad += [f"read {k} has no preparation" for k in range(len(plan["reads"])) if ("reads", k) not in done]
    return bad


def graph(plan, ticks=46.875):
    """The plan as the shared event graph (codesign/tick_e2e/event_ir.py), with its times. Every reuse of bytes becomes an edge from the last reader to the next writer,
    so order does not rest on durations: if real times differ, waiting on these edges keeps the plan correct. Returns (graph, prices, times) for verify_schedule"""
    from codesign.tick_e2e.event_ir import Event, Graph
    from codesign.tick_e2e.inventory import Quantity
    from codesign.tick_e2e.verify_schedule import Interval
    zero = min([0.] + [r["start"] for r in plan["reads"]] + [b[2] for b in plan.get("before", ())]); at = lambda x: round((x - zero) * ticks)
    ev = {}; when = {}; made = lambda r: Quantity(when[r].end - when[r].start, "cp0_tick", "modeled", "emitted plan")
    def add(k, op, need, res, a, b): ev[k] = (op, set(need), res); when[k] = Interval(at(a), at(b))
    for n, (a, z, t) in enumerate(plan.get("before", ())): add(f"before{n}", "token before", (), (), t, t)
    came = {t["use"]: t for t in plan["transfers"]}; read = {u: k for k, r in enumerate(plan["reads"]) for u in r["uses"] if u is not None}
    for g, (u, t) in enumerate(plan["gates"]): add(f"gate{g}", "route known", (f"use{u}",), (), t, t)
    for k, r in enumerate(plan["reads"]):
        need = {f"sd{k-1}"} if k else set()
        if not r["guess"]: need |= {f"gate{plan['uses'][u]['gate']}" for u in r["uses"] if u is not None}
        add(f"sd{k}", "card read", need, ("sd",), r["start"], r["end"])
    last = None
    for k, u in enumerate(plan["uses"]):
        need = {f"use{k-1}"} if k else set()
        if k in came:
            t = came[k]; w = ({f"pi{last}"} if last is not None else set()) | ({f"sd{read[k]}"} if k in read else set()) | ({f"gate{u['gate']}"} if u["gate"] is not None and not t.get("guess") else set())
            if t.get("guess"): need.add(f"gate{u['gate']}")                      # a guessed block may be here early, but its use still waits
            add(f"pi{k}", "bus transfer", w, ("pi",), t["start"], t["end"]); need.add(f"pi{k}"); last = k
        add(f"use{k}", "compute", need, ("compute",), u["first"], u["last"])
    for k, w in enumerate(plan.get("cpu", {}).get("work", ())):
        kind, j = w["job"]; job = plan[kind][j]; u = [job["use"]] if kind == "transfers" else () if job["guess"] else job["uses"]; name = f"sd{j}" if kind == "reads" else f"pi{job['use']}"
        add(f"cpu{k}", "preparation", ({f"cpu{k-1}"} if k else set()) | {f"gate{plan['uses'][x]['gate']}" for x in u if x is not None and plan["uses"][x]["gate"] is not None}, ("preparation",), w["pieces"][0][0], w["pieces"][-1][1]); ev[name][1].add(f"cpu{k}")
    # reuse of bytes: next writer waits for every earlier reader of the bytes it overwrites
    land = [(t["to"], t["to"] + t["bytes"], t["start"], f"pi{t['use']}", {f"use{t['use']}"}) for t in plan["transfers"]]
    page = [(r["to"], r["to"] + r["bytes"], r["start"], f"sd{k}", {f"pi{u}" for u in r["uses"] if u is not None} | {f"sd{k}"}) for k, r in enumerate(plan["reads"])]
    page += [(a, a + z, t - 1, None, {f"before{n}"}) for n, (a, z, t) in enumerate(plan.get("before", ()))]
    for rows in (land, page):
        done = []
        for a, b, s, k, users in sorted(rows, key=lambda r: r[2]):
            if k is not None:
                for q in done:
                    if q[0] < b and a < q[1]: ev[k][1].update(q[2])
            done = [q for q in done if not (a <= q[0] and q[1] <= b)] + [(a, b, users)]
    events = tuple(Event(k, op, tuple(sorted(need - {k})), res, "emitted plan", service_ref=k if res else None) for k, (op, need, res) in ev.items())
    return Graph(events, complete=True), {k: made(k) for k, (_, _, res) in ev.items() if res}, when
