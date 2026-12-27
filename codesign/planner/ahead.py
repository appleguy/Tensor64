"""What does it cost or save to read fewer of the forecast experts ahead (build e7dde3ccb: AHEAD 32 -> 16)? The decoder's own slot policy
(n1_rsp.h at e7dde3ccb^: ld_cut, ex_plan, n1_prefetch, den_stems) runs here inside speed's replay clock, on the experts the decoder chose
(data/routes.json), so that what has begun at each cut follows from the clock. Simulated, not measured.
Not known from the trace: the forecast itself. It is drawn: the true ranks plus noise, with strangers behind them, so that about 29 of 32 are right.
Checked against the emulator's trace (its costs, its 88 slots): the number of loads queued at each of the 44 cuts agrees to within a few.
    python3 -B ahead.py            the summary
    python3 -B ahead.py --freeze   writes data/prediction-e7dde3ccb.json, once"""
import hashlib, json, os, random, statistics as st, sys, time
import timing as T, shape as S
from timing import speed, SLOT
HELD = 1 << 30; NS = 82; LOOK = 20; HOLDS = (5, 10, 11, 12, 10); GUESS = (8, 12, 8); EARLY = 4; LAST = 14; KEPT = 10; X = 41280
G = 297232; QO = 264208 + 132112; DH = QO + 3 * G; DT = DH + 10 * 66048; DEND = DT + QO

class Policy:
    def __init__(s, m, ahead, forecast):
        s.m = m; s.ahead = ahead; s.forecast = forecast; s.put = 0; s.tick = [0] * NS; s.need = [0] * NS; s.who = [None] * NS; e = NS - LOOK - sum(HOLDS)
        s.a = [0]; [s.a.append(s.a[-1] + HOLDS[L] + (0 if e < 0 else (e + 4 - L) // 5)) for L in range(5)]
        s.den = []; s.den_x = 0; s.first = 0; s.guess = []; s.ids = {}; s.ad = None; s.ad_now = None; s.log = []; s.dense_c(-7); s.first = s.put; s.last = False
    def ld(s, n, need, tick, why): s.m.q.append([s.put, n, need, tick]); s.put += 1; s.log.append((why, n)); return s.put
    def den_load(s, at, size, need, short=0):
        t = max([0] + [s.tick[i] for i in range(at // SLOT, NS) if i * SLOT < at + size]); assert t != HELD, "dense place"
        s.den.append(s.ld(size, need, t, "dense"))
    def layer(s, k, at, need): n = (8, 4, 9, 9, 9)[k] * 33024; s.den_load(at, n, need); return at + n + 16
    def dense_c(s, c):
        a = s.layer(0, DT, 0); s.layer(1, a, 0); a = QO
        for k in (2, 3, 4): a = s.layer(k, a, c + k + 1)
        s.den_load(DH, 132096, c + 7); a = s.layer(0, 0, c + 8); s.layer(1, a, c + 9); a = DH + 132112
        for k in (2, 3, 4): a = s.layer(k, a, c + 7 if k == 2 else c + 9)
        for i in range(NS): o = i * SLOT; s.need[i] = c + 15 if o < QO else c + 12 if o + SLOT <= DH else c + 13 if o + SLOT <= DH + 132112 else c + 18 if o < DEND else 0
    def cut(s):
        m = s.m; m.run_to(m.now); begun = m.cur is not None or (m.q and m.part_of(m.q[0])); c = max(m.done + (1 if begun else 0), s.first); s.put = min(s.put, c)
        m.q = [it for it in m.q if it[0] < s.put]
        while len(s.den) > s.den_x and s.den[-1] > s.put: s.den.pop()
    def plan(s, site, q, top, sure):
        L = site % 5; M = (site + 1) % 5; own = site < KEPT - 1; lo = 0 if own else s.a[5]; a, b = s.a[M], s.a[M + 1]; now = s.m.tick; rank = {e: r for r, e in enumerate(q[:top])}; s.cut(); got = set(); keep = []; c = [site < KEPT]
        for it, i, t, e in s.guess:
            r = rank.get(e)
            if it >= s.put: s.tick[i] = t
            elif r is not None and r not in got: got.add(r); keep.append((it, i, t, e))
            else: s.tick[i] = 0
        s.guess = keep
        for i in range(a, b):
            if s.who[i] and s.who[i][0] == M:
                r = rank.get(s.who[i][1])
                if r is not None: got.add(r)
                elif sure and own: s.tick[i] = 0; s.who[i] = None
        order = [i for i in range(a, b) if own and s.tick[i] <= now]
        for w in range(17): order += [i for i in range(lo, NS) if (s.tick[i] - now == w if w else s.tick[i] <= now) and not (own and not w and a <= i < b)]
        def dense():
            if c[0]: return
            c[0] = True; at = (0, 264208, QO, QO + G, QO + 2 * G, DH, DT)
            for k in range(len(s.den) - s.den_x, 7):
                if k < 6 and site < LAST and at[k + 1] > SLOT * s.a[L + 1]: break
                if k < 5: s.layer(k, at[k], 0)
                elif k == 5: s.den_load(DH, 660480, 0)
                else: s.den_load(0, 396288, s.den_x + 2)
        f = 0
        for r in range(top):
            if f >= len(order): break
            if r in got: continue
            i = order[f]; f += 1
            if s.tick[i] > now + EARLY: dense()
            t = s.tick[i]; s.guess.append((s.put, i, t, q[r])); s.ld(X, s.need[i], t, "ahead" if sure else "guess"); s.tick[i] = HELD; s.who[i] = None
        dense()
    def prefetch(s, site, ids):
        L = site % 5; kept = site < KEPT; lo = 0 if kept else s.a[5]; a, b = s.a[L], s.a[L + 1]; rank = {e: r for r, e in enumerate(ids)}; s.cut(); cut = s.put; t0 = s.t0 = s.m.tick; got = set(); s.slot = []; s.item = []
        if site > 4:
            if s.ad[0] > s.put: s.ad = (s.ld(33024, s.need[s.ad[1]], s.ad[2], "adapter"), s.ad[1], s.ad[2])
            s.tick[s.ad[1]] = t0 + 1; s.ad_now = s.ad; s.ad = None
        def use(i, item, r, hold):
            n = len(s.slot); s.slot.append(i); s.item.append(item); got.add(r); s.tick[i], s.who[i] = (HELD, (L, ids[r])) if hold else (t0 + n // 2 + 1, None)
        for it, i, t, e in s.guess:
            r = rank.get(e); s.who[i] = None
            if it < cut and r is not None and r not in got: use(i, it + 1, r, kept and a <= i < b)
            else: s.tick[i] = 0
        for i in range(a, b):
            if s.who[i]:
                r = rank.get(s.who[i][1]) if s.who[i][0] == L else None
                if r is not None and r in got: continue
                if r is not None: use(i, 0, r, kept)
                else: s.tick[i] = 0; s.who[i] = None
        idle = [i for i in range(lo, NS) if s.tick[i] <= t0 and not (kept and a <= i < b)]; u = [0]; h = a
        def nxt(lo):
            while idle:
                i = idle.pop(0)
                if i >= lo: return i
            while u[0] < len(s.slot):
                i = s.slot[u[0]]
                if i >= lo and s.tick[i] != HELD: u[0] += 1; return i
                u[0] += 1
            return -1
        for r in range(32):
            if r in got: continue
            while kept and h < b and s.tick[h] > t0: h += 1
            own = kept and h < b
            if own: i = h; h += 1
            else: i = nxt(lo)
            assert i >= 0 and s.tick[i] <= t0 + len(s.slot) // 2, "expert slots"
            use(i, s.ld(X, s.need[i], s.tick[i], "exact"), r, own)
        s.ids[site] = ids; s.guess = []; s.first = s.put
        if 4 <= site < LAST:
            while True:
                i = nxt(0 if site < KEPT - 1 else s.a[5])
                if i < 0 or s.tick[i] != HELD: break
            assert i >= 0, "adapter slot"; t = s.tick[i]; s.ad = (s.ld(33024, s.need[i], t, "adapter"), i, t); s.tick[i] = HELD; s.first = s.put
        yield
        top = GUESS[0 if site == LAST else (site + 1) // 5]; src = 0 if site == LAST else site - 4 if site >= 4 else site + 1
        s.plan(site, s.ids.get(src, []), 0 if site == LAST or (site < 4 and not s.last) else top, 0)
        if site == LAST:
            s.last = True; q = s.ids[0]; w = s.den_x; s.dense_c(w); s.first = s.put; e = 0; s.guess = []
            for v in (w + 12, w + 13, 0, w + 15):
                for i in range(NS):
                    if e < top and s.tick[i] != HELD and s.need[i] == v: s.guess.append((s.put, i, s.tick[i], q[e])); s.ld(X, s.need[i], s.tick[i], "guess"); s.tick[i] = HELD; s.who[i] = None; e += 1

class M(speed.Machine):
    def part_of(s, it): return it[1] not in (X, 33024, 132096, 264192, 297216, 396288, 660480)

def run(tokens, forecasts, ahead):
    """tokens: visits of consecutive positions, all on the traced token's compute. Returns the time of each and the policy's log."""
    ops, _, _, setup = T.program(); c = T.calibration(); m = T.machine(M, tokens=len(tokens)); p = Policy(m, ahead, forecasts); out = []; m.freed = m.tick = 0
    for t, visits in enumerate(tokens):
        t_start = m.now; mark = len(p.log); visit = -1; e = 0; running = False; stage = 0; site = 0; gen = None; base = p.den_x; stall0 = dict(m.stall); moved0 = m.moved
        def ended():
            nonlocal running
            if m.now < m.rsp_end: return False
            if running: running = False; m.tick += 1; m.kick()
            return True
        def pair():
            nonlocal e, running
            m.now += setup * m.cpu; m.launch(speed.PAIR); e += 2; running = True
        want = lambda: max(p.item[e], p.item[e + 1])
        def poll():
            m.run_to(m.now)
            if ended() and e < 32 and m.done >= want(): pair()
        for op in ops:
            o = op[0]
            if o == "work": m.now += op[1] * m.cpu; m.run_to(m.now)
            elif o == "sync": m.until(m.rsp_end, "rsp")
            elif o == "row":
                if m.kind == speed.ROWS: m.until(m.rsp_from + (m.rsp_end - m.rsp_from) * min(1, (op[1] + 1) / m.blocks), "rows")
            elif o == "w8sum":
                if m.kind == speed.W8: m.until(m.rsp_from + (m.rsp_end - m.rsp_from) * min(1, (op[1] + 1) / m.blocks), "w8")
            elif o == "launch": m.launch(op[1])
            elif o == "pairfirst": visit += 1; e = 0; m.until(m.rsp_end, "rsp"); m.wait_item(want(), "load"); pair()
            elif o == "poll": poll()
            elif o == "pairwait": m.until(m.rsp_end, "spin_rsp"); ended()
            elif o == "spin":
                while True:
                    m.until(m.rsp_end, "spin_rsp"); ended()
                    if e == 32: break
                    m.wait_item(want(), "spin_load"); pair()
            elif o == "need":
                if 4 <= visit < 14: m.wait_item(p.ad_now[0], "load")
                else: i = p.den_x; p.den_x += 1; m.freed = max(m.freed, i - 1); m.kick(); m.wait_item(p.den[i], "load")
            elif o == "free": m.freed = max(m.freed, base + op[1] - T.DENSE0); m.kick()
            elif o == "cut":
                if site and stage == 0: p.plan(site - 1, forecasts[t][site], ahead, 1); stage = 1; continue
                if stage in (0, 1) and gen is None: gen = p.prefetch(site, visits[site]); next(gen); continue
                next(gen, None); gen = None; stage = 0; site += 1
            elif o == "pause":
                m.run_to(m.now); m.hold = True
                if m.cur is not None: m.until(m.cur[0], "read")
            elif o == "resume": m.hold = False; m.kick()
            elif o == "read":
                h = m.hold; m.run_to(m.now); m.hold = True
                if m.cur is not None: m.until(m.cur[0], "read")
                m.until(m.now + op[1] / (m.mbs * 1000) + m.per / 1000, "read"); m.hold = h; m.kick()
        out.append(dict(ms=m.now - t_start, puts=len(p.log) - mark, moved=m.moved - moved0, stall={k: v - stall0[k] for k, v in m.stall.items()}, log=p.log[mark:]))
    return out

def forecast(visits, sigma, rng):
    """The true experts in the forecaster's order: true rank plus noise, strangers from rank 32 on."""
    out = []
    for ids in visits:
        rest = [e for e in range(256) if e not in set(ids)]; rng.shuffle(rest); out.append([e for _, e in sorted((r + rng.gauss(0, sigma), e) for r, e in enumerate(ids + rest[:32]))][:32])
    return out

def right(visits, fc): return sum(len(set(a) & set(b)) for a, b in list(zip(visits, fc))[1:]) / 14

def slots(pos, base):
    """n1_rsp.h slots_at: base slots, and those in the part of the key and value cache that the position has not reached. The trace build has 74 in the emulator, 68 on the console."""
    # The last KV page leaves -16 bytes after the guard. Python floors
    # negative division. No borrowed slot can consume a permanent one.
    slack = (8 - (pos // 16 + 1)) * 18 * 8192 - 16
    return min(96, base + max(0, slack // SLOT))

def emulator():
    e = T.costs(f"{T.SPEED}/emu/serial.log"); mbs, per = T.fit(e["bursts"]); return dict(dur=e["k"], blk=e["blk"], mbs=mbs, per=per, gap=e["gap"], cpu=1.0, cpu_ms=sum(e["cpu"]))

def pair(cost, ns, sigma, seed, pos, route):
    global NS
    old, T.calibration, NS = T.calibration, (lambda: cost), ns; toks = [route[i]["visits"] for i in range(pos - 2, pos + 1)]; rng = random.Random(seed * 1000 + pos); fc = [forecast(v, sigma, rng) for v in toks]
    try: a, b = (run(toks, fc, k)[-1] for k in (32, 16))
    finally: T.calibration = old
    return a["ms"], b["ms"], right(toks[-1], fc[-1]), (b["moved"] - a["moved"]) / 1e6

def table():
    route = S.routes()[0]; con = T.calibration(); emu = emulator(); out = {}
    for name, c, base, grid in (("console", con, 68, (67, 68, 69)), ("emulator", emu, 74, (74,))):
        for b in grid:
            for sigma in (4, 7, 10):
                x = [pair(c, slots(55, b), sigma, s, 55, route) for s in range(16)]; d = [q[1] - q[0] for q in x]
                out[f"{name} position 55, {slots(55, b)} slots, noise {sigma}"] = dict(right=round(st.mean(q[2] for q in x), 1), base=round(st.mean(q[0] for q in x), 2), new=round(st.mean(q[1] for q in x), 2), change=round(st.mean(d), 2), low=round(min(d), 2), high=round(max(d), 2), more_MB=round(st.mean(q[3] for q in x), 2))
        x = [pair(c, slots(p, base), 7, 1, p, route) for p in range(6, 64)]; out[f"{name} positions 6-63, noise 7"] = dict(base=round(st.mean(q[0] for q in x), 2), new=round(st.mean(q[1] for q in x), 2), change=round(st.mean(q[1] - q[0] for q in x), 2))
    return out

def freeze(path=f"{S.HERE}/data/prediction-e7dde3ccb.json"):
    assert not os.path.exists(path), "frozen: never written twice"
    t = table(); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    json.dump(dict(
        build="e7dde3ccb (sc64/n1: AHEAD 32 -> 16 experts of the forecast read ahead), 256-wide", written=time.strftime("%Y-%m-%d %H:%M %Z"), label="simulated prediction, made before any console result of this build was seen",
        assumes="first card prompt (prompt 0), position 55, plain build, same options and same free memory as the build before it (68 slots + 14 in the unused key/value cache = 82)",
        central_ms=455.8, range_ms=[452.5, 459.0], before_measured_ms=456.3, change_ms=-0.5, change_range_ms=[-3.8, 2.7],
        if_a_mean_is_timed="over positions 6 to 63 of the same prompt the model's change is -2.4 ms; compare that only with a mean of the build before it, not with 456.3",
        emulator_figure=dict(value_ms=-3.5, known_before=True, used=False, note="Known to me from the commit message before I started. Not an input, and the central value was not moved toward it. My model with the emulator's costs and 88 slots gives its own figure (see runs): position 55 about -4.9, mean of positions 6 to 63 about -2.3."),
        own_model="central = 456.3 measured + the model's change at 82 slots, 29 to 30 of 32 forecast experts right, rounded to 0.5 ms",
        model_bias="The model's absolute time for the build before is about 449.7 ms, 6.6 ms (1.4%) under the console's 456.3. Only its difference is used.",
        why="My reading, not tested apart: 16 instead of 32: fewer wrong guesses hold slots and the bus, but about 0.3 MB more is read because held experts below rank 16 are given up. On the console the two nearly cancel at this position; in the emulator, with 6 more slots and a quicker card between transfers, the first wins.",
        wrong_if=["the forecast ranks experts better or worse than the drawn noise (it is not in the trace): 1 expert more or less right of 32 moves the change by about 0.7 ms",
                  "the console build has another number of free slots", "another prompt, position, or a mean is timed", "the new build was made with other options (live displays, queued SD reads) than the 456.3 build",
                  "the kernels or the CPU slow down or speed up with the moved card traffic (memory contention is not modelled)", "a change outside -3.8 to +2.7 ms at position 55: the slot policy or the noise model here is wrong"],
        runs=t, inputs=dict(T.fingerprint(), **{"ahead.py": sha(os.path.abspath(__file__)), "data/routes.json": sha(f"{S.HERE}/data/routes.json")})), open(path, "w"), indent=1)

if __name__ == "__main__":
    if "--freeze" in sys.argv: freeze()
    else: [print(k, v) for k, v in table().items()]
