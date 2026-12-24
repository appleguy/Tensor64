"""One settled token of a finished plan as JSON (format in SCHEDULE.md). Times are ms from the token's first operation; everything repeats every period."""
import build as B, timing as T
KINDS = ("rows", "pair", "w8", "dots", "sums")

def export(shape, q, m, bound, info, t=2, **more):
    e = m.ends; t0, t1 = e[t - 1], e[t]; P = t1 - t0; r = lambda x: round(x - t0, 6); pairs = [x for x in m.rsp if x[2] == T.speed.PAIR]
    freed = {}
    for a, f in m.marks:
        for j in range(max(freed, default=0) + 1, f + 1): freed[j] = a
    asks = {k: list(v) for k, v in m.asks.items()}; stays = {}; at = {}
    for i, l in enumerate(q.loads): at.setdefault((l.obj, l.token, l.step), []).append(i)
    key = {i: k for k, v in at.items() for i in v}
    for k, v in at.items(): stays[k] = dict(obj=k[0], addr=min(q.loads[i].addr for i in v), bytes=sum(sum(q.loads[i].lengths) for i in v), first=None, uses=[], loads=v)
    for u in q.uses:                                                  # in program order, so asks are taken in order
        ev, x = divmod(u.end, 1000); s = stays[key[u.load]]
        if 20 < x <= 260 and shape.obj[u.obj].kind != "adapter": a, b, _ = pairs[ev * 240 + x - 21]
        elif x > 20 and x <= 260: a = asks[u.load].pop(0); b = pairs[ev * 240 + x - 21][1]
        else: a = asks[u.load].pop(0); b = freed[ev * 18 + (x - 300 if x >= 300 else x)]
        s["uses"].append((u.token, u.step, a, b))
    bus = {}
    for a, b, i, n in m.bus: bus.setdefault(i, []).append((a, b, n))
    out_s, out_t = [], []
    for k, s in sorted(stays.items(), key=lambda x: min(bus[x[1]["loads"][0]])[0]):
        perm = k[1] < t and any(u[0] == t for u in s["uses"]) and any(u[0] == t + 1 for u in s["uses"]) and s["uses"][-1][2] - s["uses"][0][2] > P * 1.5
        if k[1] != t and not perm: continue
        sid = len(out_s); begin = min(bus[s["loads"][0]])[0]
        uses = [u for u in s["uses"] if u[0] == t] if perm else s["uses"]
        out_s.append(dict(id=sid, obj=s["obj"], addr=s["addr"], bytes=s["bytes"], permanent=perm, **({"from": 0.0, "to": round(P, 6)} if perm else {"from": r(begin), "to": r(max(u[3] for u in uses))}), uses=[dict(step=u[1] + 33 * (u[0] - t), start=r(u[2]), end=r(u[3])) for u in uses]))
        if perm: continue
        for i in s["loads"]:
            l = q.loads[i]; ram = l.addr
            for (a, b, n), c in zip(bus[i], l.cards): out_t.append(dict(stay=sid, card=c, ram=ram, bytes=n, start=r(a), end=r(b), after_pairs=l.tick - 240 * t if l.tick else None, after_matrices=l.free - 18 * t if l.free else None)); ram += n
    out_t.sort(key=lambda x: x["start"]); inside = lambda a, b: a >= t0 - 1e-9 and b <= t1 + 1e-9
    c = T.calibration()
    return dict(format="t64-schedule-1", label="simulated with costs measured on the console; not a console measurement", period_ms=P, bound_ms=bound["period"], gap_percent=100 * (P / bound["period"] - 1), solver=info,
        inputs=T.fingerprint(), pool=dict(slots=q.slots, slot_bytes=T.SLOT, bytes=q.pool), cost=dict(card_mb_s=m.mbs, transfer_us=m.per, gap_us=m.gap), card_page=131072,
        steps=[dict(index=i, name=n, objects=list(o)) for i, (n, o, _) in enumerate(shape.steps(q.tokens[t]))],
        stays=out_s, transfers=out_t, rsp=[dict(kind=KINDS[k], start=r(a), end=r(b)) for a, b, k in m.rsp if inside(a, b)],
        cpu_waits=[dict(start=r(a), end=r(b), why=w) for a, b, w in m.waits if inside(a, b) and b - a > 1e-9], **more)
