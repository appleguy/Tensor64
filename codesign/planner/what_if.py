"""What each fix would gain, three ways: in today's order of work (replay), on the CPU and vector-chip path alone (replay with an instant card), and in
the best possible schedule (the bound). A fix that helps only one column needs another fix beside it. All simulated with costs measured on the console.
    python what_if.py [out.json]"""
import json, sys
import timing as T, shape as S, bound as D
R = T.speed; NO_CARD = dict(mbs=1e9, per=0, gap=0)

def parts():
    """The CPU work of the token by what the vector chip has just done: for each op of kind work, the name of its part of the decoder."""
    ops = T.program()[0]; out = {}; visit = -1; last = None; inside = False
    for i, o in enumerate(ops):
        if o[0] == "pairfirst": visit += 1; inside = True; last = R.PAIR
        elif o[0] == "spin": inside = False; last = R.PAIR
        elif o[0] == "launch": last = o[1]
        elif o[0] == "work":
            if inside: out[i] = "beside the expert pairs (forecast, queue)"
            elif last == R.PAIR: out[i] = "after the experts: their sum, next route input"
            elif last in (R.DOTS, R.SUMS): out[i] = "attention: softmax between the sums"
            elif last == R.W8: out[i] = "route choice and queue"
            else: out[i] = "norms, gates and packing between matrix products"
    return ops, out

def replay(cut=None, by=.5, **o):
    ops, needs, ticks, setup = T.program()
    if cut: at = parts()[1]; ops = [(x[0], x[1] * (1 - by)) if at.get(i) in ([cut] if isinstance(cut, str) else cut) else x for i, x in enumerate(ops)]
    m = T.machine(T.Cart, **o); R.replay(ops, needs, ticks, setup, m); return m

def table(prompt=0, position=55, slots=68):
    c = T.calibration(); s = S.Shape(); tok = [{t["pos"]: t["visits"] for t in S.routes()[prompt]}[position]]; dur = lambda ks, f=.9: {k: [x * (f if k in ks else 1) for x in v] for k, v in c["dur"].items()}
    a, b = replay().now, replay(**NO_CARD).now; lb = D.solve(s, tok, slots)["period"]; rows = []
    def add(name, bound=None, **o): rows.append(dict(fix=name, today=a - replay(**o).now, compute_path=b - replay(**dict(o, **NO_CARD)).now, best_schedule=None if bound is None else lb - D.solve(s, tok, slots, **bound)["period"]))
    for name, ks in (("vector chip 10% faster, all kernels", range(5)), ("expert pair kernel 10% faster", [R.PAIR]), ("4-bit row kernel 10% faster", [R.ROWS]), ("8-bit kernel 10% faster", [R.W8])): add(name, dict(dur=dur(ks)), dur=dur(ks))
    add("CPU work 10% faster", dict(cpu=c["cpu"] * .9), cpu=c["cpu"] * .9)
    add("CPU and vector chip 10% faster", dict(cpu=c["cpu"] * .9, dur=dur(range(5))), cpu=c["cpu"] * .9, dur=dur(range(5)))
    for p in dict.fromkeys(parts()[1].values()): add("CPU halved: " + p, cut=p)
    three = [p for p in dict.fromkeys(parts()[1].values()) if p.startswith(("norms", "attention", "after"))]; add("CPU halved: the three largest parts together", cut=three)
    add("those three halved and the pair kernel 10% faster", cut=three, dur=dur([R.PAIR]))
    add("card rate 10% higher", dict(mbs=c["mbs"] * 1.1), mbs=c["mbs"] * 1.1); add("card overhead per transfer gone", dict(per=0, gap=0), per=0, gap=0)
    rows.append(dict(fix="dense transfers joined, no expert across a 128 KiB page", today=None, compute_path=0.0, best_schedule=lb - D.solve(s, tok, slots, joined=True, aligned=True)["period"]))
    rows.append(dict(fix="instant card", today=a - b, compute_path=0.0, best_schedule=lb - D.solve(s, tok, slots, free_cart=True)["period"]))
    rows.sort(key=lambda r: -r["compute_path"]); return dict(label="simulated with costs measured on the console", today_ms=a, instant_card_ms=b, bound_ms=lb, rows=rows, work={p: sum(T.program()[0][i][1] for i, q in parts()[1].items() if q == p) * c["cpu"] for p in set(parts()[1].values())})

if __name__ == "__main__":
    t = table(); f = lambda x: "    -" if x is None else "%5.1f" % x
    print("today %.1f ms, instant card %.1f, bound %.1f\nsaves: today  compute path  best schedule" % (t["today_ms"], t["instant_card_ms"], t["bound_ms"]))
    for r in t["rows"]: print("      ", f(r["today"]), "       ", f(r["compute_path"]), "        ", f(r["best_schedule"]), " ", r["fix"])
    print({k: round(v, 1) for k, v in t["work"].items()})
    if len(sys.argv) > 1: json.dump(t, open(sys.argv[1], "w"), indent=1)
