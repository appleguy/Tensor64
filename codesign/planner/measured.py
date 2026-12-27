"""What the e7dde3ccb prediction lacked: the decoder's own forecast, and the experts of the text the card build really writes, in place of a drawn forecast on
other text. The forecast depends only on values, so the console makes the same one as the emulator it was recorded in (data/forecasts.json). Simulated, not measured.
    python3 -B measured.py                the recorded run at AHEAD 32 and 16
    python3 -B measured.py --record FILE  data/forecasts.json from the FC and TR lines of an emulator log (decoder built with a forecast log)
    python3 -B measured.py --freeze K     data/prediction-ahead-K.json, once, before any console result of AHEAD = K
timing.calibration() is a console decoder run of 12-23 with the picture on, so no video cost is added. The one tensor64-sc64 found missing (about 4.4 ms a token,
integrated-20261214/sc64/start-state-20261224/RESULT.md) is from transfer timings of the planner measurement ROM, which model.py uses and this does not."""
import hashlib, json, os, statistics as st, sys, time
import ahead as A, shape as S, timing as T

BASE = 70        # expert slots at boot on the console (n1_rsp.h slots_at adds those of the unused key and value cache)
DATA = f"{S.HERE}/data/forecasts.json"

def record(log):
    """Experts and forecasts of one prompt of an emulator log. Its prompt must visit the experts of data/routes.json's first prompt (same weights, same
    prompt); the words written after it are the card build's, which are the ones the console times, so the model takes both from this run."""
    got = {}
    for f in (l.strip().split(",") for l in open(log) if l[:3] in ("FC,", "TR,")):
        got.setdefault(int(f[1]), {}).setdefault(int(f[2]), [[None] * 15, [None] * 15])[f[0] == "TR"][int(f[3])] = [int(x) for x in f[4:]]
    route = {r["pos"]: r["visits"] for r in S.routes()[0]}
    shared = lambda rows: next((i for i in range(len(route)) if i not in rows or rows[i][1] != route[i]), len(route))
    p = max(got, key=lambda p: shared(got[p])); assert shared(got[p]) >= 8, "no prompt in the log starts like data/routes.json"
    json.dump(dict(prompt=p, source=os.path.basename(log), positions_as_routes=shared(got[p]), visits={i: got[p][i][1] for i in range(64)},
                   forecast={i: got[p][i][0] for i in range(64)}), open(DATA, "w"), separators=(",", ":"))

def recorded(path=None):
    with open(DATA if path is None else path) as source:
        d = json.load(source)
    return tuple({int(p): v for p, v in d[k].items()} for k in ("visits", "forecast"))

def right(route, fc, top):
    """Of the first `top` experts of the forecast, how many the visit then uses; mean over visits 1 to 14."""
    return st.mean(len(set(route[p][v]) & set(fc[p][v][:top])) for p in fc for v in range(1, 15) if p in route)

def at(cost, pos, route, fc, ahead):
    """ms of the token at pos and MB over the card bus, after two tokens of warm-up."""
    old, T.calibration, A.NS = T.calibration, (lambda: cost), A.slots(pos, BASE); ids = range(pos - 2, pos + 1)
    try: r = A.run([route[i] for i in ids], [fc[i] for i in ids], ahead)[-1]
    finally: T.calibration = old
    return r["ms"], r["moved"] / 1e6

def summary(ahead, route, fc, cost):
    one = at(cost, 55, route, fc, ahead); rest = [at(cost, p, route, fc, ahead) for p in range(6, 64)]
    return dict(ms_55=round(one[0], 2), MB_55=round(one[1], 3), ms_6_63=round(st.mean(r[0] for r in rest), 2), MB_6_63=round(st.mean(r[1] for r in rest), 3))

def inputs(): return dict(T.fingerprint(), **{f: hashlib.sha256(open(f"{S.HERE}/{f}", "rb").read()).hexdigest() for f in ("ahead.py", "measured.py", "data/routes.json", "data/forecasts.json")})

if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]: record(sys.argv[2])
    route, fc = recorded(); cost = T.calibration()
    print(f"recorded forecast, right of its first 32: {right(route, fc, 32):.1f}, of its first 16: {right(route, fc, 16):.1f}")
    runs = {k: summary(k, route, fc, cost) for k in (32, 16)}
    if "--freeze" in sys.argv:
        k = int(sys.argv[sys.argv.index("--freeze") + 1]); path = f"{S.HERE}/data/prediction-ahead-{k}.json"; assert not os.path.exists(path), "frozen: never written twice"
        runs[k] = summary(k, route, fc, cost)
    for k, r in runs.items(): print(f"AHEAD {k}: {r}")
    if "--freeze" in sys.argv:
        # What is predicted is the change against AHEAD 16; the absolute times in "runs" are the model's and are not the claim.
        d55, dmean = runs[k]["ms_55"] - runs[16]["ms_55"], runs[k]["ms_6_63"] - runs[16]["ms_6_63"]
        json.dump(dict(build=f"sc64/n1 with AHEAD {k} instead of N1_TOPK / 2 = 16, otherwise the same build", written=time.strftime("%Y-%m-%d %H:%M %Z"),
                       label="simulated, written before any console result of this build exists", change_ms_55=round(d55, 1), change_ms_6_63=round(dmean, 1),
                       change_MB_6_63=round(runs[k]["MB_6_63"] - runs[16]["MB_6_63"], 2), runs=runs, inputs=inputs()), open(path, "w"), indent=1)
        print(f"frozen {path}: position 55 {d55:+.1f} ms, positions 6-63 {dmean:+.1f} ms")
