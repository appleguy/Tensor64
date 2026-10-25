"""Derive ABBA/slope summary from a PHYSICAL rsp_stopwatch capture (and Ares log for comparison). Usage: abba_summary.py CAPTURE ARES_LOG OUT_JSON"""
import json, math, statistics as st, sys
from collections import defaultdict
cap, ares, out = sys.argv[1:4]
def rows(path):
    r = []
    for l in open(path):
        if l.startswith("T64RSP,SAMPLE,"):
            f = dict(p.split("=", 1) for p in l.strip().split(",")[2:])
            r.append({k: int(f[k]) for k in ("fixture", "phase", "trial", "variant", "tiles", "ticks", "errors")} | {"hash": f["hash"]})
    return r
ph, ar = rows(cap), rows(ares)
N = {0: "A", 1: "B1", 2: "B2", 3: "E"}
T95 = 3.182  # t(0.975, df=3), 4 fixtures
def slope(rs, fx, v):
    m = {t: st.median([r["ticks"] for r in rs if r["fixture"] == fx and r["variant"] == v and r["tiles"] == t]) for t in (64, 1024)}
    return (m[1024] - m[64]) / 960
res = {"labels": "PHYSICAL-CONSOLE-CAPTURE (cpu-count wall, DMA-free RSP body); Ares columns are EMULATOR", "samples": len(ph)}
res["slope_ticks_per_tile_by_fixture"] = {N[v]: [round(slope(ph, f, v), 4) for f in range(4)] for v in range(4)}
res["slope_ticks_per_tile_mean"] = {n: round(st.mean(x), 4) for n, x in res["slope_ticks_per_tile_by_fixture"].items()}
res["ares_slope_ticks_per_tile_mean"] = {N[v]: round(st.mean([slope(ar, f, v) for f in range(4)]), 4) for v in range(4)}
res["rsp_clk_equiv_per_tile_mean"] = {n: round(x * 4 / 3, 3) for n, x in res["slope_ticks_per_tile_mean"].items()}
pair = {}
for arm, nm in ((1, "B1"), (2, "B2")):
    d = [slope(ph, f, arm) - slope(ph, f, 0) for f in range(4)]
    m, s = st.mean(d), st.stdev(d); se = s / math.sqrt(4)
    pair[nm + "_minus_A_slope_ticks_per_tile"] = {"per_fixture": [round(x, 4) for x in d], "mean": round(m, 4), "ci95_halfwidth": round(T95 * se, 4),
        "mean_rsp_clk": round(m * 4 / 3, 4), "ci95_halfwidth_rsp_clk": round(T95 * se * 4 / 3, 4), "pipe_predicted_rsp_clk": {"B1": -4, "B2": +4}[nm]}
res["paired_slope"] = pair
g = defaultdict(dict)
for r in ph:
    if r["phase"] > 0: g[(r["fixture"], r["phase"], r["tiles"])][r["trial"]] = r["ticks"]
abba = {}
for arm, nm in ((1, "B1"), (2, "B2")):
    for tiles in (64, 256, 1024):
        aa = [g[(f, arm, tiles)][3] - g[(f, arm, tiles)][0] for f in range(4)]
        xa = [(g[(f, arm, tiles)][1] + g[(f, arm, tiles)][2]) / 2 - (g[(f, arm, tiles)][0] + g[(f, arm, tiles)][3]) / 2 for f in range(4)]
        abba[f"{nm}_tiles{tiles}"] = {"A_last_minus_A_first_ticks": aa, "X_minus_meanA_ticks": xa, "X_minus_meanA_mean": round(st.mean(xa), 2),
            "A_drift_rel": round(st.mean([abs(x) for x in aa]) / st.mean([g[(f, arm, tiles)][0] for f in range(4)]), 6)}
res["abba"] = abba
d = [a["ticks"] - b["ticks"] for a, b in zip(ph, ar)]
res["phys_minus_ares_ticks_per_sample"] = {"identical_samples": sum(1 for x in d if x == 0), "min": min(d), "max": max(d), "mean": round(st.mean(d), 2)}
res["oracle_hash_equal_to_ares_all_samples"] = all(a["hash"] == b["hash"] for a, b in zip(ph, ar))
A, E = res["rsp_clk_equiv_per_tile_mean"]["A"], res["rsp_clk_equiv_per_tile_mean"]["E"]
res["heuristic_body_clk_A_minus_E"] = round(A - E, 2)
res["pipe_body_clk_A"] = 827; res["production_stage_equiv_clk"] = 1060.815
json.dump(res, open(out, "w"), indent=2); print(json.dumps(res, indent=1))
