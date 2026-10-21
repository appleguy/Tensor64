#!/usr/bin/env python3
"""Score the frozen X5 v6 predictions (commit 2ef3997) against console captures.

Rules are fixed in docs/research_notes/2026-10-21_task_x5v6_prediction_scorer_v1.md. Host only; touches no hardware.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

TPS = 46_875_000
BUILDS = ("g3l2", "g4l2", "g3l3", "g5l2")
CASES = ("p5_steady", "p5_sd8_hold_steady")
DIR_RE = re.compile(r"^(\d{8}-\d{6})_s(\d+)_(g\d+l\d+)$")
BACKLOG = {"g3l2": "C4 control", "g4l2": "CDB1", "g3l3": "CDB2", "g5l2": "CDB3"}
SHAPE = {"g3l2": "3 x 2 x 2", "g4l2": "4 x 2 x 2", "g3l3": "3 x 2 x 3", "g5l2": "5 x 2 x 2"}

# ---- frozen constants (2ef3997 docs/research_notes/2026-10-21_x5v6_predictions_v1.md) ----
# (timed steady point, lo, hi, wall point, lo, hi)
CASE_PRED = {
    ("g3l2", "p5_steady"): (558.1, 549.7, 566.5, 560.6, 552.2, 569.0),
    ("g3l2", "p5_sd8_hold_steady"): (577.3, 568.6, 585.9, 579.8, 571.1, 588.5),
    ("g4l2", "p5_steady"): (744.9, 733.7, 756.1, 747.4, 736.2, 758.6),
    ("g4l2", "p5_sd8_hold_steady"): (764.6, 753.1, 776.1, 767.1, 755.6, 778.6),
    ("g3l3", "p5_steady"): (770.9, 759.3, 782.4, 773.4, 761.8, 785.0),
    ("g3l3", "p5_sd8_hold_steady"): (780.7, 769.0, 792.5, 783.3, 771.5, 795.0),
    ("g5l2", "p5_steady"): (931.8, 917.8, 945.7, 934.3, 920.3, 948.3),
    ("g5l2", "p5_sd8_hold_steady"): (951.4, 937.2, 965.7, 954.0, 939.6, 968.3),
}

TOKENS_J = {
    ("g3l2", "p5_steady"): (555.6, 558.1, 558.1, 558.0),
    ("g3l2", "p5_sd8_hold_steady"): (565.3, 577.2, 577.3, 577.4),
    ("g4l2", "p5_steady"): (742.8, 744.9, 744.9, 744.9),
    ("g4l2", "p5_sd8_hold_steady"): (752.4, 764.5, 764.7, 764.8),
    ("g3l3", "p5_steady"): (770.2, 770.7, 771.1, 771.5),
    ("g3l3", "p5_sd8_hold_steady"): (779.8, 780.5, 781.0, 781.4),
    ("g5l2", "p5_steady"): (929.6, 931.8, 931.8, 931.7),
    ("g5l2", "p5_sd8_hold_steady"): (939.2, 951.4, 951.5, 951.6),
}

DEADLINE_HITS_PRED = {
    (b, "p5_steady"): [0, 0, 0, 0] for b in BUILDS
} | {(b, "p5_sd8_hold_steady"): ([0, 1, 1, 1]) for b in BUILDS}

FENCE_PRED = {
    ("g3l2", "p5_steady"): (45.2, 40.8, 49.9),
    ("g3l2", "p5_sd8_hold_steady"): (54.6, 50.6, 58.6),
    ("g4l2", "p5_steady"): (73.7, 68.0, 80.0),
    ("g4l2", "p5_sd8_hold_steady"): (83.5, 78.9, 88.2),
    ("g3l3", "p5_steady"): (28.6, 24.6, 32.6),
    ("g3l3", "p5_sd8_hold_steady"): (28.6, 24.6, 32.6),
    ("g5l2", "p5_steady"): (102.5, 95.3, 110.4),
    ("g5l2", "p5_sd8_hold_steady"): (112.4, 106.1, 118.6),
}

# derived: key -> (point, lo, hi)
DERIVED_PRED = {
    "g3l2 hold_steady minus p5_steady": (19.2, 14.0, 25.0),
    "g4l2 hold_steady minus p5_steady": (19.7, 14.0, 25.0),
    "g5l2 hold_steady minus p5_steady": (19.7, 14.0, 25.0),
    "g3l3 hold_steady minus p5_steady": (9.9, 6.0, 15.0),
    "g4l2 minus g3l2 hold_steady": (187.3, 167.0, 208.0),
    "g3l3 minus g3l2 hold_steady": (203.5, 183.0, 224.0),
    "g5l2 minus g3l2 hold_steady": (374.2, 351.0, 397.0),
    "(g5l2 minus g3l2)/2 p5_steady": (186.8, 180.0, 194.0),
}

RDRAM_POINTS = {
    ("g3l2", "p5_steady"): 7_660_800, ("g3l2", "p5_sd8_hold_steady"): 7_759_328,
    ("g4l2", "p5_steady"): 7_751_248, ("g4l2", "p5_sd8_hold_steady"): 7_849_776,
    ("g3l3", "p5_steady"): 7_673_088, ("g3l3", "p5_sd8_hold_steady"): 7_771_616,
    ("g5l2", "p5_steady"): 7_841_696, ("g5l2", "p5_sd8_hold_steady"): 7_940_224,
}
RDRAM_DELTA_LO = 4_096
RDRAM_DELTA_HI = 16_384

V5_WALL = (560.87, 580.31)  # X5 v5 measured wall periods (item 1)
PI_FLOOR = {"g4l2": 747.2, "g5l2": 934.0}  # item 2: 2G x 93.40
G3L3_FLOOR = 560.4  # item 3: 6 x 93.40
RDRAM_LIMIT = 8_357_228
RDRAM_STRICT = 7_597_480
SRAM_MAX = 18_264
BAND = (667.0, 1000.0)

BINARY_P = {"1": 0.9, "2": 0.8, "3": 0.85, "4": 0.75, "5a": 0.95, "5b": 0.9, "6": 0.8, "7": 0.65,
            "8": 0.95, "9": 0.95, "10": 0.85, "11": 0.9, "12": 0.85}
BINARY_ORDER = tuple(BINARY_P)
BINARY_NAME = {
    "1": "g3l2 wall periods (p5_steady, hold_steady) each within +/-1% of v5 560.87 / 580.31",
    "2": "g4l2 and g5l2 p5_steady wall >= 2G x 93.40 (747.2 / 934.0)",
    "3": "g3l3 p5_steady wall > 560.4 + 150 AND fence wait per token < 40 ms",
    "4": "hold_steady wall order g3l2 < g4l2 < g3l3 < g5l2",
    "5a": "CDB1 (g4l2) and CDB2 (g3l3) hold_steady wall inside 667-1000 ms",
    "5b": "CDB3 (g5l2) hold_steady wall under 1000 ms",
    "6": "hold_steady deadline_hits = 0 1 1 1 in every build and session",
    "7": "every case of all 4 ROMs strict PASS in all 3 sessions",
    "8": "no session reports T64HW,TRUNCATED",
    "9": "RDRAM high-water <= 8,357,228 B in every case and session",
    "10": "steady gap_max_ms in [2.0, 3.2] in every build and session",
    "11": "every case of every build over the strict 7,597,480 B tier as measured",
    "12": "telemetry.txt <= 18,264 B in every session",
}


def med(xs):
    return statistics.median(xs) if xs else None


def read_trace(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def fence_per_token(rows: list[dict]) -> list[float]:
    """Per timed token: sum of FENCE_BEG -> FENCE_END (paired by arg) between TOKEN_BEG and TOKEN_END, in ms."""
    out: list[float] = []
    beg: dict[str, int] = {}
    open_ = False
    for r in rows:
        t, typ, arg = int(r["t_ticks"]), r["type"], r["arg"]
        if typ == "TOKEN_BEG":
            out.append(0.0)
            open_ = True
            beg = {}
        elif typ == "TOKEN_END":
            open_ = False
        elif typ == "FENCE_BEG":
            beg[arg] = t
        elif typ == "FENCE_END" and open_ and arg in beg:
            out[-1] += (t - beg.pop(arg)) * 1000.0 / TPS
    return out


def fence_wait_ms(rows: list[dict]) -> float | None:
    per = fence_per_token(rows)
    return (per[1] + per[2]) / 2 if len(per) >= 3 else None


def trace_wall_ms(rows: list[dict]) -> float | None:
    """Mean of periods 1 and 2; period j = TOKEN_BEG[j+1] - TOKEN_BEG[j]."""
    b = [int(r["t_ticks"]) for r in rows if r["type"] == "TOKEN_BEG"]
    return ((b[3] - b[1]) / 2) * 1000.0 / TPS if len(b) >= 4 else None


def load_sessions(root: Path, since: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {b: [] for b in BUILDS}
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        m = DIR_RE.match(d.name)
        if not m or m.group(1) < since or not (d / "strict.json").is_file() or m.group(3) not in out:
            continue
        try:
            s = json.loads((d / "strict.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        tf = d / "telemetry.txt"
        text = tf.read_text(errors="replace") if tf.is_file() else ""
        cases = s.get("cases", {})
        wall: dict[str, float] = {}
        wall_src: dict[str, str] = {}
        fence: dict[str, float] = {}
        for c in CASES:
            st = cases.get(c, {}).get("steady", {})
            rows = read_trace(d / "trace" / f"{c}.csv")
            if "period1_ms" in st and "period2_ms" in st:
                wall[c] = (float(st["period1_ms"]) + float(st["period2_ms"])) / 2
                wall_src[c] = "strict"
            else:
                w = trace_wall_ms(rows)
                if w is not None:
                    wall[c] = w
                    wall_src[c] = "trace"
            fw = fence_wait_ms(rows)
            if fw is not None:
                fence[c] = fw
        out[m.group(3)].append({
            "n": int(m.group(2)), "ts": m.group(1), "dir": d, "passed": bool(s.get("passed")),
            "errors": s.get("errors", []), "cases": cases, "wall": wall, "wall_src": wall_src, "fence": fence,
            "telemetry_text": text, "telemetry_bytes": tf.stat().st_size if tf.is_file() else 0,
        })
    return out


def timed(sessions, b):
    return [s for s in sessions[b] if s["passed"]]


def interval_row(group, name, pred, measured, n, unit=""):
    point, lo, hi = pred
    if measured is None or n == 0:
        return dict(group=group, name=name, pred=pred, measured=None, verdict="PENDING", resid_pct=None, n=n, unit=unit)
    resid = (measured - point) / point * 100 if point else None
    return dict(group=group, name=name, pred=pred, measured=measured, verdict="HIT" if lo <= measured <= hi else "MISS",
                resid_pct=resid, n=n, unit=unit)


def sess_hits(case_dict, case):
    toks = case_dict.get("steady_sd", {}).get("tokens")
    if toks and len(toks) == 4:
        return [int(t["deadline_hits"]) for t in toks]
    if case == "p5_steady" and not toks:
        return [0, 0, 0, 0]
    return None


def score(sessions) -> dict:
    rows: list[dict] = []
    n_of = {b: len(timed(sessions, b)) for b in BUILDS}
    all_sessions = [s for b in BUILDS for s in sessions[b]]
    steady_m: dict = {}
    wall_m: dict = {}
    wall_n: dict = {}
    fence_m: dict = {}
    wall_src: set[str] = set()

    # 1. per-case: timed steady_ms and wall period (16)
    for (b, c), (p, lo, hi, wp, wlo, whi) in CASE_PRED.items():
        ss = timed(sessions, b)
        v = [float(s["cases"][c]["steady"]["steady_ms"]) for s in ss if "steady_ms" in s["cases"].get(c, {}).get("steady", {})]
        steady_m[(b, c)] = med(v)
        r = interval_row("steady", f"{b} {c} timed steady_ms", (p, lo, hi), med(v), len(v), "ms")
        r["spread"] = (max(v) - min(v)) if v else None
        r["per_session"] = v
        pts = TOKENS_J[(b, c)]
        tj = []
        for j in range(4):
            jv = [float(s["cases"][c]["steady"][f"tok{j}_ms"]) for s in ss if f"tok{j}_ms" in s["cases"].get(c, {}).get("steady", {})]
            jm = med(jv)
            tj.append(dict(j=j, pred=pts[j], measured=jm, resid_pct=(jm - pts[j]) / pts[j] * 100 if jm is not None else None, n=len(jv)))
        r["tok_j"] = tj
        rows.append(r)
        wv = [s["wall"][c] for s in ss if c in s["wall"]]
        wall_src.update(s["wall_src"][c] for s in ss if c in s["wall_src"])
        wall_m[(b, c)] = med(wv)
        wall_n[(b, c)] = len(wv)
        r = interval_row("wall", f"{b} {c} wall period", (wp, wlo, whi), med(wv), len(wv), "ms")
        r["spread"] = (max(wv) - min(wv)) if wv else None
        r["per_session"] = wv
        rows.append(r)

    # 2. deadline_hits (8)
    for (b, c), pred in DEADLINE_HITS_PRED.items():
        ps = timed(sessions, b)
        name = f"{b} {c} deadline_hits"
        if not ps:
            rows.append(dict(group="deadline_hits", name=name, pred=pred, measured=None, verdict="PENDING", resid_pct=None, n=0, unit=""))
            continue
        hs = [sess_hits(s["cases"].get(c, {}), c) for s in ps]
        ok = all(h == pred for h in hs)
        rows.append(dict(group="deadline_hits", name=name, pred=pred, measured=pred if ok else (hs[0] if len(ps) == 1 else hs),
                         verdict="HIT" if ok else "MISS", resid_pct=None, n=len(ps), unit="", per_session=hs))

    # 3. fence wait (8)
    for (b, c), pred in FENCE_PRED.items():
        v = [s["fence"][c] for s in timed(sessions, b) if c in s["fence"]]
        fence_m[(b, c)] = med(v)
        r = interval_row("fence", f"{b} {c} fence wait", pred, med(v), len(v), "ms")
        r["spread"] = (max(v) - min(v)) if v else None
        r["per_session"] = v
        rows.append(r)

    # 4. derived (8): difference of medians, per-session paired values
    def pair(f):
        out = []
        for ss in zip_sessions(sessions, f[1]):
            try:
                out.append(f[0](ss))
            except (KeyError, TypeError):
                pass
        return out

    def zip_sessions(sess, builds):
        by = [{s["n"]: s for s in timed(sess, b)} for b in builds]
        for n in sorted(set.intersection(*(set(d) for d in by))):
            yield [d[n] for d in by]

    def dmed(a, bb):
        return None if a is None or bb is None else a - bb

    for b in ("g3l2", "g4l2", "g5l2", "g3l3"):
        name = f"{b} hold_steady minus p5_steady"
        val = dmed(wall_m.get((b, "p5_sd8_hold_steady")), wall_m.get((b, "p5_steady")))
        pr = [s["wall"]["p5_sd8_hold_steady"] - s["wall"]["p5_steady"] for s in timed(sessions, b)
              if "p5_sd8_hold_steady" in s["wall"] and "p5_steady" in s["wall"]]
        r = interval_row("derived", name, DERIVED_PRED[name], val, len(pr), "ms")
        r["per_session"] = pr
        rows.append(r)
    for b in ("g4l2", "g3l3", "g5l2"):
        name = f"{b} minus g3l2 hold_steady"
        c = "p5_sd8_hold_steady"
        val = dmed(wall_m.get((b, c)), wall_m.get(("g3l2", c)))
        pr = [x[0]["wall"][c] - x[1]["wall"][c] for x in zip_sessions(sessions, (b, "g3l2")) if c in x[0]["wall"] and c in x[1]["wall"]]
        r = interval_row("derived", name, DERIVED_PRED[name], val, len(pr), "ms")
        r["per_session"] = pr
        rows.append(r)
    name = "(g5l2 minus g3l2)/2 p5_steady"
    c = "p5_steady"
    val = dmed(wall_m.get(("g5l2", c)), wall_m.get(("g3l2", c)))
    val = None if val is None else val / 2
    pr = [(x[0]["wall"][c] - x[1]["wall"][c]) / 2 for x in zip_sessions(sessions, ("g5l2", "g3l2")) if c in x[0]["wall"] and c in x[1]["wall"]]
    r = interval_row("derived", name, DERIVED_PRED[name], val, len(pr), "ms")
    r["per_session"] = pr
    rows.append(r)

    # 5. RDRAM (8)
    for (b, c), pt in RDRAM_POINTS.items():
        v = [s["cases"][c]["rdram_highwater_bytes"] for s in timed(sessions, b) if "rdram_highwater_bytes" in s["cases"].get(c, {})]
        r = interval_row("rdram", f"{b} {c} rdram high-water", (pt, pt - RDRAM_DELTA_LO, pt + RDRAM_DELTA_HI), med(v), len(v), "B")
        r["per_session"] = v
        rows.append(r)

    # 6. binary items
    bin_: dict[str, tuple] = {}
    W = lambda b, c: wall_m.get((b, c))  # noqa: E731
    H = "p5_sd8_hold_steady"
    P5 = "p5_steady"

    def have(*keys):
        return all(k is not None for k in keys)

    # 1
    ks = [W("g3l2", P5), W("g3l2", H)]
    bin_["1"] = (int(all(abs(w - v5) / v5 <= 0.01 for w, v5 in zip(ks, V5_WALL))) if have(*ks) else None, n_of["g3l2"], f"walls={ks}")
    # 2
    ks = [W("g4l2", P5), W("g5l2", P5)]
    bin_["2"] = (int(ks[0] >= PI_FLOOR["g4l2"] and ks[1] >= PI_FLOOR["g5l2"]) if have(*ks) else None, min(n_of["g4l2"], n_of["g5l2"]), f"walls={ks}")
    # 3
    w3, f3 = W("g3l3", P5), fence_m.get(("g3l3", P5))
    bin_["3"] = (int(w3 > G3L3_FLOOR + 150 and f3 < 40) if have(w3, f3) else None, n_of["g3l3"], f"wall={w3} fence={f3}")
    # 4
    ks = [W(b, H) for b in ("g3l2", "g4l2", "g3l3", "g5l2")]
    bin_["4"] = (int(ks[0] < ks[1] < ks[2] < ks[3]) if have(*ks) else None, min(n_of.values()), f"walls={ks}")
    # 5a / 5b
    ks = [W("g4l2", H), W("g3l3", H)]
    bin_["5a"] = (int(all(BAND[0] <= k <= BAND[1] for k in ks)) if have(*ks) else None, min(n_of["g4l2"], n_of["g3l3"]), f"walls={ks}")
    k = W("g5l2", H)
    bin_["5b"] = (int(k < BAND[1]) if k is not None else None, n_of["g5l2"], f"wall={k}")
    # 6
    hs = [sess_hits(s["cases"].get(H, {}), H) for b in BUILDS for s in timed(sessions, b)]
    bin_["6"] = (int(all(h == [0, 1, 1, 1] for h in hs)) if hs else None, len(hs), "")
    # 7
    if not all_sessions:
        o7 = None
    elif any(not s["passed"] for s in all_sessions):
        o7 = 0
    else:
        o7 = 1 if all(len(sessions[b]) >= 3 for b in BUILDS) else None
    bin_["7"] = (o7, len(all_sessions), "")
    # 8
    if all_sessions:
        tr = any("T64HW,TRUNCATED" in s["telemetry_text"] or any("truncated" in str(e).lower() for e in s["errors"]) for s in all_sessions)
        bin_["8"] = (int(not tr), len(all_sessions), "")
    else:
        bin_["8"] = (None, 0, "")
    # 9, 11
    hws = [(b, s["n"], c, ci["rdram_highwater_bytes"]) for b in BUILDS for s in timed(sessions, b)
           for c, ci in s["cases"].items() if "rdram_highwater_bytes" in ci]
    bad9 = [x for x in hws if x[3] > RDRAM_LIMIT]
    bad11 = [x for x in hws if x[3] <= RDRAM_STRICT]
    bin_["9"] = (int(not bad9) if hws else None, len(hws), f"violations={bad9}" if bad9 else "")
    bin_["11"] = (int(not bad11) if hws else None, len(hws), f"violations={bad11}" if bad11 else "")
    # 10
    gaps = [float(s["cases"][c]["steady"]["gap_max_ms"]) for b in BUILDS for s in timed(sessions, b) for c in CASES
            if "gap_max_ms" in s["cases"].get(c, {}).get("steady", {})]
    bin_["10"] = (int(all(2.0 <= g <= 3.2 for g in gaps)) if gaps else None, len(gaps), f"min={min(gaps):.3f} max={max(gaps):.3f}" if gaps else "")
    # 12
    sz = [s["telemetry_bytes"] for s in all_sessions if s["telemetry_bytes"] > 0]
    bin_["12"] = (int(all(x <= SRAM_MAX for x in sz)) if sz else None, len(sz), f"max={max(sz)}" if sz else "")

    brows = []
    for i in BINARY_ORDER:
        o, n, detail = bin_[i]
        p = BINARY_P[i]
        brows.append(dict(item=i, name=BINARY_NAME[i], P=p, outcome=o, brier=None if o is None else (p - o) ** 2, n=n, detail=detail))

    # per-build summary
    summary = []
    for b in BUILDS:
        w1, w2 = W(b, P5), W(b, H)
        sp = lambda c: (  # noqa: E731
            max(s["wall"][c] for s in timed(sessions, b) if c in s["wall"]) - min(s["wall"][c] for s in timed(sessions, b) if c in s["wall"])
            if wall_n.get((b, c)) else None)
        summary.append(dict(build=b, shape=SHAPE[b], backlog=BACKLOG[b], wall_p5_steady=w1, spread_p5_steady=sp(P5),
                            wall_hold_steady=w2, spread_hold_steady=sp(H), tok_s=1000 / w2 if w2 else None))

    failed = [dict(build=b, session=s["n"], errors=s["errors"]) for b in BUILDS for s in sessions[b] if not s["passed"]]
    return dict(rows=rows, binary=brows, summary=summary, failed_sessions=failed, wall_source=sorted(wall_src),
                n_sessions={b: len(sessions[b]) for b in BUILDS}, n_passed=n_of)


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    if isinstance(x, list):
        return " ".join(str(i) for i in x)
    return str(x)


def pred_str(p):
    return " ".join(str(x) for x in p) if isinstance(p, list) else f"{p[0]} [{p[1]}, {p[2]}]"


def render_text(res) -> str:
    out = [f"sessions: {res['n_sessions']} passed: {res['n_passed']} wall-period source: {res['wall_source'] or '-'}"]
    for r in res["rows"]:
        resid = "" if r["resid_pct"] is None else f" resid {r['resid_pct']:+.1f}%"
        sp = "" if r.get("spread") is None else f" spread {r['spread']:.3f}"
        ps = f" per-session {[round(x, 3) if isinstance(x, float) else x for x in r['per_session']]}" if r.get("per_session") else ""
        out.append(f"{r['verdict']:7} {r['group']:13} {r['name']}: pred {pred_str(r['pred'])} measured {fmt(r['measured'])}{resid}{sp} n={r['n']}{ps}")
        if r.get("tok_j"):
            toks = []
            for t in r["tok_j"]:
                rp = "" if t["resid_pct"] is None else f" {t['resid_pct']:+.1f}%"
                toks.append(f"j{t['j']}={fmt(t['measured'])} (pred {t['pred']}{rp})")
            out.append("        tokens: " + "; ".join(toks))
    for f in res["failed_sessions"]:
        out.append(f"FAILED session {f['build']} s{f['session']}: {f['errors']}")
    for g in ("steady", "wall", "deadline_hits", "fence", "derived", "rdram"):
        gr = [r for r in res["rows"] if r["group"] == g]
        out.append(f"total {g}: {sum(r['verdict'] == 'HIT' for r in gr)}/{sum(r['verdict'] != 'PENDING' for r in gr)} hits/scored"
                   f" ({sum(r['verdict'] == 'PENDING' for r in gr)} pending)")
    for b in res["binary"]:
        verdict = "PENDING" if b["outcome"] is None else str(b["outcome"])
        out.append(f"binary {b['item']} {verdict:7} P={b['P']} brier={fmt(b['brier'])} n={b['n']} {b['name']} {b['detail']}")
    sc = [b for b in res["binary"] if b["outcome"] is not None]
    out.append(f"binary outcomes true {sum(b['outcome'] for b in sc)}/{len(sc)} scored; mean Brier "
               f"{fmt(sum(b['brier'] for b in sc) / len(sc)) if sc else '-'}")
    return "\n".join(out)


def render_md(res) -> str:
    L = ["| verdict | item | prediction | measured | residual | n |", "|---|---|---|---|---:|---:|"]
    for r in res["rows"]:
        resid = "" if r["resid_pct"] is None else f"{r['resid_pct']:+.1f}%"
        L.append(f"| {r['verdict']} | {r['name']} | {pred_str(r['pred'])} | {fmt(r['measured'])} | {resid} | {r['n']} |")
    L += ["", "| # | binary item | P | outcome | Brier | n |", "|---|---|---:|---|---:|---:|"]
    for b in res["binary"]:
        L.append(f"| {b['item']} | {b['name']} | {b['P']} | {'PENDING' if b['outcome'] is None else b['outcome']} | {fmt(b['brier'])} | {b['n']} |")
    L += ["", "| build | shape (G x 2 x R) | backlog row | p5_steady wall ms (median, spread) | hold_steady wall ms (median, spread) | tok/s |",
          "|---|---|---|---|---|---:|"]
    for s in res["summary"]:
        L.append(f"| {s['build']} | {s['shape']} | {s['backlog']} | {fmt(s['wall_p5_steady'])} ({fmt(s['spread_p5_steady'])}) | "
                 f"{fmt(s['wall_hold_steady'])} ({fmt(s['spread_hold_steady'])}) | {fmt(s['tok_s'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--since", required=True, help="YYYYmmdd-HHMMSS")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    a = ap.parse_args()
    res = score(load_sessions(a.root, a.since))
    print(render_text(res))
    if a.json_out:
        a.json_out.write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
    if a.md_out:
        a.md_out.write_text(render_md(res))


if __name__ == "__main__":
    main()
