#!/usr/bin/env python3
"""Score the frozen X5 v4 predictions (commit 705634f) against console captures.

Rules are fixed in docs/research_notes/2026-10-20_task_x5v4_prediction_scorer_v1.md. Host only; touches no hardware.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

TPS = 46_875_000
ROMS = ("f1024", "f1344")
DIR_RE = re.compile(r"^(\d{8}-\d{6})_s(\d+)_(f\d+)$")

# ---- frozen constants (705634f docs/research_notes/2026-10-20_x5v4_predictions_v1.md): (point, lo, hi) ----
CASE_PRED = {
    ("f1024", "p5_notrace"): (470.0, 469.3, 471.5),
    ("f1024", "p5"): (470.7, 469.5, 473.5),
    ("f1024", "ring_cr"): (493.5, 492.3, 497.0),
    ("f1024", "p5_sd8_tokstart"): (507.0, 490.0, 525.0),
    ("f1024", "p5_sd8_deferred"): (486.0, 476.0, 500.0),
    ("f1344", "p5"): (571.0, 560.0, 592.0),
    ("f1344", "p5_sd8_tokstart"): (606.0, 585.0, 630.0),
    ("f1344", "p5_sd8_deferred"): (578.0, 568.0, 595.0),
}
STUB_CASES = (("f1024", "p5_sd8_async"), ("f1344", "p5_sd8_async"))
DERIVED_PRED = {
    "trace_overhead_ms": (0.7, 0.0, 2.5),
    "f1024_tokstart_minus_p5": (37.0, 15.0, 55.0),
    "f1024_deferred_minus_p5": (16.0, 8.0, 30.0),
    "f1344_p5_minus_f1024_p5": (100.0, 88.0, 120.0),
}
SD_POOLED_PRED = {"job_ms": (7.2, 7.0, 7.8), "read_p50_ms": (0.89, 0.86, 0.95), "engram_ms": (3.0, 2.0, 5.0)}
SD_WAIT_PRED = {
    ("f1024", "p5_sd8_tokstart"): (27.0, 5.0, 60.0),
    ("f1344", "p5_sd8_tokstart"): (46.0, 10.0, 85.0),
    ("f1024", "p5_sd8_deferred"): (0.0, 0.0, 10.0),
    ("f1344", "p5_sd8_deferred"): (5.0, 0.0, 25.0),
}
RDRAM_PRED = {"f1024_highwater": (6_810_000, 6_550_000, 7_150_000), "f1344_minus_f1024": (743_040, 735_000, 760_000)}
RDRAM_LIMIT = {"f1024": 7_597_480, "f1344": 8_357_228}
BINARY_P = {1: 0.85, 2: 0.85, 3: 0.75, 4: 0.65, 5: 0.95, 6: 0.85, 7: 0.7, 8: 0.7}
BINARY_NAME = {
    1: "deferred deadline_hits==1 in every session, both ROMs",
    2: "median deferred < median tokstart, both ROMs",
    3: "session 1 of both ROMs passed",
    4: "all 3 sessions of both ROMs passed",
    5: "every case RDRAM high-water under the per-width limit",
    6: "spread <= 0.5 ms for non-SD timed cases",
    7: "spread <= 2.0 ms for SD timed cases",
    8: "L3 slot-gated in F1024 p5 (PI_COMPLETE 764 < PASS_END 2; 0 <= PI_ISSUE 765 - PASS_END 2 <= 1.0 ms)",
}
SD_CASES = ("p5_sd8_tokstart", "p5_sd8_deferred")


def med(xs):
    return statistics.median(xs) if xs else None


def load_sessions(root: Path, since: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {r: [] for r in ROMS}
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        m = DIR_RE.match(d.name)
        if not m or m.group(1) < since or not (d / "strict.json").is_file() or m.group(3) not in out:
            continue
        s = json.loads((d / "strict.json").read_text())
        out[m.group(3)].append({"n": int(m.group(2)), "ts": m.group(1), "dir": d, "passed": bool(s.get("passed")),
                                "errors": s.get("errors", []), "cases": s.get("cases", {}), "stubs": s.get("stubs", [])})
    return out


def timed(sessions, rom):
    return [s for s in sessions[rom] if s["passed"]]


def case_vals(sessions, rom, case, key="ms_per_decoded_token", passed_only=True):
    ss = timed(sessions, rom) if passed_only else sessions[rom]
    return [s["cases"][case][key] for s in ss if key in s["cases"].get(case, {})]


def interval_row(group, name, pred, measured, n, unit=""):
    point, lo, hi = pred
    if measured is None:
        return dict(group=group, name=name, pred=pred, measured=None, verdict="PENDING", resid_pct=None, n=n, unit=unit)
    resid = (measured - point) / point * 100 if point else None
    return dict(group=group, name=name, pred=pred, measured=measured, verdict="HIT" if lo <= measured <= hi else "MISS",
                resid_pct=resid, n=n, unit=unit)


def sd_vals(sessions, key, roms=ROMS, cases=SD_CASES):
    return [s["cases"][c]["sd"][key] for r in roms for s in timed(sessions, r) for c in cases
            if key in s["cases"].get(c, {}).get("sd", {})]


def parse_trace(path: Path) -> list[dict]:
    with path.open() as f:
        return [{"t": int(r["t_ticks"]), "type": r["type"], "arg": int(r["arg"])} for r in csv.DictReader(f)]


def slot_gate(sess) -> dict | None:
    p = sess["dir"] / "trace" / "p5.csv"
    if not p.is_file():
        return None
    ev = parse_trace(p)

    def first(t, a):
        return next((e["t"] for e in ev if e["type"] == t and e["arg"] == a), None)
    tb = next((e["t"] for e in ev if e["type"] == "TOKEN_BEG"), None)
    c764, pe2, i765 = first("PI_COMPLETE", 764), first("PASS_END", 2), first("PI_ISSUE", 765)
    if None in (tb, c764, pe2, i765):
        return None
    ms = lambda t: (t - tb) * 1000.0 / TPS
    gap = ms(i765) - ms(pe2)
    return {"session": sess["n"], "complete764_ms": ms(c764), "pass_end2_ms": ms(pe2), "issue765_ms": ms(i765),
            "gated": ms(c764) < ms(pe2) and 0 <= gap <= 1.0}


def score(sessions) -> dict:
    rows: list[dict] = []
    info: list[str] = []
    n_of = {r: len(timed(sessions, r)) for r in ROMS}
    med_case = {}
    for (rom, case), pred in CASE_PRED.items():
        v = case_vals(sessions, rom, case)
        med_case[(rom, case)] = med(v)
        r = interval_row("case", f"{rom} {case}", pred, med(v), len(v), "ms")
        r["spread"] = (max(v) - min(v)) if v else None
        r["per_session"] = v
        rows.append(r)
    for rom, case in STUB_CASES:
        ss = sessions[rom]
        ok = bool(ss) and all(any(x.get("case") == case for x in s["stubs"]) and "ms_per_decoded_token" not in s["cases"].get(case, {})
                              for s in ss)
        rows.append(dict(group="stub", name=f"{rom} {case}", pred="stub", measured=None if not ss else ("stub, no timing" if ok else "not a clean stub"),
                         verdict=("HIT" if ok else "MISS") if ss else "PENDING", resid_pct=None, n=len(ss), unit=""))

    def diff(a, b):
        return None if a is None or b is None else a - b

    def paired(f):
        out = []
        for n in sorted({s["n"] for r in ROMS for s in timed(sessions, r)}):
            try:
                out.append(f(n))
            except (KeyError, StopIteration):
                pass
        return out

    def sess_case(rom, n, case):
        return next(s for s in timed(sessions, rom) if s["n"] == n)["cases"][case]["ms_per_decoded_token"]
    m = med_case
    derived = {
        "trace_overhead_ms": (diff(m[("f1024", "p5")], m[("f1024", "p5_notrace")]),
                              paired(lambda n: sess_case("f1024", n, "p5") - sess_case("f1024", n, "p5_notrace"))),
        "f1024_tokstart_minus_p5": (diff(m[("f1024", "p5_sd8_tokstart")], m[("f1024", "p5")]),
                                    paired(lambda n: sess_case("f1024", n, "p5_sd8_tokstart") - sess_case("f1024", n, "p5"))),
        "f1024_deferred_minus_p5": (diff(m[("f1024", "p5_sd8_deferred")], m[("f1024", "p5")]),
                                    paired(lambda n: sess_case("f1024", n, "p5_sd8_deferred") - sess_case("f1024", n, "p5"))),
        "f1344_p5_minus_f1024_p5": (diff(m[("f1344", "p5")], m[("f1024", "p5")]),
                                    paired(lambda n: sess_case("f1344", n, "p5") - sess_case("f1024", n, "p5"))),
    }
    for k, (val, pairs) in derived.items():
        r = interval_row("derived", k, DERIVED_PRED[k], val, len(pairs), "ms")
        r["per_session"] = pairs
        rows.append(r)

    for key, pred in SD_POOLED_PRED.items():
        v = sd_vals(sessions, key)
        rows.append(interval_row("sd", f"sd.{key} (pooled)", pred, med(v), len(v), "ms"))
        for rom in ROMS:
            for c in SD_CASES:
                x = sd_vals(sessions, key, (rom,), (c,))
                info.append(f"info sd.{key} {rom} {c}: median {med(x)} n={len(x)}")
    for (rom, case), pred in SD_WAIT_PRED.items():
        v = sd_vals(sessions, "sd_pi_wait_ms", (rom,), (case,))
        rows.append(interval_row("sd", f"sd.sd_pi_wait_ms {rom} {case}", pred, med(v), len(v), "ms"))

    # RDRAM
    hw = {rom: {} for rom in ROMS}
    for rom in ROMS:
        for s in sessions[rom]:
            for c, i in s["cases"].items():
                if "rdram_highwater_bytes" in i:
                    hw[rom].setdefault(c, []).append(i["rdram_highwater_bytes"])
    f1024_max = max((max(v) for v in hw["f1024"].values()), default=None)
    rows.append(interval_row("rdram", "f1024 max high-water (non-stub cases)", RDRAM_PRED["f1024_highwater"], f1024_max,
                             len(hw["f1024"]), "B"))
    for c, v in hw["f1024"].items():
        info.append(f"info rdram f1024 {c}: max {max(v)} B")
    d = None
    if hw["f1024"].get("p5") and hw["f1344"].get("p5"):
        d = med(hw["f1344"]["p5"]) - med(hw["f1024"]["p5"])
    rows.append(interval_row("rdram", "f1344 p5 minus f1024 p5 high-water", RDRAM_PRED["f1344_minus_f1024"], d,
                             min(len(hw["f1024"].get("p5", [])), len(hw["f1344"].get("p5", []))), "B"))
    for c in sorted(set(hw["f1024"]) & set(hw["f1344"]) - {"p5"}):
        info.append(f"info rdram f1344-f1024 {c}: {med(hw['f1344'][c]) - med(hw['f1024'][c])} B")

    # binary
    bin_: dict[int, tuple] = {}  # i -> (outcome|None, n, detail)
    hits = [s["cases"]["p5_sd8_deferred"]["sd"]["deadline_hits"] for r in ROMS for s in sessions[r]
            if "deadline_hits" in s["cases"].get("p5_sd8_deferred", {}).get("sd", {})]
    bin_[1] = (None if not hits else int(all(h == 1 for h in hits)), len(hits), f"deadline_hits={hits}")
    both = all(n_of[r] and med_case[(r, "p5_sd8_deferred")] is not None and med_case[(r, "p5_sd8_tokstart")] is not None for r in ROMS)
    bin_[2] = (int(all(med_case[(r, "p5_sd8_deferred")] < med_case[(r, "p5_sd8_tokstart")] for r in ROMS)) if both else None,
               min(n_of.values()), "")
    s1 = {r: [s for s in sessions[r] if s["n"] == 1] for r in ROMS}
    if any(x and not x[0]["passed"] for x in s1.values()):
        o3 = 0
    else:
        o3 = 1 if all(s1[r] for r in ROMS) else None
    bin_[3] = (o3, sum(len(x) for x in s1.values()), "")
    allp = [s["passed"] for r in ROMS for s in sessions[r]]
    if any(not p for p in allp):
        o4 = 0
    else:
        o4 = 1 if all(sum(1 for s in sessions[r]) >= 3 for r in ROMS) else None
    bin_[4] = (o4, len(allp), "")
    over = [(r, c, x) for r in ROMS for c, v in hw[r].items() for x in v if x >= RDRAM_LIMIT[r]]
    seen = sum(len(v) for r in ROMS for v in hw[r].values())
    bin_[5] = (None if not seen else int(not over), seen, f"over={over}" if over else "")

    def spread_item(pairs):
        sp = []
        for rom, case in pairs:
            v = case_vals(sessions, rom, case)
            if not v:
                return None, 0, ""
            sp.append((rom, case, round(max(v) - min(v), 3)))
        return sp, len(sp), ""
    ns = [("f1024", "p5"), ("f1024", "p5_notrace"), ("f1024", "ring_cr"), ("f1344", "p5")]
    sd_ = [(r, c) for r in ROMS for c in SD_CASES]
    for i, pairs, lim in ((6, ns, 0.5), (7, sd_, 2.0)):
        sp, n, _ = spread_item(pairs)
        bin_[i] = (None if sp is None else int(all(x[2] <= lim for x in sp)), n, f"spreads={sp}" if sp else "")
    gates = [g for s in timed(sessions, "f1024") if (g := slot_gate(s))]
    if gates:
        bin_[8] = (int(all(g["gated"] for g in gates)), len(gates),
                   "; ".join(f"s{g['session']}: C764={g['complete764_ms']:.3f} PE2={g['pass_end2_ms']:.3f} I765={g['issue765_ms']:.3f} ms"
                             for g in gates))
    else:
        bin_[8] = (None, 0, "")
    brows = []
    for i in range(1, 9):
        o, n, detail = bin_[i]
        p = BINARY_P[i]
        brows.append(dict(item=i, name=BINARY_NAME[i], P=p, outcome=o, brier=None if o is None else (p - o) ** 2, n=n,
                          detail=detail))
    failed = [dict(rom=r, session=s["n"], errors=s["errors"]) for r in ROMS for s in sessions[r] if not s["passed"]]
    return dict(rows=rows, binary=brows, info=info, failed_sessions=failed, n_sessions={r: len(sessions[r]) for r in ROMS},
                n_passed=n_of)


def fmt(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def render_text(res) -> str:
    out = [f"sessions: {res['n_sessions']} passed: {res['n_passed']}"]
    for r in res["rows"]:
        pred = r["pred"] if isinstance(r["pred"], str) else f"{r['pred'][0]} [{r['pred'][1]}, {r['pred'][2]}]"
        resid = "" if r["resid_pct"] is None else f" resid {r['resid_pct']:+.1f}%"
        sp = "" if r.get("spread") is None else f" spread {r['spread']:.3f}"
        ps = f" per-session {[round(x, 3) for x in r['per_session']]}" if r.get("per_session") else ""
        out.append(f"{r['verdict']:7} {r['group']:7} {r['name']}: pred {pred} measured {fmt(r['measured'])}{resid}{sp} n={r['n']}{ps}")
    for f in res["failed_sessions"]:
        out.append(f"FAILED session {f['rom']} s{f['session']}: {f['errors']}")
    out += res["info"]
    iv = [r for r in res["rows"] if r["group"] != "stub"]
    for g in ("case", "derived", "sd", "rdram"):
        gr = [r for r in iv if r["group"] == g]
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
        pred = r["pred"] if isinstance(r["pred"], str) else f"{r['pred'][0]} [{r['pred'][1]}, {r['pred'][2]}]"
        resid = "" if r["resid_pct"] is None else f"{r['resid_pct']:+.1f}%"
        L.append(f"| {r['verdict']} | {r['name']} | {pred} | {fmt(r['measured'])} | {resid} | {r['n']} |")
    L += ["", "| # | binary item | P | outcome | Brier | n |", "|---|---|---:|---|---:|---:|"]
    for b in res["binary"]:
        L.append(f"| {b['item']} | {b['name']} | {b['P']} | {'PENDING' if b['outcome'] is None else b['outcome']} | "
                 f"{fmt(b['brier'])} | {b['n']} |")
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
