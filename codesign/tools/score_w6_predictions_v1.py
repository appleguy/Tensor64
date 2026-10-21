#!/usr/bin/env python3
"""Score the frozen W6 panel + lead-prior forecasts for Q5 (P1-P6, P4) and the Q2 C5 anchor (t64-codesign, 2026-10-20).

Inputs: docs/research_notes/w6_round_20261020/predictions_v1.json (frozen extraction, committed first) and
measured_v1.json (MEASURED-PHYS from the W7 results note; MEASURED-GPU for Q2 C5). Same style as score_w4_predictions_v1.py.

Rules (fixed before the first run of this script):
  R1 interval: HIT iff lo <= measured <= hi; the point error (absolute and % of measured) is printed.
  R2 point only (no interval): HIT iff |point - measured| / |measured| <= 10%.
  R3 interval score (Gneiting-Raftery, alpha 0.2): IS = (hi - lo) + 10*max(0, lo - x) + 10*max(0, x - hi), printed divided by
     |measured|; lower is better; ranking only, never used for HIT.
  R4 deltas: for P1, P2, P3, P6 the implied saving (P - CTRL from the same answer's points; the given delta if the answer gave
     one) is scored against the measured saving (measured P - measured CTRL) with R1 when the answer gave a delta interval
     (delta-form answers only) and R2 otherwise; printed as separate "delta" rows. Answers in delta form also get their absolute
     forecast as the answer's own CTRL point + delta (and + delta lo/hi), marked "abs=CTRL+delta".
  R5 P5 is scored against the v3 build; the v1 value is printed. P4 R|Cm is also printed against v3 (99.1) as a sensitivity row
     (not counted).
  R6 Q2: R1 on C5 delta NLL and on the C5 delta MC600 interval; every other candidate and the proxy-budget item is PENDING.
Null values (missing/ambiguous in the answer) are excluded, never counted as MISS.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUND = REPO / "docs/research_notes/w6_round_20261020"
PRED = ROUND / "predictions_v1.json"
MEAS = ROUND / "measured_v1.json"
Q5_ITEMS = ("CTRL", "P1", "P2", "P3", "P5", "P6")
DELTA_ITEMS = ("P1", "P2", "P3", "P6")
P4_ITEMS = ("R|Cm", "R|P", "R|Cm+P", "Cm|R", "Cm|R+P", "P|R+Cm")
Q2_PENDING = ("C1_4x", "C1_12x", "C2a", "C2b", "C3", "C4", "proxy_budget")


def interval_score(lo, hi, x):
    return (hi - lo) + 10 * max(0.0, lo - x) + 10 * max(0.0, x - hi)


def grade(point, lo, hi, measured):
    """R1/R2/R3 on one forecast. Returns None when the point is missing (excluded)."""
    if point is None:
        return None
    err = point - measured
    r = {"point": point, "lo": lo, "hi": hi, "measured": measured, "err": err,
         "err_pct": 100 * err / abs(measured) if measured else None}
    if lo is None or hi is None:
        r.update(rule="R2", verdict="HIT" if abs(err) <= 0.10 * abs(measured) else "MISS", is_norm=None)
    else:
        r.update(rule="R1", verdict="HIT" if lo <= measured <= hi else "MISS",
                 is_norm=interval_score(lo, hi, measured) / abs(measured))
    return r


def absolute_forecast(q5, item):
    """(point, lo, hi, note) as absolute ms/token; delta-form entries use the answer's own CTRL point."""
    e = q5.get(item)
    if e is None or e["point"] is None:
        return None
    if e.get("form", "absolute") == "absolute":
        return e["point"], e["lo"], e["hi"], ""
    c = q5["CTRL"]["point"]
    if c is None:
        return None
    lo = None if e["lo"] is None else c + e["lo"]
    hi = None if e["hi"] is None else c + e["hi"]
    return c + e["point"], lo, hi, "abs=CTRL+delta"


def delta_forecast(q5, item):
    e = q5.get(item)
    if e is None or e["point"] is None:
        return None
    if e.get("form", "absolute") != "absolute":
        return e["point"], e["lo"], e["hi"]
    c = q5.get("CTRL")
    if c is None or c["point"] is None:
        return None
    return e["point"] - c["point"], None, None


def score(pred, meas):
    rows = []

    def add(rid, group, item, g, note="", counted=True, fmt="{:.1f}"):
        if g is None:
            rows.append({"id": rid, "group": group, "item": item, "verdict": "NULL", "note": "missing/ambiguous in answer; excluded",
                         "counted": False})
            return
        rows.append({"id": rid, "group": group, "item": item, "note": note, "counted": counted, "fmt": fmt, **g})

    m5 = {k: meas["q5"][k]["value"] for k in meas["q5"]}
    m5d = {k: m5[k] - m5["CTRL"] for k in DELTA_ITEMS}
    m4 = {k: meas["p4"][k]["value"] for k in meas["p4"]}
    for rid, e in pred["ids"].items():
        q5 = e["q5"]
        for item in Q5_ITEMS:
            f = absolute_forecast(q5, item)
            note = "" if item != "P5" else f"v1 build measured {meas['q5']['p5_v1']['value']} (not scored); P5 scored vs v3"
            if f:
                note = (f[3] + "; " + note).strip("; ")
            add(rid, "absolute", item, f and grade(f[0], f[1], f[2], m5[item]), note)
        for item in DELTA_ITEMS:
            f = delta_forecast(q5, item)
            add(rid, "delta", item + " saving", f and grade(f[0], f[1], f[2], m5d[item]),
                "P - CTRL from this answer's points" if f and f[1] is None else "answer's own delta")
        for item in P4_ITEMS:
            f = e["p4"].get(item)
            add(rid, "p4", item, f and grade(f["point"], f["lo"], f["hi"], m4[item]))
            if item == "R|Cm" and f:
                add(rid, "p4", "R|Cm (v3 sensitivity)", grade(f["point"], f["lo"], f["hi"], m4["r_cm_v3"]), "not counted", counted=False)
        q2 = e["q2"]
        if q2.get("all_null") or "C5" not in q2:
            add(rid, "q2", "C5", None)
        else:
            c5 = q2["C5"]
            mc = meas["q2"]["C5"]
            add(rid, "q2", "C5 dNLL", grade(c5["nll"]["point"], c5["nll"]["lo"], c5["nll"]["hi"], mc["delta_nll"]["value"]), fmt="{:+.4f}")
            add(rid, "q2", "C5 dMC600", grade(c5["mc600"]["point"], c5["mc600"]["lo"], c5["mc600"]["hi"], mc["delta_mc600"]["value"]), fmt="{:+.4f}")
            others = ", ".join(k for k in Q2_PENDING if k in q2)
            rows.append({"id": rid, "group": "q2", "item": "other candidates + proxy budget", "verdict": "PENDING",
                         "note": others + ": no matched 2.8B run", "counted": False})
    return rows


def totals(rows):
    ids = list(dict.fromkeys(r["id"] for r in rows))
    out = {}
    for rid in ids:
        t = {}
        for grp in ("absolute", "delta", "p4", "q2"):
            rs = [r for r in rows if r["id"] == rid and r["group"] == grp and r.get("counted") and r["verdict"] in ("HIT", "MISS")]
            t[grp] = {"hits": sum(r["verdict"] == "HIT" for r in rs), "scored": len(rs)}
        for key, grp in (("mean_is_q5_ms", "absolute"), ("mean_is_p4", "p4")):
            v = [r["is_norm"] for r in rows if r["id"] == rid and r["group"] == grp and r.get("counted") and r.get("is_norm") is not None]
            t[key] = sum(v) / len(v) if v else None
        out[rid] = t
    return out


def render(rows, tot):
    lines = []
    for r in rows:
        if r["verdict"] in ("NULL", "PENDING"):
            lines.append(f"{r['group']:8s} {r['id']:10s} {r['item']:32s} {r['verdict']:7s} {r['note']}")
            continue
        fmt = r.get("fmt", "{:.1f}")
        fc = fmt.format(r["point"]) + ("" if r["lo"] is None else f" [{fmt.format(r['lo'])}, {fmt.format(r['hi'])}]")
        isn = "-" if r["is_norm"] is None else f"{r['is_norm']:.3f}"
        lines.append(f"{r['group']:8s} {r['id']:10s} {r['item']:32s} {r['verdict']:4s} {r['rule']} fc {fc} vs {fmt.format(r['measured'])} "
                     f"(err {fmt.format(r['err'])}, {r['err_pct']:+.1f}%) IS/|m| {isn}" + (f"  [{r['note']}]" if r["note"] else ""))
    lines.append("\nper-id totals (hits / scored; NULL, PENDING and sensitivity rows excluded):")
    for rid, t in tot.items():
        mi = lambda x: "-" if x is None else f"{x:.3f}"
        lines.append(f"  {rid:10s} absolute {t['absolute']['hits']}/{t['absolute']['scored']}  delta {t['delta']['hits']}/{t['delta']['scored']}  "
                     f"P4 {t['p4']['hits']}/{t['p4']['scored']}  Q2 {t['q2']['hits']}/{t['q2']['scored']}  "
                     f"meanIS Q5ms {mi(t['mean_is_q5_ms'])}  meanIS P4 {mi(t['mean_is_p4'])}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, default=PRED)
    ap.add_argument("--measured", type=Path, default=MEAS)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    rows = score(json.loads(a.predictions.read_text()), json.loads(a.measured.read_text()))
    tot = totals(rows)
    print(render(rows, tot))
    if a.json_out:
        a.json_out.write_text(json.dumps({"rows": rows, "totals": tot}, indent=1) + "\n")


if __name__ == "__main__":
    main()
