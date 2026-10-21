#!/usr/bin/env python3
"""Score the frozen X5 v5 predictions (commit 39153f8) against console captures.

Rules are fixed in docs/research_notes/2026-10-20_task_x5v5_prediction_scorer_v1.md. Host only; touches no hardware.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

TPS = 46_875_000
ROMS = ("f1024", "f1344")
DIR_RE = re.compile(r"^(\d{8}-\d{6})_s(\d+)_(f\d+)$")

SINGLE_CASES = ("p5", "p5_sd8_deferred", "p5_sd8_hold")
STEADY_CASES = ("p5_steady", "p5_sd8_deferred_steady", "p5_sd8_hold_steady")
CASES = SINGLE_CASES + STEADY_CASES
SD_CASES = ("p5_sd8_deferred", "p5_sd8_hold", "p5_sd8_deferred_steady", "p5_sd8_hold_steady")

# ---- frozen constants (39153f8 docs/research_notes/2026-10-20_x5v5_predictions_v1.md): (point, lo, hi) ----
CASE_PRED = {
    ("f1024", "p5"): (471.8, 464.7, 478.8),
    ("f1024", "p5_sd8_deferred"): (522.3, 514.5, 530.2),
    ("f1024", "p5_sd8_hold"): (481.4, 474.2, 488.7),
    ("f1024", "p5_steady"): (471.6, 464.5, 478.6),
    ("f1024", "p5_sd8_deferred_steady"): (487.8, 480.5, 495.1),
    ("f1024", "p5_sd8_hold_steady"): (487.8, 480.5, 495.1),
    ("f1344", "p5"): (556.2, 547.8, 564.5),
    ("f1344", "p5_sd8_deferred"): (617.7, 608.4, 627.0),
    ("f1344", "p5_sd8_hold"): (565.8, 557.3, 577.4),
    ("f1344", "p5_steady"): (560.6, 552.2, 569.0),
    ("f1344", "p5_sd8_deferred_steady"): (577.3, 568.6, 585.9),
    ("f1344", "p5_sd8_hold_steady"): (577.3, 568.6, 585.9),
}

TOKENS_J = {
    ("f1024", "p5_steady"): (471.2, 471.5, 471.6, 471.8),
    ("f1024", "p5_sd8_deferred_steady"): (521.9, 487.7, 487.9, 487.9),
    ("f1024", "p5_sd8_hold_steady"): (480.9, 487.7, 487.9, 487.9),
    ("f1344", "p5_steady"): (555.6, 560.6, 560.6, 560.6),
    ("f1344", "p5_sd8_deferred_steady"): (617.3, 577.2, 577.3, 577.4),
    ("f1344", "p5_sd8_hold_steady"): (565.3, 577.2, 577.3, 577.4),
}

DEADLINE_HITS_PRED = {
    ("f1024", "p5_sd8_deferred"): [1],
    ("f1024", "p5_sd8_hold"): [0],
    ("f1024", "p5_sd8_deferred_steady"): [1, 1, 1, 1],
    ("f1024", "p5_sd8_hold_steady"): [0, 1, 1, 1],
    ("f1344", "p5_sd8_deferred"): [1],
    ("f1344", "p5_sd8_hold"): [0],
    ("f1344", "p5_sd8_deferred_steady"): [1, 1, 1, 1],
    ("f1344", "p5_sd8_hold_steady"): [0, 1, 1, 1],
}

SD_PI_WAIT_INFO = {
    ("f1024", "p5"): [0.0],
    ("f1024", "p5_sd8_deferred"): [40.6],
    ("f1024", "p5_sd8_hold"): [0.0],
    ("f1024", "p5_steady"): [0.0, 0.0, 0.0, 0.0],
    ("f1024", "p5_sd8_deferred_steady"): [40.7, 0.0, 0.0, 0.0],
    ("f1024", "p5_sd8_hold_steady"): [0.0, 0.0, 0.0, 0.0],
    ("f1344", "p5"): [0.0],
    ("f1344", "p5_sd8_deferred"): [51.6],
    ("f1344", "p5_sd8_hold"): [0.0],
    ("f1344", "p5_steady"): [0.0, 0.0, 0.0, 0.0],
    ("f1344", "p5_sd8_deferred_steady"): [51.7, 0.0, 0.0, 0.0],
    ("f1344", "p5_sd8_hold_steady"): [0.0, 0.0, 0.0, 0.0],
}

DERIVED_PRED = {
    ("f1024", "hold_minus_p5"): (9.6, 7.0, 16.0),
    ("f1344", "hold_minus_p5"): (9.6, 7.0, 16.0),
    ("f1024", "hold_steady_minus_p5_steady"): (16.2, 10.0, 25.0),
    ("f1344", "hold_steady_minus_p5_steady"): (16.7, 10.0, 25.0),
    ("f1024", "hold_sd_pi_wait"): (0.0, 0.0, 1.0),
    ("f1344", "hold_sd_pi_wait"): (0.0, 0.0, 1.0),
}

RDRAM_POINTS = {
    ("f1024", "single"): 6_911_984,
    ("f1024", "steady"): 7_010_288,
    ("f1344", "single"): 7_660_736,
    ("f1344", "steady"): 7_759_040,
}
RDRAM_DELTA_LO = 4_096
RDRAM_DELTA_HI = 16_384
RDRAM_PRED = {
    k: (pt, pt - RDRAM_DELTA_LO, pt + RDRAM_DELTA_HI)
    for k, pt in RDRAM_POINTS.items()
}

SRAM_PRED = (18_500, 15_000, 24_000)

RDRAM_LIMIT = {
    "f1024": 7_597_480,
    "f1344": 8_357_228,
}

BINARY_P = {
    1: 0.95,
    2: 0.80,
    3: 0.80,
    4: 0.85,
    5: 0.80,
    6: 0.70,
    7: 0.95,
    8: 0.95,
    9: 0.85,
}

BINARY_NAME = {
    1: "hold < deferred in the window, both widths",
    2: "|hold_steady - deferred_steady| < 2 ms, both widths",
    3: "F1344 p5_steady >= 558 ms",
    4: "hold window deadline_hits = 0 on the decoded token, both widths",
    5: "steady gap_max < 0.5 ms",
    6: "every case of both ROMs strict PASS in all 3 sessions",
    7: "no session reports T64HW,TRUNCATED",
    8: "RDRAM high-water under each ROM's limit in every case",
    9: "F1344 measured over strict limit but model-relevant under it",
}


def med(xs):
    return statistics.median(xs) if xs else None


def load_sessions(root: Path, since: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {r: [] for r in ROMS}
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        m = DIR_RE.match(d.name)
        if not m or m.group(1) < since or not (d / "strict.json").is_file() or m.group(3) not in out:
            continue
        try:
            s = json.loads((d / "strict.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        telem_file = d / "telemetry.txt"
        telem_text = telem_file.read_text(errors="replace") if telem_file.is_file() else ""
        telem_bytes = telem_file.stat().st_size if telem_file.is_file() else len(telem_text.encode("utf-8"))
        out[m.group(3)].append({
            "n": int(m.group(2)),
            "ts": m.group(1),
            "dir": d,
            "passed": bool(s.get("passed")),
            "errors": s.get("errors", []),
            "cases": s.get("cases", {}),
            "telemetry_text": telem_text,
            "telemetry_bytes": telem_bytes,
        })
    return out


def timed(sessions, rom):
    return [s for s in sessions[rom] if s["passed"]]


def case_metric_val(case_dict, case_name):
    if case_name in STEADY_CASES:
        return case_dict.get("steady", {}).get("steady_ms")
    return case_dict.get("ms_per_decoded_token")


def case_vals(sessions, rom, case_name, passed_only=True):
    ss = timed(sessions, rom) if passed_only else sessions[rom]
    out = []
    for s in ss:
        c_info = s["cases"].get(case_name, {})
        val = case_metric_val(c_info, case_name)
        if val is not None:
            out.append(float(val))
    return out


def steady_tok_vals(sessions, rom, case_name, j, passed_only=True):
    ss = timed(sessions, rom) if passed_only else sessions[rom]
    out = []
    for s in ss:
        c_info = s["cases"].get(case_name, {})
        st = c_info.get("steady", {})
        k = f"tok{j}_ms"
        if k in st:
            out.append(float(st[k]))
    return out


def sess_deadline_hits(case_dict, case_name):
    if case_name in ("p5_sd8_deferred", "p5_sd8_hold"):
        h = case_dict.get("sd", {}).get("deadline_hits")
        return [int(h)] if h is not None else None
    elif case_name in ("p5_sd8_deferred_steady", "p5_sd8_hold_steady"):
        toks = case_dict.get("steady_sd", {}).get("tokens")
        if toks and len(toks) == 4:
            return [int(t["deadline_hits"]) for t in toks]
        return None
    return None


def interval_row(group, name, pred, measured, n, unit=""):
    point, lo, hi = pred
    if measured is None or n == 0:
        return dict(group=group, name=name, pred=pred, measured=None, verdict="PENDING", resid_pct=None, n=n, unit=unit)
    resid = (measured - point) / point * 100 if point else None
    verdict = "HIT" if lo <= measured <= hi else "MISS"
    return dict(group=group, name=name, pred=pred, measured=measured, verdict=verdict, resid_pct=resid, n=n, unit=unit)


def score(sessions) -> dict:
    rows: list[dict] = []
    info: list[str] = []
    n_of = {r: len(timed(sessions, r)) for r in ROMS}
    med_case: dict[tuple[str, str], float | None] = {}

    # 1. Per-case predictions table (12 rows = 2 ROMs x 6 cases)
    for (rom, case_name), pred in CASE_PRED.items():
        v = case_vals(sessions, rom, case_name)
        m_val = med(v)
        med_case[(rom, case_name)] = m_val
        r = interval_row("case", f"{rom} {case_name}", pred, m_val, len(v), "ms")
        r["spread"] = (max(v) - min(v)) if v else None
        r["per_session"] = v
        if case_name in STEADY_CASES and (rom, case_name) in TOKENS_J:
            pts_j = TOKENS_J[(rom, case_name)]
            tok_info = []
            for j in range(4):
                jv = steady_tok_vals(sessions, rom, case_name, j)
                jm = med(jv)
                j_pred = pts_j[j]
                j_resid = ((jm - j_pred) / j_pred * 100) if (jm is not None and j_pred) else None
                tok_info.append(dict(j=j, pred=j_pred, measured=jm, resid_pct=j_resid, n=len(jv)))
            r["tok_j"] = tok_info
        rows.append(r)

    # 2. deadline_hits (scored, one item per SD case per ROM = 8 items)
    for (rom, case_name), pred_hits in DEADLINE_HITS_PRED.items():
        pass_sess = timed(sessions, rom)
        name = f"{rom} {case_name} deadline_hits"
        if not pass_sess:
            rows.append(dict(group="deadline_hits", name=name, pred=pred_hits, measured=None,
                             verdict="PENDING", resid_pct=None, n=0, unit=""))
        else:
            all_sess_hits = [sess_deadline_hits(s["cases"].get(case_name, {}), case_name) for s in pass_sess]
            all_match = all(h == pred_hits for h in all_sess_hits)
            verdict = "HIT" if all_match else "MISS"
            measured_repr = pred_hits if all_match else (all_sess_hits[0] if len(pass_sess) == 1 else all_sess_hits)
            rows.append(dict(group="deadline_hits", name=name, pred=pred_hits, measured=measured_repr,
                             verdict=verdict, resid_pct=None, n=len(pass_sess), unit="", per_session=all_sess_hits))

    # Info only: sd_pi_wait per token
    for (rom, case_name), expected_waits in SD_PI_WAIT_INFO.items():
        pass_sess = timed(sessions, rom)
        if case_name in ("p5", "p5_sd8_deferred", "p5_sd8_hold"):
            wv = [s["cases"][case_name]["sd"]["sd_pi_wait_ms"] for s in pass_sess
                  if "sd_pi_wait_ms" in s["cases"].get(case_name, {}).get("sd", {})]
            info.append(f"info sd_pi_wait {rom} {case_name}: expected {expected_waits[0]} measured median {med(wv)} n={len(wv)}")
        elif case_name in STEADY_CASES:
            tok_waits = []
            for j in range(4):
                jw = []
                for s in pass_sess:
                    toks = s["cases"].get(case_name, {}).get("steady_sd", {}).get("tokens", [])
                    if len(toks) > j and "sd_pi_wait_ms" in toks[j]:
                        jw.append(toks[j]["sd_pi_wait_ms"])
                tok_waits.append(med(jw))
            info.append(f"info sd_pi_wait {rom} {case_name}: expected {expected_waits} measured medians {tok_waits}")

    def diff(a, b):
        return None if a is None or b is None else a - b

    def paired(rom, f):
        out = []
        for s in timed(sessions, rom):
            try:
                v = f(s)
                if v is not None:
                    out.append(v)
            except (KeyError, TypeError):
                pass
        return out

    # 3. Derived quantities
    # hold - p5 (F1024, F1344)
    for rom in ROMS:
        k = (rom, "hold_minus_p5")
        pred = DERIVED_PRED[k]
        val = diff(med_case.get((rom, "p5_sd8_hold")), med_case.get((rom, "p5")))
        pairs = paired(rom, lambda s: (case_metric_val(s["cases"].get("p5_sd8_hold", {}), "p5_sd8_hold") -
                                       case_metric_val(s["cases"].get("p5", {}), "p5")))
        r = interval_row("derived", f"{rom} hold minus p5", pred, val, len(pairs), "ms")
        r["per_session"] = pairs
        rows.append(r)

    # hold_steady - p5_steady (F1024, F1344)
    for rom in ROMS:
        k = (rom, "hold_steady_minus_p5_steady")
        pred = DERIVED_PRED[k]
        val = diff(med_case.get((rom, "p5_sd8_hold_steady")), med_case.get((rom, "p5_steady")))
        pairs = paired(rom, lambda s: (case_metric_val(s["cases"].get("p5_sd8_hold_steady", {}), "p5_sd8_hold_steady") -
                                       case_metric_val(s["cases"].get("p5_steady", {}), "p5_steady")))
        r = interval_row("derived", f"{rom} hold_steady minus p5_steady", pred, val, len(pairs), "ms")
        r["per_session"] = pairs
        rows.append(r)

    # hold window sd_pi_wait of p5_sd8_hold (one item per ROM)
    for rom in ROMS:
        k = (rom, "hold_sd_pi_wait")
        pred = DERIVED_PRED[k]
        wv = [s["cases"]["p5_sd8_hold"]["sd"]["sd_pi_wait_ms"] for s in timed(sessions, rom)
              if "sd_pi_wait_ms" in s["cases"].get("p5_sd8_hold", {}).get("sd", {})]
        r = interval_row("derived", f"{rom} hold window sd_pi_wait", pred, med(wv), len(wv), "ms")
        r["per_session"] = wv
        rows.append(r)

    # 4. RDRAM (per ROM, two items: max over single-token cases, max over steady cases, of rdram_highwater_bytes medians)
    hw_single_meds: dict[str, list[float]] = {r: [] for r in ROMS}
    hw_steady_meds: dict[str, list[float]] = {r: [] for r in ROMS}
    for rom in ROMS:
        for c in SINGLE_CASES:
            vals = [s["cases"][c]["rdram_highwater_bytes"] for s in timed(sessions, rom)
                    if "rdram_highwater_bytes" in s["cases"].get(c, {})]
            if vals:
                hw_single_meds[rom].append(statistics.median(vals))
        for c in STEADY_CASES:
            vals = [s["cases"][c]["rdram_highwater_bytes"] for s in timed(sessions, rom)
                    if "rdram_highwater_bytes" in s["cases"].get(c, {})]
            if vals:
                hw_steady_meds[rom].append(statistics.median(vals))

        max_single = max(hw_single_meds[rom]) if hw_single_meds[rom] else None
        n_single = len(hw_single_meds[rom])
        rows.append(interval_row("rdram", f"{rom} single-token max high-water", RDRAM_PRED[(rom, "single")],
                                 max_single, n_single, "B"))

        max_steady = max(hw_steady_meds[rom]) if hw_steady_meds[rom] else None
        n_steady = len(hw_steady_meds[rom])
        rows.append(interval_row("rdram", f"{rom} steady max high-water", RDRAM_PRED[(rom, "steady")],
                                 max_steady, n_steady, "B"))

    # 5. SRAM payload: bytes of telemetry.txt per session; HIT iff every session in [15,000, 24,000] B (point 18,500)
    all_sessions = [s for r in ROMS for s in sessions[r]]
    telem_sizes = [s["telemetry_bytes"] for s in all_sessions if s.get("telemetry_bytes", 0) > 0]
    if not telem_sizes:
        rows.append(dict(group="sram", name="sram telemetry payload per session", pred=SRAM_PRED, measured=None,
                         verdict="PENDING", resid_pct=None, n=0, unit="B"))
    else:
        m_sz = med(telem_sizes)
        all_in_range = all(15_000 <= sz <= 24_000 for sz in telem_sizes)
        verdict = "HIT" if all_in_range else "MISS"
        resid = (m_sz - SRAM_PRED[0]) / SRAM_PRED[0] * 100 if m_sz else None
        rows.append(dict(group="sram", name="sram telemetry payload per session", pred=SRAM_PRED, measured=m_sz,
                         verdict=verdict, resid_pct=resid, n=len(telem_sizes), unit="B", per_session=telem_sizes))

    # 6. Binary items
    bin_: dict[int, tuple] = {}

    # Item 1: median hold < median deferred (single-token), both ROMs (.95)
    both_1 = all(len(timed(sessions, r)) > 0 and med_case.get((r, "p5_sd8_hold")) is not None and med_case.get((r, "p5_sd8_deferred")) is not None for r in ROMS)
    if both_1:
        o1 = int(all(med_case[(r, "p5_sd8_hold")] < med_case[(r, "p5_sd8_deferred")] for r in ROMS))
    else:
        o1 = None
    bin_[1] = (o1, min(n_of.values()) if n_of else 0, "")

    # Item 2: |median hold_steady - median deferred_steady| < 2 ms, both ROMs (.8)
    both_2 = all(len(timed(sessions, r)) > 0 and med_case.get((r, "p5_sd8_hold_steady")) is not None and med_case.get((r, "p5_sd8_deferred_steady")) is not None for r in ROMS)
    if both_2:
        o2 = int(all(abs(med_case[(r, "p5_sd8_hold_steady")] - med_case[(r, "p5_sd8_deferred_steady")]) < 2.0 for r in ROMS))
    else:
        o2 = None
    bin_[2] = (o2, min(n_of.values()) if n_of else 0, "")

    # Item 3: F1344 median p5_steady steady_ms >= 558 (.8)
    if len(timed(sessions, "f1344")) > 0 and med_case.get(("f1344", "p5_steady")) is not None:
        o3 = int(med_case[("f1344", "p5_steady")] >= 558.0)
    else:
        o3 = None
    bin_[3] = (o3, len(timed(sessions, "f1344")), "")

    # Item 4: p5_sd8_hold sd.deadline_hits == 0 in every passed session, both ROMs (.85)
    hold_hits = [s["cases"]["p5_sd8_hold"]["sd"]["deadline_hits"] for r in ROMS for s in timed(sessions, r)
                 if "deadline_hits" in s["cases"].get("p5_sd8_hold", {}).get("sd", {})]
    if hold_hits:
        o4 = int(all(h == 0 for h in hold_hits))
    else:
        o4 = None
    bin_[4] = (o4, len(hold_hits), f"hits={hold_hits}")

    # Item 5: max over steady cases and passed sessions of steady.gap_max_ms < 0.5 (.8)
    gaps = []
    for r in ROMS:
        for s in timed(sessions, r):
            for c in STEADY_CASES:
                gap = s["cases"].get(c, {}).get("steady", {}).get("gap_max_ms")
                if gap is not None:
                    gaps.append(float(gap))
    if gaps:
        o5 = int(max(gaps) < 0.5)
    else:
        o5 = None
    bin_[5] = (o5, len(gaps), f"max_gap={max(gaps):.3f}" if gaps else "")

    # Item 6: all 3 sessions of both ROMs passed: true (.7)
    if any(not s["passed"] for s in all_sessions):
        o6 = 0
    else:
        o6 = 1 if all(sum(1 for s in sessions[r] if s["passed"]) >= 3 for r in ROMS) else None
    bin_[6] = (o6, len(all_sessions), "")

    # Item 7: no session's telemetry.txt contains T64HW,TRUNCATED and no strict error mentions "truncated" (.95)
    if all_sessions:
        has_trunc = any("T64HW,TRUNCATED" in s.get("telemetry_text", "") or
                        any("truncated" in str(err).lower() for err in s.get("errors", []))
                        for s in all_sessions)
        o7 = int(not has_trunc)
    else:
        o7 = None
    bin_[7] = (o7, len(all_sessions), "")

    # Item 8: every case rdram_highwater_bytes < 7,597,480 (F1024) / 8,357,228 (F1344) in every passed session (.95)
    hw_violations = []
    hw_count = 0
    for r in ROMS:
        lim = RDRAM_LIMIT[r]
        for s in timed(sessions, r):
            for c, c_info in s["cases"].items():
                if "rdram_highwater_bytes" in c_info:
                    hw_count += 1
                    hw_val = c_info["rdram_highwater_bytes"]
                    if hw_val >= lim:
                        hw_violations.append((r, s["n"], c, hw_val, lim))
    if hw_count > 0:
        o8 = int(len(hw_violations) == 0)
    else:
        o8 = None
    bin_[8] = (o8, hw_count, f"violations={hw_violations}" if hw_violations else "")

    # Item 9: every F1344 case measured > 7,597,480 AND model-relevant (measured - 147,456, and also - 98,304 for steady cases) < 7,597,480, every passed session (.85)
    f1344_passed = timed(sessions, "f1344")
    f1344_cases_count = 0
    f1344_violations = []
    for s in f1344_passed:
        for c, c_info in s["cases"].items():
            if "rdram_highwater_bytes" in c_info:
                f1344_cases_count += 1
                hw_val = c_info["rdram_highwater_bytes"]
                sub = 147_456 + (98_304 if c in STEADY_CASES else 0)
                model_rel = hw_val - sub
                if not (hw_val > 7_597_480 and model_rel < 7_597_480):
                    f1344_violations.append((s["n"], c, hw_val, model_rel))
    if f1344_cases_count > 0:
        o9 = int(len(f1344_violations) == 0)
    else:
        o9 = None
    bin_[9] = (o9, f1344_cases_count, f"violations={f1344_violations}" if f1344_violations else "")

    brows = []
    for i in range(1, 10):
        o, n, detail = bin_[i]
        p = BINARY_P[i]
        brows.append(dict(item=i, name=BINARY_NAME[i], P=p, outcome=o,
                          brier=None if o is None else (p - o) ** 2, n=n, detail=detail))

    failed = [dict(rom=r, session=s["n"], errors=s["errors"]) for r in ROMS for s in sessions[r] if not s["passed"]]
    return dict(rows=rows, binary=brows, info=info, failed_sessions=failed,
                n_sessions={r: len(sessions[r]) for r in ROMS}, n_passed=n_of)


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    if isinstance(x, list):
        return " ".join(str(i) for i in x)
    return str(x)


def render_text(res) -> str:
    out = [f"sessions: {res['n_sessions']} passed: {res['n_passed']}"]
    for r in res["rows"]:
        pred = r["pred"] if isinstance(r["pred"], str) else (
            " ".join(str(x) for x in r["pred"]) if isinstance(r["pred"], list) else f"{r['pred'][0]} [{r['pred'][1]}, {r['pred'][2]}]"
        )
        resid = "" if r["resid_pct"] is None else f" resid {r['resid_pct']:+.1f}%"
        sp = "" if r.get("spread") is None else f" spread {r['spread']:.3f}"
        ps = f" per-session {[round(x, 3) if isinstance(x, float) else x for x in r['per_session']]}" if r.get("per_session") else ""
        out.append(f"{r['verdict']:7} {r['group']:13} {r['name']}: pred {pred} measured {fmt(r['measured'])}{resid}{sp} n={r['n']}{ps}")
        if r.get("tok_j"):
            tok_strs = []
            for tj in r["tok_j"]:
                rp = f" {tj['resid_pct']:+.1f}%" if tj['resid_pct'] is not None else ""
                tok_strs.append(f"j{tj['j']}={fmt(tj['measured'])} (pred {tj['pred']}{rp})")
            out.append(f"        tokens: {'; '.join(tok_strs)}")
    for f in res["failed_sessions"]:
        out.append(f"FAILED session {f['rom']} s{f['session']}: {f['errors']}")
    out += res["info"]
    for g in ("case", "deadline_hits", "derived", "rdram", "sram"):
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
        pred = r["pred"] if isinstance(r["pred"], str) else (
            " ".join(str(x) for x in r["pred"]) if isinstance(r["pred"], list) else f"{r['pred'][0]} [{r['pred'][1]}, {r['pred'][2]}]"
        )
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
