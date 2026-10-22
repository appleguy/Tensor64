#!/usr/bin/env python3
"""Per-command RSP time: ares EMULATOR vs MEASURED-PHYS console, both from x5v6 event traces (waited submits only).

Usage: compare_x5v6_rsp_v1.py ARES_DIR CAPTURE_DIR [CAPTURE_DIR ...] [--case p5_steady] [--json OUT]
ARES_DIR: run_ares_rsp_profile.py output of an X5V6_EMU ROM (guest.log with X5TR trace lines). CAPTURE_DIR: strict-PASS console
captures of the same build config (trace/<case>.csv). For every submit, RSP time = WAIT_END - SUBMIT in CP0 ticks (46.875 MHz),
kept only where the CPU really waited (WAIT_END - WAIT_BEG > --min-wait), so the RSP end ~= WAIT_END on that machine. ares runs
CPU and RSP on one emulated timeline, so its trace gives ares RSP time per submit with no run-to-submit alignment; submits are
paired by (token, index), and the script refuses if stage/kind sequences differ.
"""
import argparse, csv, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/t64_quality"))
import verify_heldout_x5_v6 as v  # noqa: E402

TPS = 46.875e6
ap = argparse.ArgumentParser()
ap.add_argument("ares"); ap.add_argument("captures", nargs="+")
ap.add_argument("--case", default="p5_steady"); ap.add_argument("--min-wait", type=int, default=10000)
ap.add_argument("--json")
a = ap.parse_args()

def tokens(events):
    """events: dicts with type, arg, t, detail (stage name for STAGE_BEG) -> list of tokens, each a list of submits."""
    subs, stage, tok = [], None, -1
    for e in events:
        t = e["type"]
        if t == "TOKEN_BEG": tok = e["arg"]
        elif t == "STAGE_BEG": stage = e["detail"]
        elif t == "RSP_SUBMIT": subs.append({"tok": tok, "kind": e["arg"] >> 12, "stage": stage, "sub": e["t"]})
        elif t == "RSP_WAIT_BEG": subs[-1]["wb"] = e["t"]
        elif t == "RSP_WAIT_END": subs[-1]["we"] = e["t"]
    by = defaultdict(list)
    for s in subs: by[s["tok"]].append(s)
    return [by[k] for k in sorted(by) if k >= 0]

def console(cap):
    return tokens({"type": e["type"], "arg": int(e["arg"]), "t": int(e["t_ticks"]), "detail": e["detail"]}
                  for e in csv.DictReader(open(Path(cap) / "trace" / f"{a.case}.csv")) if e["engine_src"] == "main")

def ares(d):
    tr = v.parse_trace_usb((Path(d) / "guest.log").read_text(errors="replace"))[a.case]["m"]
    names = v.STAGES
    evs = v.decode_events(tr, 0)
    for e in evs:
        e["detail"] = (names[e["arg"]] if names and e["type"] == "STAGE_BEG" and e["arg"] < len(names) else e["arg"])
    return tokens(evs)

caps = {Path(c).name: console(c) for c in a.captures}
emu = ares(a.ares)
ref = next(iter(caps.values()))
assert len(emu) == len(ref) and all(len(x) == len(y) for x, y in zip(emu, ref)), "token/submit counts differ"
for toks in caps.values():
    for x, y in zip(toks, ref):
        assert [(s["stage"], s["kind"]) for s in x] == [(s["stage"], s["kind"]) for s in y], "sessions disagree"
for x, y in zip(emu, ref):
    assert [s["kind"] for s in x] == [s["kind"] for s in y], "ares kind sequence differs"

waited = lambda s: s["we"] - s["wb"] > a.min_wait
ms = lambda s: (s["we"] - s["sub"]) / TPS * 1e3
pos = defaultdict(lambda: {"ares": [], "phys": [], "ares_unwaited": 0, "phys_unwaited": 0})
for ti, tok in enumerate(ref):
    for p, s0 in enumerate(tok):
        r = pos[p]; r["stage"], r["kind"] = s0["stage"], s0["kind"]
        e = emu[ti][p]
        if waited(e): r["ares"].append(ms(e))
        else: r["ares_unwaited"] += 1
        for toks in caps.values():
            s = toks[ti][p]
            if waited(s): r["phys"].append(ms(s))
            else: r["phys_unwaited"] += 1
cls = defaultdict(lambda: {"positions": 0, "ares": [], "phys": [], "ares_unwaited": 0, "phys_unwaited": 0})
for p, r in pos.items():
    if not r["phys"] or not r["ares"]: continue
    key = (r["stage"], r["kind"], round(st.median(r["phys"]), 1))
    c = cls[key]; c["positions"] += 1
    for k in ("ares", "phys"): c[k] += r[k]
    for k in ("ares_unwaited", "phys_unwaited"): c[k] += r[k]
out, tot_a, tot_p = [], 0.0, 0.0
for (stage, kind, _), c in sorted(cls.items(), key=lambda kv: -st.median(kv[1]["phys"]) * kv[1]["positions"]):
    ma, mp = st.median(c["ares"]), st.median(c["phys"])
    tot_a += ma * c["positions"]; tot_p += mp * c["positions"]
    out.append({"stage": stage, "kind": kind, "positions_per_token": c["positions"], "ares_ms_med": round(ma, 4),
                "phys_ms_med": round(mp, 4), "ares_minus_phys_pct": round(100 * (ma - mp) / mp, 2),
                "ares_n": len(c["ares"]), "phys_n": len(c["phys"]), "ares_unwaited": c["ares_unwaited"],
                "phys_unwaited": c["phys_unwaited"], "phys_spread_ms": round(max(c["phys"]) - min(c["phys"]), 4),
                "ares_spread_ms": round(max(c["ares"]) - min(c["ares"]), 4)})
summary = {"label": "EMULATOR (ares trace) vs MEASURED-PHYS (console traces); RSP time = WAIT_END - SUBMIT, waited submits",
           "case": a.case, "tokens": len(ref), "submits_per_token": len(ref[0]), "captures": list(caps),
           "per_token_rsp_ms_waited_classes": {"ares": round(tot_a, 3), "phys": round(tot_p, 3),
                                               "ares_minus_phys_pct": round(100 * (tot_a - tot_p) / tot_p, 2)},
           "classes": out}
print(json.dumps(summary, indent=1))
if a.json: Path(a.json).write_text(json.dumps(summary, indent=1) + "\n")
