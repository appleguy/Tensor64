#!/usr/bin/env python3
"""Score the per-pack weight check console sessions against the registered prediction (t64-codesign, 2026-10-24).

Sessions (ABBA): ctrl1 chk1 chk2 ctrl2 + inj. Wall ms/token = score_sol10_v3 session_metrics (TOKEN_BEG periods 1-2, 2-3).
Registered (integration design note, committed before any ROM edit): +33.4 ms/token over the plain fast control;
HIT +28.4..+38.4, structure-OK +20..+50. Primary case = p5_sd8_hold_steady (the registered 835.5 baseline); the other
two cases are reported, not chosen after the fact.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "codesign" / "tools"))
from score_sol10_v3_predictions_v1 import session_metrics  # noqa: E402

CASES = ("p5_sd8_hold_steady", "p5_steady", "p5_sd8_sched_steady")
PRIMARY = "p5_sd8_hold_steady"
PRED, HIT, OK = 33.4, (28.4, 38.4), (20.0, 50.0)


def counters(cap: Path) -> list[str]:
    out = []
    for name in ("guest_usb.log", "telemetry.txt"):
        p = cap / name
        if p.exists():
            out += [ln.strip() for ln in p.read_text(errors="replace").splitlines() if "WCHECK" in ln or "wcheck" in ln]
    return out


def main(root: Path) -> int:  # root = directory holding ctrl1/ chk1/ chk2/ ctrl2/ inj/ captures
    runs = {}
    for lab in ("ctrl1", "chk1", "chk2", "ctrl2", "inj"):
        cap = root / lab
        if (cap / "strict.json").exists():
            st = json.loads((cap / "strict.json").read_text())
            runs[lab] = {"cap": cap, "passed": bool(st.get("passed")), "errors": st.get("errors")}
            if st.get("passed"):
                runs[lab]["m"] = session_metrics(cap)
                runs[lab]["rom"] = json.loads((cap / "run_receipt.json").read_text())["rom_sha256"][:8]
    res = {"runs": {k: {x: v[x] for x in ("passed", "errors", "rom") if x in v} for k, v in runs.items()}, "cases": {}}
    for case in CASES:
        w = {k: v["m"]["cases"][case]["wall_ms"] for k, v in runs.items() if "m" in v}
        c = {"wall_ms": w}
        if all(k in w for k in ("ctrl1", "chk1", "chk2", "ctrl2")):
            d1, d2 = w["chk1"] - w["ctrl1"], w["chk2"] - w["ctrl2"]
            c |= {"delta_chk1_minus_ctrl1": d1, "delta_chk2_minus_ctrl2": d2, "abba_mean_delta": (d1 + d2) / 2,
                  "ctrl_drift_ctrl2_minus_ctrl1": w["ctrl2"] - w["ctrl1"], "chk_repeat_chk2_minus_chk1": w["chk2"] - w["chk1"],
                  "mean_chk_minus_mean_ctrl": statistics.mean((w["chk1"], w["chk2"])) - statistics.mean((w["ctrl1"], w["ctrl2"]))}
            m = c["abba_mean_delta"]
            c["registered_verdict"] = "HIT" if HIT[0] <= m <= HIT[1] else "structure-OK" if OK[0] <= m <= OK[1] else "MISS"
            c["measured_minus_registered"] = m - PRED
        if "inj" in w and "chk1" in w:
            c["inj_minus_chk_mean"] = w["inj"] - statistics.mean(w[k] for k in ("chk1", "chk2") if k in w)
        res["cases"][case] = c
    res["primary"] = PRIMARY
    res["counters"] = {k: counters(v["cap"]) for k, v in runs.items()}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
