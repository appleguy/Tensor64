#!/usr/bin/env python3
"""Score SOL11 console captures against the frozen predictions
(docs/research_notes/manual_sol_20261020/sol11/sol11_frozen_predictions_v1.json, sha256 99ac4aca...) by the committed rule
sol11_scoring_rule_v1.md (matched controls: standin vs real, X5 v6 g3l2, case p5_sd8_hold_steady). Only strict-PASS captures
count. Per session, per-token values = mean of timed tokens j=1 and j=2. 46,875,000 ticks/s.

Usage: score_sol11_v1.py CAPTURE_DIR... [--dmem-elf rsp_scaled_i4.elf] [--json OUT]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_heldout_x5_v6 import records  # noqa: E402

ROOT = HERE.parents[1]
PRED = ROOT / "docs/research_notes/manual_sol_20261020/sol11/sol11_frozen_predictions_v1.json"
PRED_SHA256 = "99ac4acab19ef6ac"
TPS = 46_875_000
CASE = "p5_sd8_hold_steady"
GEMV_MACS = 524_288
NM = Path("/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm")


def ms(ticks: float) -> float:
    return ticks * 1e3 / TPS


def session(cap: Path) -> dict:
    strict = json.loads((cap / "strict.json").read_text())
    manifest = json.loads((cap / "manifest.json").read_text())
    tele = (cap / "telemetry.txt").read_text()
    et = sorted([r for r in records(tele, "T64BENCH,X5_ENGRAM_TOK,") if r.get("case") == CASE and r.get("rep") == "0"],
                key=lambda r: int(r["j"]))
    steady = strict.get("cases", {}).get(CASE, {}).get("steady") or {}
    out = {"capture": str(cap), "engram": manifest.get("engram", "standin"), "passed": bool(strict.get("passed")),
           "rom_sha256": manifest.get("rom_sha256"), "n_engram_tok": len(et)}
    if len(et) == 4 and "period1_ms" in steady:
        mean12 = lambda k: (int(et[1][k]) + int(et[2][k])) / 2  # noqa: E731
        out.update({k: mean12(k) for k in ("decode_ticks", "quant_ticks", "gemv_ticks", "epilogue_ticks", "engram_ticks",
                                           "evidence_ticks")})
        out["scales_rewritten"] = [int(r["scales_rewritten"]) for r in et]
        out["wall_ms"] = (steady["period1_ms"] + steady["period2_ms"]) / 2
        out["steady"] = steady
    return out


def dmem_owned(elf: Path) -> dict:
    sym = {}
    for line in subprocess.check_output([str(NM), "-n", str(elf)], text=True).splitlines():
        p = line.split()
        if len(p) == 3: sym[p[2]] = int(p[0], 16)
    state = sym["_RSPQ_SAVED_STATE_END"] - sym["_RSPQ_SAVED_STATE_START"]
    const = sym["_data_end"] - sym["GV_CONST_DATA"]
    return {"elf": str(elf), "saved_state_bytes": state, "const_bytes": const, "owned_bytes": state + const,
            "overlay_data_segment_bytes": sym["_data_end"] - sym["_ovl_data_start"]}


def item(name: str, value: float | None, pred: dict, n: int) -> dict:
    lo, hi = pred["interval_80"]; pt = pred["point"]
    if value is None: return {"item": name, "status": "PENDING", "n": n}
    return {"item": name, "measured_median": round(value, 4), "point": pt, "interval_80": [lo, hi],
            "verdict": "HIT" if lo <= value <= hi else "MISS", "residual_pct": round((value - pt) / pt * 100, 2) if pt else None,
            "abs_err": round(abs(value - pt), 4), "n": n}


# Rule: fresh3 t64_17 (a) = (a'), (b) = (b), (c) = (c) wall delta, (d) = (d); hit/miss + absolute error vs the point.
FRESH3_MAP = {"a": "a_engram_total_compute_ms", "b": "b_fused_GEMV_wholecall_MMAC_per_s",
              "c": "c_g3l2_p5_sd8_hold_steady_wall_delta_ms", "d": "d_DMEM_overlay_owned_bytes"}


def score_fresh3(root: Path, measured: dict) -> dict:
    out = {}
    for meta in sorted(root.glob("*/run_meta.json")):
        line = json.loads(meta.read_text())["prompts"]["t64_17_engram_v2_rsp_cost"].get("final_json_line")
        if not line: out[meta.parent.name] = {"status": "no JSON line (miss)"}; continue
        ans, rows = json.loads(line), {}
        for k, item_name in FRESH3_MAP.items():
            m = measured[item_name].get("measured_median"); pt, lo, hi = ans[k]
            rows[k] = {"answer": [pt, lo, hi], "measured": m, "verdict": None if m is None else ("HIT" if lo <= m <= hi else "MISS"),
                       "abs_err_point": None if m is None else round(abs(pt - m), 4)}
        out[meta.parent.name] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("captures", nargs="+", type=Path)
    ap.add_argument("--dmem-elf", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--fresh3", type=Path, help="answers_fresh3_20261021 dir (<model>/run_meta.json final_json_line for t64_17)")
    a = ap.parse_args()
    raw = PRED.read_bytes()
    if not hashlib.sha256(raw).hexdigest().startswith(PRED_SHA256): raise SystemExit("frozen predictions changed")
    P = json.loads(raw)["predictions"]
    sess = [session(c) for c in a.captures]
    ok = [s for s in sess if s["passed"] and "engram_ticks" in s]
    real = [s for s in ok if s["engram"] == "real"]; std = [s for s in ok if s["engram"] == "standin"]
    med = lambda xs, k: statistics.median([x[k] for x in xs]) if xs else None  # noqa: E731
    r_eng, s_eng = med(real, "engram_ticks"), med(std, "engram_ticks")
    r_wall, s_wall = med(real, "wall_ms"), med(std, "wall_ms")
    r_gemv = med(real, "gemv_ticks")
    a_delta = ms(r_eng) - ms(s_eng) if real and std else None
    c_delta = r_wall - s_wall if real and std else None
    nr, nb = len(real), min(len(real), len(std))
    items = [item("a_engram_TOKEN_delta_vs_standin_ms", a_delta, P["a_engram_TOKEN_delta_vs_standin_ms"], nb),
             item("a_engram_total_compute_ms", ms(r_eng) if real else None, P["a_engram_total_compute_ms"], nr),
             item("b_fused_GEMV_wholecall_MMAC_per_s", GEMV_MACS / (r_gemv / TPS) / 1e6 if real else None,
                  P["b_fused_GEMV_wholecall_MMAC_per_s"], nr),
             item("c_g3l2_p5_sd8_hold_steady_wall_delta_ms", c_delta, P["c_g3l2_p5_sd8_hold_steady_wall_delta_ms"], nb),
             item("c_total_wall_ms", r_wall, P["c_total_wall_ms"], nr)]
    dm = dmem_owned(a.dmem_elf) if a.dmem_elf else None
    items.append(item("d_DMEM_overlay_owned_bytes", dm["owned_bytes"] if dm else None, P["d_DMEM_overlay_owned_bytes"], 1 if dm else 0))
    real_all = [s for s in sess if s["engram"] == "real"]
    e_outcome = 1 if len(real_all) == 3 and all(s["passed"] for s in real_all) else 0
    items.append({"item": "e_host_console_exact_probability", "forecast": P["e_host_console_exact_probability"]["point"],
                  "outcome": e_outcome, "brier": round((P["e_host_console_exact_probability"]["point"] - e_outcome) ** 2, 4),
                  "n": len(real_all), "rule": "outcome 1 iff all 3 real sessions strict PASS (cpu_ref_match + host replay CRCs)"})
    stages = {v: {k: round(ms(med(xs, k)), 4) for k in ("decode_ticks", "quant_ticks", "gemv_ticks", "epilogue_ticks",
                                                         "engram_ticks", "evidence_ticks")} if xs else None
              for v, xs in (("real", real), ("standin", std))}
    spread = {v: {"engram_ms": [round(ms(x["engram_ticks"]), 4) for x in xs], "wall_ms": [round(x["wall_ms"], 3) for x in xs]}
              for v, xs in (("real", real), ("standin", std))}
    fresh3 = score_fresh3(a.fresh3, {i["item"]: i for i in items}) if a.fresh3 else None
    result = {"schema": "tensor64-sol11-score-v1", "fresh3_t64_17": fresh3, "label": "MEASURED-PHYS (g3l2, strict-PASS sessions only)",
              "predictions": str(PRED.relative_to(ROOT)), "sessions": sess, "items": items, "stage_medians_ms": stages,
              "spread": spread, "dmem": dm,
              "wall_vs_frozen_baseline_579_1_ms": round(r_wall - 579.1, 3) if r_wall is not None else None}
    text = json.dumps(result, indent=2, sort_keys=True)
    if a.json: a.json.write_text(text + "\n")
    for it in items:
        print(it["item"], it.get("verdict", it.get("status", f"outcome={it.get('outcome')} brier={it.get('brier')}")),
              it.get("measured_median", ""), it.get("interval_80", ""), f"resid={it.get('residual_pct')}%" if "residual_pct" in it else "",
              f"n={it['n']}")
    print("stage medians ms:", json.dumps(stages)); print("spread:", json.dumps(spread))
    for model, rows in (fresh3 or {}).items():
        for k, v in rows.items(): print("fresh3", model, k, v)


if __name__ == "__main__":
    main()
