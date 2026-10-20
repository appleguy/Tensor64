#!/usr/bin/env python3
"""Fit the SIM v2.3 X5 / MoE terms from the 2026-10-19 held-out physical captures.

Reads only the three b24 X5 ping-pong sessions, the three MoE v2.3 sessions (both
MEASURED-PHYS strict.json) and the ROM A control/X6 sessions (regression check).
Every value written is SIM-FIT from MEASURED-PHYS, in-sample from now on.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TPS = 46_875_000.0
PRIV = Path("/Volumes/NVM/Tensor64-Private/working")
X5_SESSIONS = [PRIV / f"heldout_x5_pingpong_v2/captures/20261019_b24_s{i}" for i in (1, 2, 3)]
MOE_SESSIONS = [PRIV / f"heldout_c_moe_v1/captures/20261019_v23_r1p2_s{i}" for i in (1, 2, 3)]
ROMA_DIR = PRIV / "heldout_rom_a_x6_sd_v1/captures/20261019_heldout_run2"
MOE_CASES = ("x3_moe8", "x4_moe32", "x3_moe8_sd8")
OUT = ROOT / "codesign/results/sim-v23-fit/terms.json"


def _label(path: Path) -> str:
    return f"SIM-FIT from MEASURED-PHYS {path}"


def _ms(ticks: float) -> float:
    return ticks * 1000.0 / TPS


def x5_session(session: Path) -> dict[str, Any]:
    strict_path = session / "strict.json"
    cases = json.loads(strict_path.read_text())["cases"]
    x5, ctrl = cases["x5_pingpong"][0], cases["ctrl_resident"][0]
    return x5_from_cases(x5, ctrl, strict_path, session / "guest_usb.log")


def x5_from_cases(x5: dict[str, Any], ctrl: dict[str, Any], strict_path: Path,
                  usb_log: Path | None = None) -> dict[str, Any]:
    wait = _ms(sum(int(b["wait_ticks"]) for b in x5["decode_layer_boundaries"]))
    stage_x5, stage_ctrl = _ms(x5["stage_sum_ticks"]), _ms(ctrl["stage_sum_ticks"])
    ctrl_unattr = _ms(ctrl["unattributed_ticks"])
    total = float(x5["ms_per_decoded_token"])
    pi_bytes = int(x5["pi_bytes_per_token"])
    other = total - stage_x5 - wait - ctrl_unattr
    out = {
        "total_ms": total, "stage_sum_ms": stage_x5, "ctrl_stage_sum_ms": stage_ctrl,
        "ctrl_total_ms": float(ctrl["ms_per_decoded_token"]),
        "ctrl_unattributed_ms": ctrl_unattr, "unattributed_ms": _ms(x5["unattributed_ticks"]),
        "decoded_token_wait_ms": wait, "other_ms": other, "pi_bytes_per_token": pi_bytes,
        "maint_ms_per_byte_x5_hitops": other / pi_bytes,
        "stream_stage_slowdown_ms_per_byte": (stage_x5 - stage_ctrl) / pi_bytes,
        "boundaries": [{"group": int(b["group"]), "pass": int(b["pass"]), "layer": int(b["layer"]),
                        "wait_ms": _ms(int(b["wait_ticks"])), "transfer_ms": _ms(int(b["pi_transfer_ticks"]))}
                       for b in x5["decode_layer_boundaries"]],
        "label": _label(strict_path),
    }
    if usb_log is not None and usb_log.exists():
        out["prefill_cross_check"] = x5_prefill_cross_check(usb_log, pi_bytes)
    return out


def _progress(log: Path, case: str) -> dict[int, tuple[int, int]]:
    rows = {}
    pat = re.compile(rf"X5P,case={case},rep=0,pass=(\d+),ticks=(\d+),pi_wait_ticks=(\d+)")
    for line in log.read_text(errors="replace").splitlines():
        m = pat.search(line)
        if m:
            rows[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    return rows


def _d32(a: int, b: int) -> int:
    return (b - a) & 0xFFFFFFFF


def x5_prefill_cross_check(log: Path, pi_bytes: int) -> dict[str, Any]:
    """Per-step CPU time outside stages in untraced prefill steps (passes 16 -> 112, 96 steps)."""
    x5, ctrl = _progress(log, "x5_pingpong"), _progress(log, "ctrl_resident")
    if not all(p in rows for rows in (x5, ctrl) for p in (16, 112)):
        return {"available": False}
    steps = 112 - 16
    x5_dt = _d32(x5[16][0], x5[112][0])
    ctrl_dt = _d32(ctrl[16][0], ctrl[112][0])
    x5_wait = _d32(x5[16][1], x5[112][1])
    per_step_x5, per_step_ctrl = _ms(x5_dt) / steps, _ms(ctrl_dt) / steps
    per_step_wait = _ms(x5_wait) / steps
    excess = per_step_x5 - per_step_ctrl - per_step_wait
    return {"available": True, "steps": steps, "x5_ms_per_step": per_step_x5,
            "ctrl_ms_per_step": per_step_ctrl, "wait_ms_per_step": per_step_wait,
            "excess_cpu_ms_per_step": excess,
            "excess_cpu_ms_per_byte": excess / pi_bytes,
            "note": "excess = stage slowdown + hit-op/map CPU outside stages (not separable); compare with "
                    "decoded-token other_ms + stage slowdown"}


def moe_session(session: Path, ctrl_case: str = "ctrl_resident") -> dict[str, Any]:
    strict_path = session / "strict.json"
    cases = json.loads(strict_path.read_text())["cases"]
    ctrl = cases[ctrl_case][0]
    ctrl_unattr = _ms(ctrl["unattributed_ticks"]) / ctrl["decoded_tokens"]
    out: dict[str, Any] = {"label": _label(strict_path), "ctrl_unattributed_ms_per_token": ctrl_unattr}
    for name in MOE_CASES:
        c = cases[name][0]
        n = c["decoded_tokens"]
        unattr, pi_wait = _ms(c["unattributed_ticks"]) / n, _ms(c["pi_wait_ticks_per_token"])
        router, sd = _ms(c["router_ticks_total"]) / n, _ms(c["sd_ticks_total"]) / n
        other = unattr - pi_wait - router - sd - ctrl_unattr
        out[name] = {"total_ms": float(c["ms_per_decoded_token"]), "unattributed_ms": unattr,
                     "pi_wait_ms": pi_wait, "router_ms": router, "sd_ms": sd, "other_ms": other,
                     "stage_sum_ms": _ms(c["stage_sum_ticks"]) / n,
                     "ctrl_stage_sum_ms": _ms(ctrl["stage_sum_ticks"]) / ctrl["decoded_tokens"],
                     "pi_bytes_per_token": int(c["pi_bytes_per_token"]),
                     "expert_fetches_per_token": c["expert_fetches"] / n,
                     "maint_ms_per_byte_moe_hitops": other / c["pi_bytes_per_token"],
                     "pi_wait_ms_per_byte": pi_wait / c["pi_bytes_per_token"]}
    return out


ROM_A_ENGRAM_SD_MS = 440.05   # docs/research_notes/2026-10-19_heldout_rom_a_physical_results_v1.md:23 (decode + SD read window)


def rom_a_totals() -> dict[str, Any]:
    """ROM A medians of the per-prompt means (3 sessions each); Engram-SD is the results-note value."""
    out: dict[str, Any] = {}
    for key, kind, name in (("heldout_rom_a_ctrl_f1024", "control", "ctrl_f1024_full128"),
                            ("heldout_rom_a_x6_f1344", "x6", "x6_f1344_full128")):
        vals = []
        for i in (1, 2, 3):
            d = json.loads((ROMA_DIR / f"rep{i}_{kind}/strict.json").read_text())
            vals.append(float(next(p for p in d["prompts"] if p["name"] == name)["mean_ms_per_token"]))
        out[key] = {"per_session_ms": vals, "median_ms": statistics.median(vals), "label": _label(ROMA_DIR)}
    out["heldout_rom_a_engram_sd"] = {
        "median_ms": ROM_A_ENGRAM_SD_MS,
        "label": "MEASURED-PHYS docs/research_notes/2026-10-19_heldout_rom_a_physical_results_v1.md:23 (median of 3)"}
    return out


def fit() -> dict[str, Any]:
    x5 = [x5_session(s) for s in X5_SESSIONS]
    moe = [moe_session(s) for s in MOE_SESSIONS]
    med = statistics.median
    moe_per_byte = [m[c]["maint_ms_per_byte_moe_hitops"] for m in moe for c in MOE_CASES]
    moe_wait_per_byte = [m[c]["pi_wait_ms_per_byte"] for m in moe for c in MOE_CASES]
    moe_wait_per_fetch = [m[c]["pi_wait_ms"] / m[c]["expert_fetches_per_token"] for m in moe for c in MOE_CASES]
    terms = {
        "schema": "tensor64-sim-v23-fit-v1",
        "evidence": "ALL values are SIM-FIT from MEASURED-PHYS; these captures are now training data (in-sample)",
        "x5_sessions": x5, "moe_sessions": moe,
        "median": {
            "maint_ms_per_byte_x5_hitops": med(s["maint_ms_per_byte_x5_hitops"] for s in x5),
            "stream_stage_slowdown_ms_per_byte": med(s["stream_stage_slowdown_ms_per_byte"] for s in x5),
            "x5_other_ms": med(s["other_ms"] for s in x5),
            "x5_decoded_token_wait_ms": med(s["decoded_token_wait_ms"] for s in x5),
            "maint_ms_per_byte_moe_hitops": med(moe_per_byte),
            "moe_measured_pi_wait_ms_per_byte": med(moe_wait_per_byte),
            "moe_measured_pi_wait_ms_per_fetch": med(moe_wait_per_fetch),
            "moe_pi_wait_note": "NOT used as a SIM term: the v2.3 fence event model reproduces it (token 0 cold-fences the "
                                "last layer's fetch issued at the end of the untimed prefill step: T/gen_tokens)",
            "label": "SIM-FIT from MEASURED-PHYS (medians over sessions / cases listed above)",
        },
        "rom_a_regression": rom_a_totals(),
    }
    return terms


def _capacity():
    import sys
    sys.path.insert(0, str(ROOT))
    from codesign.tools import capacity_candidates_v1 as cc
    return cc


def _measured_insample(terms: dict[str, Any]) -> dict[str, float]:
    """candidate id -> measured median ms/token (MEASURED-PHYS) for the exact in-sample plans."""
    out: dict[str, float] = {}
    for case in ("ctrl_resident", "x5_pingpong", "x5_pingpong_sd8"):
        vals = [float(json.loads((s / "strict.json").read_text())["cases"][case][0]["ms_per_decoded_token"])
                for s in X5_SESSIONS]
        out[case] = statistics.median(vals)
    for cid, case in (("C_ctrl_resident", "ctrl_resident"), ("C_x3_moe8", "x3_moe8"),
                      ("C_x4_moe32", "x4_moe32"), ("C_x3_moe8_sd8", "x3_moe8_sd8")):
        vals = [float(json.loads((s / "strict.json").read_text())["cases"][case][0]["ms_per_decoded_token"])
                for s in MOE_SESSIONS]
        out[cid] = statistics.median(vals)
    for k, v in terms["rom_a_regression"].items():
        out[k] = v["median_ms"]
    return out


INSAMPLE_PLANS = {"b24_x5": "heldout-x5-pred-v1", "moe_v23": "heldout-c-moe-pred-v1", "rom_a": "heldout-rom-a-pred-v1"}


def insample(res: Path) -> dict[str, Any]:
    """Re-run the frozen b24 / MoE v2.3 / ROM A plans with SIM v2.2 (must equal the frozen numbers) and v2.3."""
    cc = _capacity()
    terms = json.loads((res / "sim-v23-fit/terms.json").read_text())
    measured = _measured_insample(terms)
    out_dir = res / "sim-v23-insample"
    rows = []
    for tag, plan in INSAMPLE_PLANS.items():
        cand = res / plan / "candidates.json"
        frozen = {r["id"]: r["compute"]["ms_per_token"]
                  for r in json.loads((res / plan / "predictions.json").read_text())["results"]}
        preds = {}
        for ver in ("v2.2", "v2.3"):
            cc.run(out_dir / f"{tag}_{ver}", cand, None, ver)
            preds[ver] = {r["id"]: r for r in json.loads((out_dir / f"{tag}_{ver}/predictions.json").read_text())["results"]}
        for cid, m in measured.items():
            if cid not in frozen:
                continue
            old, new = frozen[cid], preds["v2.3"][cid]["compute"]["ms_per_token"]
            rows.append({"plan": tag, "case": cid, "measured_ms": m, "frozen_sim_ms": old,
                         "sim_v22_rerun_ms": preds["v2.2"][cid]["compute"]["ms_per_token"],
                         "old_residual": old / m - 1, "sim_v23_ms": new, "new_residual": new / m - 1,
                         "in_sample": tag != "rom_a"})
    lines = ["# SIM v2.3 in-sample reproduction (2026-10-19)", "",
             "b24 X5 and MoE v2.3 rows are TRAINING DATA for the v2.3 terms (in-sample, not validation). ROM A rows "
             "are a regression check (terms were not fit to them). Measured = MEASURED-PHYS medians of sessions "
             "(`" + str(res / "sim-v23-fit/terms.json") + "`). v2.2 re-run must equal the frozen numbers.", "",
             "| plan | case | measured ms | frozen SIM | v2.2 re-run | old resid | SIM v2.3 | new resid |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['plan']} | {r['case']} | {r['measured_ms']:.2f} | {r['frozen_sim_ms']:.2f} | "
                     f"{r['sim_v22_rerun_ms']:.2f} | {r['old_residual']*100:+.1f}% | {r['sim_v23_ms']:.2f} | "
                     f"{r['new_residual']*100:+.1f}% |")
    (out_dir / "insample_table.md").write_text("\n".join(lines) + "\n")
    (out_dir / "insample_table.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    return {"rows": rows}


def _x5_v3_candidates(res: Path) -> list[dict[str, Any]]:
    base = {c["id"]: c for c in json.loads((res / "heldout-x5-pred-v1/candidates.json").read_text())["candidates"]}
    layer_bytes = 1_131_008
    ctrl = json.loads(json.dumps(base["ctrl_resident"]))
    ctrl["family"] = "heldout_x5_v3"
    out = [ctrl]
    for cid, policy, maint, spare in (("x5g3", "group_depth1", "hitops_x5path", 0),
                                      ("x5g3_cr", "group_depth1", "cpu_read_ranges", 0),
                                      ("x5g3_ring_cr", "ring", "cpu_read_ranges", 1)):
        c = json.loads(json.dumps(base["x5_pingpong"]))
        c["id"], c["family"] = cid, "heldout_x5_v3"
        c["config"].update({"n_physical_layers": 2, "n_groups": 3, "loops": 2, "loops_per_group": [2, 2, 2]})
        c["extensions"].update({"core_stream_policy": policy, "core_spare_slots": spare, "cache_maintenance": maint,
                                "core_layer_bytes": layer_bytes, "runtime_pi_bytes_per_token": 6 * layer_bytes,
                                "execution_case": "6 physical layers as 3 groups x 2 layers x 2 loops",
                                "core_group_asset_bytes": 2 * layer_bytes})
        out.append(c)
    return out


def _moe_v3_candidates(res: Path) -> list[dict[str, Any]]:
    base = {c["id"]: c for c in json.loads((res / "heldout-c-moe-pred-v1/candidates.json").read_text())["candidates"]}
    out = []
    ctrl = json.loads(json.dumps(base["C_ctrl_resident"]))
    ctrl["id"], ctrl["family"] = "ctrl_resident", "heldout_moe_v3"
    ctrl["extensions"]["generated_tokens"] = 6
    out.append(ctrl)
    for cid, f_s, f_e, k, maint in (("t2_moe8", 512, 256, 2, "hitops_moepath"),
                                    ("t2_moe8_cr", 512, 256, 2, "cpu_read_ranges"),
                                    ("x3w_moe8", 256, 768, 1, "hitops_moepath")):
        c = json.loads(json.dumps(base["C_x3_moe8"]))
        c["id"], c["family"] = cid, "heldout_moe_v3"
        c["config"].update({"shared_ffn_hidden": f_s, "expert_ffn_hidden": f_e, "top_k": k, "num_experts": 8})
        fetch = 3 * 512 * f_e * (0.5 + 2 / 64)
        c["extensions"].update({"cache_maintenance": maint, "generated_tokens": 6, "prompt_count": 2,
                                "expert_fetch_bytes_per_token": int(3 * k * fetch),
                                "schedule": f"{k} RDRAM expert slot(s) per layer; prev-token routing; v2.3 fence semantics"})
        out.append(c)
    return out


def heldout_v3(res: Path) -> dict[str, Any]:
    cc = _capacity()
    out_dir = res / "sim-v23-heldout-v3-pred"
    cands = _x5_v3_candidates(res) + _moe_v3_candidates(res)
    tmp = out_dir / "_input.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"candidates": cands}))
    cc.run(out_dir, tmp, None, "v2.3")
    tmp.unlink()
    return {"candidates": [c["id"] for c in cands]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", nargs="?", default="fit", choices=("fit", "insample", "heldout-v3"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.command == "fit":
        terms = fit()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(terms, indent=2, sort_keys=True) + "\n")
        print(json.dumps(terms["median"], indent=2))
    elif a.command == "insample":
        print(json.dumps(insample(ROOT / "codesign/results"), indent=2)[:3000])
    else:
        print(json.dumps(heldout_v3(ROOT / "codesign/results"), indent=2))


if __name__ == "__main__":
    main()
