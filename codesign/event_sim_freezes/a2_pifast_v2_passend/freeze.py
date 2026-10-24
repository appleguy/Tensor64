"""A2 CDB3-MoE P3p at fast PI DOM1: event-SIM freeze v2 = v1 with the ROM-order router fix (t64-codesign 2026-10-23).

Only change vs a2_pifast_v1/freeze.py: RouterPlacement(..., forced_at="pass_end") (ROM stream_token_end() runs router_finish()
after the last layer pass, before the final norm/head; the next token's first load issues after the block returns), the rate
source is read from main's codesign/event_sim/frozen copy (sha 5d450d4b checked), and the output path. Same calibration inputs
(P1G r1-r5, P2G r1-r3), same ratio, same band method. STATUS: structure fix derived POST-HOC from the a2f_r1/r2 + a2c_r1/r2
traces and the ROM source after the v1 p5 miss; a2f_r3b and a2c_r3 were NOT read before this file was committed.
Run: PYTHONPATH=<repo root> python3 freeze.py   (repo root = a checkout containing the forced_at option)

Original v1 docstring: A2 CDB3-MoE P3p at fast PI DOM1: event-SIM held-out freeze (t64-codesign 2026-10-22).

Composition test: the C model (P1G calibration + deferred FP32 router chunks run inside PI fence waits, frozen
heldout_c 661d99d9) combined with the PI-fast v2 rate (frozen heldout_pifast_v2 5d450d4b). Faster PI shrinks the fence
waits the router hides in, so the router may stop being free.

Run with the event sim exported read-only at d3eaa629 on PYTHONPATH (the live worktree is being edited):
  PYTHONPATH=<export> <eventsim-venv>/bin/python freeze.py
Allowlisted inputs: P1G r1-r5 and P2G r1-r3 captures (same as C) + the two frozen JSON files. Never opened: any capture of
build_p3p_ctrl_v2 (f5f65346) or build_p3p_fast_v3 (accaf187), and the P3p v1 captures.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, sys

from codesign.event_sim.calibration import calibrate
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.router_extension import RouterPlacement, router_calibration
from codesign.event_sim.freeze_pifast import scaled
from codesign.event_sim.freeze_c import P1, P2, CROOT, ROOT

HERE = Path(__file__).parent
OUT = HERE / "heldout_a2_pifast_v2_passend_prediction.json"
EXPORT_COMMIT = "main with forced_at (this commit)"
FROZEN_V2 = Path(__file__).resolve().parents[2] / "event_sim/frozen/heldout_pifast_v2_g5l2_prediction.json"
FROZEN_V2_SHA = "5d450d4b"
ROMS = {"ctrl": ("build_p3p_ctrl_v2/g5l2", "f5f65346", False), "fast": ("build_p3p_fast_v3/g5l2", "accaf187", True)}
CASES = {"p5_steady": "none", "p5_sd8_hold_steady": "hold"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ms(t): return t / 46875


def roms():
    out = {}
    for key, (rel, prefix, fast) in ROMS.items():
        man = ROOT / rel / "manifest.json"
        j = json.loads(man.read_text())
        flags = " ".join(j["build_command"] + j["build_flags"])
        if not j["rom_sha256"].startswith(prefix):
            raise RuntimeError(f"{key} ROM sha mismatch {j['rom_sha256']}")
        for f in ("X5V6_G=5", "X5V6_R=2", "X5V6_MOE_E=10", "X5V6_A2=1", "X5V6_A2_ROUTER_DEFER=1", "X5V6_TEXT_PAD=12288"):
            if f not in flags:
                raise RuntimeError(f"{key} missing {f}")
        if ("X5V6_PI_FAST=1" in flags) != fast:
            raise RuntimeError(f"{key} fast flag mismatch")
        out[key] = {"rom_sha256": j["rom_sha256"], "manifest_sha256": sha(man), "PI_fast": fast}
    return out


def run(cal, policy, router, ratio):
    c = scaled(cal, ratio) if ratio != 1.0 else cal
    ext = RouterPlacement(router, "defer", forced_at="pass_end")
    model = TokenSim(c, policy, stage_check=False, extension=ext)
    r = model.run()
    busy = sum(max(0, min(e, r.token_starts[t + 1]) - max(s, r.token_starts[t]))
               for kind, s, e, _ in r.operation_spans for t in (1, 2) if kind == "pi") / 2
    fence = sum(max(0, min(e, r.token_starts[t + 1]) - max(s, r.token_starts[t]))
                for kind, s, e, _ in r.operation_spans for t in (1, 2) if kind == "pi_fence") / 2
    return {"wall_ms_per_token": r.ms(), "PI_busy_ms_per_token": ms(busy), "PI_idle_ms_per_token": r.ms() - ms(busy),
            "fence_block_ms_per_token": ms(fence), "router": ext.facts(model)}


def main():
    v2 = json.loads(FROZEN_V2.read_text())
    if not sha(FROZEN_V2).startswith(FROZEN_V2_SHA):
        raise RuntimeError("frozen v2 sha mismatch")
    ratio = v2["PI_ratio_source"]["empirical_fast_to_ctrl"]
    rom = roms()
    cal = {(case, tag): calibrate(case, capture_root=CROOT, sessions=s)
           for case in CASES for tag, s in (("P1G", P1), ("P2G", P2))}
    forecast, insample_err = {}, 0.0
    for case, policy in CASES.items():
        c1 = cal[(case, "P1G")]
        base = TokenSim(c1, policy, stage_check=False).run().ms()
        insample_err = max(insample_err, max(abs(base - ms(x)) for x in c1.observed_periods))
        router = router_calibration(c1, cal[(case, "P2G")])
        f = {"ctrl": run(c1, policy, router, 1.0), "fast": run(c1, policy, router, ratio)}
        f["fast_minus_ctrl_ms_per_token"] = f["fast"]["wall_ms_per_token"] - f["ctrl"]["wall_ms_per_token"]
        forecast[case] = f
    bands = {}
    for case, policy in CASES.items():
        vals = {"ctrl": [], "fast": [], "delta": []}
        for i in range(len(P1)):
            ci = calibrate(case, i, capture_root=CROOT, sessions=P1)
            for j in range(len(P2)):
                rt = router_calibration(ci, calibrate(case, j, capture_root=CROOT, sessions=P2))
                a, b = run(ci, policy, rt, 1.0)["wall_ms_per_token"], run(ci, policy, rt, ratio)["wall_ms_per_token"]
                vals["ctrl"].append(a); vals["fast"].append(b); vals["delta"].append(b - a)
        g = insample_err + 0.01 * max(vals["fast"])
        bands[case] = {"ctrl_wall_ms_per_token": [min(vals["ctrl"]) - insample_err, max(vals["ctrl"]) + insample_err],
                       "fast_wall_ms_per_token": [min(vals["fast"]) - g, max(vals["fast"]) + g],
                       "delta_ms_per_token": [min(vals["delta"]) - g, max(vals["delta"]) + g]}
    meta = {
        "kind": "Tensor64 event-SIM A2 P3p fast-PI freeze v2 (forced router block at last PASS_END, ROM order)",
        "status": "SIM structure-fix freeze v2: derived post-hoc from a2f_r1/r2,a2c_r1/r2 traces + ROM source; committed before a2f_r3b/a2c_r3 were read; DO NOT revise after physical scoring",
        "event_sim_export_commit": EXPORT_COMMIT,
        "frozen_v2_rate_source": {"path": str(FROZEN_V2), "sha256": sha(FROZEN_V2), "empirical_fast_to_ctrl": ratio},
        "ROMs": rom,
        "model": "C model (P1G non-router durations, P2G-P1G router block split into 400 128-element chunks run in PI fence "
                 "polls while held, forced remainder at token end) with every PI DMA duration scaled by the v2 rate",
        "no_leak": "Calibration inputs unchanged (P1G/P2G). Diagnosis read the a2f_r1,a2f_r2,a2c_r1,a2c_r2 traces and the v1 n=2 score; NOT read: a2f_r3b, a2c_r3 (not captured when written). v1 freeze untouched.",
        "input_sha256": {str(p): sha(p) for c in cal.values() for p in c.input_paths},
        "forecast": forecast, "bands": bands,
        "band_method": "15 P1G x P2G session combinations min/max; ctrl expanded by the largest P1G in-sample residual, fast "
                       "and delta also by 1% of the fast wall (RDRAM contention/layout guard, as in v2). Descriptive, not a CI.",
        "limits": ["v2 changes only the forced router block position/issue rule; remaining ~3.7 ms forced-period under-prediction (both v1 and v2, steady and hold) is untouched","No I-cache/layout model (P3p text pad 12288 assumed alias-free, as measured for P3p v1)",
                   "CPU/RSP overlap not modelled (x5v6 runs them serially)",
                   "steady (no SD) router calibration is the C steady cross-check, not used in the C freeze"],
    }
    if OUT.exists():
        raise RuntimeError("refusing overwrite")
    OUT.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    (HERE / "SHA256SUMS").write_text(f"{sha(OUT)}  {OUT.name}\n")
    print(json.dumps({"sha256": sha(OUT), "ratio": ratio,
                      "pred": {k: {"ctrl": v["ctrl"]["wall_ms_per_token"], "fast": v["fast"]["wall_ms_per_token"],
                                   "delta": v["fast_minus_ctrl_ms_per_token"],
                                   "router_forced": v["fast"]["router"]} for k, v in forecast.items()},
                      "bands": bands}, sort_keys=True, default=str))


if __name__ == "__main__":
    sys.exit(main())
