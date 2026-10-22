"""PI-rate what-if, frozen before any console run of the fast-DOM1 ROM (t64-codesign, SIM only).

Fast ROM: x5v6 g5l2 real Engram --text-pad 8192 --pi-fast (DOM1 5,4,15,0 in the timed decode tokens), branch
agent/codesign-pifast 2d5d3076; control = same .text as 38e73a81. Calibration = the same SOL10 g5l2 B sessions as
freeze_shape (point) and the A stage sessions (sensitivity). The only change: every streamed-layer PI duration and the
pre-window PI residual are multiplied by the MEASURED-PHYS 64 KiB DMA tick ratio fast/control from the PI sweep
(2026-10-22_pi_timing_sweep_physical_results_v1.md). SD job, ISR, CPU and RSP durations are unchanged.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import replace
from pathlib import Path
from .calibration import calibrate
from .resim import TokenSim
from .freeze_shape import BROOT, BSESSIONS, AROOT, ASESSIONS, CASES, ms

FAST_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_pifast")
ROMS = {"fast": ("builds_fast_v1", "be010893"), "ctrl": ("builds_ctrl_v1", "89f38ead")}
# Sweep medians (ticks per 64 KiB DMA): control (5,5,15,1) 207422, fast (5,4,15,0) 157872 (all D runs).
PI_RATIO = 157872 / 207422
PI_RATIO_RANGE = (157872 / 207422, 157873 / 207399)
FROZEN = Path(__file__).parent / "frozen/heldout_pifast_g5l2_prediction.json"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scaled(c, r):
    return replace(c, pi_ticks={k: round(v * r) for k, v in c.pi_ticks.items()},
                   initial_pi_residual_ticks=round(c.initial_pi_residual_ticks * r))


def run(c, case, r):
    # Historical frozen 4b85a25b behavior: intentionally preserve its old
    # missing token-boundary hold for checksum/regression only; the v2 model
    # uses the corrected default TokenSim without this compatibility flag.
    p = TokenSim(scaled(c, r) if r != 1.0 else c, CASES[case],
                 stage_check=False, legacy_sd_boundary=True).run()
    busy = [sum(max(0, min(e, p.token_starts[t + 1]) - max(s, p.token_starts[t]))
                for kind, s, e, _ in p.operation_spans if kind == "pi") for t in (1, 2)]
    walls = [p.token_starts[t + 1] - p.token_starts[t] for t in (1, 2)]
    return {"wall_ms_per_token": p.ms(), "periods_ms": [ms(w) for w in walls],
            "PI_busy_ms": sum(ms(b) for b in busy) / 2, "PI_idle_ms": sum(ms(w - b) for w, b in zip(walls, busy)) / 2}


def main():
    roms = {}
    for name, (d, prefix) in ROMS.items():
        m = json.loads((FAST_ROOT / d / "g5l2/manifest.json").read_text())
        if not m["rom_sha256"].startswith(prefix): raise RuntimeError(f"ROM sha mismatch {name}")
        if (name == "fast") != ("X5V6_PI_FAST=1" in " ".join(m["build_command"])): raise RuntimeError(f"pi_fast flag {name}")
        roms[name] = {"rom_sha256": m["rom_sha256"], "rom_build_id": m["rom_build_id"]}
    point = {}
    for case in CASES:
        c = calibrate("p5_steady" if case == "p5_steady" else "p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
        point[case] = {"ctrl": run(c, case, 1.0), "fast": run(c, case, PI_RATIO)}
        point[case]["fast_minus_ctrl_ms"] = point[case]["fast"]["wall_ms_per_token"] - point[case]["ctrl"]["wall_ms_per_token"]
    samples, resid = [], []
    for root, sessions in ((BROOT, BSESSIONS), (AROOT, ASESSIONS)):
        for i, s in enumerate(sessions):
            b = calibrate("p5_steady", i, capture_root=root, sessions=sessions)
            h = calibrate("p5_sd8_hold_steady", i, capture_root=root, sessions=sessions)
            resid += [abs(TokenSim(b, "none", stage_check=False).run().ms() - ms(b.observed_periods[0])),
                      abs(TokenSim(h, "hold", stage_check=False).run().ms() - ms(h.observed_periods[0]))]
            rec = {"session": s, "cases": {}}
            for case in CASES:
                c = b if case == "p5_steady" else h
                for r in PI_RATIO_RANGE:
                    f, k = run(c, case, r)["wall_ms_per_token"], run(c, case, 1.0)["wall_ms_per_token"]
                    rec["cases"].setdefault(case, []).append({"ratio": r, "fast_ms": f, "ctrl_ms": k, "delta_ms": f - k})
            samples.append(rec)
    e = max(resid)
    bands = {}
    for case in CASES:
        vals = [x for s in samples for x in s["cases"][case]]
        lo_d, hi_d = min(v["delta_ms"] for v in vals), max(v["delta_ms"] for v in vals)
        lo_f, hi_f = min(v["fast_ms"] for v in vals), max(v["fast_ms"] for v in vals)
        # Un-modeled: extra RDRAM contention on CPU/RSP at 19.5 vs 14.8 MB/s PI (probe ROM 2 v5: x1.003 GEMV,
        # x1.037 cold line fill at 14.7 MB/s) -> widen the slow side by 1% of the fast wall.
        bands[case] = {"delta_ms": [lo_d - e, hi_d + e + 0.01 * hi_f], "fast_wall_ms": [lo_f - e, hi_f + e + 0.01 * hi_f]}
    meta = {
        "kind": "Tensor64 event token simulator v1: PI DOM1 rate what-if, frozen before any fast-ROM console run",
        "evidence_type": "SIM (calibrated on MEASURED-PHYS g5l2 traces) x MEASURED-PHYS PI sweep tick ratio",
        "roms": roms, "pi_ratio_fast_over_ctrl": PI_RATIO, "pi_ratio_range": PI_RATIO_RANGE,
        "calibration": {"point": [str(BROOT / s) for s in BSESSIONS], "sensitivity": [str(AROOT / s) for s in ASESSIONS]},
        "assumptions": "only streamed-layer PI durations and the pre-window PI residual scale; SD (libcart ACS timing), ISR, "
                       "CPU and RSP durations unchanged; fast timing set just before token 0 so periods 1-2 and 2-3 are fully fast",
        "sim_gap": "RDRAM contention increase on CPU/RSP at the higher PI rate is not modeled (band widened +1% on the slow side)",
        "forecast": point,
        "bands_ms_per_token": bands, "max_in_sample_wall_residual_ms": e, "session_sensitivity": samples,
        "verdict_gates": {"p5_and_hold_paired_delta": "PASS if |SIM - MEASURED| <= 10% of the measured fast-ctrl delta",
                          "fast_hold_wall": "PASS within 1%", "sched": "report only",
                          "minimum_physical_evidence": "three strict-PASS rotated paired rounds (ctrl, fast, fast, ctrl, ctrl, fast)"},
    }
    if FROZEN.exists(): raise RuntimeError("refusing to overwrite frozen file")
    FROZEN.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    with (FROZEN.parent / "SHA256SUMS").open("a") as f: f.write(f"{sha(FROZEN)}  {FROZEN.name}\n")
    print(json.dumps({"sha256": sha(FROZEN), "point": {c: {k: round(v["wall_ms_per_token"], 3) if isinstance(v, dict) else round(v, 3)
                      for k, v in x.items()} for c, x in point.items()}, "bands": bands, "resid": e}, indent=1))


if __name__ == "__main__":
    main()
