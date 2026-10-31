#!/usr/bin/env python3
"""Freeze SIM-only predictions for the four source-pinned RSP control modes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from codesign.pipeline.parameters import RSPParameters, manifest
from codesign.pipeline.probe_trace import scalar_trace
from codesign.pipeline.rsp import simulate_rsp

HERE = Path(__file__).resolve().parent
DEST = HERE / "prediction_freeze_v2.json"
MODES = (0, 128, 512, 2048)


def build():
    build_manifest_path = HERE / "build_manifest_v2.json"
    build_manifest_bytes = build_manifest_path.read_bytes()
    build_manifest = json.loads(build_manifest_bytes)
    controls, rows = [], []
    for mode, count in enumerate(MODES):
        path = HERE / f"rsp_tick_holdout_{count:04d}.S"
        source = path.read_bytes()
        instructions = scalar_trace(source.decode("ascii"), params={}, max_instructions=1_000_000)
        result = simulate_rsp(instructions, RSPParameters())
        controls.append({"path": str(path.relative_to(ROOT)),
                         "sha256": hashlib.sha256(source).hexdigest()})
        rows.append({"mode": mode, "control_ops": count,
                     "rsp_instruction_count": result.instructions,
                     "rsp_clock_point": result.cycles,
                     "cp0_count_point": result.cycles * 3 / 4,
                     "launch_poll_overhead_count_ticks": {"point": 0, "low": 0, "high": 4096,
                         "evidence": "ANALYTIC unmeasured prior, retained from prior freeze"},
                     "dual_issues": result.dual_issues,
                     "stalls": result.stalls,
                     "uncertain_hazard_count": len(result.hazards)})
    return {"evidence": "SIM / UNCLEAN / prospective freeze; no physical timings read",
            "fixture": "T64-TICK-HOLDOUT-LAUNCH-HALT-V1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "rom_source_commit": build_manifest["rom_source_commit"],
            "build_manifest_sha256": hashlib.sha256(build_manifest_bytes).hexdigest(),
            "toolchain_tree_sha256": build_manifest["toolchain"]["full_install_tree"]["sha256_tree"],
            "simulator_python": {"executable": sys.executable,
                                 "version": sys.version.split()[0],
                                 "sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()},
            "parameter_manifest": manifest(RSPParameters()),
            "count_ticks_per_rsp_clock": "3/4 nominal ratio; conversion only",
            "scored_boundary": "CPU CP0 Count immediately before SP-PC programming and SP HALT clear; stop at CPU observation of SP HALT after bounded polling",
            "models": "RSP instruction issue trace only; CPU launch/poll/wait/detection point is not calibrated (point 0 retained, 0..4096 unmeasured envelope)",
            "count_wrap": "raw 32-bit Count; elapsed=(end-start) modulo 2^32",
            "rom_sha256": hashlib.sha256((HERE / "rsp_tick_holdout_v1_v2.z64").read_bytes()).hexdigest(),
            "capture_parser": {"path": str((HERE / "parse_capture.py").relative_to(ROOT)),
                               "sha256": hashlib.sha256((HERE / "parse_capture.py").read_bytes()).hexdigest()},
            "ucode_sources": controls,
            "compiled_ucode_imem": build_manifest["rsp_microcode_imem_bytes"],
            "exposure": "No physical results opened. Previous five-case/empty64 and Q6 evidence remain disclosed and are not scored here. This is prospective with respect to the four newly specified modes only.",
            "legacy_calibration": "FAIL remains: prior worst residual 32.4732%",
            "cases": rows}


def main():
    if DEST.exists():
        raise SystemExit("refusing to overwrite immutable prediction freeze")
    payload = (json.dumps(build(), sort_keys=True, indent=2) + "\n").encode()
    DEST.write_bytes(payload)
    print(json.dumps({"path": str(DEST.relative_to(ROOT)),
                      "sha256": hashlib.sha256(payload).hexdigest()}))


if __name__ == "__main__":
    main()
