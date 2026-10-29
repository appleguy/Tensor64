"""SIM prediction freeze; scoring is separate and must verify committed bytes.

This module never reads PHYS timings. Inputs: unchanged probe source, parameter
manifest, and fixed case selection. No train/eval corpus or lockbox is used.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from .parameters import RESIDUALS, RSPParameters, manifest
from .probe_trace import probe_trace
from .rsp import hazard_check, simulate_rsp

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos.S"
DEST = "docs/research_notes/2026-10-29_tick_pipeline_predictions_v1.json"
CASES = ((1, 0), (1, 1), (2, 1), (4, 1), (8, 1))


def build_predictions():
    source = (ROOT / SOURCE).read_bytes()
    rows = []
    for positions, reuse in CASES:
        trace = probe_trace(source.decode(), positions=positions, repeats=64, reuse=reuse)
        result = simulate_rsp(trace)
        # CPU launch/wait is deliberately uncalibrated and not subtracted from
        # the observed Count wall. Zero point makes the missing term visible.
        rows.append({"case": f"M{positions}_reuse{reuse}_R64_fixture0",
                     "positions": positions, "reuse": reuse, "repeats": 64, "fixture": 0,
                     "rsp_clocks": result.cycles, "count_ticks": result.cycles * 3 / 4,
                     "launch_wait_count_ticks_prior": {"point": 0, "low": 0, "high": 4096,
                         "source": "ANALYTIC unmeasured CPU launch/wait envelope; not inferred from scored captures"},
                     "instructions": result.instructions, "dual_issues": result.dual_issues,
                     "stalls": result.stalls,
                     "point_uncertain_hazard_count": len(result.hazards)})
    return {"evidence": "SIM / UNCLEAN", "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": SOURCE, "source_sha256": hashlib.sha256(source).hexdigest(),
            "code_parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "parameters": manifest(RSPParameters()), "count_ticks_per_rsp_clock": "3/4 nominal N64 clock ratio",
            "scored_metric": "median CPU Count launch-to-HALT wall at fixture0, R64; no DMA in body",
            "scoring_convention": {"source": "codesign/ares_rsp_profiler/score_rsp_prediction_v1.py",
                "signed_error_pct": "100 * (prediction - physical_median) / physical_median",
                "max_case_abs_pct": 2.0, "sum_error_abs_pct": 1.5},
            "selection": "five fixed M/reuse cases; no timing data read to generate these predictions",
            "exposure": "94,929-tick GEMV and historical throughput anchors were disclosed before selection; excluded from blind validation. New worker has not read selected per-case timing results before this freeze. This is chronological within this run, not globally unseen data.",
            "residuals": list(RESIDUALS) + ["CPU launch/wait point=0; not a measured wall-time overhead", "Source expansion, not an ELF trace; ROM/source binding must be checked at scoring"],
            "cases": rows}


def main():
    dest = ROOT / DEST
    if dest.exists():
        raise SystemExit("refusing to overwrite immutable prediction freeze")
    payload = json.dumps(build_predictions(), sort_keys=True, indent=2) + "\n"
    dest.write_text(payload)
    print(json.dumps({"path": DEST, "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
