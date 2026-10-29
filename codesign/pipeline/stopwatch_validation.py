"""SIM five replacement cases with existing PHYS captures; no timing reads."""
from datetime import datetime, timezone
import hashlib
import json

from .validation import ROOT
from .parameters import RESIDUALS, RSPParameters, manifest
from .probe_trace import stopwatch_trace
from .rsp import simulate_rsp

DEST = "docs/research_notes/2026-10-29_tick_pipeline_stopwatch_predictions_v1.json"
CASES = ((0, "baseline", 64), (1, "early", 64), (2, "hoist", 64), (3, "empty", 64), (0, "baseline", 256))


def build():
    rows = []
    for variant, name, tiles in CASES:
        path = f"benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_{name}.S"
        source = (ROOT / path).read_bytes()
        trace = stopwatch_trace(source.decode(), tiles=tiles)
        r = simulate_rsp(trace)
        rows.append({"case": f"{name}_tiles{tiles}_fixture0", "variant": variant,
                     "tiles": tiles, "fixture": 0, "source": path,
                     "source_sha256": hashlib.sha256(source).hexdigest(),
                     "instructions": r.instructions, "rsp_clocks": r.cycles,
                     "dual_issues": r.dual_issues, "stalls": r.stalls,
                     "count_ticks": r.cycles*3/4})
    return {"evidence": "SIM / UNCLEAN", "created_utc": datetime.now(timezone.utc).isoformat(),
            "reason": "Initial M cases have no accepted PHYS samples. Retain initial freeze as unscored; replace with five stopwatch cells before reading this capture's timings.",
            "exposure": "Historical throughput anchors, 94,929-tick GEMV, and DMA-hide post-hoc nodma=867.96 clocks/tile were already read. Stopwatch raw case timings not read before this freeze. This is not globally unseen data or independent validation of all parameters. No parameter tuned on scored cases.",
            "parameters": manifest(RSPParameters()), "count_ticks_per_rsp_clock": "3/4 nominal clock ratio",
            "launch_wait_prior_count_ticks": {"point": 0, "low": 0, "high": 4096,
                "source": "ANALYTIC unmeasured envelope retained from initial freeze"},
            "scoring": {"metric": "median Count launch-to-HALT wall per fixture0/variant/tiles across capture samples",
                "signed_error_pct": "100*(prediction-observation)/observation", "max_case_abs_pct": 2.0,
                "sum_error_abs_pct": 1.5, "source": "codesign/ares_rsp_profiler/score_rsp_prediction_v1.py"},
            "capture_candidate": "/Volumes/NVM/Tensor64-Private/working/rsp_stopwatch_probe/run_20261024_1901/capture.log",
            "residuals": list(RESIDUALS)+["CPU launch/wait point=0; no calibrated constant subtraction", "Source trace must match capture's linked IMEM; source digest alone is insufficient"],
            "cases": rows}


def main():
    dest = ROOT / DEST
    if dest.exists():
        raise SystemExit("refusing to overwrite frozen predictions")
    payload = json.dumps(build(), indent=2, sort_keys=True)+"\n"
    dest.write_text(payload)
    print(json.dumps({"path": DEST, "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
