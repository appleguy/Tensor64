#!/usr/bin/env python3
"""Pre-registered SIM-PIPE-UNVALIDATED prediction of the Mamba2 scan row loop (overlay as written).

Scope: the instruction path of `.Lrow_loop` in benchmarks/n64/rsp/rsp_mamba_scan.S (the OLD overlay:
Q15 C, int32 dot; the contract kernel will use Q14 C and a wider dot, so its listing differs).
Pipe is the in-order SU/VU issue estimator in codesign/event_sim/rsp_pipe.py. It excludes the SP DMA
engine, the tile prologue/epilogue, DMEM and RDRAM contention, and any reciprocal unit. No physical
scan measurement exists; this prediction is registered before the first probe (T6-8 / T8-8 ladder).
Unit: RSP clocks. Usage: predict_pipe_mamba_scan_row.py [OUT_JSON]
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCAN = ROOT / "benchmarks/n64/rsp/rsp_mamba_scan.S"
PIPE = ROOT / "codesign/event_sim/rsp_pipe.py"
ROWS_PER_TILE = 8
ROWS_PER_LAYER = 512
spec = importlib.util.spec_from_file_location("rsp_pipe", PIPE)
pipe = importlib.util.module_from_spec(spec)
sys.modules["rsp_pipe"] = pipe
spec.loader.exec_module(pipe)


def row_loop_listing(text):
    """Lines after `.Lrow_loop:` through the delay-slot nop that follows `bnez t7, .Lrow_loop`."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(".Lrow_loop:"))
    end = next(i for i in range(start, len(lines)) if "bnez t7, .Lrow_loop" in lines[i])
    return "\n".join(lines[start + 1:end + 2])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict():
    insts = pipe.parse_listing(row_loop_listing(SCAN.read_text()))
    out = {}
    for name, repeat in (("one_row_first_pass", 1), ("tile_8_rows", ROWS_PER_TILE),
                         ("layer_512_rows", ROWS_PER_LAYER)):
        r = pipe.simulate(insts, repeat=repeat)
        out[name] = dict(r.as_dict(), rows=repeat, cycles_per_row=round(r.cycles / repeat, 3))
    units = {"VU": sum(i.unit == "VU" for i in insts), "SU": sum(i.unit == "SU" for i in insts)}
    return {
        "label": "SIM-PIPE-UNVALIDATED instruction path only; unit = RSP clocks; DMA, tile prologue/epilogue, contention not modeled",
        "kernel": "OLD overlay rsp_mamba_scan.S .Lrow_loop (Q15 C, int32 dot); not the contract kernel (Q14 C, wider dot)",
        "inputs": {"scan_sha256": sha(SCAN), "rsp_pipe_sha256": sha(PIPE)},
        "row_loop": {"instructions": len(insts), "vector_unit": units["VU"], "scalar_unit": units["SU"]},
        "predicted": out,
        "reference_floors_from_task_06": {
            "ideal_overlap_clk_per_layer_512_rows": 38912, "no_pair_clk_per_layer_512_rows": 52224,
            "note": "chatgpt task 06 turn 2 (rows T6-4, T6-10); floors, not predictions"},
        "falsifiable_hypotheses": {
            "H1": "scan-row stopwatch (rows 8..512, compute only) slope lands within +/-5% of cycles_per_row of the 512-row case",
            "H2": "slope near the 76 clk/row ideal-overlap floor would mean Pipe's in-order pairing rule is too pessimistic for this load-all/compute-all/store-all ordering",
            "H3": "slope well above Pipe means DMEM bank/vector-store conflicts or taken-branch cost exceed the Pipe rules"},
    }


if __name__ == "__main__":
    text = json.dumps(predict(), indent=2)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n")
    print(text)
