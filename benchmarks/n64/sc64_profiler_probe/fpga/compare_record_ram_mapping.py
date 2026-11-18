#!/usr/bin/env python3
"""Profiler-only MachXO2 area comparison, no netlist artifact or hardware."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

DECL = 'reg [15:0] ram [0:63] /* synthesis syn_ramstyle = "distributed" */;'


def compare(source):
    yosys = shutil.which("yosys")
    if not yosys:
        raise ValueError("yosys not found")
    original = source.read_bytes()
    rtl = original.decode()
    if rtl.count(DECL) != 1:
        raise ValueError("expected exactly one original 64×16 record RAM declaration")
    report = {
        "scope": "profiler only; primitives, not packed slices, routing or timing",
        "yosys": subprocess.check_output([yosys, "-V"], text=True).strip(),
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "techmap": {},
    }
    with TemporaryDirectory(prefix="sc64-record-area-") as work:
        # Only the mapping annotation changes. Neither path adds a read stage,
        # changes collision behavior, or changes the profiler protocol.
        for style in ("auto", "distributed", "block"):
            source_text = rtl if style == "auto" else rtl.replace(
                DECL, f'(* ram_style = "{style}" *) {DECL}')
            Path(work, "profiler.sv").write_text(source_text)
            run = subprocess.run(
                [yosys, "-Q", "-p",
                 "read_verilog -sv profiler.sv; synth_lattice -family xo2 "
                 "-top n64_profiler; write_json profiler.json"],
                cwd=work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=90, check=False,
            )
            if run.returncode:
                raise ValueError(f"{style} mapping failed: {run.stdout[-4000:]}")
            netlist = json.loads(Path(work, "profiler.json").read_text())
            cells = netlist["modules"]["n64_profiler"]["cells"]
            report["techmap"][style] = dict(Counter(c["type"] for c in cells.values()))
    if not report["techmap"]["distributed"].get("TRELLIS_DPR16X4"):
        raise ValueError("distributed selection failed to infer distributed RAM")
    if report["techmap"]["block"].get("DP8KC") != 1:
        raise ValueError("block selection did not infer exactly one EBR")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.rtl), indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"mapping comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
