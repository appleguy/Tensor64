#!/usr/bin/env python3
"""Fail-closed preflight for private SC64 Diamond project conversion.

This only emits converted Verilog and diagnostics, never a bitstream or a
place-and-route result. Run once per source tree; see --help. SC64 stays private.
"""
import argparse
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

# sv2v 0.0.13 emitted these assignments for the real bidirectional PI bus.
# A one-way assignment is not an implementation of an inout connection.
BROKEN_PI = re.compile(r"(?m)^\s*assign\s+n64_pi_ad\s*=\s*n64_(?:top|pi)_inst\.n64_pi_ad\s*;")


def inspect_conversion(verilog):
    return len(BROKEN_PI.findall(verilog))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path, help="private SC64 source tree")
    parser.add_argument("output", type=pathlib.Path, help="new, private output directory (must not exist)")
    parser.add_argument("--sv2v", default="sv2v")
    args = parser.parse_args()
    project = (args.source / "fw/project/lcmxo2").resolve()
    ldf = project / "sc64.ldf"
    root = ET.parse(ldf).getroot()
    sources = [str((project / node.attrib["name"]).resolve())
               for node in root.iter("Source") if node.get("type") == "Verilog"]
    if not sources:
        raise RuntimeError("no Verilog project sources")
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"device={root.get('device')} sources={len(sources)}", flush=True)
    # Use the real project working directory, including relative $readmemh paths.
    with (args.output / "top.v").open("w") as out, (args.output / "sv2v.stderr").open("w") as err:
        result = subprocess.run([args.sv2v, "--top=top", *sources], cwd=project, stdout=out, stderr=err, check=False)
    if result.returncode:
        print(f"BLOCKED: sv2v exited {result.returncode}; inspect sv2v.stderr")
        return 1
    converted = (args.output / "top.v").read_text()
    broken = inspect_conversion(converted)
    # Extract and check all literal $readmemh paths relative to the real project.
    memories = re.findall(r'\$readmemh\s*\(\s*"([^"]+)"', converted)
    missing = [name for name in memories if not (project / name).is_file()]
    if broken:
        print(f"BLOCKED: {broken} one-way assignments replace n64_pi_ad bidirectional connections")
    for name in missing:
        print(f"BLOCKED: missing $readmemh input {name} (relative to {project})")
    if broken or missing:
        print("No synthesis, route, timing, or bitstream was attempted by this preflight.")
        return 1
    # Absence of known hazards is not proof of correctness; multiple other inouts
    # and unsupported MachXO2 hard blocks still require independent validation.
    print("No known PI/memory hazard found; other inouts and hard blocks remain unvalidated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
