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

# Explicitly scoped to the observed SC64 top and hierarchy, not a general SV
# converter. Each listed connection must occur exactly once or we fail closed.
INOUT_LINKS = {
    "n64_pi_ad": ("n64_pi_inst", "n64_top_inst"),
    "n64_si_dq": ("n64_si_inst", "n64_top_inst"),
    "n64_cic_dq": ("n64_cic_inst", "n64_top_inst"),
    "usb_miosi": ("usb_ft1248_inst",),
    "sd_cmd": ("sd_cmd_inst", "sd_top_inst"),
    "sd_dat": ("sd_dat_inst", "sd_top_inst"),
    "sdram_dq": ("memory_sdram_inst",),
    "flash_dq": ("memory_flash_inst",),
}


INOUT_WIDTHS = {"n64_pi_ad": 16, "usb_miosi": 8, "sd_dat": 4, "sdram_dq": 16, "flash_dq": 4}


def link_pattern(net, instance):
    return re.compile(r"(?m)^(\s*)assign\s+" + re.escape(net) +
                      r"\s*=\s*" + re.escape(instance) + r"\." +
                      re.escape(net) + r"\s*;")


def inspect_conversion(verilog):
    return sum(len(link_pattern(net, inst).findall(verilog))
               for net, instances in INOUT_LINKS.items() for inst in instances)


def repair_inouts(verilog):
    # Restrict to the known top signature; additions require explicit review.
    match = re.search(r"(?ms)^module top\s*\(.*?^\);(.*?)(?:^\s*wire clk;)", verilog)
    if not match:
        raise ValueError("cannot verify top inout declarations")
    declarations = re.findall(r"(?m)^\s*inout\s+(?:\[(\d+):(\d+)\]\s*)?(\w+)\s*;", match.group(1))
    ports = {name: (int(msb) - int(lsb) + 1 if msb else 1)
             for msb, lsb, name in declarations}
    expected = {name: INOUT_WIDTHS.get(name, 1) for name in INOUT_LINKS}
    if ports != expected or len(declarations) != len(expected):
        raise ValueError(f"unexpected top inouts or widths: {ports}")
    # Reject any newly introduced same-name hierarchy link instead of
    # overlooking it when the known links still happen to be present.
    all_links = re.findall(r"(?m)^\s*assign\s+(\w+)\s*=\s*(\w+)\.(\w+)\s*;", verilog)
    observed = [(net, inst) for net, inst, child in all_links if net in INOUT_LINKS and net == child]
    expected_links = [(net, inst) for net, instances in INOUT_LINKS.items() for inst in instances]
    if sorted(observed) != sorted(expected_links):
        raise ValueError(f"unexpected hierarchy links: {observed}")
    for net, instances in INOUT_LINKS.items():
        for inst in instances:
            pattern = link_pattern(net, inst)
            if len(pattern.findall(verilog)) != 1:
                raise ValueError(f"expected exactly one link: {net} to {inst}.{net}")
            width = INOUT_WIDTHS.get(net, 1)
            array = f" [{width - 1}:0]" if width > 1 else ""
            verilog = pattern.sub(lambda m: m.group(1) + f"tran sv2v_inout_{inst}_{net}{array} ({net}, {inst}.{net});", verilog)
    return verilog


def audit_lpf(text):
    """Conservative parser coverage audit, not proof of electrical semantics."""
    uncommented = "\n".join(re.split(r"#|//", line, maxsplit=1)[0] for line in text.splitlines())
    statements = uncommented.split(";")
    if statements[-1].strip():
        raise ValueError("unterminated LPF statement")
    unsupported = []
    for statement in statements[:-1]:
        statement = " ".join(statement.split())
        if not statement:
            continue
        # nextpnr accepts these forms syntactically, but actual support for
        # each electrical attribute and applied timing still needs validation.
        locate = re.fullmatch(r'LOCATE COMP "[^"]+" SITE "[^"]+"', statement)
        freq = re.fullmatch(r'FREQUENCY (?:NET|PORT) "[^"]+" [0-9.]+ (?:M|K)?Hz', statement, re.I)
        iobuf = re.fullmatch(r'IOBUF PORT "[^"]+"(?: (?:IO_TYPE|PULLMODE)=[A-Za-z0-9_]+)+', statement)
        if not (locate or freq or iobuf):
            unsupported.append(statement)
    return unsupported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path, help="private SC64 source tree")
    parser.add_argument("output", type=pathlib.Path, help="new, private output directory (must not exist)")
    parser.add_argument("--sv2v", default="sv2v")
    parser.add_argument("--repair-sc64-inouts", action="store_true", help="experimentally replace verified SC64 links with Verilog tran primitives")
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
    if args.repair_sc64_inouts:
        try:
            fixed = repair_inouts(converted)
        except ValueError as exc:
            print(f"BLOCKED: inout repair refused: {exc}")
            return 1
        (args.output / "top-repaired.v").write_text(fixed)
        print(f"Repaired {broken} known hierarchy links experimentally; further verification required.")
        broken = inspect_conversion(fixed)
    # Extract and check all literal $readmemh paths relative to the real project.
    memories = re.findall(r'\$readmemh\s*\(\s*"([^"]+)"', converted)
    missing = [name for name in memories if not (project / name).is_file()]
    if broken:
        print(f"BLOCKED: {broken} one-way assignments replace SC64 bidirectional hierarchy links")
    for name in missing:
        print(f"BLOCKED: missing $readmemh input {name} (relative to {project})")
    lpf = project / "sc64.lpf"
    try:
        unsupported = audit_lpf(lpf.read_text())
    except (OSError, ValueError) as exc:
        print(f"BLOCKED: cannot audit LPF: {exc}")
        return 1
    if unsupported:
        kinds = sorted({item.split()[0] for item in unsupported})
        print(f"BLOCKED: {len(unsupported)} LPF statements not safely handled: {', '.join(kinds)}")
        (args.output / "lpf-unsupported.txt").write_text(";\n".join(unsupported) + ";\n")
    if broken or missing or unsupported:
        print("No synthesis, route, timing, or bitstream was attempted by this preflight.")
        return 1
    # Absence of known hazards is not proof of correctness; multiple other inouts
    # and unsupported MachXO2 hard blocks still require independent validation.
    print("No known PI/memory hazard found; other inouts and hard blocks remain unvalidated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
