"""Matched open SC64 full-top mapping screen; no routing, bitstream, or timing."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from compare_flash_equality import generated_candidate, stats

CANDIDATE_SHA = "b0b81e6dd839cc81172f999480a22354d938b6ea22de11f140ac16f423b7b08e"
COMBINATIONAL = {"LUT4", "CCU2D", "PFUMX", "L6MUX21", "INV"}
ARM = "fused_8_True"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def command(args, cwd, timeout=240):
    p = subprocess.run(args, cwd=cwd, check=False, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, timeout=timeout)
    if p.returncode:
        raise ValueError((p.stdout + p.stderr)[-5500:])
    return p.stdout


def graph_depth(net):
    wires = net["netnames"]
    launch = set(wires["flash_mem_bus.address"]["bits"][:24])
    counter = set(wires["memory_flash_inst.counter"]["bits"])
    if len(launch) != 24 or len(counter) != 3 or not all(type(b) is int for b in launch | counter):
        raise ValueError("missing original flash address/counter bits")
    drivers, fanout, qbits, sinks = {}, defaultdict(set), set(), []
    for cell in net["cells"].values():
        pins = cell["connections"]
        typ = cell["type"]
        if typ == "TRELLIS_FF":
            qbits.update(pins["Q"])
            is_counter = bool(counter.intersection(pins["Q"]))
            sinks.extend((b, pin, is_counter)
                         for pin in ("DI", "CE", "LSR") for b in pins.get(pin, ()))
        elif typ in COMBINATIONAL:
            inputs = {b for k, bits in pins.items() if cell["port_directions"][k] == "input"
                      for b in bits if type(b) is int}
            outputs = {b for k, bits in pins.items() if cell["port_directions"][k] == "output"
                       for b in bits if type(b) is int}
            for out in outputs:
                if out in drivers:
                    raise ValueError("multiple mapped drivers")
                drivers[out] = inputs
                for b in inputs:
                    fanout[b].add(out)
    if not ((launch | counter) <= qbits):
        raise ValueError("expected all flash address and counter endpoints registered")
    reachable = set(launch)
    todo = deque(launch)
    while todo:
        for out in fanout[todo.popleft()] - reachable:
            reachable.add(out)
            todo.append(out)
    pending = {b: len(drivers.get(b, set()) & reachable) for b in reachable}
    todo.extend(b for b in launch if pending[b] == 0)
    depth = dict.fromkeys(launch, 0)
    seen = 0
    while todo:
        bit = todo.popleft()
        seen += 1
        for out in fanout[bit]:
            depth[out] = max(depth.get(out, 0), depth[bit] + 1)
            pending[out] -= 1
            if pending[out] == 0:
                todo.append(out)
    if seen != len(reachable):
        raise ValueError("cyclic address dependency")
    all_d = [depth[b] for b, _, _ in sinks if b in depth]
    cnt_d = [depth[b] for b, _, flag in sinks if flag and b in depth]
    if not cnt_d:
        raise ValueError("no mapped flash address-to-counter path")
    return {"any_ff": max(all_d), "counter_ff": max(cnt_d)}


def inputs(root):
    ldf = root / "fw/project/lcmxo2/sc64.ldf"
    names = [(ldf.parent / e.attrib["name"]).resolve().relative_to(root)
             for e in ET.parse(ldf).iter("Source") if e.attrib["type"] == "Verilog"
             and e.get("excluded", "").upper() != "TRUE"]
    if len(names) != len(set(names)) or len(names) != 53:
        raise ValueError("unexpected source set")
    return names


def integrated(root):
    sources = inputs(root)
    flash = Path("fw/rtl/memory/memory_flash.sv")
    cic = Path("sw/cic/build/cic.mem")
    efb = Path("sim/cae_library/EFB.v")
    files = {file: (root / file).read_bytes() for file in (*sources, cic, efb)}
    c = generated_candidate(files[flash], ARM)
    if sha(c.encode()) != CANDIDATE_SHA:
        raise ValueError("candidate hash mismatch")
    # Export only audited port and parameter declarations, not behavioral stubs.
    boundary, sep, _ = files[efb].decode().partition("    wire [7:0] wb_addr=")
    if not sep or boundary.count("module EFB (") != 1:
        raise ValueError("unrecognized EFB boundary")
    boundary += ("endmodule\nmodule ODDRXE(input D0,D1,RST,SCLK,output Q); endmodule\n"
                 "module OB(input I,output O); endmodule\n")
    results = {
        "scope": "flattened project top, open MachXO2 mapper, primitive boundary shells; no fitting or timing",
        "input_sha256": {str(file): sha(data) for file, data in files.items()},
        "candidate_sha256": CANDIDATE_SHA,
        "arms": {},
    }
    with TemporaryDirectory(prefix="t64-flash-fullmap-") as tmp:
        path = Path(tmp)
        (path / "cic.mem").write_bytes(files[cic])
        (path / "boundary.v").write_text(boundary)
        results["yosys"] = command(["yosys", "-V"], path).strip()
        results["sv2v"] = command(["sv2v", "--version"], path).strip()
        for file in sources:
            (path / file).parent.mkdir(parents=True, exist_ok=True)
            (path / file).write_bytes(files[file])
        for arm in ("baseline", ARM):
            if arm != "baseline":
                (path / flash).write_text(c)
            v = command(["sv2v", *map(str, sources)], path)
            old = '"../../../sw/cic/build/cic.mem"'
            if v.count(old) != 1:
                raise ValueError("unexpected CIC image references")
            (path / "top.v").write_text(v.replace(old, '"cic.mem"'))
            log = command(["yosys", "-Q", "-T", "-p",
                           "read_verilog -lib +/lattice/cells_sim_xo2.v "
                           "+/lattice/cells_bb_xo2.v boundary.v; "
                           "read_verilog top.v; hierarchy -top top; "
                           "synth_lattice -family xo2 -top top -json top.json"], path)
            net = json.loads((path / "top.json").read_text())["modules"]["top"]
            mem_reg = sorted(re.findall(r"^using FF mapping for memory (.*)$", log, re.M))
            results["arms"][arm] = {
                "cells": stats(net), "address_to_ff_cell_depth": graph_depth(net),
                "memories_mapped_to_registers": mem_reg,
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_project_root", type=Path)
    opts = parser.parse_args()
    print(json.dumps(integrated(opts.private_project_root.resolve()), indent=2, sort_keys=True))
