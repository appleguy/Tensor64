"""Compare the exact SC64 flash FSM with a cycle-preserving grouped equality."""
import argparse
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from compare_counter_cones import replace_once, run

SOURCE_SHA = "ad8238fc58cf037fe43a9d2a020a91079bab0e7b78d5774255f0ab4fd273dfff"
PORTS = """module memory_flash(
    input clk, reset, busy, valid,
    input [7:0] rdata,
    input mem_request, mem_write,
    input [1:0] mem_wmask,
    input [26:0] mem_address,
    input [15:0] mem_wdata,
    output logic mem_ack,
    output logic [15:0] mem_rdata,
    input flash_erase_pending,
    input [7:0] flash_erase_block,
    output logic flash_erase_done,
    output logic start, finish, output_enable, quad_enable,
    output logic [7:0] wdata
);
"""


ARMS = {"group4_read": (4, False), "group4_shared": (4, True),
        "group2_shared": (2, True), "group3_shared": (3, True), "group6_shared": (6, True)}


FUSED_ARMS = {f"fused_{width}_{hold}": (width, hold)
              for width in (1, 2, 3, 4, 6, 8) for hold in (False, True)}


def fused_candidate(raw, width, hold):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("unexpected flash FSM source")
    s = raw.decode().replace("\r\n", "\n")
    groups = 24 // width
    attr = "(* keep *) " if hold else ""
    eq = f"    {attr}wire [{groups-1}:0] read_group_match;"
    for i in range(groups):
        lo = i * width
        hi = lo + width - 1
        a, b = f"mem_bus.address[{hi}:{lo}]", f"current_address[{hi}:{lo}]"
        if i == 0:
            eq += f"\n    assign read_group_match[{i}] = {{mem_bus.write, {a}}} == {{1'b0, {b}}};"
        else:
            eq += f"\n    assign read_group_match[{i}] = {a} == {b};"
    anchor = "    logic [23:0] current_address;"
    s = replace_once(s, anchor, anchor + "\n" + eq)
    return replace_once(s, "(mem_bus.write || (mem_bus.address[23:0] != current_address))",
                        "(!(&read_group_match))")


def candidate(raw, width=4, share=False):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("unexpected flash FSM source")
    s = raw.decode().replace("\r\n", "\n")
    anchor = "    logic [23:0] current_address;"
    groups = 24 // width
    eq = f"    (* keep *) wire [{groups-1}:0] address_match_group;"
    for i in range(groups):
        sl = f"[{i*width+width-1}:{i*width}]"
        eq += f"\n    assign address_match_group[{i}] = mem_bus.address{sl} == current_address{sl};"
    s1 = replace_once(s, anchor, anchor + "\n" + eq)
    s1 = replace_once(s1, "(mem_bus.address[23:0] != current_address)",
                      "(!(&address_match_group))")
    return (replace_once(s1, "(mem_bus.address[23:0] == current_address)",
                         "(&address_match_group)") if share else s1)


def generated_candidate(raw, arm):
    if arm in FUSED_ARMS:
        return fused_candidate(raw, *FUSED_ARMS[arm])
    return candidate(raw, *ARMS[arm])


def isolate(rtl):
    _, ctl = rtl.split("module memory_flash (", 1)
    s = PORTS + ctl[ctl.index("    typedef enum bit [7:0]"):]
    return s.replace("mem_bus.", "mem_").replace("flash_scb.", "flash_")


def address_depth(net):
    """Unweighted conservative cell graph, from address bits to FF D/CE."""
    cells = net["cells"]
    drivers = {}
    launch = set(net["ports"]["mem_address"]["bits"][:24])
    for cell in cells.values():
        if cell["type"] == "TRELLIS_FF":
            continue  # entire combinational cone only
        inputs = tuple(bit for port, bits in cell["connections"].items()
                       if cell["port_directions"][port] == "input" for bit in bits)
        for port, bits in cell["connections"].items():
            if cell["port_directions"][port] == "output":
                for bit in bits:
                    drivers[bit] = inputs

    @cache
    def depth(bit):
        if bit in launch:
            return 0
        longest = max((depth(x) for x in drivers.get(bit, ())), default=-1)
        return longest + 1 if longest >= 0 else -1

    all_sinks, counter = [], []
    counter_bits = set(net["netnames"]["counter"]["bits"])
    for cell in cells.values():
        if cell["type"] != "TRELLIS_FF":
            continue
        pins = cell["connections"]
        depths = [depth(b) for pin in ("DI", "CE", "LSR") for b in pins.get(pin, ())]
        all_sinks.extend(depths)
        if set(pins["Q"]) & counter_bits:
            counter.extend(depths)
    return {"any_ff": max(all_sinks), "counter_ff": max(counter)}


def stats(net):
    counts = Counter(cell["type"] for cell in net["cells"].values())
    return dict(sorted(counts.items()))


def compare(source):
    raw = source.read_bytes()
    arm_names = (*ARMS, *FUSED_ARMS)
    emitted = {name: generated_candidate(raw, name) for name in arm_names}
    arms = {"baseline": isolate(raw.decode()),
            **{name: isolate(rtl) for name, rtl in emitted.items()}}
    with TemporaryDirectory(prefix="sc64-flash-equality-") as tmp:
        root = Path(tmp)
        for name, rtl in arms.items():
            (root / f"{name}.sv").write_text(rtl)
            run(root, f"read_verilog -sv {name}.sv; hierarchy -top memory_flash; "
                f"proc; opt; rename memory_flash {name}; write_rtlil {name}.il")
        proven = {}
        for name in arm_names:
            proof = run(root, f"read_rtlil baseline.il; read_rtlil {name}.il; "
                        f"equiv_make baseline {name} equivalence; "
                        "hierarchy -top equivalence; equiv_simple -seq 1; "
                        "equiv_induct -seq 1; equiv_status -assert")
            proven[name] = int(re.search(r"Of those cells (\d+) are proven", proof)[1])
        result = {
            "source_sha256": SOURCE_SHA,
            "scope": "entire flash FSM cut at QSPI interface; MachXO2 primitive counts, no place/route",
            "yosys": subprocess.check_output(["yosys", "-V"], text=True).strip(),
            "proven_equiv_cells": proven,
            "candidate_sha256": {name: hashlib.sha256(rtl.encode()).hexdigest()
                                 for name, rtl in emitted.items()},
            "variants": {},
        }
        for name in arms:
            run(root, f"read_verilog -sv {name}.sv; synth_lattice -family xo2 "
                f"-top memory_flash -json {name}.json")
            net = json.loads((root / f"{name}.json").read_text())["modules"]["memory_flash"]
            result["variants"][name] = {
                "cells": stats(net), "address_to_ff_cell_depth": address_depth(net),
            }
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--emit", type=Path, help="write verified full source; refuses overwrite")
    parser.add_argument("--arm", choices=(*ARMS, *FUSED_ARMS))
    args = parser.parse_args()
    if bool(args.arm) != bool(args.emit):
        parser.error("--arm and --emit must be used together")
    report = compare(args.source)
    if args.emit:
        with args.emit.open("x") as f:
            f.write(generated_candidate(args.source.read_bytes(), args.arm))
    print(json.dumps(report, indent=2, sort_keys=True))
