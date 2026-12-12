"""Source-bound instruction price for CEIL's 128-column LPV + VMACF strip.

Returns SIM issue groups, never elapsed console time. The names and expansion
are specific to the checked-in source. Other kernels should have separate
lowerings. DMA, CPU, fences and ping/pong ownership live in the event model.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

from codesign.event_sim.rsp_pipe import parse_listing
from .rsp import RSPInstruction, simulate_rsp

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/n64/aggressive_core_probe/rsp_core.S"
CALL = re.compile(r"(dot8|tail8) (\$v\d{2}), (-?\d+)")
OFFSET = re.compile(r"\((-?\d+)\+(\d+)\)")


def hot_trace(source: str):
    macros = {}
    for name in ("dot8", "tail8"):
        match = re.search(rf"(?m)^\.macro {name} ax, bias\n(.*?)^\.endm", source, re.S)
        if not match:
            raise ValueError(f"missing {name} macro")
        macros[name] = match[1].strip().splitlines()
    head = source.split(".Ldot128:\n")
    if len(head) != 2 or ".Ldot128_end:\n" not in head[1]:
        raise ValueError("missing or duplicate hot strip labels")
    lines = []
    for raw in head[1].split(".Ldot128_end:\n")[0].splitlines():
        line = raw.strip()
        if match := CALL.fullmatch(line):
            name, ax, bias = match.groups()
            for instruction in macros[name]:
                instruction = instruction.replace(r"\ax\()", ax).replace(r"\bias", bias)
                lines.append(OFFSET.sub(lambda m: str(int(m[1])+int(m[2])), instruction))
        elif line:
            lines.append(line)
    decoded = parse_listing("\n".join(lines))
    # The bytes read are eight contiguous weights at bank center plus signed
    # LPV displacement. Activation addresses use the first strip; subsequent
    # strips move 256 B. This default model does not price DMEM bank conflicts.
    trace = []
    for i, op in enumerate(decoded):
        address, width = None, 0
        if op.op == "lpv":
            offset = int(op.operands[2])
            if not -512 <= offset <= 504 or offset % 8:
                raise ValueError("LPV displacement is not representable")
            address, width = 0x600 + offset, 8
        elif op.op == "lqv":
            address, width = int(op.operands[2]), 16
        trace.append(RSPInstruction(op, i*4, address, width))
    for mnemonic, number in (("lpv", 128), ("lqv",16), ("vmacf",128), ("addiu",1)):
        if sum(e.instruction.op == mnemonic for e in trace) != number:
            raise ValueError(f"unexpected {mnemonic} census")
    if len(trace) != 273:
        raise ValueError("unexpected hot strip instruction count")
    return tuple(trace)


def price(source: Path = SOURCE, *, trace: bool = False):
    raw = source.read_bytes()
    seq = hot_trace(raw.decode())
    values = {}
    for profile in ("conservative_v1", "ares_registers_v2"):
        r = simulate_rsp(seq, pairing=profile)
        values[profile] = dict(cycles=r.cycles, instructions=r.instructions, dual=r.dual_issues,
                               stalls=r.stalls, uncertain_hazards=[asdict(x) for x in r.hazards])
        if trace:
            values[profile]["issue"] = [
                dict(cycle=cy, op=entry.instruction.original, relative_pc=entry.pc,
                     dmem=entry.address, memory_bytes=entry.memory_bytes)
                for cy, entry in zip(r.issue_cycles, seq, strict=True)
            ]
    return dict(evidence="SIM / uncalibrated source-derived issue", source=source.name,
                sha256=sha256(raw).hexdigest(), clocks="62.5 MHz nominal RSP", profiles=values,
                vector_macs=128, lane_macs=1024, hot_strip_ideal_cycles=145)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    print(json.dumps(price(trace=a.trace), indent=2))
