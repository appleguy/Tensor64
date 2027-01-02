"""Exact schedule of any straight-line RSP block read from a source file.

Usage: python3 straight.py FILE FROM_LINE TO_LINE   (1-based, inclusive)

Instructions and registers are parsed by codesign/event_sim/rsp_pipe.py; the
CP-SAT model is generate.schedule. Registers are the ones written in the source
(no renaming). Memory is not analysed: every store stays ordered against every
load and store, and COP0 moves (DMA set-up, status) stay ordered among
themselves. A block may end in one branch plus its delay slot; the solver may
choose which instruction fills the slot. Loop-carried and cross-block latencies
are only modelled through `ready_by`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[2]))

import generate as G
from codesign.event_sim.rsp_pipe import COP_MOVES, parse_listing, simulate

COP0 = ("mfc0", "mtc0")


def source_lines(text: str) -> list[str]:
    """Instruction lines only: comments, labels and directives dropped."""
    out = []
    for raw in text.splitlines():
        line = re.split(r"#|//", raw)[0].strip()
        if line and not line.endswith(":") and not line.startswith((".", "/*", "*")):
            out.append(line)
    return out


def parse(lines):
    ins = parse_listing("\n".join(lines))
    assert len(ins) == len(lines), "macros are not expanded here"
    ops = [G.Op(line, i.unit, i.reads - {"S:zero"}, i.writes - {"S:zero"},
                load=i.load, store=i.store)   # COP0 moves are both to the load->store rule
           for line, i in zip(lines, ins)]
    branches = [n for n, i in enumerate(ins) if i.branch]
    if branches not in ([], [len(ins) - 2]):
        raise ValueError("one block: a branch only as the last-but-one line")
    return ops, ins, bool(branches)


SIZE = {"lb": 1, "lbu": 1, "sb": 1, "lh": 2, "lhu": 2, "sh": 2, "lw": 4, "sw": 4, "lbv": 1, "sbv": 1,
        "lsv": 2, "ssv": 2, "llv": 4, "slv": 4, "ldv": 8, "sdv": 8, "lpv": 8, "luv": 8, "spv": 8, "suv": 8,
        "lqv": 16, "sqv": 16}


def address(inst):
    """(base register, first byte, size) of a plain load or store, else None."""
    if inst.op not in SIZE:
        return None
    text = inst.operands[-1]
    offset = re.fullmatch(r"(-?(?:0x[0-9a-fA-F]+|\d+))\((\w+)\)", text)
    if offset:
        return offset[2], int(offset[1], 0), SIZE[inst.op]
    if len(inst.operands) == 4:   # vector form: register, element, offset, base
        return text, int(inst.operands[2], 0), SIZE[inst.op]
    return None


def order_edges(ops, ins):
    """Memory and COP0 order. COP0 moves (DMA set-up and status) fence all memory traffic.
    Two accesses are independent only off one unchanged base register with no overlap."""
    edges, memory, cop, version = [], [], [], {}
    for j, (op, inst) in enumerate(zip(ops, ins)):
        if inst.op in COP0:
            edges += [(i, j, 1) for i, _ in memory]
            if cop:
                edges.append((cop[-1], j, 1))
            cop.append(j)
        # COP2 transfers can trigger the issue hazard, but access no DMEM.
        elif inst.op not in COP_MOVES and (op.load or op.store):
            where = address(inst)
            if where:
                where = (where[0], version.get("S:" + where[0], 0)) + where[1:]
            for i, other in memory:
                if (ops[i].store or op.store) and not (
                        where and other and where[:2] == other[:2]
                        and (where[2] + where[3] <= other[2] or other[2] + other[3] <= where[2])):
                    edges.append((i, j, 1))
            if cop:
                edges.append((cop[-1], j, 1))
            memory.append((j, where))
        for reg in op.writes:
            version[reg] = version.get(reg, 0) + 1
    return edges


def _latency(op, reg):
    return G.LAT_ACC if reg in ("ACC", "VCO", "VCC", "VCE") else 4 if reg.startswith("$V") else 3 if op.load else 1


def ares_cycles(lines):
    """Issue cycles in an isolated aligned block, with Ares' eager SU/VU pairing.

    Ares picks the pair before checking either member's scoreboard, so a
    blocked second instruction can delay the first. From Ares b21f5349,
    ares/n64/rsp/{rsp.cpp,rsp.hpp}; DMA and incoming scoreboard are external.
    """
    ins = parse_listing("\n".join(lines))
    ready, loads = {}, set()
    cycle = index = 0
    while index < len(ins):
        first = ins[index]
        group = [first]
        if index + 1 < len(ins) and not first.branch and not (index and ins[index - 1].branch):
            second = ins[index + 1]
            vector_writes = {r for r in first.writes if r.startswith("$V") or r in {"VCO", "VCC", "VCE"}}
            if first.unit != second.unit and not vector_writes & (second.reads | second.writes):
                group.append(second)
        cycle = max([cycle, *(ready.get(r, 0) for op in group for r in op.reads)])
        if any(op.store for op in group):
            while cycle - 2 in loads:
                cycle += 1
        if any(op.load for op in group):
            loads.add(cycle)
        for op in group:
            for reg in op.writes:
                ready[reg] = cycle + _latency(op, reg)
        index += len(group)
        cycle += 1
    return cycle


def solve(lines, *, ready_by=None, time_limit_s=55.0, lat_acc=G.LAT_ACC, tries=20, keep_edges=False,
          issue_cost=None):
    """(scheduled lines, info). ready_by: {register: cycle by which its result must be ready}.

    keep_edges: nothing visible to the neighbouring blocks gets worse than as written: COP0 moves
    come no closer to each other or to either end of the block (the console has DMA set-up hazards
    the emulator lacks), late results are ready no later, and early reads of incoming vector
    registers come no earlier."""
    ops, ins, branch = parse(lines)
    issue_cost = issue_cost or _issued
    hand = simulate(ins)
    at = [0] * len(ops)
    for issue in hand.issues:
        for i in issue.indices:
            at[i] = issue.cycle
    cop = [i for i, x in enumerate(ins) if x.op in COP0]

    avoided_slots = set()

    def extra(model, start, _):
        if ready_by:
            for i, op in enumerate(ops):
                for reg in op.writes & ready_by.keys():
                    model.add(start[i] + _latency(op, reg) <= ready_by[reg])
        length = model.new_int_var(0, 4 * len(ops) + 65, "length")
        model.add_max_equality(length, [s + 1 for s in start])
        if keep_edges:
            for a, b in zip(cop, cop[1:]):
                model.add(start[b] - start[a] >= at[b] - at[a])
            if cop:
                model.add(start[cop[0]] >= at[cop[0]])
                model.add(length - start[cop[-1]] >= hand.cycles - at[cop[-1]])
            tail = {}
            for i, op in enumerate(ops):
                for reg in op.writes:
                    tail[reg] = at[i] + _latency(op, reg) - hand.cycles
            written = set()
            for i, op in enumerate(ops):
                for reg in op.writes:
                    model.add(start[i] + _latency(op, reg) - length <= max(0, tail[reg]))
                for reg in op.reads - written:
                    if reg.startswith("$V"):
                        model.add(start[i] >= min(at[i], 3))
                written |= op.writes
        if not branch:
            return
        b = len(ops) - 2
        slot = []
        for i in range(len(ops)):
            if i != b:
                d = model.new_bool_var(f"slot{i}")
                model.add(start[i] == start[b] + 1).only_enforce_if(d)
                model.add(start[i] <= start[b]).only_enforce_if(d.Not())
                if i in avoided_slots:
                    model.add(d == 0)
                slot.append(d)
        model.add_exactly_one(slot)

    b = len(ops) - 2 if branch else -1
    # The hardware pairs neighbours in the emitted order, which can issue earlier than the
    # model's cycle and then stall. Take other optimal solutions until one issues as solved.
    best = None
    bound = None
    for seed in range(tries):
        try:
            starts, info = G.schedule(ops, lat_acc=lat_acc, extra=extra, extra_edges=order_edges(ops, ins),
                                      time_limit_s=time_limit_s, seed=seed, hint=at)
        except RuntimeError:
            if best is None:
                raise
            break
        if bound is None:
            bound = info["bound"]
        # Within a cycle SU goes first, except that a branch must be second in its pair.
        order = sorted(range(len(ops)), key=lambda i: (starts[i], 2 if i == b else 0 if ops[i].unit == "SU" else 1))
        out = [ops[i].asm for i in order]
        info["issued"] = issue_cost(out)
        info["original_bound"] = bound
        if best is None or info["issued"] < best[1]["issued"]:
            best = out, info
        if info["issued"] <= bound:
            break
        if branch and issue_cost is not _issued:
            # Try a different delay-slot filler when the in-order stream
            # fails to realize the relaxed issue-cycle bound.
            avoided_slots.add(order[-1])
    return best


def blocks(text):
    """[(label, [(line number from 0, instruction)])]: cut at labels and after each delay slot."""
    out, block, label, slot, comment = [], [], "", False, False
    for n, raw in enumerate(text.splitlines()):
        line = re.sub(r"/\*.*?\*/", "", raw)
        if comment:
            comment = "*/" not in line
            line = "" if comment else line.split("*/", 1)[1]
        if "/*" in line:
            line, comment = line.split("/*")[0], True
        line = re.split(r"#|//", line)[0].strip()
        if not line or line.startswith("."):
            continue
        if line.endswith(":"):
            if block and not slot:
                out.append((label, block))
                block = []
            label = line[:-1]
            continue
        block.append((n, line))
        if slot:
            out.append((label, block))
            block, slot, label = [], False, label + "'"
        elif line.split()[0] in ("b", "beq", "bne", "beqz", "bnez", "bgtz", "bltz", "blez", "bgez", "j", "jr", "jal"):
            slot = True
    if block:
        out.append((label, block))
    return out


def schedule_file(text):
    """(new source, rows). Every block that issues above one instruction per unit per cycle is
    solved; the others are already at that floor. Instructions only move inside their block."""
    lines, rows = text.splitlines(), []
    for label, block in blocks(text):
        asm = [a for _, a in block]
        ops, ins, _ = parse(asm)
        floor = max(sum(o.unit == u for o in ops) for u in ("SU", "VU"))
        row = dict(label=label, line=block[0][0] + 1, su=sum(o.unit == "SU" for o in ops),
                   vu=sum(o.unit == "VU" for o in ops), hand=simulate(ins).cycles, floor=floor)
        row.update(solved=row["hand"], bound=floor, status="floor" if row["hand"] == floor else "")
        if row["hand"] > floor:
            out, info = solve(asm, keep_edges=True)
            row.update(bound=int(info["bound"]), status=info["status"])
            if info["issued"] < row["hand"]:
                row["solved"] = info["issued"]
                for (n, _), new in zip(block, out):
                    lines[n] = "    " + new
        rows.append(row)
    return "\n".join(lines) + "\n", rows


def _issued(lines):
    return simulate(parse_listing("\n".join(lines))).cycles

if __name__ == "__main__":
    path, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    block = source_lines("\n".join(Path(path).read_text().splitlines()[first - 1:last]))
    out, info = solve(block)
    print("\n".join(out))
    print(f"# as written {simulate(parse_listing(chr(10).join(block))).cycles} cycles, solved "
          f"{simulate(parse_listing(chr(10).join(out))).cycles}; {info['status']} makespan "
          f"{info['makespan']} bound {info['bound']}", file=sys.stderr)
