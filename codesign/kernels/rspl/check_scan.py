"""Run the library scan driver with three schedules of the RSPL group body."""
from collections import defaultdict, deque
from dataclasses import dataclass, replace
import os
import re
import sys

import numpy as np

from tooling import HERE, assemble, compile_rs, instructions, run

sys.path[:0] = [str(HERE.parent / "two_step"), str(HERE.parents[2])]
import kernel
from modulo import solve
from codesign.event_sim.rsp_pipe import parse_listing, simulate


@dataclass
class PlainLoop:
    body: list[str]
    delay: str
    unroll: bool = False

    def part(self, stages, branch=None):
        if branch is None:
            return []
        if self.unroll:
            group = [*self.body, *([] if self.delay == "nop" else [self.delay])]
            return [*group, "beqz t3, 2f", "nop", *group, branch, "nop", "2:"]
        if self.delay.startswith("addiu t3,"):
            return [*self.body, self.delay, branch, "nop"]
        return [*self.body, branch, self.delay]


def plain(text):
    lines = instructions(text, "scan_group")
    if lines[-2] != "jr ra":
        raise ValueError("expected a straight-line function with one return and its delay slot")
    return PlainLoop(lines[:-2], lines[-1])


def split(line):
    return re.split(r"[, ]+", line)


def op_key(parts):
    mnemonic, *args = parts
    if mnemonic in {"llv", "lqv", "lrv", "lpv"}:
        return mnemonic, args[2], args[3]
    if mnemonic == "vmadh" and args[1] == "$v27":
        return mnemonic, "bias"
    return mnemonic,


def lift(lines, reference):
    """Recover the SSA operands for modulo scheduling with the library's scan contract.

    Match actual emitted instructions and check all fixed and dataflow operands.
    MAC terms follow column order in the un-reordered source. The two partial
    loads of each odd-weight vector share one live range.
    """
    candidates = defaultdict(deque)
    for index, op in enumerate(reference):
        text = op.text.replace("{@}", str(op.offset[1])) if op.offset else op.text
        candidates[op_key(split(text))].append((index, op, text))

    registers = {}
    lifted = [None] * len(reference)
    for line in lines:
        if line == "nop":
            continue
        actual = split(line)
        pending = candidates[op_key(actual)]
        if not pending:
            raise ValueError(f"unexpected RSPL instruction {line}")
        index, op, expected = pending.popleft()
        tags = split(expected)
        replacements = []
        if len(actual) != len(tags):
            raise ValueError(f"{line} does not match {expected}")
        for position, (arg, tag) in enumerate(zip(actual, tags)):
            placeholder = re.fullmatch(r"\{(\w+)\}(\.e\d)?", tag)
            if placeholder is None:
                if tag != arg:
                    raise ValueError(f"{line} does not match {expected}")
                replacements.append(arg)
                continue
            name, element = placeholder.groups()
            reg, _, lane = arg.partition(".")
            if (element or "") != ("." + lane if lane else ""):
                raise ValueError(f"wrong lane in {line}, expected {expected}")
            if position == 1 and name in op.writes:
                if actual[0] == "lrv" and registers.get(reg) != name:
                    raise ValueError(f"{line} does not complete its LQV")
            elif name not in op.reads or registers.get(reg) != name:
                raise ValueError(f"wrong operand dataflow in {line}, expected {expected}")
            replacements.append(tag)
        if op.writes:
            registers[actual[1]] = op.writes[0]
        if op.offset:
            replacements[3] = "{@}"
        lifted[index] = replace(op, text=replacements[0] + " " + ", ".join(replacements[1:]))
    if any(item is None for item in lifted):
        raise ValueError("RSPL omitted an instruction required by the scan contract")
    return lifted


def fixtures(where, code, name):
    for seed, blocks, threshold in [(1, 16, 0), (2, 16, 123), (3, 2, -127)]:
        yield kernel.test_program(where, code, seed, blocks, threshold=threshold, name=f"{name}/{where['cols']}/{seed}")
    # Alternating top-bit endpoints exercise carries in the packed rows and extreme scales.
    width = where["cols"]
    codes = np.array([-128, 127, 0, -1, 64, -64, 63, -65], dtype=np.int8)
    row = np.arange(32)[:, None]
    q = codes[(row + row // 8 + np.arange(width)) % len(codes)]
    x = np.resize(np.array([-127, 127, 0, 1, -20, 11, -1, 32], dtype=np.int16), width)
    scales = np.resize(np.array([0, 1, 126, 127, 127], dtype=np.uint8), (32, where["groups"]))
    yield kernel.test_program(where, code, blocks=2, q=q, scale=scales, x=x, name=f"{name}/{width}/endpoints")


def comparison(settings):
    from choose_order import Comparison

    where = kernel.shape(settings.get("cols", 512))
    baseline = kernel.loop()
    scheduled = None

    def schedule(listing):
        nonlocal scheduled
        raw = plain(listing)
        lifted = lift([*raw.body, raw.delay], baseline.ops)
        scheduled = solve(lifted, baseline.period, kernel.FREE, seconds=2, workers=1, hint=baseline.at)
        return listing, {"status": scheduled.status, "period": scheduled.period, "turn": scheduled.length}

    def link(listing, name):
        loop = scheduled if name == "cp-sat" else replace(plain(listing), unroll=name == "unrolled-order")
        return kernel.program(where, loop)

    return Comparison(link, lambda code: list(fixtures(where, code, "scan")), f"scan/{where['cols']}/1", schedule)


def main():
    baseline = kernel.loop()
    source = HERE / "scan.rspl"
    raw = plain(compile_rs(source, "scan-plain"))
    reordered = plain(compile_rs(source, "scan-reordered", reorder=True))
    lifted = lift([*raw.body, raw.delay], baseline.ops)
    # The known floor's schedule is a feasible starting point only after checking the emitted dataflow.
    if os.environ.get("T64_RSPL_SOLVE") == "1":
        scheduled = solve(lifted, baseline.period, kernel.FREE, seconds=4, workers=1, hint=baseline.at)
    else:
        scheduled = replace(baseline, ops=lifted)
    print(f"scan modulo schedule: {scheduled.status}, period {scheduled.period}, turn {scheduled.length}")
    variants = {"library": baseline, "rspl": raw, "rspl-reordered": reordered, "rspl-cp-sat": scheduled}
    jobs = []
    for name, loop in variants.items():
        listing = loop.part((0, 1), "bnez t3, group_loop")
        issue = simulate(parse_listing("\n".join(listing)), repeat=8).cycles
        print(f"{name}: {issue} issue cycles for 8 groups; "
              f"{sum(i.unit == 'VU' for i in parse_listing(chr(10).join(listing)))} VU/group", flush=True)
        for cols in [int(a) for a in sys.argv[1:]] or [512]:
            where = kernel.shape(cols)
            code = assemble(kernel.program(where, loop))
            print(f"{name}/{cols}: {len(code)} IMEM bytes", flush=True)
            jobs.extend(fixtures(where, code, name))
    for name, result in run(jobs).items():
        print(f"{name}: {result['us'] * 62.5:.0f} cycles, {result['us']:.3f} us, "
              f"{result['words']} words, {result['wrong']} wrong")


if __name__ == "__main__":
    main()
