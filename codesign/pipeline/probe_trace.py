"""HOST: bounded source trace for the unchanged INT4 multi-position probe.

Only this source's one-word pseudos and scalar subset are supported. VU values
are opaque. Unknown scalar load values propagate, and a branch on one fails.
This is not an ELF decoder or a vector correctness oracle. Freeze the source
digest with predictions and verify the capture's ROM/source binding separately.
"""
from dataclasses import replace
import re

from .rsp import RSPInstruction
from codesign.event_sim.rsp_pipe import parse_listing, VLOAD, VSTORE


def expand_probe(text):
    macros, lines, labels = {}, [], {}
    recording = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("/*", "*")):
            continue
        if line.startswith(".macro "):
            recording = line.split()[1]
            macros[recording] = []
        elif line == ".endm":
            recording = None
        elif recording is not None:
            macros[recording].append(line)
        else:
            lines.append(line)

    def expand(lines, depth=0):
        if depth > 8:
            raise ValueError("recursive macro")
        out = []
        for line in lines:
            out.extend(expand(macros[line], depth+1) if line in macros else [line])
        return out

    program = []
    for line in expand(lines):
        if line == ".data":
            break
        if line.endswith(":"):
            labels[line[:-1]] = len(program)
        elif line.startswith("."):
            if line.startswith(".align "):
                alignment = 1 << int(line.split()[1])
                if alignment not in {4, 8, 16}:
                    raise ValueError("unsupported text alignment")
                while len(program)*4 % alignment:
                    program.append(parse_listing("nop")[0])
            elif not line.startswith((".set ", ".text", ".globl ")):
                raise ValueError("unsupported source directive: " + line)
        else:
            program.append(parse_listing(line)[0])
    return tuple(program), labels


def probe_trace(text, *, positions, repeats, reuse, max_instructions=1_000_000):
    if positions not in {1, 2, 4, 8} or type(repeats) is not int or repeats < 1 or reuse not in {0, 1}:
        raise ValueError("invalid probe shape")
    params = {0xf00: positions, 0xf04: repeats, 0xf08: reuse}
    return scalar_trace(text, params=params, max_instructions=max_instructions)


def stopwatch_trace(text, *, tiles, max_instructions=1_000_000):
    if type(tiles) is not int or tiles < 1:
        raise ValueError("tiles must be positive")
    return scalar_trace(text, params={0x180: tiles}, max_instructions=max_instructions)


def scalar_trace(text, *, params, max_instructions):
    program, labels = expand_probe(text)
    regs = {"zero": 0}
    pc = labels["_start"]
    pending = None
    target_entry = False
    result = []
    number = lambda s: int(s, 0)
    signed = lambda n: n if n < 0x80000000 else n-0x100000000

    def read(name):
        return regs.get(name)

    def address(op):
        if op.op in VLOAD | VSTORE:
            return None if read(op.operands[3]) is None else (number(op.operands[2]) + read(op.operands[3])) & 4095
        match = re.fullmatch(r"(-?(?:0x[0-9a-fA-F]+|\d+))\((\w+)\)", op.operands[-1])
        if not match:
            raise ValueError("unsupported memory operand")
        base = read(match[2])
        return None if base is None else (base+number(match[1])) & 4095

    while 0 <= pc < len(program):
        if len(result) >= max_instructions:
            raise ValueError("trace safety limit")
        op = program[pc]
        args, name = op.operands, op.op
        addr, width, taken, target = None, 0, False, None
        old_pending = pending
        pending = None
        if name in VLOAD | VSTORE | {"lw", "lhu"}:
            addr = address(op)
            width = 16 if name in {"lqv", "sqv"} else (4 if name == "lw" else 2)
            if name in {"lw", "lhu"}:
                regs[args[0]] = params.get(addr)
        elif name in {"li", "lui"}:
            value = number(args[1])
            if not -32768 <= value <= 65535:
                raise ValueError("multiword li pseudo requires assembled listing")
            regs[args[0]] = (value << 16 if name == "lui" else value) & 0xffffffff
        elif name in {"sll", "srl", "sra", "addiu", "addu", "andi", "slti"}:
            dest = args[0]
            left = read(args[1]) if len(args) == 3 else read(dest)
            right = read(args[-1]) if name == "addu" else number(args[-1])
            value = None
            if left is not None and right is not None:
                if name == "sll": value = left << right
                elif name == "srl": value = left >> right
                elif name == "sra": value = signed(left) >> right
                elif name in {"addiu", "addu"}: value = left+right
                elif name == "andi": value = left & right
                elif name == "slti": value = int(signed(left) < right)
            regs[dest] = None if value is None else value & 0xffffffff
        elif op.branch:
            if old_pending is not None:
                raise ValueError("branch in delay slot")
            target = labels[args[-1]]
            if name == "b": taken = True
            elif name in {"beqz", "bnez"}:
                value = read(args[0])
                if value is None: raise ValueError("branch depends on unknown scalar load")
                taken = (value == 0) if name == "beqz" else (value != 0)
            elif name == "bne":
                left, right = read(args[0]), read(args[1])
                if left is None or right is None: raise ValueError("unknown branch operand")
                taken = left != right
            else:
                raise ValueError("unsupported probe branch")
            pending = target if taken else pc+2
        elif not (name.startswith("v") or name in {"mtc2", "ctc2", "nop", "break"}):
            raise ValueError("unsupported trace instruction: " + name)
        result.append(RSPInstruction(op, pc*4, addr, width, taken, target_entry))
        target_entry = False
        regs["zero"] = 0
        if name == "break":
            return tuple(result)
        if old_pending is not None:
            pc = old_pending
            target_entry = result[-2].taken
        else:
            pc += 1
    raise ValueError("probe did not reach BREAK")
