"""Validate strict accumulator barriers on RSPL's expanded, unreordered listing."""
from collections import deque
from dataclasses import dataclass
import re


START = {"vmulf", "vmulu", "vmulq", "vmudl", "vmudm", "vmudn", "vmudh"}
USE = {"vmacf", "vmacu", "vmacq", "vmadl", "vmadm", "vmadn", "vmadh",
       "vrndp", "vrndn", "vsar", "vsaw"}
LOW = {"vabs", "vadd", "vaddc", "vsub", "vsubc", "vand", "vnand", "vor", "vnor",
       "vxor", "vnxor", "veq", "vne", "vlt", "vge", "vcl", "vch", "vcr", "vmrg",
       "vmov", "vrcp", "vrcpl", "vrcph", "vrsq", "vrsql", "vrsqh"}
READ = {"vsar", "vsaw"}
BRANCH = {"b", "j", "jr", "jal", "jalr", "bal", "beq", "bne", "beqz", "bnez",
          "bgtz", "bltz", "bgez", "blez", "bgezal", "bltzal"}
FUNCTION = re.compile(r"^([\w.]+):\s*## Regs:")
SOURCE = re.compile(r"## L:(\d+)\s*\|[^|]*\|\s*(.*?)(?: ##|$)")
STRICT = re.compile(r'^\s*@Barrier\("([^"]+)"(?:\s*,\s*strict)?\)\s*')


@dataclass
class Instruction:
    op: str
    operand: str
    origin: str
    tags: set


def _chains(function, instructions, labels):
    if not instructions:
        return
    # Follow the original branches (after their delay slots). Track the low
    # word separately: VMADH preserves it, and VAND only overwrites that word.
    frontier = deque([0])
    incoming = {0: (set(), set())}
    parents = {}
    while frontier:
        i = frontier.popleft()
        inst = instructions[i]
        high, low = incoming[i]
        if inst.op in USE:
            deps = parents.setdefault(i, set())
            if inst.op in READ:
                deps.update(low if inst.operand.lower() in {"cop2_acc_lo", "10", "0xa"} else high)
            else:
                deps.update(high)
                if inst.op != "vmadh":
                    deps.update(low)
        if inst.op in START | (USE - READ):
            high = {i}
        if inst.op in START | LOW | (USE - READ - {"vmadh"}):
            low = {i}
        jumps = [i + 1]
        if inst.op == "break":
            jumps = []
        elif i and instructions[i - 1].op in BRANCH:
            branch = instructions[i - 1]
            if branch.op in {"b", "j", "jr"}:
                jumps = []
            if branch.operand in labels:
                jumps.append(labels[branch.operand])
        for successor in jumps:
            if successor >= len(instructions):
                continue
            old = incoming.get(successor)
            new = (old[0] | high, old[1] | low) if old else (high, low)
            if new != old:
                incoming[successor] = new
                frontier.append(successor)

    # At a control-flow join every possible producer must share the same
    # barrier with its consumers. Check the full chain, not just each edge.
    neighbours = {}
    for reader, writers in parents.items():
        neighbours.setdefault(reader, set()).update(writers)
        for writer in writers:
            neighbours.setdefault(writer, set()).add(reader)
    seen = set()
    for i in sorted(parents):
        if i in seen:
            continue
        connected, common = [i], set(instructions[i].tags)
        origin = instructions[i].origin
        while connected:
            idx = connected.pop()
            if idx in seen:
                continue
            seen.add(idx)
            inst = instructions[idx]
            common.intersection_update(inst.tags)
            if not common:
                raise ValueError(f"{function}, {origin}: accumulator chain needs one shared strict @Barrier"
                                 + (f" with {inst.origin}" if origin != inst.origin else " on every use"))
            connected.extend(sorted(neighbours[idx] - seen))


def check(listing):
    """Fail before reordering if a multiply/accumulate chain has no common tag.

    The compiler emits line origins (including expanded macros and asm_op)
    and a barrier mask. A mask alone also accepts directional annotations.
    """
    function = "<entry>"
    instructions, labels = [], {}
    for line in listing.splitlines():
        if header := FUNCTION.match(line):
            _chains(function, instructions, labels)
            function, instructions, labels = header[1], [], {}
            continue
        code = line.split("##", 1)[0].strip()
        if not code:
            continue
        if code.endswith(":"):
            labels[code[:-1]] = len(instructions)
            continue
        op = code.split()[0]
        if op in {".word", ".long", ".incbin", ".include", "#include"}:
            raise ValueError(f"{function}: cannot check accumulator barriers in opaque code: {code}")
        if op.startswith("."):
            continue
        origin = SOURCE.search(line)
        tags = set()
        source = origin[2] if origin and " ## Barrier: 0x" in line else ""
        while match := STRICT.match(source):
            tags.add(match[1])
            source = source[match.end():]
        where = f"RSPL line {origin[1] if origin else '?'} ({op})"
        operand = code.split()[-1].rsplit(",", 1)[-1]
        instructions.append(Instruction(op, operand, where, tags))
    _chains(function, instructions, labels)
