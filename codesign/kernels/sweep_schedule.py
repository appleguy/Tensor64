"""Schedule captured RSP instructions without changing IMEM layout or encodings.

The sweep searches each supported basic block independently. The event replay
decides which same-size images to keep. Unknown instructions, COP0 transfers
and indirect control transfers stay at their original addresses.
"""
from collections import defaultdict, deque
import json
from pathlib import Path
import struct
import sys

REGS = "zero at v0 v1 a0 a1 a2 a3 t0 t1 t2 t3 t4 t5 t6 t7 s0 s1 s2 s3 s4 s5 s6 s7 t8 t9 k0 k1 gp sp fp ra".split()
SPECIAL = dict(zip((0, 2, 3, 4, 6, 7, 32, 33, 34, 35, 36, 37, 38, 39, 42, 43),
                   "sll srl sra sllv srlv srav add addu sub subu and or xor nor slt sltu".split()))
IMMEDIATE = dict(enumerate("addi addiu slti sltiu andi ori xori lui".split(), 8))
ACCESS = {32: "lb", 33: "lh", 35: "lw", 36: "lbu", 37: "lhu", 40: "sb", 41: "sh", 43: "sw"}
VECTOR = dict(enumerate("vmulf vmulu - - vmudl vmudm vmudn vmudh vmacf vmacu - - vmadl vmadm vmadn vmadh "
                        "vadd vsub - vabs vaddc vsubc - - - - - - - vsar - - "
                        "vlt veq vne vge - - - - vand vnand vor vnor vxor vnxor".split()))
VMEM = "bv sv lv dv qv rv pv uv hv fv wv tv".split()
SCALE = (1, 2, 4, 8, 16, 16, 8, 8, 16, 16, 16, 16)


def signed(value, width):
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def raw_words(image):
    return [word for (word,) in struct.iter_unpack(">I", image)]


def branch(word, index):
    op, rs, rt = word >> 26, word >> 21 & 31, word >> 16 & 31
    if op in (2, 3):
        return ("j" if op == 2 else "jal") + f" 0x{(word & 1023)*4:03x}", word & 1023
    if op in (1, 4, 5, 6, 7):
        mnemonic = {4: "beq", 5: "bne", 6: "blez", 7: "bgtz"}.get(op)
        target = (index + 1 + signed(word & 65535, 16)) & 1023
        if op == 1 and rt in (0, 1):
            mnemonic = "bltz" if rt == 0 else "bgez"
        if not mnemonic:
            return None, target
        compare = f", {REGS[rt]}" if op in (4, 5) else ""
        return f"{mnemonic} {REGS[rs]}{compare}, 0x{target*4:03x}", target
    if op == 0 and word & 63 in (8, 9):
        return None, None
    return ()


def decode(word):
    op = word >> 26
    rs, rt, rd, shift, function = (word >> 21 & 31, word >> 16 & 31, word >> 11 & 31, word >> 6 & 31, word & 63)
    sr, tr, dr = (REGS[i] for i in (rs, rt, rd))
    imm = word & 65535
    if op == 0:
        if word == 0:
            return "nop"
        if function in SPECIAL:
            args = f"{dr}, {tr}, {shift}" if function in (0, 2, 3) else (
                f"{dr}, {tr}, {sr}" if function in (4, 6, 7) else f"{dr}, {sr}, {tr}")
            return f"{SPECIAL[function]} {args}"
    if op in IMMEDIATE:
        if op == 15:
            return f"lui {tr}, {imm}"
        return f"{IMMEDIATE[op]} {tr}, {sr}, {signed(imm, 16) if op < 12 else imm}"
    if op in ACCESS:
        return f"{ACCESS[op]} {tr}, {signed(imm, 16)}({sr})"
    if op in (50, 58) and rd < len(VMEM) and rd not in (8, 10, 11):
        kind = ("l" if op == 50 else "s") + VMEM[rd]
        return f"{kind} $v{rt:02}[{word >> 7 & 15}], {signed(word & 127, 7)*SCALE[rd]}({sr})"
    if op == 18:
        if rs >= 16:
            mnemonic = VECTOR.get(function, "-")
            if mnemonic == "vsar":
                return f"vsar $v{shift:02}, $v00, $v00[{rs & 15}]"
            if mnemonic != "-":
                return f"{mnemonic} $v{shift:02}, $v{rd:02}, $v{rt:02}[{rs & 15}]"
        if rs in (0, 4):
            return f"{'mfc2' if rs == 0 else 'mtc2'} {tr}, $v{rd:02}[{word >> 7 & 15}]"
        if rs in (2, 6):
            flag = ("VCO", "VCC", "VCE", "VCE")[rd & 3]
            return f"{'cfc2' if rs == 2 else 'ctc2'} {tr}, {flag}"
    return None


def basic_blocks(words, entries):
    targets = set(i // 4 for i in entries)
    branches = {}
    for index, word in enumerate(words):
        edge = branch(word, index)
        if edge:
            branches[index] = edge[0]
            if edge[1] is not None:
                targets.add(edge[1])
    start = 0
    index = 0
    while index < len(words):
        if index in targets and index > start:
            yield start, index, []
            start = index
        if index in branches:
            delay = index + 1
            # Another entry point can execute the delay-slot word directly.
            if delay < len(words) and delay not in targets and branches[index] and decode(words[delay]):
                yield start, delay + 1, [branches[index], decode(words[delay])]
            else:
                yield start, index, []
            start = delay + 1
            index = start
            continue
        if not decode(words[index]):
            yield start, index, []
            start = index + 1
        index += 1
    yield start, len(words), []


def schedule_image(words, entries, seconds):
    modules = str(Path(__file__).resolve().parent / "generate")
    if modules not in sys.path:
        sys.path.insert(0, modules)
    from straight import ares_cycles, parse, solve

    changes = []
    for start, end, tail in basic_blocks(words, entries):
        if end - start < 3:
            continue
        lines = [decode(word) for word in words[start:end-len(tail)]] + tail
        ops, _, _ = parse(lines)
        floor = max(sum(op.unit == unit for op in ops) for unit in ("SU", "VU"))
        original = ares_cycles(lines)
        if original <= floor:
            continue
        try:
            order, info = solve(lines, keep_edges=True, time_limit_s=seconds, tries=3, issue_cost=ares_cycles)
        except RuntimeError as exc:
            print(f"0x{4*start:03x}: {exc}", file=sys.stderr)
            continue
        if info["issued"] >= original:
            continue
        locations = defaultdict(deque)
        for n, line in enumerate(lines, start):
            locations[line].append(n)
        indices = [locations[line].popleft() for line in order]
        if tail and indices[-2] != end - 2:
            raise ValueError("Branch address changed")
        changes.append(dict(first=start, order=indices, issue_before=original, issue_after=info["issued"],
                            status=info["status"], bound=info["bound"]))
    return changes


def main():
    image_list, output, seconds = sys.argv[1:]
    results = {}
    for key, case in json.loads(Path(image_list).read_text()).items():
        changes = schedule_image(raw_words(bytes.fromhex(case["imem"])), case["entries"], float(seconds))
        results[key] = changes
        Path(output).write_text(json.dumps(results, indent=2) + "\n")
        print(f"{key}: {len(changes)} improved blocks", flush=True)


if __name__ == "__main__":
    main()
