#!/usr/bin/env python3
"""Static VR4300 rev1.x multiply-erratum hazard scan for MIPS ELFs.

Checks the disassembly for:
  * adjacent multiply ops in linear code order (mul immediately followed by mul)
  * multiplies in branch/jump delay slots whose next dynamically executed
    instruction (branch target and/or fall-through) is a multiply op
Reports all counts and detail rows.
"""
import re
import subprocess
import sys

MUL_OPS = {"mul.s", "mul.d", "mult", "multu", "dmult", "dmultu"}
BRANCH_OPS = {
    "b", "bal", "beq", "bne", "beqz", "bnez", "blez", "bgtz", "bltz",
    "bgez", "bltzal", "bgezal", "beql", "bnel", "blezl", "bgtzl",
    "bltzl", "bgezl", "bltzall", "bgezall",
    "j", "jal", "jr", "jalr",
    "bc1f", "bc1t", "bc1fl", "bc1tl", "bc2f", "bc2t", "bc2fl", "bc2tl",
}
UNCOND_OPS = {"b", "bal", "j", "jal"}
INDIRECT_OPS = {"jr", "jalr"}
INSN_RE = re.compile(
    r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)$")
TARGET_RE = re.compile(r"(?:0x)?([0-9a-f]{8})\b")


def disasm(elf, objdump):
    out = subprocess.check_output([objdump, "-d", elf], text=True)
    sections = []
    cur = []
    sec_name = None
    for line in out.splitlines():
        m = re.match(r"Disassembly of section ([^:]+):", line)
        if m:
            if cur:
                sections.append((sec_name, cur))
            sec_name = m.group(1)
            cur = []
            continue
        m = INSN_RE.match(line)
        if m:
            addr = int(m.group(1), 16)
            op = m.group(3)
            ops = m.group(4).strip()
            cur.append((addr, op, ops))
    if cur:
        sections.append((sec_name, cur))
    return sections


def target_of(op, ops):
    # objdump prints branch targets as 8-hex-digit addresses, usually bare
    m = TARGET_RE.search(ops)
    if m:
        return int(m.group(1), 16)
    return None


def scan(elf, objdump):
    sections = disasm(elf, objdump)
    insns = 0
    muls = 0
    adjacent = []
    delay_muls = []
    for sec_name, seq in sections:
        addr_set = {a: i for i, (a, op, ops) in enumerate(seq)}
        for i, (addr, op, ops) in enumerate(seq):
            insns += 1
            if op in MUL_OPS:
                muls += 1
            # linear adjacent multiply pair
            if op in MUL_OPS and i + 1 < len(seq):
                na, nop, nops = seq[i + 1]
                if na == addr + 4 and nop in MUL_OPS:
                    adjacent.append((sec_name, addr, op, na, nop))
        for i, (addr, op, ops) in enumerate(seq):
            if op not in BRANCH_OPS:
                continue
            # delay slot is next instruction in same section
            if i + 1 >= len(seq):
                continue
            da, dop, dops = seq[i + 1]
            if da != addr + 4 or dop not in MUL_OPS:
                continue
            succ = []
            if op in INDIRECT_OPS:
                succ.append(("indirect", None))
            else:
                tgt = target_of(op, ops)
                # For unconditional branch/jump only target executes next.
                # For conditional branches both target and fall-through can
                # execute next; include both (fall-through is addr+8).
                if tgt is not None:
                    succ.append(("target", tgt))
                if op not in UNCOND_OPS:
                    succ.append(("fallthrough", addr + 8))
            delay_muls.append({
                "section": sec_name,
                "branch_addr": addr,
                "branch_op": op,
                "branch_ops": ops,
                "mul_addr": da,
                "mul_op": dop,
                "successors": succ,
            })
    # resolve dangerous successors
    by_addr = {}
    for sec_name, seq in sections:
        for addr, op, ops in seq:
            by_addr[addr] = op
    dangerous = []
    unknown = []
    for dm in delay_muls:
        bad = False
        for kind, taddr in dm["successors"]:
            if kind == "indirect":
                unknown.append(dm)
                continue
            nop = by_addr.get(taddr)
            dm[f"{kind}_op"] = nop
            if nop in MUL_OPS:
                bad = True
                dm[f"{kind}_dangerous"] = True
        if bad:
            dangerous.append(dm)
    return {
        "elf": elf,
        "sections": [(n, len(s)) for n, s in sections],
        "insns": insns,
        "mul_ops": muls,
        "adjacent_runs": len(adjacent),
        "adjacent_detail": adjacent,
        "delay_slot_mul_cases": len(delay_muls),
        "dangerous_successors": len(dangerous),
        "dangerous_detail": dangerous,
        "unknown_successors": len(unknown),
        "delay_muls": delay_muls,
    }


def main():
    objdump = sys.argv[1]
    for elf in sys.argv[2:]:
        r = scan(elf, objdump)
        print(f"ELF {elf}")
        print(f"insns {r['insns']} mul_ops {r['mul_ops']} "
              f"adjacent_runs {r['adjacent_runs']} "
              f"delay_slot_mul_cases {r['delay_slot_mul_cases']} "
              f"dangerous_successors {r['dangerous_successors']} "
              f"unknown_indirect {r['unknown_successors']}")
        for d in r["adjacent_detail"]:
            print("  ADJ", d)
        for d in r["dangerous_detail"]:
            print("  DANGER", d)
        for d in r["delay_muls"]:
            print("  DSMUL", d)


if __name__ == "__main__":
    main()
