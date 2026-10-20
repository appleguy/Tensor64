#!/usr/bin/env python3
"""Static safety audit of the A-P1 EBUS window routines in a built ELF (host only).

Checks per ebus_* routine: 32-byte aligned (task needs >= 16), <= 512 B, no stack/frame/global-pointer base
register, no call/jump-and-link/cache/syscall/trap, every load/store base register is one of the routine's
address registers, parameter loads (a0) all before the first MI_MODE write, result stores (a0) all after the
last MI_MODE read, and no VR4300 I-cache index overlap with run_window (the only code between the last dry
call and the real call).  Writes JSON and the objdump excerpt.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TC = "/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-"
FORBIDDEN = re.compile(r"^(jal|jalr|bal|bgezal|bltzal|cache|syscall|break|t[a-z]+i?|eret|mtc0|ll|sc|lld|scd)$")
MEM = re.compile(r"^(l[bhwd]u?|s[bhwd]|ld|sd)$")
ICACHE_LINE, ICACHE_BYTES = 32, 16384


def sh(cmd):
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("elf", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--excerpt", type=Path)
    args = ap.parse_args()
    syms = {}
    for line in sh([TC + "nm", "-S", "--defined-only", str(args.elf)]).splitlines():
        p = line.split()
        if len(p) == 4 and p[3] in ("run_window",) or (len(p) == 4 and p[3].startswith("ebus_")):
            syms[p[3]] = (int(p[0], 16), int(p[1], 16))
    dis = sh([TC + "objdump", "-d", "-M", "no-aliases", str(args.elf)]) if False else sh([TC + "objdump", "-d", str(args.elf)])
    routines = {}
    cur = None
    for line in dis.splitlines():
        m = re.match(r"^([0-9a-f]+) <(\w+)>:", line)
        if m:
            cur = m.group(2) if m.group(2) in syms else None
            if cur:
                routines[cur] = []
            continue
        m = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)$", line)
        if m and cur:
            routines[cur].append((int(m.group(1), 16), m.group(3), m.group(4).split("#")[0].strip()))
    results, problems, excerpt = {}, [], []
    for name, ins in routines.items():
        if not name.startswith("ebus_"):
            continue
        addr, size = syms[name]
        errs = []
        if addr % 32:
            errs.append("not 32-byte aligned")
        if size > 512:
            errs.append("larger than 512 B")
        first_mi = last_mi_read = None
        a0_loads, a0_stores, mem_bases = [], [], set()
        for i, (pc, op, ops) in enumerate(ins):
            if FORBIDDEN.match(op) and op not in ("tr",):
                if op not in ("xor", "addu", "addiu", "andi", "subu"):
                    errs.append(f"forbidden op {op} at {pc:x}")
            for reg in ("sp", "fp", "gp", "s8"):
                if re.search(r"\b" + reg + r"\b", ops):
                    errs.append(f"{reg} used at {pc:x}")
            if MEM.match(op):
                mm = re.search(r"\((\w+)\)", ops)
                base = mm.group(1) if mm else "?"
                mem_bases.add(base)
                if base == "t7" and op.startswith("s") and first_mi is None:
                    first_mi = i
                if base == "t7" and op.startswith("l"):
                    last_mi_read = i
                if base == "a0":
                    (a0_loads if op.startswith("l") else a0_stores).append(i)
        if first_mi is None or last_mi_read is None:
            errs.append("MI_MODE writes/reads not found")
        else:
            if any(i > first_mi for i in a0_loads):
                errs.append("a0 parameter load after EBUS set")
            if any(i < last_mi_read for i in a0_stores):
                errs.append("a0 result store before the final MI_MODE readback")
        if mem_bases - {"a0", "t7", "t0", "v0"}:
            errs.append(f"unexpected memory base registers {sorted(mem_bases)}")
        results[name] = {"addr": f"{addr:08x}", "size": size, "align32": addr % 32 == 0, "mem_bases": sorted(mem_bases),
                         "icache_lines": [(addr % ICACHE_BYTES) // ICACHE_LINE, ((addr + size - 1) % ICACHE_BYTES) // ICACHE_LINE],
                         "errors": errs}
        problems += [f"{name}: {e}" for e in errs]
        excerpt.append(f"== {name} @ {addr:08x} size {size} bytes, mem bases {sorted(mem_bases)}")
        excerpt += [f"  {pc:08x}  {op:6s} {ops}" for pc, op, ops in ins if op != "nop" or True]
    rw = syms.get("run_window")
    if rw:
        lo, hi = (rw[0] % ICACHE_BYTES) // ICACHE_LINE, ((rw[0] + rw[1] - 1) % ICACHE_BYTES) // ICACHE_LINE
        for name, r in results.items():
            a, b = r["icache_lines"]
            if not (b < lo or a > hi):
                problems.append(f"{name}: I-cache index overlap with run_window lines {lo}-{hi}")
        results["run_window"] = {"addr": f"{rw[0]:08x}", "size": rw[1], "icache_lines": [lo, hi]}
    else:
        problems.append("run_window symbol not found (inlined?)")
    out = {"schema": "t64_ebus_window_audit_v1", "routines": results, "problems": problems, "ok": not problems}
    text = json.dumps(out, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    if args.excerpt:
        args.excerpt.write_text("\n".join(excerpt) + "\n")
    print(text if not args.output else f"audit ok={out['ok']} problems={problems}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
