#!/usr/bin/env python3
"""Insert a nop after any VR4300 multiply immediately followed by another
multiply in GCC assembly output.

GCC's -mno-fix4300 removes the workaround nops; the rev 1.x VR4300 erratum can
then corrupt the second multiply when the first multiply has a zero/Inf/NaN
source operand. Inserting a nop only at actual adjacent pairs preserves the
normal scheduler's placement and costs only the pairs that need it.
"""
from __future__ import annotations

import re
import sys

MUL_RE = re.compile(r"^(mul\.s|mul\.d|multu?|dmultu?)$")


def opcode(line: str) -> str | None:
    text = line.strip()
    if not text or text.startswith(".") or text.startswith("#") or text.endswith(":"):
        return None
    match = re.match(r"^([A-Za-z][A-Za-z0-9._]*)\b", text)
    return match.group(1) if match else None


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: life_mul_fix_asm.py INPUT.s OUTPUT.s", file=sys.stderr)
        return 2
    source, target = sys.argv[1], sys.argv[2]
    with open(source, encoding="utf-8") as handle:
        lines = handle.readlines()
    insns = [(index, opcode(line)) for index, line in enumerate(lines)]
    insns = [(index, name) for index, name in insns if name is not None]
    insert_after = set()
    for (first_i, first_op), (_, second_op) in zip(insns, insns[1:]):
        if MUL_RE.match(first_op) and MUL_RE.match(second_op):
            insert_after.add(first_i)
    with open(target, "w", encoding="utf-8") as handle:
        for index, line in enumerate(lines):
            handle.write(line)
            if index in insert_after:
                handle.write("\tnop\n")
    print(f"life_mul_fix_asm: inserted {len(insert_after)} nop(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
