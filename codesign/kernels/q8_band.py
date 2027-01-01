"""Sum 64 rows of 8-bit weights on the RSP for any multiple of 128 inputs, up to 768.

Weights come in strips of 256 inputs, each strip as 8 tiles of 8 rows: 2,048 weight
bytes (32 inputs x 8 rows, group after group) and 64 half-float scales. That is the
V6 program, benchmarks/n64/tinybrain_packed_kernels/value_rsp.S, unchanged but for its
count. A last strip of 128 inputs has tiles of 1,024 weight bytes and 32 scales; its
tile loop is made here from the same instructions with the second half left out.

With half-float scales the program decodes only 2^-12 up to 2^-7. With whole=True the
scales are stored ready to use, as big-endian unsigned scale x 2^22: no decode, the whole
16-bit range, same result bits. A matrix with a scale of 2^-6 or more needs a smaller power.
"""
from __future__ import annotations

from pathlib import Path
import re
import struct

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/n64/tinybrain_packed_kernels/value_rsp.S"
ROWS, INPUTS, ALPHA, CONFIG = 64, 0x3b5940, 0xf90, 0xfc0
WEIGHTS, RESULT = 0x83f80, 0x562f10


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one {old!r} in {SOURCE.name}, found {text.count(old)}")
    return text.replace(old, new)


def check(columns):
    if columns % 128 or not 256 <= columns <= 768:
        raise ValueError("inputs must be a multiple of 128 from 256 to 768")


def no_decode(text):
    """Load each scale vector straight into the register its product reads."""
    lines, out, at = text.split("\n"), [], 0
    while at < len(lines):
        load = re.fullmatch(r"    lqv \$v01, 0, (0|64), t0", lines[at])
        if load:
            at = next(k for k in range(at, len(lines)) if re.match(r"    vmudl .*\$v00\.e[04]$", lines[k]))
            for k in range(4):
                register = re.search(r", (\$v\d+),", lines[at + k])[1]
                out.append(f"    lqv {register}, 0, {int(load[1]) + 16 * k}, t0")
        else:
            out.append(lines[at])
            at += 1
    return "\n".join(out)


def source(columns, whole=False):
    text = with_tail(columns)
    return no_decode(text) if whole else text


def with_tail(columns):
    check(columns)
    strips, tail = columns // 256, columns % 256 // 128
    text = "#include <rsp.inc>\n" + SOURCE.read_text().split("\n", 1)[1]
    text = once(text, "addiu s5, zero, 24", f"addiu s5, zero, {8 * (strips + tail)}")
    text = once(text, "addiu t9, zero, 1535", f"addiu t9, zero, {2 * columns - 1}")
    if not tail:
        return text
    first = text[text.index("    lqv $v00, 0, 0, a0\n"):]
    first = first[:first.index("    vsar $v22, COP2_ACC_MD\n")]
    loop = f"""tail:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, tail
    nop
    addiu t0, zero, 0x800
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 63
    mtc0 t9, COP0_DMA_READ
    jal dots
    addiu t1, zero, 0x200
    vor $v21, $v13, $v13
    vor $v22, $v14, $v14
    vor $v23, $v15, $v15
    vor $v24, $v16, $v16
    vor $v25, $v17, $v17
    vor $v26, $v18, $v18
    vor $v27, $v19, $v19
    vor $v28, $v20, $v20
    addiu s5, s5, -1
tail_loaded:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, tail_loaded
    addiu t0, zero, 0x800
    beqz s5, 2f
    addiu s0, s0, 64
    mtc0 zero, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1023
    mtc0 t9, COP0_DMA_READ
    addiu s0, s0, 1024
2:
{first}    vsar $v22, COP2_ACC_MD
    lqv $v01, 0, 0, s3
    lqv $v07, 0, 16, s3
    addiu s6, s6, -256
    vaddc $v24, $v22, $v07
    vadd $v08, $v21, $v01
    sqv $v24, 0, 16, s3
    sqv $v08, 0, 0, s3
    bnez s5, tail
    addiu s3, s3, 32
    b words
    addiu t2, zero, 0xf80
"""
    # After the last whole strip eight tiles remain, and they are half tiles.
    text = once(text, "    b tile\n    addiu a0, a0, 16\n",
                "    addiu t0, zero, 8\n    bne s5, t0, tile\n    addiu a0, a0, 16\n" + loop)
    return text


def real(half):
    return (half & 1023 | 1024) * 2. ** ((half >> 10) - 25)


def pack(weights, scales, columns, whole=False, power=22):
    """weights[row][column] and scales[row][column // 32] (half-float bits) in the program's order.

    Whole-number scales are scale x 2^power. With power=21 the program's result is half as large."""
    check(columns)
    out = bytearray()
    for start in range(0, columns, 256):
        groups = range(start // 32, min(start + 256, columns) // 32)
        for top in range(0, ROWS, 8):
            rows = range(top, top + 8)
            for group in groups:
                for column in range(32 * group, 32 * group + 32):
                    out += struct.pack(">8b", *(weights[row][column] for row in rows))
            for group in groups:
                bits = [scales[row][group] for row in rows]
                out += struct.pack(">8H", *(round(real(x) * 2**power) for x in bits)) if whole else struct.pack("<8H", *bits)
    return bytes(out)


def reference(weights, scales, inputs, alpha, columns):
    """Row sums in double precision: products x input scale x weight scale."""
    return [sum(sum(row[32 * g + c] * inputs[32 * g + c] for c in range(32)) * alpha[g] * real(scale[g])
                for g in range(columns // 32)) for row, scale in zip(weights, scales)]


def program(name, code, constants, weights, inputs, alpha, output):
    """One launch. constants is the program's own table at 0xfe0; output the expected 256 result bytes."""
    dmem = bytearray(4096)
    struct.pack_into(f">{len(alpha)}H", dmem, ALPHA, *alpha)
    struct.pack_into(">3I", dmem, CONFIG, WEIGHTS, INPUTS, RESULT)
    dmem[0xfe0:0xff0] = constants
    from event_run import Program
    return Program(name, code, bytes(dmem), inputs=[(WEIGHTS, weights), (INPUTS, struct.pack(f">{len(inputs)}h", *inputs))],
                   outputs=[("rdram", RESULT, output)])
