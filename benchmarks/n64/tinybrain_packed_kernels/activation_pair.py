"""Emit the opt-in paired AP upper page. No change to activation.c or its ABI."""
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = "523318e4c9269128de85d81a4e3548ef74c34afe738a9d8023bc98418ebcc45c"
CONTROL = "9d72990f84bf2812d2b4526fa26f8b1c7945e642e461a37b4045c1bedd138b73"
SIZE = 816


def microcode():
    """Reorder the pinned donor in memory. Indices count statements including labels."""
    src = (HERE/"activation.S").read_bytes()
    if subprocess.check_output(["zhash", "-"], input=src).split()[0].decode() != SOURCE:
        raise ValueError("activation.S changed, recheck the paired schedule")
    prefix, body = src.decode().split("_start:\n")
    op = [s.strip() for s in re.sub(r"/\*.*?\*/", "", body, flags=re.S).splitlines() if s.strip()]
    if len(op) != 180 or op[34] != ".Lquant:" or op[145] != ".Lvalue:":
        raise ValueError("unexpected AP donor")
    out = []

    def put(*ids):
        out.extend(op[i] if isinstance(i, int) else i for i in ids)

    def pairs(vu, su):
        for v, s in zip(vu, su, strict=True):
            put(v, s)

    # Keep the startup VADD clearing VCO. Move useful work into branch delays.
    # factor[11] == 1024. Fold the slab shift into a byte address once.
    # max(0xc40, 0xc42+2*shift+2*exp) is the original table index,
    # including its zero sentinel. Initial VADD and slab-ending VADD
    # (affine) or VLT (value) leave zero carry into the descriptor sums.
    put(0, 1, 2, 3, 4, 8, 12, 5, 6, 9, "ori t0, zero, 0xc40", 10,
        "mtc2 t0, $v29.e0", 11, "lsv $v29, 2, 86, s2", 13, 7, *range(15, 20),
        21, "vadd $v08, $v28, $v28", 20, "vadd $v08, $v08, $v27.e4", 22, 23, 25)
    # One shared first high half in the branch delay. Finish the high plane
    # first. Three independent loads separate its last LSV from the first use.
    # The exponent, sign and upper mantissa need no low half. Both stride
    # paths do the same VU work and consume only their own eight inputs.
    put(26, 27, "lsv $v00, 0, 0, a0")
    for stride in (4, 8):
        if stride == 8:
            put(32)
        for i in range(1, 8):
            put(f"lsv $v00, {2*i}, {stride*i}, a0")
        lo = [f"lsv $v01, {2*i}, {stride*i+2}, a0" for i in range(8)]
        put(*lo[:3])
        pairs(range(35, 38), lo[3:6])
        put(lo[6], "vmudl $v04, $v02, $v29.e1", lo[7])
        if stride == 4:
            put(30)
        put(39)  # branch delay for stride 4, fallthrough for stride 8

    # Store index addresses as soon as v04 is ready. The store and scalar
    # loads don't touch the accumulator. Complete both VSARs before any
    # affine threshold work. Use a common first table load in the delay.
    put(34, "vadd $v04, $v04, $v08.e2", 40, 45,
        "vge $v04, $v04, $v29.e0", 46, 47, 48, 49, 50, 51, 53, 52, *range(54, 62), 66)
    # Affine path. VCC and VCO producer/consumer order remains unchanged.
    pairs([63,64,65,72,73,68,69], [67,70,71,74,76,79,80])
    put(75,77,78,*range(81,92))
    # a0 equals s0 only on the first half. Neither pointer moves until
    # the block has consumed all 16 values, including both Q4 parities.
    put("bne a0, s0, .Lfinish16", 96, 94, 95, "nop", 97, 98)
    put(*range(99, 127))
    # The sums trailer is read only once all the slab's FP32 inputs retired.
    put(*range(127, 134), *range(135, 142), 134, 143, 144)

    # Value path. Neither pointer increment is involved in the reciprocal
    # product. Keep CFC2 after the comparison and read all 96 repair masks.
    put(145, *range(147, 154), 154, 166, 167, *range(155, 163), 164, 163, 165)
    put(169, 168, *range(170, 179), ".balign 16")
    return prefix + "_start:\n" + "".join(("" if s.endswith(":") else "    ") + s + "\n" for s in out)


if __name__ == "__main__":
    print(microcode(), end="")
