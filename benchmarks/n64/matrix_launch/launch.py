"""Q8 band, whole scales. One image for all columns, positions and block counts."""

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "codesign/kernels"))
import q8_band


def command(weights, x, y, rows, groups, positions):
    """Three physical RDRAM pointers. Each group has 32 columns; pad in the packer."""
    if min(rows, groups, positions) <= 0 or any(p % 16 for p in (weights, x, y)):
        raise ValueError("positive dimensions, aligned addresses, positive positions")
    q = (groups + 3) // 4
    return struct.pack(">8I", weights, x, y, (rows + 63) // 64, q, positions, 272 * q, 0)


def batches(positions):
    while positions > 0:
        n = min(3, positions)
        yield n
        positions -= n


def kernel():
    donor = q8_band.source(512, whole=True)
    # Inline the donor's dot instructions with rotating sources, four groups per
    # iteration. 144 memory slots; 128 multiplies + 8 extracts. A scale load can
    # occupy the SU slot as soon as its old weight source is dead.
    dots = donor.split("dots:\n")[1].split("    jr ra")[0].splitlines()
    scalar = []
    alu = []
    for i, op in enumerate([s for s in dots if "vmudh" in s or "vmadh" in s]):
        if i % 8 == 0:
            scalar.append(f"lqv $v{i // 8 % 4:02}, 0, {2 * i - 256}, s6")
        scalar.append(f"lpv $v{4 + i % 16:02}, 0, {i * 8 - 512}, t1")
        alu.append(f"{op.split()[0]} $v30, $v{4 + i % 16:02}, $v{i // 8 % 4:02}.e{i % 8}")
        if i % 32 == 31:
            alu.extend(
                [
                    f"vsar $v{21 + 2 * (i // 32):02}, COP2_ACC_HI",
                    f"vsar $v{22 + 2 * (i // 32):02}, COP2_ACC_MD",
                ]
            )
    assert (len(scalar), len(alu)) == (144, 136)
    scale = donor.split("    lqv $v00, 0, 0, a0\n")[1].split("    lqv $v00, 0, 0, a0")[0]
    loads, *fold = scale.strip().split("vmudl", 1)
    scalar += ["lqv $v00, 0, 0, s6"] + [s.strip() for s in loads.strip().splitlines()]
    scalar += ["addiu t4, t4, -1"]
    # Pairs are SU then VU. The last four LPV uses are at distance >=4.
    paired = ["    " + s + ("\n    " + alu[i - 14] if i >= 14 else "") for i, s in enumerate(scalar)]
    assert len(paired) == 150
    paired.insert(9, "warm:")
    mul = ("vmudl" + fold[0]).strip().splitlines()

    # Leave the early-exit cases (more positions or a strip boundary) a
    # separate suffix. In steady state retire this bank and launch the tile
    # after next under the same multiply chain. Wait for both DMA slots.
    def pair(s, v):
        if s:
            paired.append("    " + s)
        paired.append("    " + v.strip())

    assert len(mul) == 26
    for su, vu in zip(
        ["lqv $v13, 0, 0, s3", "lqv $v14, 0, 16, s3", "sltiu v1, s5, 2", "or v1, v1, t4"], mul
    ):
        pair(su, vu)
    paired.extend(
        [
            "    bnez v1, boundary",
            "    addiu s6, s6, 272",
            "available:",
            "    mfc0 t9, COP0_DMA_BUSY",
            "    addiu t5, t0, -1024",
            "    addu v0, s0, t2",
            "    bnez t9, available",
            "    addu v1, v0, t3",
        ]
    )
    schedule = [
        "mtc0 t5, COP0_DMA_SPADDR",
        "mtc0 v0, COP0_DMA_RAMADDR",
        "move s0, v0",
        "move t4, k0",
        "mtc0 t6, COP0_DMA_READ",
        "move s6, a3",
        "addiu s5, s5, -1",
        "mtc0 t0, COP0_DMA_SPADDR",
        "mtc0 v1, COP0_DMA_RAMADDR",
        "xori t0, t0, 0xc40",
        "addiu t1, t0, -512",
        "mtc0 t7, COP0_DMA_READ",
        "move t5, s3",
        "addiu s3, s3, 256",
        "subu s3, s3, a0",
        "addiu s3, s3, 32",
    ]
    for i, vu in enumerate(mul[4:]):
        pair(schedule[i] if i < len(schedule) else "", vu)
    # Fill VSAR->VADD and VADD->SQV gaps with the next dot's leading loads.
    for i in range(9):
        paired.append("    " + scalar[i])
        if i == 4:
            paired.append("    vaddc $v24, $v22, $v14")
        if i == 5:
            paired.append("    vadd $v20, $v21, $v13")
    paired.extend(["    sqv $v24, 0, 16, t5", "    b warm", "    sqv $v20, 0, 0, t5", "boundary:"])
    paired.extend("    " + line.strip() for line in mul[4:])
    return (
        Path(__file__)
        .with_name("launch.S.in")
        .read_text()
        .replace("    /* DOT AND FOLD */", "\n".join(paired))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("rows", "groups", "positions"):
        parser.add_argument(field, type=int)
    parser.add_argument(
        "--command",
        nargs=3,
        type=lambda v: int(v, 0),
        metavar=("W", "X", "Y"),
        help="emit the binary command for these physical RDRAM addresses",
    )
    args = parser.parse_args()
    head = command(*(args.command or (0, 0, 0)), args.rows, args.groups, args.positions)
    if args.command:
        sys.stdout.buffer.write(head)
    else:
        print(kernel())
