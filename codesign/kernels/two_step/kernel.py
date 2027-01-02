"""First pass of a word scan from the top two bits of 8-bit weights: layout, program, and the same arithmetic in numpy.

Any table with 32-weight groups and one scale a group (GGUF Q8_0). Rows go 16 at a time.
A group of 16 rows by 32 columns is 144 bytes: 128 of weights, then a 7-bit scale for each
row. A tile is `tile_groups` groups, a block is a row of tiles, a packet is up to 16 blocks.
The output ranks the rows; the best ones must be scored again with all eight bits.

Two rows share a 16-bit lane (as in benchmarks/n64/tinybrain_packed_kernels/top_bits.S, the
two-step scan of the 360M model), so one multiply does sixteen weights. Sixteen bytes hold
four columns of sixteen rows: the first two columns are read at the address, the other two
at the address plus one. This keeps the two rows of a lane 12 bits apart.
"""
import json
from pathlib import Path
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
LIMIT = 1337            # largest sum of |input code| in a group: 1.5 x it stays inside 11 bits
GROUP = 144


def shape(cols):
    """DMEM places for a row width."""
    if cols % 32 or not 64 <= cols <= 1024:
        raise ValueError("width must be 64 to 1,024 in steps of 32")
    groups = cols // 32
    free = 4096 - 16 - 544 - 16 - 68 * groups
    tile = next((t for t in range(min(groups, free // (2 * GROUP)), 1, -1) if groups % t == 0), 0)
    if not tile:
        raise ValueError(f"{groups} groups do not split into equal tiles that fit; pad the width")
    bias = 64 * groups
    constants = bias + -(-4 * groups // 16) * 16
    first = constants + 16
    return dict(cols=cols, groups=groups, tile=tile, tiles=groups // tile, bias=bias, constants=constants, first=first,
                second=first + tile * GROUP, scores=0xff0 - 544, flags=0xff0 - 32, command=0xff0, block=groups * GROUP)


def pack(q, scale):
    """Signed 8-bit weights (rows, cols) and 7-bit scales (rows, cols / 32) -> bytes. Rows are a multiple of 16."""
    rows, cols = q.shape
    b = ((q.astype(np.int16) >> 6) + 2).astype(np.uint8).reshape(rows // 16, 16, cols // 32, 8, 4).transpose(0, 2, 3, 1, 4)
    b = b.copy()
    b[:, :, :, 8:, 1::2] ^= 2                                   # upper rows, odd columns: two's complement
    nib = b[..., 0::2] | b[..., 1::2] << 2                      # (block, group, chunk, row, pair)
    w = np.zeros(nib.shape[:3] + (16,), np.uint8)
    for i in range(8):
        w[..., 2 * i + 1] |= nib[..., i, 0]
        w[..., 2 * i] |= nib[..., 8 + i, 0] << 4
        w[..., 2 * i + 1] |= nib[..., 8 + i, 1] << 4
        w[..., (2 * i + 2) % 16] |= nib[..., i, 1]
    s = scale.astype(np.uint8).reshape(rows // 16, 16, cols // 32).transpose(0, 2, 1)
    return np.concatenate([w.reshape(rows // 16, cols // 32, 128), s], 2).tobytes()


def scales7(scale):
    """Row factors as 7-bit whole numbers on one factor for the whole table."""
    return np.maximum(np.rint(scale / scale.max() * 127), 0).astype(np.uint8)


def encode(x):
    """Input codes: the largest whole-number coding that keeps every group inside LIMIT and 8 bits."""
    a = np.abs(x).reshape(-1, 32)
    peak = max(a.sum(1).max() / (LIMIT - 16), a.max() / 127)
    return np.zeros(len(x), np.int16) if not peak else np.rint(x / peak).astype(np.int16)


def dmem(x, where, packet, out, blocks, threshold):
    """The data memory image of one launch (the CPU writes only the four command words after the first)."""
    data = bytearray(4096)
    c = x.reshape(-1, 32).astype(np.int32)
    struct.pack_into(f">{x.size}h", data, 0, *(x * np.tile([16, 4], x.size // 2)).tolist())
    total, odd = c.sum(1), c[:, 1::2].sum(1)
    upper = -((3 * total - 4 * odd) // 2)                       # -1.5 total + 2 odd, rounded up
    for g in range(where["groups"]):
        struct.pack_into(">hh", data, where["bias"] + 4 * g, int(-24 * total[g]), int(-2 * upper[g]))
    struct.pack_into(">8H", data, where["constants"], 0x3003, 0xc00c, 2048, 1, 0x8000, 0, 0, 0)
    struct.pack_into(">IIIi", data, where["command"], packet, out, blocks, threshold)
    return bytes(data)


def scores(x, q, scale):
    """What the program writes: 16-bit scores of all rows."""
    c = x.reshape(-1, 32).astype(np.int64)
    b = (q.astype(np.int64) >> 6) + 2
    rows = len(q)
    s = np.einsum("rgc,gc->rg", b.reshape(rows, -1, 32), c)
    total, odd = c.sum(1), c[:, 1::2].sum(1)
    low = np.arange(rows) % 16 < 8
    out = np.zeros(rows, np.int64)
    lower = (16 * s - 24 * total).reshape(rows // 16, 16, -1)
    a, up = lower[:, :8], s.reshape(rows // 16, 16, -1)[:, 8:] + -((3 * total - 4 * odd) // 2) - 2 * odd
    high = up + (a >> 16)                                       # the lower row's sign borrows one
    z = scale.reshape(rows // 16, 16, -1).astype(np.int64)
    both = np.concatenate([(a * 4096 + 32768 >> 16), high], 1)
    product = both * z * 512 + 32768 >> 16
    for g in range(c.shape[0]):
        out = np.clip(out + product[:, :, g].reshape(-1), -32768, 32767)
    assert np.abs(a).max() <= 32767 and low.any()
    return out.astype(np.int16)


def body():
    """One group of 32 columns by 16 rows."""
    from modulo import Op
    ops = [Op(f"lqv {{c{k}}}, 0, {{@}}, t0", "SU", (), (f"c{k}",), ("t0", 16 * k)) for k in range(4)]
    for j in range(8):
        ops += [Op(f"lqv {{w{j}}}, 0, {{@}}, t1", "SU", (), (f"w{j}",), ("t1", 16 * j)),
                Op(f"lqv {{o{j}}}, 0, {{@}}, t6", "SU", (), (f"o{j}",), ("t6", 16 * j)),
                Op(f"lrv {{o{j}}}, 0, {{@}}, t6", "SU", (), (f"o{j}",), ("t6", 16 * j))]
        for m in range(4):
            source, column = ("w", "o")[m // 2] + str(j), 4 * j + m
            ops += [Op(f"vand {{m{column}}}, {{{source}}}, $v20.e{m % 2}", "VU", (source,), (f"m{column}",)),
                    Op(f"vmadh $v31, {{m{column}}}, {{c{column // 8}}}.e{column % 8}", "VU", (f"m{column}", f"c{column // 8}"), acc=("sum", "add"))]
    ops += [Op("llv {bias}, 0, {@}, t5", "SU", (), ("bias",), ("t5", 0)),
            Op("vmudh $v31, $v30, {bias}.e0", "VU", ("bias",), acc=("sum", "open")),
            Op("vmadh $v31, $v27, {bias}.e1", "VU", ("bias",), acc=("sum", "add")),
            Op("vsar {md}, COP2_ACC_MD", "VU", (), ("md",), acc=("sum", "read")),
            Op("vsar {hi}, COP2_ACC_HI", "VU", (), ("hi",), acc=("sum", "read")),
            Op("lpv {sa}, 0, {@}, t1", "SU", (), ("sa",), ("t1", 128)),
            Op("lpv {sb}, 0, {@}, t1", "SU", (), ("sb",), ("t1", 136)),
            Op("vmulf {lo}, {md}, $v20.e2", "VU", ("md",), ("lo",), acc=("lo", "open")),
            Op("vmulf {pa}, {lo}, {sa}", "VU", ("lo", "sa"), ("pa",), acc=("pa", "open")),
            Op("vmulf {pb}, {hi}, {sb}", "VU", ("hi", "sb"), ("pb",), acc=("pb", "open")),
            Op("vadd $v28, $v28, {pa}", "VU", ("pa",)),
            Op("vadd $v29, $v29, {pb}", "VU", ("pb",)),
            Op("addiu t0, t0, 64", "SU", advance=("t0", 64)),
            Op(f"addiu t1, t1, {GROUP}", "SU", advance=("t1", GROUP)),
            Op(f"addiu t6, t6, {GROUP}", "SU", advance=("t6", GROUP)),
            Op("addiu t5, t5, 4", "SU", advance=("t5", 4)),
            Op("addiu t3, t3, -1", "SU", advance=("t3", 1))]
    return ops


FREE = [n for n in range(32) if n not in (20, 27, 28, 29, 30, 31)]


def kept(ops, period, registers, save, seconds=300):
    """The solved loop, read from `save` while the loop body is unchanged. It does not depend on the width."""
    from modulo import Loop, solve
    text = [op.text for op in ops]
    if save.exists():
        row = json.loads(save.read_text())
        if row["text"] == text and row["period"] == period:
            return Loop(ops, period, row["at"], row["register"], row["length"], row["status"])
    got = solve(ops, period, registers, seconds)
    save.write_text(json.dumps(dict(period=period, at=got.at, register=got.register, length=got.length, status=got.status, text=text)) + "\n")
    return got


def loop():
    return kept(body(), 74, FREE, HERE / "loop.json")


def program(where, kernel):
    """Assembly source for one shape."""
    w, tile = where, where["tile"] * GROUP
    code = lambda lines: "\n".join("    " + x for x in lines)
    start = f"""    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, {tile - 1}
    mtc0 t9, COP0_DMA_READ"""
    return f"""/* Generated by codesign/kernels/two_step/kernel.py for {w['cols']} columns. Top two bits, 16 rows a block.
 * DMEM: 0x000 input codes, {w['bias']:#x} biases, {w['constants']:#x} constants, {w['first']:#x} and {w['second']:#x} tiles,
 * {w['scores']:#x} scores, {w['flags']:#x} flags, {w['command']:#x} packet, output, blocks, threshold. */
#include <rsp.inc>
.set noreorder
.text
.balign 32
.globl entry
entry:
    ctc2 zero, $0                   /* clear the carry that vadd reads */
    lw s0, {w['command']:#x}(zero)
    lw s1, {w['command'] + 4:#x}(zero)
    lw s4, {w['command'] + 8:#x}(zero)
    addiu t0, zero, {w['constants']:#x}
    lqv $v20, 0, 0, t0
    addiu t1, zero, {w['command']:#x}
    lqv $v26, 0, 0, t1
    addiu s2, zero, {w['first']:#x}
    addiu s3, zero, {w['scores']:#x}
    addiu a0, zero, {w['flags']:#x}
    vxor $v31, $v31, $v31
    vxor $v28, $v28, $v28
    vxor $v29, $v29, $v29
    nop
    vor $v30, $v31, $v20.e3
    vor $v27, $v31, $v20.e4
{start}
    move a2, s4
block:
    addiu s5, zero, {w['tiles']}
    move t0, zero
    addiu t5, zero, {w['bias']:#x}
tile:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, tile
    nop
    move t1, s2
    addiu t6, s2, 1
    xori s2, s2, {w['first'] ^ w['second']}
    addiu s5, s5, -1
    /* The next tile's transfer, unless this is the last tile of the last block. */
    addiu t8, a2, -1
    or t8, t8, s5
    beqz t8, 1f
    addiu t3, zero, {w['tile']}
    addiu s0, s0, {tile}
{start}
1:
{code(kernel.part((0,)))}
.balign 8
group_loop:
{code(kernel.part((0, 1), 'bnez t3, group_loop'))}
{code(kernel.part((1,)))}
    bnez s5, tile
    nop
    addiu a2, a2, -1
    lqv $v26, 0, {w['command'] - w['scores']}, {'s6'}
    vge $v31, $v28, $v26.e7
    sqv $v28, 0, 0, s3
    cfc2 t0, COP2_CTRL_VCC
    vge $v31, $v29, $v26.e7
    sqv $v29, 0, 16, s3
    cfc2 t1, COP2_CTRL_VCC
    vxor $v28, $v28, $v28
    andi t0, t0, 0xff
    vxor $v29, $v29, $v29
    andi t1, t1, 0xff
    sll t1, t1, 8
    or t0, t0, t1
    sh t0, 0(a0)
    addiu a0, a0, 2
    bnez a2, block
    addiu s3, s3, 32
    addiu s3, zero, {w['scores']:#x}
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 543
    mtc0 t9, COP0_DMA_WRITE
last:
    mfc0 t9, COP0_DMA_BUSY
    nop
    bnez t9, last
    nop
    break
    nop
""".replace("    move a2, s4\n", f"    move a2, s4\n    addiu s6, zero, {w['scores']:#x}\n").replace(
        f"    addiu t1, zero, {w['command']:#x}\n    lqv $v26, 0, 0, t1\n", "")


def test_program(where, code, seed=1, blocks=16, q=None, scale=None, x=None, threshold=0, name=None):
    """A launch with its expected words, for event_run."""
    from event_run import Program
    r = np.random.default_rng(seed)
    rows = 16 * blocks
    if q is None:
        q = r.integers(-127, 128, (rows, where["cols"])).astype(np.int8)
        scale = r.integers(0, 128, (rows, where["groups"])).astype(np.uint8)
        x = encode(r.normal(size=where["cols"]) * np.exp(r.normal(size=where["cols"]) * .5))
    packet, out = 0x200000, 0x280000
    s = scores(x, q, scale)
    flags = np.packbits((s >= threshold).reshape(-1, 16), axis=1, bitorder="little").reshape(-1, 2)[:, ::-1]
    answer = s.astype(">i2").tobytes()
    want = [("rdram", out, answer), ("rdram", out + 512, flags.tobytes())] if blocks % 2 == 0 else [("rdram", out, answer)]
    return Program(name or f"two-step {rows}x{where['cols']} seed {seed}", code, dmem(x, where, packet, out, blocks, threshold),
                   inputs=[(packet, pack(q, scale))], outputs=want)


if __name__ == "__main__":
    import record
    import event_run
    sys.path.insert(0, str(HERE.parents[2]))
    from codesign.event_sim.rsp_pipe import parse_listing, simulate
    kernel = loop()
    lines = kernel.part((0, 1), "bnez t3, group_loop")
    print("loop", kernel.status, "period", kernel.period, "one turn", kernel.length, "registers", len(set(kernel.register.values())),
          "issue model, 8 turns", simulate(parse_listing("\n".join(lines)), repeat=8).cycles)
    jobs = []
    for cols in [int(a) for a in sys.argv[1:]] or [512]:
        where = shape(cols)
        source = program(where, kernel)
        code = record.assemble(source)
        print(cols, where, "instruction bytes", len(code))
        jobs += [test_program(where, code, seed, blocks) for seed, blocks in ((1, 16), (2, 16), (3, 2))]
    for name, row in event_run.run(jobs).items():
        print(name, f"{row['us']:.2f} us", f"{row['us'] * 62.5:.0f} RSP cycles", row["words"], "words, wrong", row["wrong"])
