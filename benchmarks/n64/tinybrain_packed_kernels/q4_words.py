"""Opt-in Q4S signed-word returns. Compose the existing strip driver in memory.

Choose this assembly and consumer together for the entire low-page binding.
No new resident tags, external constants, packet format or scratch bytes.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _weight(i):
    return f"luv $v{i % 8:02}, 0, {8 * (i % 16)}, t1"


def _mask(i):
    return f"vand $v{8+i%8:02}, $v{i%8:02}, $v20.e0"


def _terms(i):
    pair = i % 8
    y = 16 if i < 8 else 18
    op = "vmadh" if i else "vmudh"
    yield f"{op} $v31, $v{pair:02}, $v{y}.e{pair}"
    yield f"vmadh $v31, $v{8+pair:02}, $v{y+1}.e{pair}"


def _body(begin, end, first=False):
    # Triple of VU operations per pair. Refill after last use, six pairs
    # ahead of the product, mask three ahead. VAND changes ACC_LO only.
    # A loop turn spans pairs 10..15, two slice reads and pairs 0..9.
    for i in range(begin, end):
        mac, low = _terms(i)
        yield mac
        if i in (4, 5):
            yield f"lqv $v{14+i}, 0, {(i-2)*16}, t0"
        elif i == 8:
            yield "addiu t3, t3, -1"
        elif i == 9:
            yield _weight(15)
        elif i == 10:
            yield "addiu t1, t1, 128"
        elif i == 11:
            yield "addiu t0, t0, 64"
        elif i in (13, 14):
            yield f"lqv $v{i+3}, 0, {(i-13)*16}, t0"
        yield low
        if i != 9:
            yield _weight(i+6)
        elif not first:
            yield "bnez t3, q4w_turn"
        yield _mask(i+3)
        if i in (1, 2) and not first:
            # Overwrite only consumed weights, in the current DMA bank.
            yield f"sqv $v{20+i}, 0, {-128+(i-1)*16}, t1"


MINS = (12, 13, 14, 15, 16, 17, 19, 23)


def _scaled():
    """The last six pairs and the sum of scaled dots, left as v01:v00 = P << 3."""
    # Last group has no successor. Use its scalar slots to read the
    # first three saved dots and scale bytes instead of crossing the bank.
    dest = [(0, 1), (8, 9), (16, 17), (2, 3), (4, 5), (6, 7), (10, 11), (21, 22)]
    def dot(g):
        return [f"lqv $v{v:02}, 0, {g*128+j*16}, t4" for j,v in enumerate(dest[g])]
    def scale(g):
        return f"lpv $v{23+g}, 0, {8*g}, t7"
    # v23..v30 hold scales until the corresponding high MAC. In
    # particular the last two scales are live across the last min loads.
    def minimum(g):
        return f"lpv $v{MINS[g]}, 0, {64+8*g}, t7"

    loads = dot(0)+dot(1)+dot(2)+[scale(i) for i in range(8)]
    last = []
    for i in range(10,16):
        last.extend(_terms(i))
        if i < 13:
            last.append(_mask(i+3))
    last += ["vsar $v21, COP2_ACC_HI", "vsar $v22, COP2_ACC_MD"]
    loads += dot(3) + ["lqv $v18, 0, 512, t5"]
    for op, load in zip(last, loads, strict=True):
        yield op
        yield load

    # Each signed 32-bit dot carries 11 low zeros. LPV supplies the
    # unsigned six-bit coefficient << 8. Accumulate the exact sum << 19.
    # VMADH uses the signed high limb, VMADN the unsigned low limb.
    more = dot(4)+dot(5)+dot(6)+[minimum(i) for i in range(8)]
    for g,(high,low) in enumerate(dest):
        op = "vmadn" if g else "vmudn"
        yield f"{op} $v31, $v{low:02}, $v{23+g}"
        if g < 7:
            yield more[2*g]
        yield f"vmadh $v31, $v{high:02}, $v{23+g}"
        if g < 7:
            yield more[2*g+1]

    # Drop the empty 16-bit slice, then shift the remaining pair by 3.
    # Use separate HI and MD temporaries so each VSAR can retire.
    yield "vsar $v00, COP2_ACC_MD"
    yield "vsar $v01, COP2_ACC_HI"


def _tail():
    yield from _scaled()
    yield "vmudl $v31, $v00, $v20.e1"
    yield "vmadm $v31, $v01, $v20.e1"
    yield "vsar $v02, COP2_ACC_MD"
    yield "vsar $v03, COP2_ACC_LO"

    def words(high, low, base):
        for lane in range(8):
            yield f"ssv $v{high:02}, {lane*2}, {base+4*lane}, t2"
            yield f"ssv $v{low:02}, {lane*2}, {base+4*lane+2}, t2"
    # Pair stores of P with the independent min correction. N is
    # scaled by 256, so use the existing 256 constant for its shift.
    stores = iter(words(2,3,0))
    for i in range(8):
        yield ("vmadh" if i else "vmudh")+f" $v31, $v{MINS[i]}, $v18.e{i}"
        if i >= 3:
            yield next(stores)
    for op in ("vsar $v04, COP2_ACC_MD", "vsar $v05, COP2_ACC_HI",
               "vmudl $v31, $v04, $v20.e2", "vmadm $v31, $v05, $v20.e2",
               "vsar $v06, COP2_ACC_MD", "vsar $v07, COP2_ACC_LO"):
        yield op
        yield next(stores)
    yield from stores
    yield from words(6,7,32)
    yield "jr ra"
    yield "nop"


def _fold():
    """Add alpha * (P*A + N*B) to eight row sums at s4 (q4_fold.S drives this)."""
    yield from _scaled()
    loads = iter(("lqv $v24, 0, 128, t7", "lqv $v25, 0, 144, t7", "lsv $v26, 0, 0, a0",
                  "lqv $v27, 0, 0, s4", "lqv $v28, 0, 16, s4", "ori t8, zero, 0xd00"))
    for i in range(8):
        yield ("vmadh" if i else "vmudh")+f" $v31, $v{MINS[i]}, $v18.e{i}"
        yield from (op for op in (next(loads, None),) if op)
    # N comes out times 256. Bring it to P's factor of 8 instead of
    # shifting both, which also keeps three more bits of each product.
    yield from ("vsar $v04, COP2_ACC_MD", "vsar $v05, COP2_ACC_HI",
                "vmudl $v31, $v04, $v20.e1", "vmadm $v31, $v05, $v20.e1",
                "vsar $v06, COP2_ACC_MD", "vsar $v07, COP2_ACC_LO",
                "vmudn $v31, $v00, $v24", "sqv $v24, 0, 0, t8",
                "vmadh $v31, $v01, $v24", "vmadn $v31, $v07, $v25", "vmadh $v31, $v06, $v25",
                "vsar $v08, COP2_ACC_HI", "vsar $v09, COP2_ACC_MD",
                "vmudn $v31, $v09, $v26.e0", "vmadh $v31, $v08, $v26.e0",
                "vsar $v10, COP2_ACC_HI", "vsar $v11, COP2_ACC_MD",
                "vaddc $v28, $v28, $v11", "vadd $v27, $v27, $v10",
                "sqv $v28, 0, 16, s4", "jr ra", "sqv $v27, 0, 0, s4")


def microcode(fold=False):
    """Pass to joint_payload_v8.q4s_assembly as for qi, with the new length."""
    # Preserve every Q4S release, halt, and transfer instruction. Keep the
    # uploaded table usable by the stock Q4 owner. Substitute two elements
    # locally in registers. The third element is already 256.
    driver = (HERE/("q4_fold.S" if fold else "q4_strip.S")).read_text()
    start = """.globl affine_entry
affine_entry:
    lw t0, 0xfc0(zero)
    lw t1, 0xfc4(zero)
    lw t2, 0xfc8(zero)
    lw t3, 0xfcc(zero)
    ori t6, zero, 0xfa0
    lqv $v20, 0, 0, t6
    move t4, t1
    move t5, t0
    addiu t7, t1, 1024
    ori t6, zero, 0x0780
    mtc2 t6, $v20.e0
    ori t6, zero, 8192
    mtc2 t6, $v20.e1
    lqv $v16, 0, 0, t0
    lqv $v17, 0, 16, t0
"""
    if fold:
        start = start.replace("    lw t2, 0xfc8(zero)\n", "").replace("8192", "2048")
    def asm(seq):
        return "".join(f"    {op}\n" for op in seq)
    prefix = [_weight(i) for i in range(4)]
    prefix += [_mask(0), _weight(4), _mask(1), _weight(5), _mask(2)]
    return (driver+"\n"+start+asm(prefix)+asm(_body(0,10,first=True))+
            ".balign 8\nq4w_turn:\n"+asm(_body(10,16))+
            "    vsar $v21, COP2_ACC_HI\n    vsar $v22, COP2_ACC_MD\n"+
            asm(_body(0,10))+asm(_fold() if fold else _tail())+".balign 8\n")


def consumer(source):
    """Apply once to the expanded Q4S C unit after payload lowering."""
    marker = "static void q4s_fold("
    old = "reduce(input,slab,source+"
    if source.count(marker)!=1 or source.count(old)!=1:
        raise ValueError("need one expanded Q4S fold")
    audit = """#ifdef TB_PK_AUDIT
        tb_pk_audit_tile(words,true);
#endif"""
    if source.count(audit)!=1:
        raise ValueError("expected original Q4S planes in audit")
    return (source.replace(marker, (HERE/"q4_words.inc").read_text()+"\n"+marker)
            .replace(audit, """#ifdef TB_PK_HOST_TEST
        q4w_model(words);
#endif
#ifdef TB_PK_AUDIT
        q4w_audit(words);
#endif""").replace(old,"q4w_reduce(input,slab,source+"))


if __name__ == "__main__":
    print(microcode(),end="")
