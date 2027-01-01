"""V6 fast Q4 only. Return the final P low bits as one halfword at offset 256.
Q8 already clears that halfword. All normal and error joins remain unchanged.
Word ranges refer to the original IMEM images. Comments give new byte PCs.
"""
import re
from mixed_direct_build import edit

QT_CODE = (
    # 0ec  bnez t6, q4c_wait
    (59, 60, "15c0032b"),
    # 3e4  beqz t8, q4c_act
    (249, 250, "13000273"),
    (812, 813, ""),
    # ce0  bgtz s5, q4c_tile
    (825, 826, "1ea0fcfb"),
    # d1c  vand $v09, $v26, $v30.e6
    (840, 842, "4bded268"),
    # d30  vge $v10, $v09, $v30.e6
    (846, 846, "4bde4aa3"),
    # d44  cfc2 t0, COP2_CTRL_VCC
    (850, 850, "48480800"),
    # d58  sh t0, 0xf20(zero)
    (854, 854, "a4080f20"),
    # db8  blez t8, q4c_act_back
    (877, 878, "1b00fd8c"),
    (885, 886, ""),
)

QP_CODE = (
    # 9a4  beqz t8, next_slab
    (617, 618, "13000147"),
    (700, 701, ""),
    (702, 703, ""),
    # c58  bnez t6, busy
    (792, 793, "15c00094"),
    # c88  beqz s5, penultimate
    (804, 805, "12a00084"),
    # d94  vand $v09, $v17, $v29.e6
    (871, 871, "4bdd8a68"),
    (873, 874, ""),
    # da8  vge $v10, $v09, $v29.e6
    (876, 876, "4bdd4aa3"),
    # db8  cfc2 t0, COP2_CTRL_VCC
    # dbc  ori t8, zero, 0xd20
    # dc0  ori t9, zero, 271
    # dc4  sh t0, 0xe20(zero)
    # dc8  sh t0, 0xf30(zero)
    (879, 879, "48480800 34180d20 3419010f a4080e20 a4080f30"),
    (883, 915, ""),
    # de0  addiu t6, t6, 32
    # de4  ssv $v00, 0, -32, s4
    # de8  ssv $v01, 0, -30, s4
    # dec  ssv $v02, 0, -32, t6
    # df0  ssv $v03, 0, -30, t6
    # df4  ssv $v00, 2, -28, s4
    # df8  ssv $v01, 2, -26, s4
    # dfc  ssv $v02, 2, -28, t6
    # e00  ssv $v03, 2, -26, t6
    # e04  ssv $v00, 4, -24, s4
    # e08  ssv $v01, 4, -22, s4
    # e0c  ssv $v02, 4, -24, t6
    # e10  ssv $v03, 4, -22, t6
    # e14  ssv $v00, 6, -20, s4
    # e18  ssv $v01, 6, -18, s4
    # e1c  ssv $v02, 6, -20, t6
    # e20  ssv $v03, 6, -18, t6
    # e24  ssv $v00, 8, -16, s4
    # e28  ssv $v01, 8, -14, s4
    # e2c  ssv $v02, 8, -16, t6
    # e30  ssv $v03, 8, -14, t6
    # e34  ssv $v00, 10, -12, s4
    # e38  ssv $v01, 10, -10, s4
    # e3c  ssv $v02, 10, -12, t6
    # e40  ssv $v03, 10, -10, t6
    # e44  ssv $v00, 12, -8, s4
    # e48  ssv $v01, 12, -6, s4
    # e4c  ssv $v02, 12, -8, t6
    # e50  ssv $v03, 12, -6, t6
    # e54  ssv $v00, 14, -4, s4
    # e58  ssv $v01, 14, -2, s4
    # e5c  ssv $v02, 14, -4, t6
    (916, 916, "25ce0020 ea800870 ea810871 e9c20870 e9c30871 ea800972 ea810973 e9c20972 e9c30973 ea800a74 ea810a75 e9c20a74 e9c30a75 ea800b76 ea810b77 e9c20b76 e9c30b77 ea800c78 ea810c79 e9c20c78 e9c30c79 ea800d7a ea810d7b e9c20d7a e9c30d7b ea800e7c ea810e7d e9c20e7c e9c30e7d ea800f7e ea810f7f e9c20f7e"),
    # e64  ssv $v03, 14, -2, t6
    (917, 919, "e9c30f7f"),
    (921, 922, ""),
    (926, 927, ""),
    # ea4  j preload
    (936, 937, "0900072a"),
    # ebc  j resume
    (942, 943, "09000718"),
    (959, 960, ""),
)

def image(data, name, changes):
    first = data.index("uint32_t " + name + "[] = {")
    last = data.index("};", first)
    block = data[first:last]
    words = re.findall(r"0x[0-9a-f]{8}", block)
    updated = list(words)
    for i, j, code in reversed(changes):
        updated[i:j] = ["0x" + x for x in code.split()]
    assert len(words) == len(updated)
    it = iter(updated)
    return data[:first] + re.sub(r"0x[0-9a-f]{8}", lambda _: next(it), block) + data[last:]


def gather(data):
    data = image(image(data, "qt_code", QT_CODE), "qp_code", QP_CODE)
    return edit(data, """    int e=0;
    for (unsigned k=0;k<8;++k) e|=(q4f_return[slot].last[k]&1)<<k;
""", """    const int e=q4f_return[slot].last[0];
""")

# Author — Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670
