"""Stage a C2K-only resident RSP image from the production kernel sources."""
from pathlib import Path

MODES = ("paged", "resident", "active", "dual", "paired")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"C2K resident source anchor drift: {old!r}")
    return text.replace(old, new, 1)


def between(text, start, end):
    a = text.index(start)
    b = text.index(end, a + len(start))
    return text[a:b]


def active_attention(kv):
    # a3 is the nonempty count of valid positions, not the bank stride. Round
    # accesses up to a whole native DMA tile. The external ABI is unchanged.
    kv = replace_once(kv, " li s6,32\n", " addiu s6,a3,7\n srl s6,s6,3\n move a3,s6\n")
    kv = replace_once(kv, " li t9,32\n subu t9,t9,s6\n", " subu t9,a3,s6\n")
    kv = replace_once(kv, " li t0,1023\n move t1,zero\n jal DMAOut\n",
                      " sll t0,a3,5\n addiu t0,-1\n move t1,zero\n jal DMAOut\n")
    kv = replace_once(kv, " li s6,16\n", " addiu s6,a3,15\n srl s6,s6,4\n move a3,s6\n")
    kv = replace_once(kv, " li t0,16\n subu t0,t0,s6\n", " subu t0,a3,s6\n")
    return kv


def dual_value(kv, *, paired=False):
    # LPV loads signed V * 256. C2K softmax coefficients are unsigned Q15.
    # VMUDM/VMADM sum signed-times-unsigned products without the 16-bit shift
    # of VMUDH/VMADH. 16 terms remain below 2**35 in signed ACC48. Reassemble
    # ACC >> 8 exactly, including negative dots. No rounding or saturation.
    start = kv.index("ValueDot_Run:\n")
    value = kv[start:]
    a = value.index(" vmudm $v00,$v00,$v24.e0\n")
    b = value.index(" vaddc $v29,$v29,$v04\n", a)
    macs = [f" {'vmudm' if i == 0 else 'vmadm'} $v28,$v{i:02},$v{16+i//8}.e{i%8}\n"
            for i in range(16)]
    if paired:
        # LPV uses the scalar/load issue pipe. Pair each load from the fifth
        # onward with the MAC four groups behind to avoid a vector RAW stall.
        # Source register order does not change, including the ACC48 chain.
        loads_start = value.index(" lpv $v00,0,0,t8\n")
        loads = value[loads_start:a].splitlines(keepends=True)
        if len(loads) != 16 or any(not line.startswith(" lpv ") for line in loads):
            raise ValueError("C2K Value LPV sequence drift")
        fast = "".join(loads[:4]) + "".join(ld + mac for ld, mac in zip(loads[4:], macs[:12], strict=True))
        fast += "".join(macs[12:])
        a = loads_start
    else:
        fast = "".join(macs)
    fast += """ vsar $v29,COP2_ACC_LO
 vsar $v30,COP2_ACC_MD
 vsar $v31,COP2_ACC_HI
 lqv $v04,0,0,t9
 lqv $v05,0,16,t9
 vmudl $v29,$v29,$v24.e0
 vmudl $v00,$v30,$v24.e0
 vmudn $v30,$v30,$v24.e0
 vmudn $v31,$v31,$v24.e0
 addiu t8,8
 vor $v29,$v29,$v30
 vor $v30,$v00,$v31
"""
    value = value[:a] + fast + value[b:]
    # Two feature lanes unrolled: one branch/delay pair per 16 features.
    # Keep the existing per-vector stores and the exact accumulation order.
    label = ".Lv2_features:\n"
    loopctrl = " bnez t6,.Lv2_features\n nop\n"
    body = between(value, label, loopctrl)[len(label):]
    value = replace_once(value, label + body + loopctrl,
                         ".macro value_feature8\n" + body + ".endm\n" +
                         label + " value_feature8\n value_feature8\n addiu t6,-2\n" + loopctrl)
    return kv[:start] + value


def transform(gemv, kv, main, make, mode):
    if mode not in MODES:
        raise ValueError(f"invalid resident arm {mode}")
    # Legacy Run has no C2K callers. Remove it in the lean grouped-pager
    # control as well, so the residence comparison doesn't price dead code.
    header = between(gemv, "RSPQ_BeginOverlayHeader\n", ".text\n")
    gemv_head = """RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand ScaledGemv_Batch,32
 RSPQ_DefineCommand KeyDot_Run,16
 RSPQ_DefineCommand ValueDot_Run,16
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
.align 4
GV_CONST_DATA:
 .half 15,15,15,15,15,15,15,15
 .half 4096,4096,4096,4096,4096,4096,4096,4096
 .half 256,256,256,256,256,256,256,256
 .half 16,16,16,16,16,16,16,16
KV_CONST: .half 256,256,256,256,256,256,256,256
.bss
 .align 4
GV_STATE:
KV_STATE: .ds.b 0xD10
"""
    if mode == "paged":
        gemv_head = gemv_head.replace(" RSPQ_DefineCommand KeyDot_Run,16\n"
                                     " RSPQ_DefineCommand ValueDot_Run,16\n", "")
        gemv_head = gemv_head.replace("KV_CONST: .half 256,256,256,256,256,256,256,256\n", "")
        gemv_head = gemv_head.replace("GV_STATE:\nKV_STATE: .ds.b 0xD10", "GV_STATE: .ds.b 0xD10")
    gemv = replace_once(gemv, header, gemv_head)
    run_start = gemv.index("ScaledGemv_Run:\n")
    batch_start = gemv.index("ScaledGemv_Batch:\n", run_start)
    gemv = gemv[:run_start] + gemv[batch_start:]
    gemv = gemv[:gemv.index(".macro unpack_4words ")] + gemv[gemv.index(".macro unpack_preloaded\n"):]
    main = replace_once(main, "rspq_write(scaled_overlay, 1, w7_phys24(m->codes)",
                        "rspq_write(scaled_overlay, 0, w7_phys24(m->codes)")
    if mode == "paged":
        old_kv_data = between(kv, "RSPQ_BeginSavedState\n", ".text\n")
        kv = replace_once(kv, old_kv_data, """RSPQ_EmptySavedState
.align 4
KV_CONST: .half 256,256,256,256,256,256,256,256
.bss
 .align 4
KV_STATE: .ds.b 0xB00
""")
        return gemv, kv, main, make
    kv_macros = between(kv, "#define KA ", ".set noreorder\n")
    kv_text = kv[kv.index("KeyDot_Run:\n"):]
    if mode != "resident":
        kv_text = active_attention(kv_text)
    if mode in ("dual", "paired"):
        kv_text = dual_value(kv_text, paired=mode == "paired")
    fused = gemv + "\n" + kv_macros + kv_text

    main = replace_once(main, "DEFINE_RSP_UCODE(rsp_attention_kv);\n", "")
    main = replace_once(main, "kv_overlay = rspq_overlay_register(&rsp_attention_kv);",
                        "kv_overlay = scaled_overlay;")
    main = replace_once(main, "rspq_write(kv_overlay, 0,", "rspq_write(kv_overlay, 1,")
    main = replace_once(main, "rspq_write(kv_overlay, 1, w7_phys24(state.vc", "rspq_write(kv_overlay, 2, w7_phys24(state.vc")
    if mode != "resident":
        main = replace_once(main, "w7_phys24(raw + h * E_CTX * 2), E_CTX);",
                            "w7_phys24(raw + h * E_CTX * 2), state.pos + 1);")
        main = replace_once(main, "w7_phys24(raw + h * E_HD * 2), E_CTX);",
                            "w7_phys24(raw + h * E_HD * 2), state.pos + 1);")
        main = replace_once(main,
            "    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);",
            """    // KV is reset to zero per prompt, and only the current row is written.
    // Reconstitute the zero tail explicitly so stage-probe CRCs retain exact parity.
    unsigned rows = (state.pos + 8) & ~7u;
    for (unsigned h = 0; h < E_NH; h++) {
        int32_t *dst = dots + h * E_CTX;
        unpack_dots(raw + h * E_CTX * 2, rows, dst);
        memset(dst + rows, 0, (E_CTX - rows) * sizeof(*dst));
    }""")
    make = replace_once(make, "$(BUILD_DIR)/rsp_scaled_i4.o $(BUILD_DIR)/rsp_attention_kv.o",
                        "$(BUILD_DIR)/rsp_scaled_i4.o")
    return fused, kv, main, make


def stage(cdir: Path, mode: str):
    gemv, attn, main, make = (cdir / n for n in
                            ("rsp_scaled_i4.S", "rsp_attention_kv.S", "main.c", "Makefile"))
    for path, data in zip((gemv, attn, main, make), transform(
            gemv.read_text(), attn.read_text(), main.read_text(), make.read_text(), mode), strict=True):
        if path.read_text() != data:
            path.write_text(data)


def stage_overlap(cdir: Path, *, ffn: bool):
    """Keep the overlap producer's live command and length contracts."""
    stage(cdir, "paired")
    overlap = cdir / "x5v6_cdb3_overlap.h"
    if overlap.exists():
        c = overlap.read_text()
        c = replace_once(c, "rspq_write(kv_overlay, 0,", "rspq_write(kv_overlay, 1,")
        c = replace_once(c, "rspq_write(kv_overlay, 1, w7_phys24(c3o_s->vc",
                         "rspq_write(kv_overlay, 2, w7_phys24(c3o_s->vc")
        if ffn:
            c = replace_once(c, "rspq_write(scaled_overlay, 1,", "rspq_write(scaled_overlay, 0,")
        overlap.write_text(c)
    fast = cdir / "x5v6_cdb3_fast.h"
    if fast.exists():
        c = fast.read_text()
        c = replace_once(c, "rspq_write(kv_overlay, 0,", "rspq_write(kv_overlay, 1,")
        c = replace_once(c, "rspq_write(kv_overlay, 1, w7_phys24(s->vc",
                         "rspq_write(kv_overlay, 2, w7_phys24(s->vc")
        fast.write_text(c)
    if ffn:
        # Both producers know the pitch. Encode it unconditionally rather
        # than allocating four more IMEM instructions to the zero fallback.
        # A matrix row window and its pitch are multiples of 32 rows.
        main = cdir / "main.c"
        c = main.read_text()
        c = replace_once(c, "w7_phys24(raw), m->rows,\n",
                         "w7_phys24(raw), m->rows | ((uint32_t)m->rows << 16),\n")
        main.write_text(c)
        kernel = cdir / "rsp_scaled_i4.S"
        s = kernel.read_text()
        old = between(s, " srl t5, a3, 16", " srl s6, a3, 5\n") + " srl s6, a3, 5\n"
        kernel.write_text(replace_once(s, old, """ srl t3, a3, 18
 sll t2, t3, 7
 srl s6, a3, 5
 andi s6, s6, 0x7ff
"""))
