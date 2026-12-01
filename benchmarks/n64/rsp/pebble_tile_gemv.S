# Pebble-25M RSP GEMV for the T64TIL01 tile+plane layout.
#
# One row loop consumes one 8x64 tile row: 64 codes of one output row in one
# 64-column group.  The tile layout is the one written by
# scripts/pebble_tile_repack.py:
#
#   low tile   16 halfwords per row, halfword j = OR_k lo(col 4j+k) << 4k
#   high plane 5-bit: 8 bytes per row, byte b = nibble(2b) | nibble(2b+1) << 4,
#              nibble n = 4 high bits of cols 4n..4n+3 (8-column stride)
#              6-bit: 16 bytes per row, byte j = 4 two-bit fields of
#              cols 4j..4j+3 (4-column stride)
#              4-bit: absent
#   scale      one big-endian FP16 per row per group
#
# Contract used by the loops (fixed point, stated so the count is falsifiable):
#   * activations x are Q5 signed 16-bit (|x| <= 16), pre-permuted into the
#     lane orders the unpack produces:
#       v14..v17  x[4j+k]        v18..v21  x[32+4j+k]
#       v22..v25  16*x[8j+k]     v26..v29  16*x[8j+4+k]   (5-bit)
#       v22..v25  16*x[4j+k]     v26..v29  16*x[32+4j+k]  (6-bit)
#   * codes are unsigned u = code + bias (bias 8/16/32 for 4/5/6-bit), so the
#     signed dot is dot_u - bias*sum(x); s1 holds bias*sum(x) for the group.
#   * the low nibble is <= 15 and the high field <= 15 (5-bit) or <= 3
#     (6-bit), so one VU lane accumulates at most
#       8*15*16 + 8*15*256 = 32,640 < 32,768
#     and vsar COP2_ACC_MD alone returns the exact signed lane partial.
#     The eight lane partials are summed in 32-bit scalars.
#   * the FP16 scale is converted to Q15 inline: scale_q15 = (1024+m) << (e-10).
#     Valid for e >= 10; the re-packer rejects any scale with e < 10, and the
#     policy pack's scales have e in 16..25.  The output is Q10 of the real dot:
#       out = (dot * scale_q15) >> 20,  dot = dot_u - bias*sum(x)
#     computed from the 64-bit mult result so the product cannot overflow.
#
# Prologue (once per 64-column group, not counted in the row loops): load the
# 64 Q5 activations, build v14..v21 in 4-column order and v22..v29 in the
# high-plane order scaled by 16, compute s1 = bias*sum(x), set v30 (0xF or 0x3)
# and v31 (0x1).  The group's eight rows then run the matching row loop.
#
# Schedule: shifts are grouped ahead of their masks, the FP16 scale conversion
# and the output load are hoisted into the unpack window, and the high-bit
# extraction reuses the low-unpack registers after the low MACs consume them.
# Not modelled here: SP DMA, RSPQ dispatch, the x-vector permutation prologue,
# DMEM bank conflicts, reciprocal units.  Evidence class SIM-PIPE-UNVALIDATED.

    .set noreorder

# ---------------------------------------------------------------------------
# 5-bit row loop: 64 codes = 2 low quads + 1 high llv.
#   a0 row base (low at +0, high at +32, scale at +32+high_bytes), a3 output
#   s1 bias*sum(x), t9 row counter
#   v30 0x000F, v31 0x0001
# ---------------------------------------------------------------------------
.Lrow5:
    lqv   $v00, 0x0, 0x00, a0
    lqv   $v08, 0x0, 0x10, a0
    llv   $v10, 0x0, 0x20, a0
    lhu   t2, 40(a0)
    vsrl  $v02, $v00, 4
    srl   t3, t2, 10
    vsrl  $v03, $v00, 8
    andi  t2, t2, 0x03FF
    vsrl  $v04, $v00, 12
    ori   t2, t2, 0x0400
    vsrl  $v06, $v08, 4
    addiu t3, t3, -10
    vsrl  $v07, $v08, 8
    sllv  t2, t2, t3
    vsrl  $v09, $v08, 12
    lw    t5, 0(a3)
    vand  $v01, $v00, $v30
    vand  $v02, $v02, $v30
    vand  $v03, $v03, $v30
    vand  $v04, $v04, $v30
    vand  $v05, $v08, $v30
    vand  $v06, $v06, $v30
    vand  $v07, $v07, $v30
    vand  $v09, $v09, $v30
    vand  $v11, $v10, $v30
    vsrl  $v12, $v10, 4
    vmudm $v01, $v01, $v14
    vmadm $v02, $v02, $v15
    vmadm $v03, $v03, $v16
    vmadm $v04, $v04, $v17
    vmadm $v05, $v05, $v18
    vmadm $v06, $v06, $v19
    vmadm $v07, $v07, $v20
    vmadm $v09, $v09, $v21
    vand  $v01, $v11, $v31
    vsrl  $v02, $v11, 1
    vsrl  $v03, $v11, 2
    vsrl  $v04, $v11, 3
    vand  $v05, $v12, $v31
    vsrl  $v06, $v12, 1
    vsrl  $v07, $v12, 2
    vsrl  $v08, $v12, 3
    vand  $v02, $v02, $v31
    vand  $v03, $v03, $v31
    vand  $v04, $v04, $v31
    vand  $v06, $v06, $v31
    vand  $v07, $v07, $v31
    vand  $v08, $v08, $v31
    vmadm $v01, $v01, $v22
    vmadm $v02, $v02, $v23
    vmadm $v03, $v03, $v24
    vmadm $v04, $v04, $v25
    vmadm $v05, $v05, $v26
    vmadm $v06, $v06, $v27
    vmadm $v07, $v07, $v28
    vmadm $v08, $v08, $v29
    vsar  $v00, COP2_ACC_MD
    mfc2  t0, $v00.e0
    mfc2  t1, $v00.e1
    addu  t0, t0, t1
    mfc2  t1, $v00.e2
    addu  t0, t0, t1
    mfc2  t1, $v00.e3
    addu  t0, t0, t1
    mfc2  t1, $v00.e4
    addu  t0, t0, t1
    mfc2  t1, $v00.e5
    addu  t0, t0, t1
    mfc2  t1, $v00.e6
    addu  t0, t0, t1
    mfc2  t1, $v00.e7
    addu  t0, t0, t1
    subu  t0, t0, s1
    mult  t0, t2
    nop
    nop
    nop
    mfhi  t3
    mflo  t4
    sll   t3, t3, 12
    srl   t4, t4, 20
    or    t0, t3, t4
    addu  t5, t5, t0
    sw    t5, 0(a3)
    addiu a0, a0, 42
    addiu a3, a3, 4
    addiu t9, t9, 1
    bne   t9, 8, .Lrow5
    nop

# ---------------------------------------------------------------------------
# 6-bit row loop: 64 codes = 2 low quads + 2 high llv (4 two-bit fields/byte).
#   v30 0x0003; v22..v25 16*x[4j+k], v26..v29 16*x[32+4j+k].
# ---------------------------------------------------------------------------
.Lrow6:
    lqv   $v00, 0x0, 0x00, a0
    lqv   $v08, 0x0, 0x10, a0
    llv   $v10, 0x0, 0x20, a0
    llv   $v11, 0x0, 0x28, a0
    lhu   t2, 48(a0)
    vsrl  $v02, $v00, 4
    srl   t3, t2, 10
    vsrl  $v03, $v00, 8
    andi  t2, t2, 0x03FF
    vsrl  $v04, $v00, 12
    ori   t2, t2, 0x0400
    vsrl  $v06, $v08, 4
    addiu t3, t3, -10
    vsrl  $v07, $v08, 8
    sllv  t2, t2, t3
    vsrl  $v09, $v08, 12
    lw    t5, 0(a3)
    vand  $v01, $v00, $v30
    vand  $v02, $v02, $v30
    vand  $v03, $v03, $v30
    vand  $v04, $v04, $v30
    vand  $v05, $v08, $v30
    vand  $v06, $v06, $v30
    vand  $v07, $v07, $v30
    vand  $v09, $v09, $v30
    vmudm $v01, $v01, $v14
    vmadm $v02, $v02, $v15
    vmadm $v03, $v03, $v16
    vmadm $v04, $v04, $v17
    vmadm $v05, $v05, $v18
    vmadm $v06, $v06, $v19
    vmadm $v07, $v07, $v20
    vmadm $v09, $v09, $v21
    vand  $v01, $v10, $v30
    vsrl  $v02, $v10, 2
    vsrl  $v03, $v10, 4
    vsrl  $v04, $v10, 6
    vand  $v05, $v11, $v30
    vsrl  $v06, $v11, 2
    vsrl  $v07, $v11, 4
    vsrl  $v08, $v11, 6
    vand  $v02, $v02, $v30
    vand  $v03, $v03, $v30
    vand  $v04, $v04, $v30
    vand  $v06, $v06, $v30
    vand  $v07, $v07, $v30
    vand  $v08, $v08, $v30
    vmadm $v01, $v01, $v22
    vmadm $v02, $v02, $v23
    vmadm $v03, $v03, $v24
    vmadm $v04, $v04, $v25
    vmadm $v05, $v05, $v26
    vmadm $v06, $v06, $v27
    vmadm $v07, $v07, $v28
    vmadm $v08, $v08, $v29
    vsar  $v00, COP2_ACC_MD
    mfc2  t0, $v00.e0
    mfc2  t1, $v00.e1
    addu  t0, t0, t1
    mfc2  t1, $v00.e2
    addu  t0, t0, t1
    mfc2  t1, $v00.e3
    addu  t0, t0, t1
    mfc2  t1, $v00.e4
    addu  t0, t0, t1
    mfc2  t1, $v00.e5
    addu  t0, t0, t1
    mfc2  t1, $v00.e6
    addu  t0, t0, t1
    mfc2  t1, $v00.e7
    addu  t0, t0, t1
    subu  t0, t0, s1
    mult  t0, t2
    nop
    nop
    nop
    mfhi  t3
    mflo  t4
    sll   t3, t3, 12
    srl   t4, t4, 20
    or    t0, t3, t4
    addu  t5, t5, t0
    sw    t5, 0(a3)
    addiu a0, a0, 50
    addiu a3, a3, 4
    addiu t9, t9, 1
    bne   t9, 8, .Lrow6
    nop

# ---------------------------------------------------------------------------
# 4-bit row loop: 64 codes = 2 low quads, no high plane.
#   v30 0x000F.
# ---------------------------------------------------------------------------
.Lrow4:
    lqv   $v00, 0x0, 0x00, a0
    lqv   $v08, 0x0, 0x10, a0
    lhu   t2, 32(a0)
    vsrl  $v02, $v00, 4
    srl   t3, t2, 10
    vsrl  $v03, $v00, 8
    andi  t2, t2, 0x03FF
    vsrl  $v04, $v00, 12
    ori   t2, t2, 0x0400
    vsrl  $v06, $v08, 4
    addiu t3, t3, -10
    vsrl  $v07, $v08, 8
    sllv  t2, t2, t3
    vsrl  $v09, $v08, 12
    lw    t5, 0(a3)
    vand  $v01, $v00, $v30
    vand  $v02, $v02, $v30
    vand  $v03, $v03, $v30
    vand  $v04, $v04, $v30
    vand  $v05, $v08, $v30
    vand  $v06, $v06, $v30
    vand  $v07, $v07, $v30
    vand  $v09, $v09, $v30
    vmudm $v01, $v01, $v14
    vmadm $v02, $v02, $v15
    vmadm $v03, $v03, $v16
    vmadm $v04, $v04, $v17
    vmadm $v05, $v05, $v18
    vmadm $v06, $v06, $v19
    vmadm $v07, $v07, $v20
    vmadm $v09, $v09, $v21
    vsar  $v00, COP2_ACC_MD
    mfc2  t0, $v00.e0
    mfc2  t1, $v00.e1
    addu  t0, t0, t1
    mfc2  t1, $v00.e2
    addu  t0, t0, t1
    mfc2  t1, $v00.e3
    addu  t0, t0, t1
    mfc2  t1, $v00.e4
    addu  t0, t0, t1
    mfc2  t1, $v00.e5
    addu  t0, t0, t1
    mfc2  t1, $v00.e6
    addu  t0, t0, t1
    mfc2  t1, $v00.e7
    addu  t0, t0, t1
    subu  t0, t0, s1
    mult  t0, t2
    nop
    nop
    nop
    mfhi  t3
    mflo  t4
    sll   t3, t3, 12
    srl   t4, t4, 20
    or    t0, t3, t4
    addu  t5, t5, t0
    sw    t5, 0(a3)
    addiu a0, a0, 34
    addiu a3, a3, 4
    addiu t9, t9, 1
    bne   t9, 8, .Lrow4
    nop
