# Exact widened v3 dot with in-DMEM fusion. N = 8192*h + 64*m + l, h and
# m in [-64,64], l in [-32,31]. Same T64TIL03 MAC as pb3_kernel.inc:
# LPV b = b<<8; multiply unmasked by x_low*256, then multiply the high
# two bits by x_high*{4,16,64} - x_low*256. The largest coefficient
# magnitude is 64*(256+64), below signed 16-bit saturation. All terms
# are multiples of 2^16, so vector ALU writes to ACC_LO do not affect
# the exact signed 32-bit dot in ACC_HI:ACC_MD.
#
# a0 = first code block; t9 = last block; a1 = plane; a2 = digit 0..2;
# a3 = output minus stride, signed hi vector then unsigned lo vector.
# v28 e0 = code mask, e1 = 2^13 or 2^6 for shifted digits, e7 = 32.

#if PEBBLE_W5
# Five-bit T64TIL05 records: a full record is 40 byte planes (320 B), the
# exact-fit tail 24 planes (192 B).  Plane p (0..39) carries column p's u
# (0..31) in bits 0..4.  Columns 40..63 are split u = d0 + 8*d1 (d0 = u&7,
# d1 = u>>3): d0 of column 40+p in plane p bits 5..7 (planes 0..23); d1 of
# columns 40..55 in planes 24..39 bits 5..6; the columns 56..63 d1 bits 0/1
# in bit 7 of planes 24..31 / 32..39.  Tail: columns 0..23 low five bits,
# column 24+j d0 in plane j bits 5..7 and d1 in plane 8+j bits 5..6.
#
# Same widened MAC and per-digit shift as the six-bit kernel; the field
# weights become 8 (d0), 64 (d1), 16/32 (the split bit-7 fields), and the
# stored code is u = code + 16, so the zero point is 16.  One plane can need
# two masked fields (d1 and bit 7), so the second field ring lives in
# v11/v12/v13/v10, the output add loads move to v14/v15 and ACC_HI to v09.
# v28 e0/e1/e2 = 0xE000/0x6000/0x8000, e3 = digit shift, e7 = 16.

# Field-mask selection follows the plane being refilled (pos/8 + 3): planes
# 0..23 use e0; planes 24..39 use e1 (d1) and e2 (bit 7, into the second
# ring).  The mask written now is consumed three slots later by the MAC.
.macro pb3_wide5_slot pos, e, code, hi, g, clo, chi, cg, pcode, phi, pg, b
    vmadn $v08, \code, \clo, VE_\e
    vmadn $v08, \hi,   \chi, VE_\e
    .if \b
    vmadn $v08, \g, \cg, VE_\e
    .endif
    .if \pos < 288
    lpv   \code, 0, (\pos+32), a0
    .endif
    .if \pos < 168
    vand  \phi, \pcode, $v28, e(0)
    .elseif \pos < 296
    vand  \phi, \pcode, $v28, e(1)
    vand  \pg,  \pcode, $v28, e(2)
    .endif
.endm

.macro pb3_wide5_bytes base, clo, chi, cg, b
    pb3_wide5_slot (\base+0),  0, $v00, $v01, $v11, \clo, \chi, \cg, $v06, $v07, $v10, \b
    pb3_wide5_slot (\base+8),  1, $v02, $v03, $v12, \clo, \chi, \cg, $v00, $v01, $v11, \b
    pb3_wide5_slot (\base+16), 2, $v04, $v05, $v13, \clo, \chi, \cg, $v02, $v03, $v12, \b
    pb3_wide5_slot (\base+24), 3, $v06, $v07, $v10, \clo, \chi, \cg, $v04, $v05, $v13, \b
    pb3_wide5_slot (\base+32), 4, $v00, $v01, $v11, \clo, \chi, \cg, $v06, $v07, $v10, \b
    pb3_wide5_slot (\base+40), 5, $v02, $v03, $v12, \clo, \chi, \cg, $v00, $v01, $v11, \b
    pb3_wide5_slot (\base+48), 6, $v04, $v05, $v13, \clo, \chi, \cg, $v02, $v03, $v12, \b
    pb3_wide5_slot (\base+56), 7, $v06, $v07, $v10, \clo, \chi, \cg, $v04, $v05, $v13, \b
.endm

.Lentry5wide:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 8
    mtc2  t0, $v30.e0
    li    t0, 16
    mtc2  t0, $v30.e1
    li    t0, 32
    mtc2  t0, $v30.e2
    li    t0, 64
    mtc2  t0, $v30.e3
    li    t0, 256
    mtc2  t0, $v30.e4
    li    t0, 1
    mtc2  t0, $v30.e5

    # Zero-point correction, -16*sum(x). Per-lane and total sums fit int16.
    vmudn $v10, $v00, $v30, e(5)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(5)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    # Coefficients, all from this digit plane: 256*x for the low five bits,
    # 8*x40/48/56 - 256*x_lo for d0, 64*x40/48 - 256*x_lo for d1, and
    # 16*x56 / 32*x56 - 256*x_lo for the two split bit-7 fields.
    vmudn $v16, $v00, $v30, e(4)
    vmudn $v17, $v05, $v30, e(0)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(4)
    vmudn $v19, $v06, $v30, e(0)
    vsub  $v19, $v19, $v18
    vmudn $v20, $v02, $v30, e(4)
    vmudn $v21, $v07, $v30, e(0)
    vsub  $v21, $v21, $v20
    vmudn $v22, $v03, $v30, e(4)
    vmudn $v23, $v05, $v30, e(3)
    vsub  $v23, $v23, $v22
    vmudn $v24, $v07, $v30, e(1)
    vsub  $v24, $v24, $v22
    vmudn $v25, $v04, $v30, e(4)
    vmudn $v26, $v06, $v30, e(3)
    vsub  $v26, $v26, $v25
    vmudn $v27, $v07, $v30, e(2)
    vsub  $v27, $v27, $v25

    li    t0, 0xe000
    mtc2  t0, $v28.e0
    li    t0, 0x6000
    mtc2  t0, $v28.e1
    li    t0, 0x8000
    mtc2  t0, $v28.e2
    li    t0, 16
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide5_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide5_shift_set:
    mtc2  t0, $v28.e3

.Lblk5wide:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide5_bytes 0,   $v16, $v17, $v17, 0
    pb3_wide5_bytes 64,  $v18, $v19, $v19, 0
    pb3_wide5_bytes 128, $v20, $v21, $v21, 0
    pb3_wide5_bytes 192, $v22, $v23, $v24, 1
    pb3_wide5_bytes 256, $v25, $v26, $v27, 1

    vsar  $v08, COP2_ACC_MD
    vsar  $v09, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide5_add
    nop
    vmudl $v14, $v08, $v28, e(3)
    vmudn $v08, $v08, $v28, e(3)
    vmudn $v09, $v09, $v28, e(3)
    vor   $v09, $v09, $v14
    beqz  a2, .Lwide5_store
    nop
.Lwide5_add:
    lqv   $v14, 0, 16, a3
    lqv   $v15, 0, 0, a3
    vaddc $v08, $v08, $v14
    vadd  $v09, $v09, $v15
.Lwide5_store:
    sqv   $v09, 0, 0, a3
    sqv   $v08, 0, 16, a3
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
    addiu t0, a2, -2
    bnez  t0, .Lwide5_done
    nop
    lqv   $v11, 0, 320, a0
    sqv   $v11, 0, 32, a3
.Lwide5_done:
#endif
    bne   a0, fp, .Lblk5wide
    addiu a0, a0, PB3_STAGE_REC
    jr    ra
    nop

# Exact-fit five-bit tail: 24 planes, 32 real columns.  Columns 24..31 carry
# d0 in planes 0..7 bits 5..7 and d1 in planes 8..15 bits 5..6; planes 16..23
# are the low five bits of columns 16..23.  Two masked calls, then one
# unmasked call for planes 16..23.
.macro pb3_wide5_tail_slot pos, e, code, hi, clo, chi, pcode, phi
    vmadn $v08, \code, \clo, VE_\e
    .if \pos < 128
    vmadn $v08, \hi, \chi, VE_\e
    .endif
    .if \pos < 160
    lpv   \code, 0, (\pos+32), a0
    .endif
    .if \pos < 40
    vand  \phi, \pcode, $v28, e(0)
    .elseif \pos < 104
    vand  \phi, \pcode, $v28, e(1)
    .endif
.endm

.macro pb3_wide5_tail_bytes base, clo, chi
    pb3_wide5_tail_slot (\base+0),  0, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide5_tail_slot (\base+8),  1, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide5_tail_slot (\base+16), 2, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide5_tail_slot (\base+24), 3, $v06, $v07, \clo, \chi, $v04, $v05
    pb3_wide5_tail_slot (\base+32), 4, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide5_tail_slot (\base+40), 5, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide5_tail_slot (\base+48), 6, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide5_tail_slot (\base+56), 7, $v06, $v07, \clo, \chi, $v04, $v05
.endm

#if !PEBBLE_TIL06
.Lentry5wide_tail:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 8
    mtc2  t0, $v30.e0
    li    t0, 64
    mtc2  t0, $v30.e3
    li    t0, 256
    mtc2  t0, $v30.e4
    li    t0, 1
    mtc2  t0, $v30.e5

    # Zero-point correction, -16*sum(x); columns 32..63 are zero.
    vmudn $v10, $v00, $v30, e(5)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(5)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    vmudn $v16, $v00, $v30, e(4)
    vmudn $v17, $v03, $v30, e(0)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(4)
    vmudn $v19, $v03, $v30, e(3)
    vsub  $v19, $v19, $v18
    vmudn $v20, $v02, $v30, e(4)

    li    t0, 0xe000
    mtc2  t0, $v28.e0
    li    t0, 0x6000
    mtc2  t0, $v28.e1
    li    t0, 16
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide5_tail_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide5_tail_shift_set:
    mtc2  t0, $v28.e3

.Lblk5wide_tail:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide5_tail_bytes 0,   $v16, $v17
    pb3_wide5_tail_bytes 64,  $v18, $v19
    pb3_wide5_tail_bytes 128, $v20, $v21

    vsar  $v08, COP2_ACC_MD
    vsar  $v09, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide5_tail_add
    nop
    vmudl $v14, $v08, $v28, e(3)
    vmudn $v08, $v08, $v28, e(3)
    vmudn $v09, $v09, $v28, e(3)
    vor   $v09, $v09, $v14
    beqz  a2, .Lwide5_tail_store
    nop
.Lwide5_tail_add:
    lqv   $v14, 0, 16, a3
    lqv   $v15, 0, 0, a3
    vaddc $v08, $v08, $v14
    vadd  $v09, $v09, $v15
.Lwide5_tail_store:
    sqv   $v09, 0, 0, a3
    sqv   $v08, 0, 16, a3
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
    addiu t0, a2, -2
    bnez  t0, .Lwide5_tail_done
    nop
    lqv   $v11, 0, PB3_TAIL_CODE, a0
    sqv   $v11, 0, 32, a3
.Lwide5_tail_done:
#endif
    bne   a0, fp, .Lblk5wide_tail
    addiu a0, a0, PB3_TAIL_STAGE_REC
    jr    ra
    nop
#endif /* !PEBBLE_TIL06 */

.purgem pb3_wide5_bytes
.purgem pb3_wide5_slot
.purgem pb3_wide5_tail_bytes
.purgem pb3_wide5_tail_slot

#if PEBBLE_TIL06
# Mixed 4/5-bit T64TIL06 records.  A full 4-bit record is 32 byte planes
# (256 B), the exact-fit tail 16 planes (128 B).  Plane p's byte holds
# column p in the low nibble and column p+32 (tail: p+16) in the high
# nibble, stored u = code + 8 (zero point 8).
#
# LPV b = b<<8.  Multiply the byte by 256*x_p and the 0xF0-masked byte by
# 16*x_{p+32} - 256*x_p:
#   (lo+16hi)*256*256*x_p + 16hi*256*(16*x_hi - 256*x_p)
#     = 2^16*(lo*x_p + hi*x_{p+32}),
# so every product is a multiple of 2^16, ACC_LO stays zero and the dot in
# ACC_HI:MD is exact.  The digit shifts (8192/64/64) and the output ABI are
# the same as the five/six-bit kernels; only the coefficients and the mask
# differ.  The tail's columns 32..63 are zero in x16.
.macro pb3_wide4_slot pos, e, code, hi, clo, chi, pcode, phi
    vmadn $v08, \code, \clo, VE_\e
    vmadn $v08, \hi, \chi, VE_\e
    .if \pos < 224
    lpv   \code, 0, (\pos+32), a0
    .endif
    .if \pos < 232
    vand  \phi, \pcode, $v28, e(0)
    .endif
.endm

.macro pb3_wide4_bytes base, clo, chi
    pb3_wide4_slot (\base+0),  0, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide4_slot (\base+8),  1, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide4_slot (\base+16), 2, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide4_slot (\base+24), 3, $v06, $v07, \clo, \chi, $v04, $v05
    pb3_wide4_slot (\base+32), 4, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide4_slot (\base+40), 5, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide4_slot (\base+48), 6, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide4_slot (\base+56), 7, $v06, $v07, \clo, \chi, $v04, $v05
.endm

.Lentry4wide:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 1
    mtc2  t0, $v30.e0
    li    t0, 16
    mtc2  t0, $v30.e1
    li    t0, 256
    mtc2  t0, $v30.e2

    # Zero-point correction, -8*sum(x). Per-lane and total sums fit int16.
    vmudn $v10, $v00, $v30, e(0)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(0)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    # Low-nibble coefficient 256*x_p; high-nibble 16*x_{p+32} - 256*x_p.
    vmudn $v16, $v00, $v30, e(2)
    vmudn $v17, $v04, $v30, e(1)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(2)
    vmudn $v19, $v05, $v30, e(1)
    vsub  $v19, $v19, $v18
    vmudn $v20, $v02, $v30, e(2)
    vmudn $v21, $v06, $v30, e(1)
    vsub  $v21, $v21, $v20
    vmudn $v22, $v03, $v30, e(2)
    vmudn $v23, $v07, $v30, e(1)
    vsub  $v23, $v23, $v22

    li    t0, 0xf000
    mtc2  t0, $v28.e0
    li    t0, 8
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide4_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide4_shift_set:
    mtc2  t0, $v28.e3

.Lblk4wide:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide4_bytes 0,   $v16, $v17
    pb3_wide4_bytes 64,  $v18, $v19
    pb3_wide4_bytes 128, $v20, $v21
    pb3_wide4_bytes 192, $v22, $v23

    vsar  $v08, COP2_ACC_MD
    vsar  $v13, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide4_add
    nop
    # Shift the signed dot as two limbs; VMUDL obtains unsigned carry.
    vmudl $v09, $v08, $v28, e(3)
    vmudn $v08, $v08, $v28, e(3)
    vmudn $v13, $v13, $v28, e(3)
    vor   $v13, $v13, $v09
    beqz  a2, .Lwide4_store
    nop
.Lwide4_add:
    lqv   $v11, 0, 16, a3
    lqv   $v12, 0, 0, a3
    vaddc $v08, $v08, $v11
    vadd  $v13, $v13, $v12   # signed high word fits (|I| <= 2^30)
.Lwide4_store:
    sqv   $v13, 0, 0, a3
    sqv   $v08, 0, 16, a3
    bne   a0, fp, .Lblk4wide
    addiu a0, a0, 256
    jr    ra
    nop

# 4-bit exact-fit tail: 16 planes, 32 real columns; column p in the low
# nibble and p+16 in the high nibble.  Columns 32..63 are zero in x16.
.macro pb3_wide4_tail_slot pos, e, code, hi, clo, chi, pcode, phi
    vmadn $v08, \code, \clo, VE_\e
    vmadn $v08, \hi, \chi, VE_\e
    .if \pos < 96
    lpv   \code, 0, (\pos+32), a0
    .endif
    .if \pos < 104
    vand  \phi, \pcode, $v28, e(0)
    .endif
.endm

.macro pb3_wide4_tail_bytes base, clo, chi
    pb3_wide4_tail_slot (\base+0),  0, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide4_tail_slot (\base+8),  1, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide4_tail_slot (\base+16), 2, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide4_tail_slot (\base+24), 3, $v06, $v07, \clo, \chi, $v04, $v05
    pb3_wide4_tail_slot (\base+32), 4, $v00, $v01, \clo, \chi, $v06, $v07
    pb3_wide4_tail_slot (\base+40), 5, $v02, $v03, \clo, \chi, $v00, $v01
    pb3_wide4_tail_slot (\base+48), 6, $v04, $v05, \clo, \chi, $v02, $v03
    pb3_wide4_tail_slot (\base+56), 7, $v06, $v07, \clo, \chi, $v04, $v05
.endm

#if !PEBBLE_TIL06
.Lentry4wide_tail:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 1
    mtc2  t0, $v30.e0
    li    t0, 16
    mtc2  t0, $v30.e1
    li    t0, 256
    mtc2  t0, $v30.e2

    # Zero-point correction, -8*sum(x); columns 32..63 are zero.
    vmudn $v10, $v00, $v30, e(0)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(0)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    vmudn $v16, $v00, $v30, e(2)
    vmudn $v17, $v02, $v30, e(1)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(2)
    vmudn $v19, $v03, $v30, e(1)
    vsub  $v19, $v19, $v18

    li    t0, 0xf000
    mtc2  t0, $v28.e0
    li    t0, 8
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide4_tail_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide4_tail_shift_set:
    mtc2  t0, $v28.e3

.Lblk4wide_tail:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide4_tail_bytes 0,  $v16, $v17
    pb3_wide4_tail_bytes 64, $v18, $v19

    vsar  $v08, COP2_ACC_MD
    vsar  $v13, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide4_tail_add
    nop
    vmudl $v09, $v08, $v28, e(3)
    vmudn $v08, $v08, $v28, e(3)
    vmudn $v13, $v13, $v28, e(3)
    vor   $v13, $v13, $v09
    beqz  a2, .Lwide4_tail_store
    nop
.Lwide4_tail_add:
    lqv   $v11, 0, 16, a3
    lqv   $v12, 0, 0, a3
    vaddc $v08, $v08, $v11
    vadd  $v13, $v13, $v12
.Lwide4_tail_store:
    sqv   $v13, 0, 0, a3
    sqv   $v08, 0, 16, a3
    bne   a0, fp, .Lblk4wide_tail
    addiu a0, a0, 128
    jr    ra
    nop
#endif /* !PEBBLE_TIL06 */

.purgem pb3_wide4_bytes
.purgem pb3_wide4_slot
.purgem pb3_wide4_tail_bytes
.purgem pb3_wide4_tail_slot
#endif /* PEBBLE_TIL06 */
#else
.macro pb3_wide_slot pos, e, code, hi, coefflo, coeffhi, pcode, phi
    vmadn $v08, \code, \coefflo, VE_\e
    vmadn $v08, \hi,   \coeffhi, VE_\e
    .if \pos < 352
    lpv   \code, 0, (\pos+32), a0
    .endif
    .if \pos < 360
    vand  \phi, \pcode, $v28, e(0)
    .endif
.endm

.macro pb3_wide_bytes base, coefflo, coeffhi
    pb3_wide_slot (\base+0), 0, $v00, $v01, \coefflo, \coeffhi, $v06, $v07
    pb3_wide_slot (\base+8), 1, $v02, $v03, \coefflo, \coeffhi, $v00, $v01
    pb3_wide_slot (\base+16), 2, $v04, $v05, \coefflo, \coeffhi, $v02, $v03
    pb3_wide_slot (\base+24), 3, $v06, $v07, \coefflo, \coeffhi, $v04, $v05
    pb3_wide_slot (\base+32), 4, $v00, $v01, \coefflo, \coeffhi, $v06, $v07
    pb3_wide_slot (\base+40), 5, $v02, $v03, \coefflo, \coeffhi, $v00, $v01
    pb3_wide_slot (\base+48), 6, $v04, $v05, \coefflo, \coeffhi, $v02, $v03
    pb3_wide_slot (\base+56), 7, $v06, $v07, \coefflo, \coeffhi, $v04, $v05
.endm

.Lentry6wide:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 4
    mtc2  t0, $v30.e0
    li    t0, 16
    mtc2  t0, $v30.e1
    li    t0, 64
    mtc2  t0, $v30.e2
    li    t0, 256
    mtc2  t0, $v30.e3
    li    t0, 1
    mtc2  t0, $v30.e4

    # Zero-point correction, -32*sum(x). Per-lane and total sums fit int16.
    vmudn $v10, $v00, $v30, e(4)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(4)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    vmudn $v16, $v00, $v30, e(3)
    vmudn $v17, $v06, $v30, e(0)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(3)
    vmudn $v19, $v07, $v30, e(0)
    vsub  $v19, $v19, $v18
    vmudn $v20, $v02, $v30, e(3)
    vmudn $v21, $v06, $v30, e(1)
    vsub  $v21, $v21, $v20
    vmudn $v22, $v03, $v30, e(3)
    vmudn $v23, $v07, $v30, e(1)
    vsub  $v23, $v23, $v22
    vmudn $v24, $v04, $v30, e(3)
    vmudn $v25, $v06, $v30, e(2)
    vsub  $v25, $v25, $v24
    vmudn $v26, $v05, $v30, e(3)
    vmudn $v27, $v07, $v30, e(2)
    vsub  $v27, $v27, $v26

    li    t0, 0xc000
    mtc2  t0, $v28.e0
    li    t0, 32
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide_shift_set:
    mtc2  t0, $v28.e1

.Lblk6wide:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide_bytes 0,   $v16, $v17
    pb3_wide_bytes 64,  $v18, $v19
    pb3_wide_bytes 128, $v20, $v21
    pb3_wide_bytes 192, $v22, $v23
    pb3_wide_bytes 256, $v24, $v25
    pb3_wide_bytes 320, $v26, $v27

    vsar  $v08, COP2_ACC_MD
    vsar  $v13, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide_add
    nop
    # Shift the signed dot as two limbs; VMUDL obtains unsigned carry.
    vmudl $v09, $v08, $v28, e(1)
    vmudn $v08, $v08, $v28, e(1)
    vmudn $v13, $v13, $v28, e(1)
    vor   $v13, $v13, $v09
    beqz  a2, .Lwide_store
    nop
.Lwide_add:
    lqv   $v11, 0, 16, a3
    lqv   $v12, 0, 0, a3
    vaddc $v08, $v08, $v11
    vadd  $v13, $v13, $v12   # signed high word fits (|I| <= 2^30)
.Lwide_store:
    sqv   $v13, 0, 0, a3
    sqv   $v08, 0, 16, a3
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
#if PEBBLE_D2
    /* Two-digit commands stop after pass 1, so that is where the CPU's
     * recombine needs the FP16 scales (pass 2 would have copied them). */
    addiu t0, s6, -2
    bnez  t0, .Lwide_scale_p2
    nop
    addiu t0, a2, -1
    beqz  t0, .Lwide_scale_copy
    nop
.Lwide_scale_p2:
#endif
    addiu t0, a2, -2
    bnez  t0, .Lwide_done
    nop
.Lwide_scale_copy:
    lqv   $v11, 0, 384, a0
#if PEBBLE_TIL04
    sqv   $v11, 0, 32, a3     /* 16 B of FP16 row scales */
#else
    lqv   $v12, 0, 400, a0
    sqv   $v11, 0, 32, a3
    sqv   $v12, 0, 48, a3
#endif
.Lwide_done:
#endif
    bne   a0, fp, .Lblk6wide
    addiu a0, a0, PB3_STAGE_REC
    jr    ra
    nop

#if PEBBLE_EXACT_FIT
# Exact-fit tail group: 24 byte planes (192 B) + 16 B FP16 scales.
# Columns 0..23 are the low six bits of planes 0..23; columns 24..31 are the
# high two bits, field g of columns 24..31 riding in planes 8g..8g+7 and
# weighted 4/16/64 (the same field packing the full record uses at 48..63).
# Three pb3_wide_bytes calls cover the 24 planes; the scale copy is at 192.
.Lentry6wide_tail:
    lqv   $v00, 0, 0, a1
    lqv   $v01, 0, 16, a1
    lqv   $v02, 0, 32, a1
    lqv   $v03, 0, 48, a1
    lqv   $v04, 0, 64, a1
    lqv   $v05, 0, 80, a1
    lqv   $v06, 0, 96, a1
    lqv   $v07, 0, 112, a1

    li    t0, 4
    mtc2  t0, $v30.e0
    li    t0, 16
    mtc2  t0, $v30.e1
    li    t0, 64
    mtc2  t0, $v30.e2
    li    t0, 256
    mtc2  t0, $v30.e3
    li    t0, 1
    mtc2  t0, $v30.e4

    # Zero-point correction, -32*sum(x); columns 32..63 are zero in the packet.
    vmudn $v10, $v00, $v30, e(4)
    .irp reg,$v01,$v02,$v03,$v04,$v05,$v06,$v07
    vmadn $v10, \reg, $v30, e(4)
    .endr
    vsar  $v10, COP2_ACC_LO
    mfc2  t0, $v10.e0
    .irp ix,1,2,3,4,5,6,7
    mfc2  t1, $v10.e\ix
    addu  t0, t0, t1
    .endr
    negu  t0, t0
    mtc2  t0, $v29.e0
    vxor  $v15, $v15, $v15
    vor   $v29, $v15, $v29, e(0)

    vmudn $v16, $v00, $v30, e(3)
    vmudn $v17, $v03, $v30, e(0)
    vsub  $v17, $v17, $v16
    vmudn $v18, $v01, $v30, e(3)
    vmudn $v19, $v03, $v30, e(1)
    vsub  $v19, $v19, $v18
    vmudn $v20, $v02, $v30, e(3)
    vmudn $v21, $v03, $v30, e(2)
    vsub  $v21, $v21, $v20

    li    t0, 0xc000
    mtc2  t0, $v28.e0
    li    t0, 32
    mtc2  t0, $v28.e7
    bnez  a2, .Lwide_tail_shift_set
    li    t0, 64
    li    t0, 8192
.Lwide_tail_shift_set:
    mtc2  t0, $v28.e1

.Lblk6wide_tail:
    addiu a3, a3, PB3_OUT_REC
    vmudh $v09, $v29, $v28, e(7)
    lpv   $v00, 0, 0, a0
    lpv   $v02, 0, 8, a0
    lpv   $v04, 0, 16, a0
    lpv   $v06, 0, 24, a0
    vand  $v01, $v00, $v28, e(0)
    vand  $v03, $v02, $v28, e(0)
    vand  $v05, $v04, $v28, e(0)
    vand  $v07, $v06, $v28, e(0)
    pb3_wide_bytes 0,   $v16, $v17
    pb3_wide_bytes 64,  $v18, $v19
    pb3_wide_bytes 128, $v20, $v21

    vsar  $v08, COP2_ACC_MD
    vsar  $v13, COP2_ACC_HI
    addiu t0, a2, -2
    beqz  t0, .Lwide_tail_add
    nop
    vmudl $v09, $v08, $v28, e(1)
    vmudn $v08, $v08, $v28, e(1)
    vmudn $v13, $v13, $v28, e(1)
    vor   $v13, $v13, $v09
    beqz  a2, .Lwide_tail_store
    nop
.Lwide_tail_add:
    lqv   $v11, 0, 16, a3
    lqv   $v12, 0, 0, a3
    vaddc $v08, $v08, $v11
    vadd  $v13, $v13, $v12
.Lwide_tail_store:
    sqv   $v13, 0, 0, a3
    sqv   $v08, 0, 16, a3
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
#if PEBBLE_D2
    /* Two-digit commands stop after pass 1 (see the full-record kernel). */
    addiu t0, s6, -2
    bnez  t0, .Lwide_tail_scale_p2
    nop
    addiu t0, a2, -1
    beqz  t0, .Lwide_tail_scale_copy
    nop
.Lwide_tail_scale_p2:
#endif
    addiu t0, a2, -2
    bnez  t0, .Lwide_tail_done
    nop
.Lwide_tail_scale_copy:
    lqv   $v11, 0, PB3_TAIL_CODE, a0
    sqv   $v11, 0, 32, a3
.Lwide_tail_done:
#endif
    bne   a0, fp, .Lblk6wide_tail
    addiu a0, a0, PB3_TAIL_STAGE_REC
    jr    ra
    nop
#endif

.purgem pb3_wide_bytes
.purgem pb3_wide_slot
#endif
