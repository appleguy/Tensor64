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

# Four-slot load/MAC schedule with the shift-and-refill vand lagged by one
# slot: the pair loaded in the previous slot is masked at the end of this one,
# four instructions after its LPV, so neither the load result nor the vand
# result is read back immediately (both were 1-instruction dependencies and
# cost ~130 issue slots per record on the RSP pipe model).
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
    bne   a0, t9, .Lblk6wide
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
    bne   a0, t9, .Lblk6wide_tail
    addiu a0, a0, PB3_TAIL_STAGE_REC
    jr    ra
    nop
#endif

.purgem pb3_wide_bytes
.purgem pb3_wide_slot
