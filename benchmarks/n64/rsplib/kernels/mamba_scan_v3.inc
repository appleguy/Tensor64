/* rsplib block: Mamba2 scan update + C dot for one 4-row tile (d_state 128).
 *
 * Contract (checked by test/gen_scan_fixture.py and test/check_scan.py):
 *   st'[n] = sat16( (st[n]*r + B[n]*c + 0x4000) >> 15 )       Q15 state, Q15 r/B/c
 *   dot    = ( sum_n st'[n]*C[n] ) >> 16                      int32, Q14, floor
 * VMULF adds the single 0x8000 rounding at Q30; VMACF adds the B*c term with no
 * second rounding; the destination register is the saturated 16-bit result, so
 * the value stored is exactly sat16.  VMUDH/VMADH accumulate each 8-element
 * slice of the row as a 32-bit Q30 sum in ACC bits 16..47; VSAR MD/HI are that
 * sum's low and high halves, so sum(HI) + (sum(MD) >> 16) is floor(total>>16).
 * Bounds: one product <= 2^30.  Per lane, each 8-product half-row sum AND the
 * 16-product total must stay in signed 32 bits (a half can wrap while the total
 * fits); the fixture generator asserts both.  Sufficient for any state: the sum
 * of |C[n]| over the 16 n with the same n mod 8 is <= 65535.
 *
 * Arguments (driver `scan_stream`):
 *   a0 state tile in DMEM (4 rows x 256 B, low 64 n then high 64 n)
 *   a1 rc: 4 rows x (r_q15, c_q15), 4 B per row
 *   a2 B[128] Q15, a3 C[128] Q15 (a 64-n half is read at a time)
 *   v0 128 B partial scratch (4 rows x MD/HI)
 *   v1 dots: 4 x int32 big-endian
 * Clobbers a0-a3, v0, v1, t0-t3, t6-t9 and all vector registers.
 * Preserves s0-s7, t4, t5, k0, k1, fp, gp.
 *
 * DMEM staging layout (driver `scan_stream`, RSPLIB_STAGE = 0x420):
 *   0x420 state A, 0x820 state B, 0xC20 B|C, 0xE20 rc A, 0xE30 rc B,
 *   0xE40 partials, 0xEC0 dots.
 */
#define SCAN_ROW_BYTES 256

/* One 64-n half of one row: load, update in place, write back, leave the
 * Q30 partial in ACC and read VSAR MD/HI into $v24/$v25.
 * B is $v00..$v07, C is $v08..$v15, r/c are $v26/$v27 element 0. */
.macro SCAN_HALF st
    lqv   $v16, 0, 0x00, \st
    lqv   $v17, 0, 0x10, \st
    lqv   $v18, 0, 0x20, \st
    lqv   $v19, 0, 0x30, \st
    lqv   $v20, 0, 0x40, \st
    lqv   $v21, 0, 0x50, \st
    lqv   $v22, 0, 0x60, \st
    lqv   $v23, 0, 0x70, \st

    vmulf $v16, $v16, $v26.e0
    vmacf $v16, $v00, $v27.e0
    vmulf $v17, $v17, $v26.e0
    vmacf $v17, $v01, $v27.e0
    vmulf $v18, $v18, $v26.e0
    vmacf $v18, $v02, $v27.e0
    vmulf $v19, $v19, $v26.e0
    vmacf $v19, $v03, $v27.e0
    vmulf $v20, $v20, $v26.e0
    vmacf $v20, $v04, $v27.e0
    vmulf $v21, $v21, $v26.e0
    vmacf $v21, $v05, $v27.e0
    vmulf $v22, $v22, $v26.e0
    vmacf $v22, $v06, $v27.e0
    vmulf $v23, $v23, $v26.e0
    vmacf $v23, $v07, $v27.e0

    sqv   $v16, 0, 0x00, \st
    sqv   $v17, 0, 0x10, \st
    sqv   $v18, 0, 0x20, \st
    sqv   $v19, 0, 0x30, \st
    sqv   $v20, 0, 0x40, \st
    sqv   $v21, 0, 0x50, \st
    sqv   $v22, 0, 0x60, \st
    sqv   $v23, 0, 0x70, \st

    vmudh $v24, $v16, $v08
    vmadh $v24, $v17, $v09
    vmadh $v24, $v18, $v10
    vmadh $v24, $v19, $v11
    vmadh $v24, $v20, $v12
    vmadh $v24, $v21, $v13
    vmadh $v24, $v22, $v14
    vmadh $v24, $v23, $v15
    vsar  $v24, COP2_ACC_MD
    vsar  $v25, COP2_ACC_HI
.endm

/* Load one 64-n half of B and C into $v00..$v07 / $v08..$v15. */
.macro SCAN_BC b, c
    lqv   $v00, 0, 0x00, \b
    lqv   $v01, 0, 0x10, \b
    lqv   $v02, 0, 0x20, \b
    lqv   $v03, 0, 0x30, \b
    lqv   $v04, 0, 0x40, \b
    lqv   $v05, 0, 0x50, \b
    lqv   $v06, 0, 0x60, \b
    lqv   $v07, 0, 0x70, \b
    lqv   $v08, 0, 0x00, \c
    lqv   $v09, 0, 0x10, \c
    lqv   $v10, 0, 0x20, \c
    lqv   $v11, 0, 0x30, \c
    lqv   $v12, 0, 0x40, \c
    lqv   $v13, 0, 0x50, \c
    lqv   $v14, 0, 0x60, \c
    lqv   $v15, 0, 0x70, \c
.endm

/* Exact Q14 dot from the lane sums of the row.
 *
 * VMUDH/VMADH leave each lane's 32-bit Q30 sum in ACC bits 16..47: VSAR MD is
 * its low half (unsigned fraction), VSAR HI is its high half (signed integer
 * part), so lane = (HI << 16) + MD.  Summing the eight lanes' MD and HI
 * separately and folding the MD carry once is exact:
 *   floor(sum_lanes lane / 2^16) = sum(HI) + (sum(MD) >> 16)
 * Bounds: 8 x 16-bit MD <= 2^19 and 8 x signed HI <= 2^18, so no GPR wrap.
 * Valid while every half-row and full lane sum fits signed 32 bits. */
.macro SCAN_DOT out
    addu  t0, zero, zero
    mfc2  t1, $v24.e0
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e1
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e2
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e3
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e4
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e5
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e6
    andi  t1, t1, 0xffff
    addu  t0, t0, t1
    mfc2  t1, $v24.e7
    andi  t1, t1, 0xffff
    addu  t0, t0, t1

    addu  t2, zero, zero
    mfc2  t1, $v25.e0
    addu  t2, t2, t1
    mfc2  t1, $v25.e1
    addu  t2, t2, t1
    mfc2  t1, $v25.e2
    addu  t2, t2, t1
    mfc2  t1, $v25.e3
    addu  t2, t2, t1
    mfc2  t1, $v25.e4
    addu  t2, t2, t1
    mfc2  t1, $v25.e5
    addu  t2, t2, t1
    mfc2  t1, $v25.e6
    addu  t2, t2, t1
    mfc2  t1, $v25.e7
    addu  t2, t2, t1

    srl   t0, t0, 16
    addu  t2, t2, t0
    sw    t2, 0(\out)
.endm

# ---- body (test/check_scan.py runs this text after a prologue + break) ----

    addu  t8, a0, zero            /* state row */
    addu  t6, a1, zero            /* rc row */
    addu  t3, v0, zero            /* partial row */
    addu  t9, v1, zero            /* dots */
    li    t7, 4
    SCAN_BC a2, a3
.Lrow_a:
    lhu   t0, 0(t6)
    mtc2  t0, $v26.e0
    lhu   t0, 2(t6)
    mtc2  t0, $v27.e0
    SCAN_HALF t8
    sqv   $v24, 0, 0x00, t3
    sqv   $v25, 0, 0x10, t3
    addiu t8, t8, SCAN_ROW_BYTES
    addiu t6, t6, 4
    addiu t3, t3, 32
    addiu t7, t7, -1
    bnez  t7, .Lrow_a
    nop

    addiu a2, a2, 128
    addiu a3, a3, 128
    addu  t8, a0, zero
    addu  t6, a1, zero
    addu  t3, v0, zero
    addu  t9, v1, zero
    li    t7, 4
    SCAN_BC a2, a3
.Lrow_b:
    lhu   t0, 0(t6)
    mtc2  t0, $v26.e0
    lhu   t0, 2(t6)
    mtc2  t0, $v27.e0
    addiu t4, t8, 128
    SCAN_HALF t4
    lqv   $v28, 0, 0x00, t3
    lqv   $v29, 0, 0x10, t3
    vaddc $v24, $v24, $v28      /* MD: 16-bit sum, carry out in VCO */
    vadd  $v25, $v25, $v29      /* HI: sum + that carry; saturates only if a
                                 * full lane leaves signed 32 bits */
    SCAN_DOT t9
    addiu t8, t8, SCAN_ROW_BYTES
    addiu t6, t6, 4
    addiu t3, t3, 32
    addiu t9, t9, 4
    addiu t7, t7, -1
    bnez  t7, .Lrow_b
    nop
    jr    ra
    nop
