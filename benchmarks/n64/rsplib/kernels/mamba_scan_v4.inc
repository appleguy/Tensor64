/* rsplib block: Mamba2 scan v4, one 128-state row (mode-3 fixed point).
 *
 * Contract (checked by test/gen_scan_fixture_v4.py and test/check_scan_v4.py):
 *   st    int32 S11.20, |st| <= 2^30 (saturated every step)
 *   dA15  u16 Q15 decay, 0..32767
 *   K     int32 in 2^-35 units, |K| <= 2^30
 *   Bq     int16, B block float
 *   Cq     int16, C block float
 *
 *   st'[j] = sat30( (st[j]*dA15 + Bq[j]*K + 16384) >> 15 )
 *   dot    = sum_j st'[j] * Cq[j]                    (exact int64, floor)
 *
 * sat30 clamps to [-2^30, 2^30] and is applied after the shift; the host model
 * in pebble_ops.c (PEBBLE_RSP_SCAN == 3) is the reference.
 *
 * Vector scheme, 8 elements per step.  ACC holds T + 16384 exactly:
 *   st_hi*dA15 << 16      VMADH   (st_hi signed high half of st)
 *   Bq*K_hi   << 16       VMADH   (K_hi signed high half of K)
 *   st_lo*dA15            VMADN   (st_lo unsigned low half)
 *   Bq*K_lo               VMADM   (K_lo unsigned low half)
 *   1*16384               VMADM
 * Bounds: |st_hi*dA15 + Bq*K_hi| <= 2^30, so the shifted pair is < 2^47;
 * st_lo*dA15 + Bq*K_lo + 16384 < 2^32; the sum stays inside signed 48 bits.
 *
 * st' = ACC >> 15 = 2*(ACC >> 16) + bit15(ACC).  VSAR reads ACC_HI (>>32),
 * ACC_MD (>>16) and ACC_LO (>>0); VADDC/VADD double the middle word with the
 * carry, VMUDL(Lo,2) pulls bit 15.  Three VLT/VMRG rounds clamp to +-2^30
 * (hi-clamp forces the low word to 0, so 2^30 is exactly representable).
 *
 * Dot: a second pass over the clamped planar row, four vectors per ACC load.
 * Per lane, four st_hi*Cq<<16 terms plus four st_lo*Cq terms stay below 2^47
 * (Cq <= 32767; Cq == -32768 with |st| == 2^30 reaches -2^47 exactly), so the
 * 48-bit lane sum is exact.  HI, MD and LO lanes are folded into an exact
 * int64 in GPR and written big-endian.
 *
 * Arguments (DMEM):
 *   a0  state row, low-16 plane (256 B); high-16 plane at a0 + 256
 *   a1  Bq[128]      (256 B)
 *   a2  Cq[128]      (256 B)
 *   a3  rc: u16 dA15 at +0, int32 K at +4
 *   v0  dot out: int32 high word at +0, int32 low word at +4 (big-endian)
 *   t5  constants: 4 x 16 B of {0x0001, 0x4000, 0x3FFF, 0xC000}
 * Clobbers a0-a3, t0-t9, v0, v1 and all vector registers.
 * Preserves s0-s7, k0, k1, fp, gp.
 */

# ---- body
    .balign 8
rsplib_mamba_scan_v4_row:
    lhu   t0, 0(a3)
    lw    t1, 4(a3)
    addiu a3, a0, 256             /* high-16 plane */
    mtc2  t0, $v04.e0             /* dA15 broadcast */
    sra   t6, t1, 16
    mtc2  t6, $v05.e0             /* K_hi */
    mtc2  t1, $v06.e0             /* K_lo */
    li    t6, 16384
    mtc2  t6, $v07.e0             /* rounding */
    lqv   $v13, 0, 0x00, t5       /* ones */
    lqv   $v28, 0, 0x10, t5       /* +0x4000 */
    lqv   $v29, 0, 0x20, t5       /* +0x3FFF */
    lqv   $v30, 0, 0x30, t5       /* -0x4000 */
    li    t6, 2
    mtc2  t6, $v31.e0             /* bit-15 extract */
    vxor  $v27, $v27, $v27        /* zero */

    /* Pass 1: update the row in place, clamped to +-2^30. */
    li    t9, 16
.Lv4_upd:
    lqv   $v18, 0, 0x00, a0       /* st_lo */
    lqv   $v19, 0, 0x00, a3       /* st_hi */
    lqv   $v02, 0, 0x00, a1       /* Bq */
    vmudh $v20, $v27, $v27        /* ACC = 0 */
    vmadh $v20, $v19, $v04.e0
    vmadh $v20, $v02, $v05.e0
    vmadn $v20, $v18, $v04.e0
    vmadm $v20, $v02, $v06.e0
    vmadm $v20, $v13, $v07.e0
    vsar  $v21, COP2_ACC_HI
    vsar  $v22, COP2_ACC_MD
    vsar  $v23, COP2_ACC_LO
    vaddc $v24, $v22, $v22        /* 2*MD, carry into HI */
    vadd  $v09, $v21, $v21        /* 2*HI + carry */
    vmudl $v25, $v23, $v31.e0     /* bit 15 of ACC */
    vor   $v08, $v24, $v25        /* low word of st' */
    vlt   $v10, $v09, $v28        /* v10 = min(Rhi, 0x4000) */
    vmrg  $v08, $v08, $v27        /* VCC = Rhi < 0x4000; hi-clamp -> low 0 */
    vor   $v09, $v10, $v10
    vlt   $v12, $v10, $v30        /* VCC = (Rhi < -0x4000) */
    vmrg  $v08, $v27, $v08        /* lo-clamp: low word = 0 */
    vmrg  $v09, $v30, $v10
    sqv   $v08, 0, 0x00, a0
    sqv   $v09, 0, 0x00, a3
    addiu a0, a0, 16
    addiu a3, a3, 16
    addiu a1, a1, 16
    addiu t9, t9, -1
    bnez  t9, .Lv4_upd
    nop

    /* Pass 2: exact dot over the clamped row. */
    addiu a0, a0, -256
    addiu a3, a3, -256
    li    t5, 0                   /* dot low 32 */
    li    v1, 0                   /* dot high 32 */
    li    t9, 4
.Lv4_chunk:
    vmudh $v20, $v27, $v27
    li    t8, 4
.Lv4_dot:
    lqv   $v10, 0, 0x00, a0
    lqv   $v11, 0, 0x00, a3
    lqv   $v03, 0, 0x00, a2
    vmadh $v20, $v11, $v03
    vmadn $v20, $v10, $v03
    addiu a0, a0, 16
    addiu a3, a3, 16
    addiu a2, a2, 16
    addiu t8, t8, -1
    bnez  t8, .Lv4_dot
    nop
    vsar  $v12, COP2_ACC_HI
    vsar  $v13, COP2_ACC_MD
    vsar  $v14, COP2_ACC_LO

    /* t0 = sum(HI lanes), t1 = sum(MD lanes), t2 = sum(LO lanes) */
    li    t0, 0
    li    t1, 0
    li    t2, 0
    mfc2  t4, $v12.e0
    addu  t0, t0, t4
    mfc2  t4, $v12.e1
    addu  t0, t0, t4
    mfc2  t4, $v12.e2
    addu  t0, t0, t4
    mfc2  t4, $v12.e3
    addu  t0, t0, t4
    mfc2  t4, $v12.e4
    addu  t0, t0, t4
    mfc2  t4, $v12.e5
    addu  t0, t0, t4
    mfc2  t4, $v12.e6
    addu  t0, t0, t4
    mfc2  t4, $v12.e7
    addu  t0, t0, t4
    mfc2  t4, $v13.e0
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e1
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e2
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e3
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e4
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e5
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e6
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v13.e7
    andi  t4, t4, 0xffff
    addu  t1, t1, t4
    mfc2  t4, $v14.e0
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e1
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e2
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e3
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e4
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e5
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e6
    andi  t4, t4, 0xffff
    addu  t2, t2, t4
    mfc2  t4, $v14.e7
    andi  t4, t4, 0xffff
    addu  t2, t2, t4

    /* dot64 += (t1 << 16) + t2 + (t0 << 32) */
    sll   t3, t1, 16
    srl   t4, t1, 16
    addu  t5, t5, t3
    sltu  t6, t5, t3
    addu  v1, v1, t4
    addu  v1, v1, t6
    addu  t5, t5, t2
    sltu  t6, t5, t2
    addu  v1, v1, t6
    addu  v1, v1, t0              /* sum(HI) << 32 */
    addiu t9, t9, -1
    bnez  t9, .Lv4_chunk
    nop

    sw    v1, 0(v0)
    sw    t5, 4(v0)
    jr    ra
    nop
