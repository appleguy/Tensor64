/* Driver: stream (ngroups x nblocks) tiles through a DMEM-resident kernel.
 *
 * Shell independent and width independent.  The unit stub passes
 *   v0 = bytes per block, a0 = kernel entry, v1 = value handed to the kernel
 * and the shell provides RSPLIB_ARG(n), RSPLIB_WORK, DMAIn, DMAOut and ra.
 *
 * Args: 0 blocks (RDRAM), 1 nblocks per group, 2 ngroups,
 *       3 coefficient tables (224 B per group), 4 output (nblocks*32 B per group)
 * nblocks * block bytes must fit RSPLIB_STAGE..0x1000.
 *
 * Kernel call: a0 first block, t9 LAST block, a1 coefficients, a3 output of
 * the first block (32 B scratch below it), v1 passthrough; returns with jr ra.
 * The kernel may use s0-s7, t0-t9, a0-a3, v0, v1 and every vector register.
 * It must leave k0, k1, fp and gp alone.
 *
 * Adapted from pebble25_rsp_v2/rsp_pebble_tile_v2_body.inc.
 */
#define TS_COEF  (RSPLIB_WORK + 0x000)
#define TS_SCR   (RSPLIB_WORK + 0x0E0)
#define TS_OUT0  (RSPLIB_WORK + 0x100)
#define TS_VARS  (RSPLIB_WORK + 0x1E0)

/* k0 input stride per group, fp output stride per group, k1 output (RDRAM) */
rsplib_drv_tile_stream:
    li    t0, TS_VARS
    sw    ra, 0(t0)
    sw    v1, 4(t0)
    sw    a0, 8(t0)
    lw    s1, RSPLIB_ARG(0)
    lw    s2, RSPLIB_ARG(1)
    lw    s3, RSPLIB_ARG(2)
    lw    s5, RSPLIB_ARG(3)
    lw    k1, RSPLIB_ARG(4)
    sll   s1, s1, 8                  /* rspq keeps the command ID up here */
    srl   s1, s1, 8
    sll   fp, s2, 5
    move  k0, $0
    move  t1, s2
1:  addiu t1, t1, -1
    bnez  t1, 1b
    addu  k0, k0, v0                 /* delay slot: nblocks * block bytes */
    subu  t1, k0, v0
    sw    t1, 12(t0)                 /* offset of the last block */

.Lts_group:
    move  s0, s1
    li    s4, RSPLIB_STAGE
    addiu t0, k0, -1
    jal   DMAIn
    li    t1, 0

    move  s0, s5
    li    s4, TS_COEF
    li    t0, 223
    jal   DMAIn
    li    t1, 0
    addiu s5, s5, 224

    /* zero the scratch and output slots: the kernel accumulates into them */
    vxor  $v00, $v00, $v00
    li    t0, TS_SCR
    addiu t1, t0, 32
    addu  t1, t1, fp
.Lts_zero:
    sqv   $v00, 0, 0, t0
    addiu t0, t0, 16
    bne   t0, t1, .Lts_zero
    nop

    li    t0, TS_VARS
    sw    s1, 16(t0)
    sw    s2, 20(t0)
    sw    s3, 24(t0)
    sw    s5, 28(t0)
    lw    v1, 4(t0)
    lw    t1, 8(t0)
    lw    t9, 12(t0)
    li    a0, RSPLIB_STAGE
    addu  t9, t9, a0
    li    a1, TS_COEF
    jalr  ra, t1
    li    a3, TS_OUT0

    li    t0, TS_VARS
    lw    s1, 16(t0)
    lw    s2, 20(t0)
    lw    s3, 24(t0)
    lw    s5, 28(t0)

    move  s0, k1
    li    s4, TS_OUT0
    addiu t0, fp, -1
    jal   DMAOut
    li    t1, 0
    addu  k1, k1, fp
    addu  s1, s1, k0
    addiu s3, s3, -1
    bnez  s3, .Lts_group
    nop

    li    t0, TS_VARS
    lw    ra, 0(t0)
    jr    ra
    nop
