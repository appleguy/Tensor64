/* Driver: stream 4-row x 128-n state tiles through the Mamba scan block.
 *
 * Shell independent.  The page body gives the driver the block entry in v0
 * (unit stub) and the shell gives RSPLIB_ARG(n), RSPLIB_WORK, DMAIn/DMAOut.
 *
 * Args: 0 state (RDRAM, 1,024 B per tile, 4 rows x 256 B)
 *       1 ntiles
 *       2 B|C (RDRAM: B[128] Q15 then C[128] Q15, 512 B, constant per call)
 *       3 dots (RDRAM, 4 x int32 per tile, flushed 128 B every 8 tiles)
 *       4 rc (RDRAM, 4 x (r_q15, c_q15) = 16 B per tile)
 *       5 unused
 *
 * Block call: a0 state tile in DMEM, a1 rc, a2 B half, a3 C half, v0 partial
 * scratch, v1 dots slot.  The block preserves s0-s7, t4, t5, k0, k1, fp.
 *
 * Pipeline: two state/rc buffers.  Tile k is computed while tile k+1 is in
 * flight; after the block the driver waits out that prefetch, writes tile k
 * back and starts tile k+2 into the buffer just written.  The write of tile k
 * and the read of tile k+2 overlap the compute of tile k+1, so only a compute
 * shorter than 2 KB of DMA exposes transfer time.
 *
 * DMEM (RSPLIB_STAGE = 0x420):
 *   0x420 state A   0x820 state B   0xC20 B|C
 *   0xE20 rc A      0xE30 rc B      0xE40 partials (128 B)
 *   0xEC0 dots (128 B)              end 0xF40
 */
#define SC_ST0  (RSPLIB_STAGE + 0x000)
#define SC_ST1  (RSPLIB_STAGE + 0x400)
#define SC_BC   (RSPLIB_STAGE + 0x800)
#define SC_RC0  (RSPLIB_STAGE + 0xA00)
#define SC_RC1  (RSPLIB_STAGE + 0xA10)
#define SC_PART (RSPLIB_STAGE + 0xA20)
#define SC_DOTS (RSPLIB_STAGE + 0xAA0)

#define SS_RA   0x00
#define SS_K0   0x04
#define SS_K1   0x08
#define SS_FP   0x0C
#define SS_ENT  0x10

rsplib_drv_scan_stream:
    li    t0, RSPLIB_WORK
    sw    ra, SS_RA(t0)
    sw    k0, SS_K0(t0)
    sw    k1, SS_K1(t0)
    sw    fp, SS_FP(t0)
    sw    v0, SS_ENT(t0)          /* block entry from the unit stub */

    lw    s1, RSPLIB_ARG(0)
    sll   s1, s1, 8
    srl   s1, s1, 8               /* rspq keeps the command id up here */
    move  k0, s1                  /* tile 0 RDRAM */
    lw    s2, RSPLIB_ARG(1)       /* tiles */
    lw    t3, RSPLIB_ARG(2)       /* B|C */
    lw    k1, RSPLIB_ARG(3)       /* dots group cursor */
    lw    t5, RSPLIB_ARG(4)       /* rc */

    move  s0, t3                  /* B and C: 512 B, once per command */
    li    s4, SC_BC
    li    t0, 511
    jal   DMAIn
    li    t1, 0

    move  s0, t5                  /* tile 0 rc */
    li    s4, SC_RC0
    li    t0, 15
    jal   DMAIn
    li    t1, 0
    addiu t5, t5, 16

    move  s0, s1                  /* tile 0 state */
    li    s4, SC_ST0
    li    t0, 1023
    jal   DMAIn
    li    t1, 0
    addiu s1, s1, 1024

    li    s3, SC_ST0
    li    s5, SC_ST1
    li    s6, SC_RC0
    li    s7, SC_RC1
    move  fp, zero

    li    t2, 2                   /* tile 1, if it exists */
    slt   t2, s2, t2
    bnez  t2, .Lss_one
    nop
    move  s0, s1
    move  s4, s5
    li    t0, 1023
    jal   DMAInAsync
    li    t1, 0
    addiu s1, s1, 1024

    move  s0, t5
    move  s4, s7
    li    t0, 15
    jal   DMAInAsync
    li    t1, 0
    addiu t5, t5, 16
.Lss_one:

.Lss_tile:
    li    t2, RSPLIB_WORK
    lw    t1, SS_ENT(t2)
    move  a0, s3
    move  a1, s6
    li    a2, SC_BC
    addiu a3, a2, 256
    li    v0, SC_PART
    li    v1, SC_DOTS
    sll   t0, fp, 4
    addu  v1, v1, t0
    jalr  ra, t1
    nop

    jal   DMAWaitIdle             /* tile k+1 is now in the other buffer */
    nop

    move  s0, k0                  /* write tile k back */
    move  s4, s3
    li    t0, 1023
    jal   DMAOutAsync
    li    t1, 0

    li    t2, 3                   /* tile k+2, if it exists */
    slt   t2, s2, t2
    bnez  t2, .Lss_nopre
    nop
    move  s0, s1
    move  s4, s3
    li    t0, 1023
    jal   DMAInAsync
    li    t1, 0
    addiu s1, s1, 1024

    move  s0, t5
    move  s4, s6
    li    t0, 15
    jal   DMAInAsync
    li    t1, 0
    addiu t5, t5, 16
.Lss_nopre:
    addiu s2, s2, -1
    addiu k0, k0, 1024

    addiu fp, fp, 1               /* flush dots every 8 tiles, and at the end */
    li    t0, 8
    beq   fp, t0, .Lss_flush
    nop
    bnez  s2, .Lss_swap
    nop
.Lss_flush:
    move  s0, k1
    li    s4, SC_DOTS
    sll   t0, fp, 4
    addiu t0, t0, -1
    jal   DMAOut
    li    t1, 0
    addiu k1, k1, 128
    move  fp, zero
.Lss_swap:
    move  t0, s3
    move  s3, s5
    move  s5, t0
    move  t0, s6
    move  s6, s7
    move  s7, t0
    bnez  s2, .Lss_tile
    nop

    jal   DMAWaitIdle
    nop
    li    t0, RSPLIB_WORK
    lw    ra, SS_RA(t0)
    lw    k0, SS_K0(t0)
    lw    k1, SS_K1(t0)
    lw    fp, SS_FP(t0)
    jr    ra
    nop
