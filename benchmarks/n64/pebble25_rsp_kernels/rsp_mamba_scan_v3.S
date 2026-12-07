# Pebble-25M RSP Mamba scan v3 (d_state = 128, 1,216 rows/layer).
#
# One RSPQ command scans ntiles 4-row x 128-n int16 state tiles:
#   state[row][n] (Q15, in/out), B[128]/C[128] (Q15), rc[row] = (r_q15, c_q15).
# For each element:
#   st' = sat16((st*r + B*c + 0x4000) >> 15)       (VMULF rounds once, VMACF adds)
#   dot = (sum_n st'[n]*C[n]) >> 16                (int32, Q14, floor)
# The dot is sum(HI) + (sum(MD) >> 16) over the eight 32-bit lane sums read
# from VSAR ACC_MD (bits 16..31) and ACC_HI (bits 32..47); VADDC on MD then
# VADD on HI carries the fraction sum into the integer half.  Exact while each
# lane's 16-product Q30 sum stays in signed 32 bits; the fixture generator
# asserts that bound and scales the inputs to it.
#
# DMEM map: saved state at 0x220 (0x200 B: partials at +0x20, dots at +0xA0);
# state tiles 0x420/0x820; B 0xC20; C 0xD20; rc 0xE20/0xE30. End 0xE40.
#
# Command payload (20 B incl. 4 B header):
#   +0  state RDRAM base (physical24, in the header word)
#   +4  BC RDRAM base: B[128] then C[128]
#   +8  rc RDRAM base: ntiles*4 rows x 4 B
#   +12 dots RDRAM base: ntiles*4 int32
#   +16 ntiles (rows must be a multiple of 4)

#include <rsp_queue.inc>

#define SC_PART   (%lo(SC_STATE) + 0x020)
#define SC_DOT    (%lo(SC_STATE) + 0x0A0)
#define SC_ST0    0x420
#define SC_ST1    0x820
#define SC_BQ     0xC20
#define SC_CQ     0xD20
#define SC_RC0    0xE20
#define SC_RC1    0xE30
#define SC_CMD_SIZE 20

    .data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand MambaScanV3Cmd_Run, SC_CMD_SIZE
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
SC_STATE: .ds.b 0x200
RSPQ_EndSavedState

    .text
    .set noreorder
    .set at

# One 64-n half of one row.
#   \st  DMEM address of the half (8 vectors, 128 B)
# Reads B from $v00..$v07 and C from $v08..$v15; r/c are $v26.e0/$v27.e0.
# Writes the updated half back and leaves VSAR MD/HI in $v24/$v25.
.macro SCAN_HALF st
    lqv  $v16, 0, 0x00, \st
    lqv  $v17, 0, 0x10, \st
    lqv  $v18, 0, 0x20, \st
    lqv  $v19, 0, 0x30, \st
    lqv  $v20, 0, 0x40, \st
    lqv  $v21, 0, 0x50, \st
    lqv  $v22, 0, 0x60, \st
    lqv  $v23, 0, 0x70, \st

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

    sqv  $v16, 0, 0x00, \st
    sqv  $v17, 0, 0x10, \st
    sqv  $v18, 0, 0x20, \st
    sqv  $v19, 0, 0x30, \st
    sqv  $v20, 0, 0x40, \st
    sqv  $v21, 0, 0x50, \st
    sqv  $v22, 0, 0x60, \st
    sqv  $v23, 0, 0x70, \st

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

# Sum the eight 32-bit lanes of $v24(low)/$v25(high) into t0 and store at \out.
# MD is unsigned 16-bit, HI is signed; sum(MD) + (sum(HI)<<16) is the exact
# 32-bit lane sum. Bounds: |lane| < 2^19, |row| < 2^22.
.macro SCAN_DOT out
    move  t0, zero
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

    move  t2, zero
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

    sll   t2, t2, 16
    addu  t0, t0, t2
    sw    t0, 0(\out)
.endm

# Load B (\b) and C (\c) 64-n halves from DMEM into $v00..$v07/$v08..$v15.
.macro SCAN_BC b, c
    li   t0, \b
    lqv  $v00, 0, 0x00, t0
    lqv  $v01, 0, 0x10, t0
    lqv  $v02, 0, 0x20, t0
    lqv  $v03, 0, 0x30, t0
    lqv  $v04, 0, 0x40, t0
    lqv  $v05, 0, 0x50, t0
    lqv  $v06, 0, 0x60, t0
    lqv  $v07, 0, 0x70, t0
    li   t0, \c
    lqv  $v08, 0, 0x00, t0
    lqv  $v09, 0, 0x10, t0
    lqv  $v10, 0, 0x20, t0
    lqv  $v11, 0, 0x30, t0
    lqv  $v12, 0, 0x40, t0
    lqv  $v13, 0, 0x50, t0
    lqv  $v14, 0, 0x60, t0
    lqv  $v15, 0, 0x70, t0
.endm

MambaScanV3Cmd_Run:
    move s7, ra
    lw   s5, CMD_ADDR(0, SC_CMD_SIZE)
    sll  s5, s5, 8
    srl  s5, s5, 8                  # state base, physical24
    move s2, s5
    lw   t6, CMD_ADDR(4, SC_CMD_SIZE)   # B/C base
    lw   t5, CMD_ADDR(8, SC_CMD_SIZE)   # rc base
    lw   k1, CMD_ADDR(12, SC_CMD_SIZE)  # dots base
    lw   s6, CMD_ADDR(16, SC_CMD_SIZE)  # tiles
    ctc2 zero, COP2_CTRL_VCO

    # B and C: 512 B, then tile 0 rc and state.
    move s0, t6
    li   s4, SC_BQ
    li   t0, 511
    move t1, zero
    jal  DMAIn
    nop

    move s0, t5
    li   s4, SC_RC0
    li   t0, 15
    move t1, zero
    jal  DMAInAsync
    nop
    addiu t5, t5, 16

    move s0, s5
    li   s4, SC_ST0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, s5, 1024

    li   s3, SC_ST0
    li   s1, SC_ST1
    li   a1, SC_RC0
    li   a2, SC_RC1
    li   k0, SC_DOT
    move fp, zero

.Ltile_loop:
    jal  DMAWaitIdle
    nop

    addiu t0, s6, -1
    beqz t0, .Lno_prefetch
    nop
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, s5, 1024

    move s0, t5
    move s4, a2
    li   t0, 15
    move t1, zero
    jal  DMAInAsync
    nop
    addiu t5, t5, 16
.Lno_prefetch:

    # Pass A: low 64 n of each of the four rows, park MD/HI partials.
    SCAN_BC SC_BQ, SC_CQ
    move t8, s3
    move t6, a1
    li   t9, SC_PART
    li   t7, 4
.Lrow_a:
    lh   t0, 0(t6)
    mtc2 t0, $v26.e0
    lh   t0, 2(t6)
    mtc2 t0, $v27.e0
    SCAN_HALF t8
    sqv  $v24, 0, 0x00, t9
    sqv  $v25, 0, 0x10, t9
    addiu t8, t8, 256
    addiu t6, t6, 4
    addiu t9, t9, 32
    addiu t7, t7, -1
    bnez t7, .Lrow_a
    nop

    # Pass B: high 64 n, add the parked partial, reduce once per row.
    SCAN_BC (SC_BQ + 128), (SC_CQ + 128)
    move t8, s3
    addiu t8, t8, 128
    move t6, a1
    li   t9, SC_PART
    sll  t4, fp, 4
    addu t4, k0, t4
    li   t7, 4
.Lrow_b:
    lh   t0, 0(t6)
    mtc2 t0, $v26.e0
    lh   t0, 2(t6)
    mtc2 t0, $v27.e0
    SCAN_HALF t8
    lqv  $v28, 0, 0x00, t9
    lqv  $v29, 0, 0x10, t9
    vaddc $v24, $v24, $v28
    vadd  $v25, $v25, $v29
    SCAN_DOT t4
    addiu t8, t8, 256
    addiu t6, t6, 4
    addiu t9, t9, 32
    addiu t4, t4, 4
    addiu t7, t7, -1
    bnez t7, .Lrow_b
    nop

    # Write the four updated rows out; they went back into the same buffer.
    move s0, s2
    move s4, s3
    li   t0, 1023
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, s2, 1024

    # Dots accumulate in DMEM; flush 128 B every 8 tiles.
    addiu fp, fp, 1
    li   t0, 8
    bne  fp, t0, .Lno_flush
    nop
    move s0, k1
    move s4, k0
    li   t0, 127
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu k1, k1, 128
    move fp, zero
.Lno_flush:

    # Swap state and rc double buffers.
    move t0, s3
    move s3, s1
    move s1, t0
    move t0, a1
    move a1, a2
    move a2, t0

    addiu s6, s6, -1
    bnez s6, .Ltile_loop
    nop

    # Flush a partial dot group and wait for the last state write.
    beqz fp, .Ldone
    nop
    move s0, k1
    move s4, k0
    sll  t0, fp, 4
    addiu t0, t0, -1
    move t1, zero
    jal  DMAOut
    nop
.Ldone:
    jal  DMAWaitIdle
    nop
    move ra, s7
    jr   ra
    nop

    .balign 8
