#include <rsp_queue.inc>

# Vectorized INT16 Mamba2 State Scan & C-Dot Overlay (rows-of-64 in vector lanes)
#
# Processed in 8-row tiles (1024 B state per tile).
# Total rows per layer: 768 rows (96 tiles).
# Each row has N=64 int16 state elements (8 vectors).
#
# Inputs:
#   a0: RDRAM pointer to state[rows][64] (in/out, 128 B per row)
#   a1: RDRAM pointer to B_q15[64] (128 B) followed by C_q15[64] (128 B)
#   a2: RDRAM pointer to rc[rows][2] (r_q15, c_q15 pairs, 4 B per row)
#   a3: (tiles << 24) | (dots_rdram & 0x00FFFFFF)
#
# Outputs:
#   state in RDRAM updated in-place (128 B per row)
#   dots[rows] in RDRAM written as exact int32_t dot products (4 B per row)

#define MS_ST0    (%lo(MS_STATE) + 0x000)   # Buffer 0: 8 rows x 128 B = 1024 B
#define MS_ST1    (%lo(MS_STATE) + 0x400)   # Buffer 1: 8 rows x 128 B = 1024 B
#define MS_B      (%lo(MS_STATE) + 0x800)   # B_q15: 64 x int16 = 128 B
#define MS_C      (%lo(MS_STATE) + 0x880)   # C_q15: 64 x int16 = 128 B
#define MS_RC0    (%lo(MS_STATE) + 0x900)   # rc parameters buf 0: 8 rows x 4 B = 32 B
#define MS_RC1    (%lo(MS_STATE) + 0x920)   # rc parameters buf 1: 8 rows x 4 B = 32 B
#define MS_DOT0   (%lo(MS_STATE) + 0x940)   # dots output buf 0: 8 rows x 4 B = 32 B
#define MS_DOT1   (%lo(MS_STATE) + 0x960)   # dots output buf 1: 8 rows x 4 B = 32 B

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand MambaScanCmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
MS_STATE: .ds.b 0x980
RSPQ_EndSavedState

    .text

MambaScanCmd_Run:
    move s7, ra
    move s5, a0                    # s5: state RDRAM read pointer
    move s2, a0                    # s2: state RDRAM write pointer
    move t5, a2                    # t5: rc RDRAM read pointer
    lui  t6, 0x00FF
    ori  t6, t6, 0xFFFF
    and  t6, a3, t6                # t6: dots RDRAM write pointer
    srl  s6, a3, 24                # s6: tiles count (e.g. 96)
    ctc2 zero, COP2_CTRL_VCO

    # 1. DMA in B_q15 (128 B) and C_q15 (128 B)
    move s0, a1
    li   s4, MS_B
    li   t0, 255                   # 256 bytes total
    move t1, zero
    jal  DMAIn
    nop

    # 2. Load B_q15 into $v08..$v15
    li   t0, MS_B
    lqv  $v08, 0, 0x00, t0
    lqv  $v09, 0, 0x10, t0
    lqv  $v10, 0, 0x20, t0
    lqv  $v11, 0, 0x30, t0
    lqv  $v12, 0, 0x40, t0
    lqv  $v13, 0, 0x50, t0
    lqv  $v14, 0, 0x60, t0
    lqv  $v15, 0, 0x70, t0

    # 3. Load C_q15 into $v16..$v23
    li   t0, MS_C
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    lqv  $v20, 0, 0x40, t0
    lqv  $v21, 0, 0x50, t0
    lqv  $v22, 0, 0x60, t0
    lqv  $v23, 0, 0x70, t0

    # 4. Prefetch tile 0 state into MS_ST0
    move s0, s5
    li   s4, MS_ST0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024

    # 5. Prefetch tile 0 rc into MS_RC0
    move s0, t5
    li   s4, MS_RC0
    li   t0, 31
    move t1, zero
    jal  DMAInAsync
    nop
    addiu t5, 32

    li   s3, MS_ST0                # s3: current state buffer
    li   s1, MS_ST1                # s1: prefetch state buffer
    li   a1, MS_RC0                # a1: current rc buffer
    li   a2, MS_RC1                # a2: prefetch rc buffer
    li   a0, MS_DOT0               # a0: current dots buffer
    li   v0, MS_DOT1               # v0: next dots buffer

.Ltile_loop:
    jal  DMAWaitIdle               # wait for current tile and previous DMA out
    nop

    # Prefetch next tile if remaining > 1
    addiu t3, s6, -1
    beqz t3, .Lno_prefetch
    nop

    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024

    move s0, t5
    move s4, a2
    li   t0, 31
    move t1, zero
    jal  DMAInAsync
    nop
    addiu t5, 32

.Lno_prefetch:
    move t8, s3                    # t8: state buffer pointer
    move t9, a0                    # t9: dots buffer pointer
    move s4, a1                    # s4: rc buffer pointer
    li   t7, 8                     # 8 rows per tile

.Lrow_loop:
    lh   t1, 0(s4)                 # r_q15
    lh   t2, 2(s4)                 # c_q15
    mtc2 t1, $v26.e0
    mtc2 t2, $v27.e0

    # Load 8 state vectors (64 int16 elements)
    lqv  $v00, 0, 0x00, t8
    lqv  $v01, 0, 0x10, t8
    lqv  $v02, 0, 0x20, t8
    lqv  $v03, 0, 0x30, t8
    lqv  $v04, 0, 0x40, t8
    lqv  $v05, 0, 0x50, t8
    lqv  $v06, 0, 0x60, t8
    lqv  $v07, 0, 0x70, t8

    # State update: st[n] = (st[n] * r + B[n] * c + 0x4000) >> 15 (clamped)
    vmulf $v00, $v00, $v26.e0
    vmacf $v00, $v08, $v27.e0
    vmulf $v01, $v01, $v26.e0
    vmacf $v01, $v09, $v27.e0
    vmulf $v02, $v02, $v26.e0
    vmacf $v02, $v10, $v27.e0
    vmulf $v03, $v03, $v26.e0
    vmacf $v03, $v11, $v27.e0
    vmulf $v04, $v04, $v26.e0
    vmacf $v04, $v12, $v27.e0
    vmulf $v05, $v05, $v26.e0
    vmacf $v05, $v13, $v27.e0
    vmulf $v06, $v06, $v26.e0
    vmacf $v06, $v14, $v27.e0
    vmulf $v07, $v07, $v26.e0
    vmacf $v07, $v15, $v27.e0

    # Store updated state back to DMEM
    sqv  $v00, 0, 0x00, t8
    sqv  $v01, 0, 0x10, t8
    sqv  $v02, 0, 0x20, t8
    sqv  $v03, 0, 0x30, t8
    sqv  $v04, 0, 0x40, t8
    sqv  $v05, 0, 0x50, t8
    sqv  $v06, 0, 0x60, t8
    sqv  $v07, 0, 0x70, t8

    # Dot product: sum(st_new[n] * C[n]) in 48-bit accumulator
    vmudh $v28, $v00, $v16
    vmadh $v28, $v01, $v17
    vmadh $v28, $v02, $v18
    vmadh $v28, $v03, $v19
    vmadh $v28, $v04, $v20
    vmadh $v28, $v05, $v21
    vmadh $v28, $v06, $v22
    vmadh $v28, $v07, $v23

    # Extract 32-bit partials from all 8 lanes
    vsar $v28, COP2_ACC_MD
    vsar $v29, COP2_ACC_HI

    # Scalar horizontal reduction of the 8 lanes
    move t0, zero

    mfc2 t1, $v28.e0
    mfc2 t2, $v29.e0
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e1
    mfc2 t2, $v29.e1
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e2
    mfc2 t2, $v29.e2
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e3
    mfc2 t2, $v29.e3
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e4
    mfc2 t2, $v29.e4
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e5
    mfc2 t2, $v29.e5
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e6
    mfc2 t2, $v29.e6
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    mfc2 t1, $v28.e7
    mfc2 t2, $v29.e7
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    # Store exact int32 dot product to DMEM
    sw   t0, 0(t9)

    addiu t8, 128
    addiu t9, 4
    addiu s4, 4
    addiu t7, -1
    bnez t7, .Lrow_loop
    nop

    # DMA out updated state (1024 B) to RDRAM
    move s0, s2
    move s4, s3
    li   t0, 1023
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, 1024

    # DMA out dots (32 B) to RDRAM
    move s0, t6
    move s4, a0
    li   t0, 31
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu t6, 32

    # Swap state double buffers
    move t0, s3
    move s3, s1
    move s1, t0

    # Swap rc buffers
    move t0, a1
    move a1, a2
    move a2, t0

    # Swap dots buffers
    move t0, a0
    move a0, v0
    move v0, t0

    addiu s6, -1
    bnez s6, .Ltile_loop
    nop

    # Wait for final DMA out to finish
    jal  DMAWaitIdle
    nop

    move ra, s7
    jr   ra
    nop
