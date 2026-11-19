#include <rsp_queue.inc>

# W8 g32 group dots: out[r] = 256 * sum_c act[c] * code[r][c] (exact int32, wraps mod 2^32)
# for one 32-column group of `rows` rows (multiple of 32).
#
# Weight layout is the T64FHW01 group-major slab: row r of the group is 32 contiguous
# signed bytes. LPV widens each byte into the high byte of an int16 lane (code << 8), so
# VMUDH/VMADH against the int16 activation yields 256 * dot, which is the contract the C
# reference falcon_w8_gemv() calls readout(): the CPU applies the per-group Q0.15 scale.
# Lane partials are summed on the RSP scalar unit as in GemvCmd_RunI8K128.

#define W8_ACT  (%lo(W8_STATE) + 0x000)
#define W8_W0   (%lo(W8_STATE) + 0x040)
#define W8_W1   (%lo(W8_STATE) + 0x440)
#define W8_OUT  (%lo(W8_STATE) + 0x840)

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvW8Cmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
W8_STATE: .ds.b 0x8C0
RSPQ_EndSavedState

    .text

GemvW8Cmd_Run:
    # a0: weights (RDRAM), 32 signed bytes per row
    # a1: activation int16[32] (RDRAM)
    # a2: int32 output[rows] (RDRAM)
    # a3: rows, multiple of 32
    move s5, a0
    move s2, a2
    move s7, ra
    srl  s6, a3, 5                 # 32-row chunks remaining

    move s0, a1
    li   s4, W8_ACT
    li   t0, 63
    move t1, zero
    jal  DMAIn
    nop
    li   t0, W8_ACT
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0

    # prefetch chunk 0 into buffer 0
    move s0, s5
    li   s4, W8_W0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
    li   s3, W8_W0                 # buffer being processed
    li   s1, W8_W1                 # buffer being prefetched

.Lw8_chunk:
    jal  DMAWaitIdle               # current chunk landed, previous output written
    nop
    addiu t3, s6, -1
    beqz t3, .Lw8_no_prefetch
    nop
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
.Lw8_no_prefetch:
    move t8, s3                    # weight row pointer
    li   t9, W8_OUT                # output word pointer
    li   t6, 32                    # rows per chunk

.Lw8_row:
    lpv  $v01, 0x0, 0x00, t8
    lpv  $v02, 0x0, 0x08, t8
    lpv  $v03, 0x0, 0x10, t8
    lpv  $v04, 0x0, 0x18, t8
    vmudh $v05, $v01, $v16
    vmadh $v05, $v02, $v17
    vmadh $v05, $v03, $v18
    vmadh $v05, $v04, $v19
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_HI
    move t0, zero
    mfc2 t1, $v06.e0
    mfc2 t2, $v07.e0
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e1
    mfc2 t2, $v07.e1
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e2
    mfc2 t2, $v07.e2
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e3
    mfc2 t2, $v07.e3
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e4
    mfc2 t2, $v07.e4
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e5
    mfc2 t2, $v07.e5
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e6
    mfc2 t2, $v07.e6
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v06.e7
    mfc2 t2, $v07.e7
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    sw   t0, 0(t9)
    addiu t8, 32
    addiu t9, 4
    addiu t6, -1
    nop                              # RSP scalar result latency before branch compare
    nop
    bnez t6, .Lw8_row
    nop

    move s0, s2
    li   s4, W8_OUT
    li   t0, 127
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, 128
    move t0, s3                    # swap buffers
    move s3, s1
    move s1, t0
    addiu s6, -1
    bnez s6, .Lw8_chunk
    nop

    jal  DMAWaitIdle
    nop
    move ra, s7
    jr ra
    nop
