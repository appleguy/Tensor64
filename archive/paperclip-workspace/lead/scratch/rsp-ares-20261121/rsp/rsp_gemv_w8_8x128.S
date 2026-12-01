#include <rsp_queue.inc>

# W8 128-column tile with two DISTINCT group64 raw dot outputs per row.
# Each out[r*2 + g] = uint32(256 * sum_{c in group g} act[c] * code[r][c]).
# The CPU MUST apply each group64 scale after that group’s raw sum, never
# apply a single scale across all 128 columns or round each 32-col half.
# Weight bank is 8 rows x 128 codes (1024B), two banks. 8-row chunks.
# This source is EXPERIMENTAL; assembled as relocatable ELF32 but not ROM-linked;
# no real RSP/SC64 execution or oracle parity.
#
# Weight layout is the proposed N64-specific row-major group64 tile: row r is 128 contiguous
# signed bytes. LPV widens each byte into the high byte of an int16 lane (code << 8), so
# VMUDH/VMADH against the int16 activation yields 256 * dot, which is the contract the C
# reference falcon_w8_gemv() calls readout(): the CPU applies the per-group Q0.15 scale.
# Lane partials are reduced on the RSP VU as in the existing W8 source.
# EXPERIMENTAL SOURCE-ADAPTED VARIANT: NOT physically run; exact-ROM link and parity check required,
# or run on physical hardware. Must pass oracle + source exact DMA control.

#define W8X128_ACT  (%lo(W8X128_STATE) + 0x000)
#define W8X128_W0   (%lo(W8X128_STATE) + 0x100)
#define W8X128_W1   (%lo(W8X128_STATE) + 0x500)
#define W8X128_OUT  (%lo(W8X128_STATE) + 0x900)

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvW8x128Cmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
W8X128_STATE: .ds.b 0x940
RSPQ_EndSavedState

    .text

GemvW8x128Cmd_Run:
    # a0: weights (RDRAM), 128 signed bytes per row, two group64s
    # a1: activation int16[128] (RDRAM)
    # a2: two consecutive int32 group64 partials per row (RDRAM)
    # a3: rows, multiple of 8
    move s5, a0
    move s2, a2
    move s7, ra
    srl  s6, a3, 3                 # 8-row chunks remaining

    move s0, a1
    li   s4, W8X128_ACT
    li   t0, 255
    move t1, zero
    jal  DMAIn
    nop
    li   t0, W8X128_ACT
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    lqv  $v20, 0, 0x40, t0
    lqv  $v21, 0, 0x50, t0
    lqv  $v22, 0, 0x60, t0
    lqv  $v23, 0, 0x70, t0
    lqv  $v24, 0, 0x80, t0
    lqv  $v25, 0, 0x90, t0
    lqv  $v26, 0, 0xA0, t0
    lqv  $v27, 0, 0xB0, t0
    lqv  $v28, 0, 0xC0, t0
    lqv  $v29, 0, 0xD0, t0
    lqv  $v30, 0, 0xE0, t0
    lqv  $v31, 0, 0xF0, t0

    # prefetch chunk 0 into buffer 0
    move s0, s5
    li   s4, W8X128_W0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
    li   s3, W8X128_W0                 # buffer being processed
    li   s1, W8X128_W1                 # buffer being prefetched

.Lw8x128_chunk:
    jal  DMAWaitIdle               # current chunk landed, previous output written
    nop
    addiu t3, s6, -1
    beqz t3, .Lw8x128_no_prefetch
    nop
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
.Lw8x128_no_prefetch:
    move t8, s3                    # weight row pointer
    li   t9, W8X128_OUT                # output word pointer
    li   t6, 8                     # rows per chunk

.Lw8x128_row:
    lpv  $v01, 0x0, 0x00, t8
    lpv  $v02, 0x0, 0x08, t8
    lpv  $v03, 0x0, 0x10, t8
    lpv  $v04, 0x0, 0x18, t8
    lpv  $v10, 0x0, 0x20, t8
    lpv  $v11, 0x0, 0x28, t8
    lpv  $v12, 0x0, 0x30, t8
    lpv  $v13, 0x0, 0x38, t8
    vmudh $v05, $v01, $v16
    vmadh $v05, $v02, $v17
    vmadh $v05, $v03, $v18
    vmadh $v05, $v04, $v19
    vmadh $v05, $v10, $v20
    vmadh $v05, $v11, $v21
    vmadh $v05, $v12, $v22
    vmadh $v05, $v13, $v23
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_HI
    # Fold the 8 lanes' 32-bit partials (md = low 16 unsigned, hi = signed high 16) in the
    # vector unit: pairwise 1q, 2h, 4e; carries ride VCO from VADDC into VADD. Lane 0 ends
    # with the row sum mod 2^32 (hi:md), stored as one big-endian word.
    vaddc $v06, $v06, $v06.q1
    vadd  $v07, $v07, $v07.q1
    vaddc $v06, $v06, $v06.h2
    vadd  $v07, $v07, $v07.h2
    vaddc $v06, $v06, $v06.e4
    vadd  $v07, $v07, $v07.e4
    ssv  $v07, 0, 0, t9
    ssv  $v06, 0, 2, t9
    addiu t0, t8, 64                 # second group64 packed codes
    lpv  $v01, 0x0, 0x00, t0
    lpv  $v02, 0x0, 0x08, t0
    lpv  $v03, 0x0, 0x10, t0
    lpv  $v04, 0x0, 0x18, t0
    lpv  $v10, 0x0, 0x20, t0
    lpv  $v11, 0x0, 0x28, t0
    lpv  $v12, 0x0, 0x30, t0
    lpv  $v13, 0x0, 0x38, t0
    vmudh $v05, $v01, $v24
    vmadh $v05, $v02, $v25
    vmadh $v05, $v03, $v26
    vmadh $v05, $v04, $v27
    vmadh $v05, $v10, $v28
    vmadh $v05, $v11, $v29
    vmadh $v05, $v12, $v30
    vmadh $v05, $v13, $v31
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_HI
    # Fold the 8 lanes' 32-bit partials (md = low 16 unsigned, hi = signed high 16) in the
    # vector unit: pairwise 1q, 2h, 4e; carries ride VCO from VADDC into VADD. Lane 0 ends
    # with the row sum mod 2^32 (hi:md), stored as one big-endian word.
    vaddc $v06, $v06, $v06.q1
    vadd  $v07, $v07, $v07.q1
    vaddc $v06, $v06, $v06.h2
    vadd  $v07, $v07, $v07.h2
    vaddc $v06, $v06, $v06.e4
    vadd  $v07, $v07, $v07.e4
    ssv  $v07, 0, 4, t9
    ssv  $v06, 0, 6, t9
    addiu t8, 128
    addiu t9, 8
    addiu t6, -1
    nop                              # RSP scalar result latency before branch compare
    nop
    bnez t6, .Lw8x128_row
    nop

    move s0, s2
    li   s4, W8X128_OUT
    li   t0, 63
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, 64
    move t0, s3                    # swap buffers
    move s3, s1
    move s1, t0
    addiu s6, -1
    bnez s6, .Lw8x128_chunk
    nop

    jal  DMAWaitIdle
    nop
    move ra, s7
    jr ra
    nop
