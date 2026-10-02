#include <rsp_queue.inc>

# Vectorized INT4 group-GEMV (K=64 per command), rows in vector lanes.
#
# Weight layout per 8-row block (256 B = 16 vectors): vector j, lane r is the big-endian
# u16 holding the unsigned 4-bit codes of columns 4j..4j+3 of row r (column 4j+k at
# bits 4k..4k+3). A command covers one 64-column group for `rows` rows (multiple of 32),
# rows stored block after block. Activation: 64 x int16 (128 B).
# Output per 8-row block (32 B): u16[8] low halves, then s16[8] high halves of the exact
# int32 dot sum(u * a), u = unsigned code 0..15. int32 = (hi << 16) | lo.
#
# Accumulation uses VMUDH/VMADH (signed x signed, product in ACC_MD/ACC_HI). Logic ops
# (VAND) only touch ACC_LO, but VMUDL overwrites the whole accumulator, so nibbles are
# unpacked into registers first (4 words = 16 vectors per segment) and then multiplied
# in an uninterrupted chain.

#define GV_ACT (%lo(GV_STATE) + 0x000)
#define GV_W0  (%lo(GV_STATE) + 0x080)
#define GV_W1  (%lo(GV_STATE) + 0x480)
#define GV_OUT (%lo(GV_STATE) + 0x880)
#define GV_CONSTS (%lo(GV_CONST_DATA))

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvVCmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
GV_STATE: .ds.b 0x900
RSPQ_EndSavedState

    .align 4
GV_CONST_DATA:
    .half 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F
    .half 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096
    .half 256, 256, 256, 256, 256, 256, 256, 256
    .half 16, 16, 16, 16, 16, 16, 16, 16

    .text

.macro unpack_word off, d0, d1, d2, d3
    lqv \d3, 0, \off, t8
    vand  \d0, \d3, $v24
    vmudl \d1, \d3, $v25
    vand  \d1, \d1, $v24
    vmudl \d2, \d3, $v26
    vand  \d2, \d2, $v24
    vmudl \d3, \d3, $v27
.endm

GemvVCmd_Run:
    # a0: weights (RDRAM), a1: activation int16[64], a2: output (RDRAM), a3: rows
    move s5, a0
    move s2, a2
    move s7, ra
    srl  s6, a3, 5                 # 32-row chunks remaining
    ctc2 zero, COP2_CTRL_VCO

    move s0, a1
    li   s4, GV_ACT
    li   t0, 127
    move t1, zero
    jal  DMAIn
    nop

    li   t0, GV_CONSTS
    lqv  $v24, 0, 0x00, t0
    lqv  $v25, 0, 0x10, t0
    lqv  $v26, 0, 0x20, t0
    lqv  $v27, 0, 0x30, t0
    li   t0, GV_ACT
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    lqv  $v20, 0, 0x40, t0
    lqv  $v21, 0, 0x50, t0
    lqv  $v22, 0, 0x60, t0
    lqv  $v23, 0, 0x70, t0

    # prefetch chunk 0 into buffer 0
    move s0, s5
    li   s4, GV_W0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
    li   s3, GV_W0                 # buffer being processed
    li   s1, GV_W1                 # buffer being prefetched

.Lv_chunk:
    jal  DMAWaitIdle               # current chunk landed, previous output written
    nop
    addiu t3, s6, -1
    beqz t3, .Lv_no_prefetch
    nop
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
.Lv_no_prefetch:
    move t8, s3                    # weight block pointer
    li   t9, GV_OUT                # output block pointer
    li   t6, 4                     # blocks per chunk

.Lv_block:
    unpack_word 0x00, $v00, $v01, $v02, $v03
    unpack_word 0x10, $v04, $v05, $v06, $v07
    unpack_word 0x20, $v08, $v09, $v10, $v11
    unpack_word 0x30, $v12, $v13, $v14, $v15
    vmudh $v28, $v00, $v16.e0
    vmadh $v28, $v01, $v16.e1
    vmadh $v28, $v02, $v16.e2
    vmadh $v28, $v03, $v16.e3
    vmadh $v28, $v04, $v16.e4
    vmadh $v28, $v05, $v16.e5
    vmadh $v28, $v06, $v16.e6
    vmadh $v28, $v07, $v16.e7
    vmadh $v28, $v08, $v17.e0
    vmadh $v28, $v09, $v17.e1
    vmadh $v28, $v10, $v17.e2
    vmadh $v28, $v11, $v17.e3
    vmadh $v28, $v12, $v17.e4
    vmadh $v28, $v13, $v17.e5
    vmadh $v28, $v14, $v17.e6
    vmadh $v28, $v15, $v17.e7
    vsar $v29, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    unpack_word 0x40, $v00, $v01, $v02, $v03
    unpack_word 0x50, $v04, $v05, $v06, $v07
    unpack_word 0x60, $v08, $v09, $v10, $v11
    unpack_word 0x70, $v12, $v13, $v14, $v15
    vmudh $v28, $v00, $v18.e0
    vmadh $v28, $v01, $v18.e1
    vmadh $v28, $v02, $v18.e2
    vmadh $v28, $v03, $v18.e3
    vmadh $v28, $v04, $v18.e4
    vmadh $v28, $v05, $v18.e5
    vmadh $v28, $v06, $v18.e6
    vmadh $v28, $v07, $v18.e7
    vmadh $v28, $v08, $v19.e0
    vmadh $v28, $v09, $v19.e1
    vmadh $v28, $v10, $v19.e2
    vmadh $v28, $v11, $v19.e3
    vmadh $v28, $v12, $v19.e4
    vmadh $v28, $v13, $v19.e5
    vmadh $v28, $v14, $v19.e6
    vmadh $v28, $v15, $v19.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_word 0x80, $v00, $v01, $v02, $v03
    unpack_word 0x90, $v04, $v05, $v06, $v07
    unpack_word 0xa0, $v08, $v09, $v10, $v11
    unpack_word 0xb0, $v12, $v13, $v14, $v15
    vmudh $v28, $v00, $v20.e0
    vmadh $v28, $v01, $v20.e1
    vmadh $v28, $v02, $v20.e2
    vmadh $v28, $v03, $v20.e3
    vmadh $v28, $v04, $v20.e4
    vmadh $v28, $v05, $v20.e5
    vmadh $v28, $v06, $v20.e6
    vmadh $v28, $v07, $v20.e7
    vmadh $v28, $v08, $v21.e0
    vmadh $v28, $v09, $v21.e1
    vmadh $v28, $v10, $v21.e2
    vmadh $v28, $v11, $v21.e3
    vmadh $v28, $v12, $v21.e4
    vmadh $v28, $v13, $v21.e5
    vmadh $v28, $v14, $v21.e6
    vmadh $v28, $v15, $v21.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    unpack_word 0xc0, $v00, $v01, $v02, $v03
    unpack_word 0xd0, $v04, $v05, $v06, $v07
    unpack_word 0xe0, $v08, $v09, $v10, $v11
    unpack_word 0xf0, $v12, $v13, $v14, $v15
    vmudh $v28, $v00, $v22.e0
    vmadh $v28, $v01, $v22.e1
    vmadh $v28, $v02, $v22.e2
    vmadh $v28, $v03, $v22.e3
    vmadh $v28, $v04, $v22.e4
    vmadh $v28, $v05, $v22.e5
    vmadh $v28, $v06, $v22.e6
    vmadh $v28, $v07, $v22.e7
    vmadh $v28, $v08, $v23.e0
    vmadh $v28, $v09, $v23.e1
    vmadh $v28, $v10, $v23.e2
    vmadh $v28, $v11, $v23.e3
    vmadh $v28, $v12, $v23.e4
    vmadh $v28, $v13, $v23.e5
    vmadh $v28, $v14, $v23.e6
    vmadh $v28, $v15, $v23.e7
    vsar $v28, COP2_ACC_MD
    vsar $v31, COP2_ACC_HI
    vaddc $v29, $v29, $v28
    vadd  $v30, $v30, $v31
    sqv  $v29, 0, 0x00, t9
    sqv  $v30, 0, 0x10, t9
    addiu t8, 256
    addiu t9, 32
    addiu t6, -1
    bnez t6, .Lv_block
    nop

    move s0, s2
    li   s4, GV_OUT
    li   t0, 127
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, 128
    move t0, s3                    # swap buffers
    move s3, s1
    move s1, t0
    addiu s6, -1
    bnez s6, .Lv_chunk
    nop

    jal  DMAWaitIdle
    nop
    move ra, s7
    jr ra
    nop
