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

#define GV_ACT0 (%lo(GV_STATE) + 0x000)
#define GV_ACT1 (%lo(GV_STATE) + 0x080)
#define GV_W0   (%lo(GV_STATE) + 0x100)
#define GV_W1   (%lo(GV_STATE) + 0x500)
#define GV_OUT0 (%lo(GV_STATE) + 0x900)
#define GV_OUT1 (%lo(GV_STATE) + 0x980)
#if T64_FALCON_RSP_EPILOGUE
#define GV_M0   (%lo(GV_STATE) + 0xA00)
#define GV_M1   (%lo(GV_STATE) + 0xA80)
#endif

#define GV_ACT GV_ACT0
#define GV_OUT GV_OUT0
#define GV_CONSTS (%lo(GV_CONST_DATA))

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvVCmd_Run, 16
    RSPQ_DefineCommand GemvVCmd_RunBatch, 16
#if T64_FALCON_RSP_EPILOGUE
    RSPQ_DefineCommand GemvVCmd_RunEpi, 24
#endif
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
#if T64_FALCON_RSP_EPILOGUE
GV_STATE: .ds.b 0xB00
#else
GV_STATE: .ds.b 0xA00
#endif
RSPQ_EndSavedState

    .align 4
GV_CONST_DATA:
    .half 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F, 0x000F
    .half 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096
    .half 256, 256, 256, 256, 256, 256, 256, 256
    .half 16, 16, 16, 16, 16, 16, 16, 16
#if T64_FALCON_RSP_EPILOGUE
    .half 1, 1, 1, 1, 1, 1, 1, 1
    .half 2, -32768, 16384, 0, 0, 0, 0, 0
#endif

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

.macro unpack_4words off0, off1, off2, off3
    # Stage 4 vector loads to hide the 3-cycle load-use hazard
    lqv  $v03, 0, \off0, t8
    lqv  $v07, 0, \off1, t8
    lqv  $v11, 0, \off2, t8
    lqv  $v15, 0, \off3, t8

    # Nibble 0 (bits 0..3): $v03 is ready (4 cycles since load)
    vand  $v00, $v03, $v24
    vand  $v04, $v07, $v24
    vand  $v08, $v11, $v24
    vand  $v12, $v15, $v24

    # Nibble 1 (bits 4..7): issue multiply shifts
    vmudl $v01, $v03, $v25
    vmudl $v05, $v07, $v25
    vmudl $v09, $v11, $v25
    vmudl $v13, $v15, $v25

    # Mask Nibble 1: $v01 ready (4 cycles since vmudl)
    vand  $v01, $v01, $v24
    vand  $v05, $v05, $v24
    vand  $v09, $v09, $v24
    vand  $v13, $v13, $v24

    # Nibble 2 (bits 8..11): issue multiply shifts
    vmudl $v02, $v03, $v26
    vmudl $v06, $v07, $v26
    vmudl $v10, $v11, $v26
    vmudl $v14, $v15, $v26

    # Mask Nibble 2: $v02 ready (4 cycles since vmudl)
    vand  $v02, $v02, $v24
    vand  $v06, $v06, $v24
    vand  $v10, $v10, $v24
    vand  $v14, $v14, $v24

    # Nibble 3 (bits 12..15): final multiply shift
    vmudl $v03, $v03, $v27
    vmudl $v07, $v07, $v27
    vmudl $v11, $v11, $v27
    vmudl $v15, $v15, $v27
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
    unpack_4words 0x00, 0x10, 0x20, 0x30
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
    unpack_4words 0x40, 0x50, 0x60, 0x70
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
    unpack_4words 0x80, 0x90, 0xa0, 0xb0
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
    unpack_4words 0xc0, 0xd0, 0xe0, 0xf0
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

#define GV_OUT_STRIDE 54272   /* SD_DOTS * 4 = 13568 * 4 */

GemvVCmd_RunBatch:
    # a0[23:0]: weights RDRAM
    # a1: act0 RDRAM
    # a2: [31:16] = rows, [15:0] = act_stride (bytes)
    # a3: out0 RDRAM
    move s5, a0                    # s5 = weights RDRAM ptr
    move s2, a3                    # s2 = out0 RDRAM ptr
    move s7, ra                    # s7 = saved return address
    andi t0, a2, 0xFFFF            # t0 = act_stride
    addu s3, a1, t0                # s3 = act1 RDRAM (temp use of s3)
    srl  s6, a2, 21                # s6 = chunk_count = rows >> 5
                                   #   (rows is [31:16], so >>16 then >>5 = >>21)
    ctc2 zero, COP2_CTRL_VCO

    # Compute out1 = out0 + hardcoded stride
    li   t0, GV_OUT_STRIDE
    addu v0, s2, t0                # v0 = out1 RDRAM ptr (persistent)

    # DMA in act0 (128 B)
    move s0, a1                    # s0 = act0 RDRAM
    li   s4, GV_ACT0
    li   t0, 127
    move t1, zero
    jal  DMAIn
    nop

    # DMA in act1 (128 B)   — s3 holds act1 RDRAM addr
    move s0, s3                    # s0 = act1 RDRAM
    li   s4, GV_ACT1
    li   t0, 127
    move t1, zero
    jal  DMAIn
    nop

    # Load unpack constants
    li   t0, GV_CONSTS
    lqv  $v24, 0, 0x00, t0
    lqv  $v25, 0, 0x10, t0
    lqv  $v26, 0, 0x20, t0
    lqv  $v27, 0, 0x30, t0

    # Prefetch first weight chunk into buffer 0
    move s0, s5
    li   s4, GV_W0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
    li   s3, GV_W0                 # s3 = current weight buffer
    li   s1, GV_W1                 # s1 = prefetch weight buffer

.Lv_b2_chunk:
    jal  DMAWaitIdle
    nop
    addiu t3, s6, -1
    beqz t3, .Lv_b2_no_prefetch
    nop
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
.Lv_b2_no_prefetch:
    move t8, s3                    # t8 = weight block pointer
    li   t9, GV_OUT0               # t9 = token 0 output pointer
    li   v1, GV_OUT1               # v1 = token 1 output pointer
    li   t6, 4                     # blocks per chunk
    li   t4, GV_ACT0               # t4 = act0 DMEM base
    li   t5, GV_ACT1               # t5 = act1 DMEM base

.Lv_b2_block:
    # ===== Segment 0 (cols 0-15): initialize accumulators =====
    lqv  $v16, 0, 0x00, t4         # act0[0:7]
    lqv  $v17, 0, 0x10, t4         # act0[8:15]
    lqv  $v18, 0, 0x00, t5         # act1[0:7]
    lqv  $v19, 0, 0x10, t5         # act1[8:15]
    unpack_4words 0x00, 0x10, 0x20, 0x30
    # Token 0 MAC chain
    vmudh $v20, $v00, $v16.e0
    vmadh $v20, $v01, $v16.e1
    vmadh $v20, $v02, $v16.e2
    vmadh $v20, $v03, $v16.e3
    vmadh $v20, $v04, $v16.e4
    vmadh $v20, $v05, $v16.e5
    vmadh $v20, $v06, $v16.e6
    vmadh $v20, $v07, $v16.e7
    vmadh $v20, $v08, $v17.e0
    vmadh $v20, $v09, $v17.e1
    vmadh $v20, $v10, $v17.e2
    vmadh $v20, $v11, $v17.e3
    vmadh $v20, $v12, $v17.e4
    vmadh $v20, $v13, $v17.e5
    vmadh $v20, $v14, $v17.e6
    vmadh $v20, $v15, $v17.e7
    vsar $v28, COP2_ACC_MD
    vsar $v29, COP2_ACC_HI
    # Token 1 MAC chain (reusing same $v00-$v15 weights)
    vmudh $v20, $v00, $v18.e0
    vmadh $v20, $v01, $v18.e1
    vmadh $v20, $v02, $v18.e2
    vmadh $v20, $v03, $v18.e3
    vmadh $v20, $v04, $v18.e4
    vmadh $v20, $v05, $v18.e5
    vmadh $v20, $v06, $v18.e6
    vmadh $v20, $v07, $v18.e7
    vmadh $v20, $v08, $v19.e0
    vmadh $v20, $v09, $v19.e1
    vmadh $v20, $v10, $v19.e2
    vmadh $v20, $v11, $v19.e3
    vmadh $v20, $v12, $v19.e4
    vmadh $v20, $v13, $v19.e5
    vmadh $v20, $v14, $v19.e6
    vmadh $v20, $v15, $v19.e7
    vsar $v22, COP2_ACC_MD
    vsar $v23, COP2_ACC_HI

    # ===== Segment 1 (cols 16-31): accumulate =====
    lqv  $v16, 0, 0x20, t4
    lqv  $v17, 0, 0x30, t4
    lqv  $v18, 0, 0x20, t5
    lqv  $v19, 0, 0x30, t5
    unpack_4words 0x40, 0x50, 0x60, 0x70
    vmudh $v20, $v00, $v16.e0
    vmadh $v20, $v01, $v16.e1
    vmadh $v20, $v02, $v16.e2
    vmadh $v20, $v03, $v16.e3
    vmadh $v20, $v04, $v16.e4
    vmadh $v20, $v05, $v16.e5
    vmadh $v20, $v06, $v16.e6
    vmadh $v20, $v07, $v16.e7
    vmadh $v20, $v08, $v17.e0
    vmadh $v20, $v09, $v17.e1
    vmadh $v20, $v10, $v17.e2
    vmadh $v20, $v11, $v17.e3
    vmadh $v20, $v12, $v17.e4
    vmadh $v20, $v13, $v17.e5
    vmadh $v20, $v14, $v17.e6
    vmadh $v20, $v15, $v17.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v28, $v28, $v20
    vadd  $v29, $v29, $v30
    # Token 1
    vmudh $v20, $v00, $v18.e0
    vmadh $v20, $v01, $v18.e1
    vmadh $v20, $v02, $v18.e2
    vmadh $v20, $v03, $v18.e3
    vmadh $v20, $v04, $v18.e4
    vmadh $v20, $v05, $v18.e5
    vmadh $v20, $v06, $v18.e6
    vmadh $v20, $v07, $v18.e7
    vmadh $v20, $v08, $v19.e0
    vmadh $v20, $v09, $v19.e1
    vmadh $v20, $v10, $v19.e2
    vmadh $v20, $v11, $v19.e3
    vmadh $v20, $v12, $v19.e4
    vmadh $v20, $v13, $v19.e5
    vmadh $v20, $v14, $v19.e6
    vmadh $v20, $v15, $v19.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v22, $v22, $v20
    vadd  $v23, $v23, $v30

    # ===== Segment 2 (cols 32-47): accumulate =====
    lqv  $v16, 0, 0x40, t4
    lqv  $v17, 0, 0x50, t4
    lqv  $v18, 0, 0x40, t5
    lqv  $v19, 0, 0x50, t5
    unpack_4words 0x80, 0x90, 0xa0, 0xb0
    vmudh $v20, $v00, $v16.e0
    vmadh $v20, $v01, $v16.e1
    vmadh $v20, $v02, $v16.e2
    vmadh $v20, $v03, $v16.e3
    vmadh $v20, $v04, $v16.e4
    vmadh $v20, $v05, $v16.e5
    vmadh $v20, $v06, $v16.e6
    vmadh $v20, $v07, $v16.e7
    vmadh $v20, $v08, $v17.e0
    vmadh $v20, $v09, $v17.e1
    vmadh $v20, $v10, $v17.e2
    vmadh $v20, $v11, $v17.e3
    vmadh $v20, $v12, $v17.e4
    vmadh $v20, $v13, $v17.e5
    vmadh $v20, $v14, $v17.e6
    vmadh $v20, $v15, $v17.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v28, $v28, $v20
    vadd  $v29, $v29, $v30
    vmudh $v20, $v00, $v18.e0
    vmadh $v20, $v01, $v18.e1
    vmadh $v20, $v02, $v18.e2
    vmadh $v20, $v03, $v18.e3
    vmadh $v20, $v04, $v18.e4
    vmadh $v20, $v05, $v18.e5
    vmadh $v20, $v06, $v18.e6
    vmadh $v20, $v07, $v18.e7
    vmadh $v20, $v08, $v19.e0
    vmadh $v20, $v09, $v19.e1
    vmadh $v20, $v10, $v19.e2
    vmadh $v20, $v11, $v19.e3
    vmadh $v20, $v12, $v19.e4
    vmadh $v20, $v13, $v19.e5
    vmadh $v20, $v14, $v19.e6
    vmadh $v20, $v15, $v19.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v22, $v22, $v20
    vadd  $v23, $v23, $v30

    # ===== Segment 3 (cols 48-63): accumulate =====
    lqv  $v16, 0, 0x60, t4
    lqv  $v17, 0, 0x70, t4
    lqv  $v18, 0, 0x60, t5
    lqv  $v19, 0, 0x70, t5
    unpack_4words 0xc0, 0xd0, 0xe0, 0xf0
    vmudh $v20, $v00, $v16.e0
    vmadh $v20, $v01, $v16.e1
    vmadh $v20, $v02, $v16.e2
    vmadh $v20, $v03, $v16.e3
    vmadh $v20, $v04, $v16.e4
    vmadh $v20, $v05, $v16.e5
    vmadh $v20, $v06, $v16.e6
    vmadh $v20, $v07, $v16.e7
    vmadh $v20, $v08, $v17.e0
    vmadh $v20, $v09, $v17.e1
    vmadh $v20, $v10, $v17.e2
    vmadh $v20, $v11, $v17.e3
    vmadh $v20, $v12, $v17.e4
    vmadh $v20, $v13, $v17.e5
    vmadh $v20, $v14, $v17.e6
    vmadh $v20, $v15, $v17.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v28, $v28, $v20
    vadd  $v29, $v29, $v30
    vmudh $v20, $v00, $v18.e0
    vmadh $v20, $v01, $v18.e1
    vmadh $v20, $v02, $v18.e2
    vmadh $v20, $v03, $v18.e3
    vmadh $v20, $v04, $v18.e4
    vmadh $v20, $v05, $v18.e5
    vmadh $v20, $v06, $v18.e6
    vmadh $v20, $v07, $v18.e7
    vmadh $v20, $v08, $v19.e0
    vmadh $v20, $v09, $v19.e1
    vmadh $v20, $v10, $v19.e2
    vmadh $v20, $v11, $v19.e3
    vmadh $v20, $v12, $v19.e4
    vmadh $v20, $v13, $v19.e5
    vmadh $v20, $v14, $v19.e6
    vmadh $v20, $v15, $v19.e7
    vsar $v20, COP2_ACC_MD
    vsar $v30, COP2_ACC_HI
    vaddc $v22, $v22, $v20
    vadd  $v23, $v23, $v30

    # ===== Store outputs for both tokens =====
    sqv  $v28, 0, 0x00, t9         # token 0 lo
    sqv  $v29, 0, 0x10, t9         # token 0 hi
    sqv  $v22, 0, 0x00, v1         # token 1 lo
    sqv  $v23, 0, 0x10, v1         # token 1 hi
    addiu t8, 256                  # advance weight pointer
    addiu t9, 32                   # advance token 0 output pointer
    addiu v1, 32                   # advance token 1 output pointer
    addiu t6, -1
    bnez t6, .Lv_b2_block
    nop

    # DMA out token 0 output (128 B, blocking)
    move s0, s2
    li   s4, GV_OUT0
    li   t0, 127
    move t1, zero
    jal  DMAOut
    nop
    addiu s2, 128

    # DMA out token 1 output (128 B, async — overlaps next chunk prefetch)
    move s0, v0
    li   s4, GV_OUT1
    li   t0, 127
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu v0, 128

    # Swap weight double buffers
    move t0, s3
    move s3, s1
    move s1, t0
    addiu s6, -1
    bnez s6, .Lv_b2_chunk
    nop

    jal  DMAWaitIdle
    nop
    move ra, s7
    jr   ra
    nop

#if T64_FALCON_RSP_EPILOGUE
GemvVCmd_RunEpi:
    # a0: weights RDRAM ptr
    # a1: activation int16[64] RDRAM ptr
    # a2: output int16[rows] RDRAM ptr (2 bytes per row)
    # a3: rows (multiple of 32)
    # CMD_ADDR(16, 24): meta_planar RDRAM ptr (32 bytes per 8 rows, 128 bytes per 32 rows)
    # CMD_ADDR(20, 24): sum_a (32-bit signed scalar)

    move s5, a0                    # s5 = weights RDRAM ptr
    move s2, a2                    # s2 = output RDRAM ptr
    move s7, ra                    # s7 = saved return address
    srl  s6, a3, 5                 # s6 = chunk_count (rows >> 5)
    ctc2 zero, COP2_CTRL_VCO

    lw   v0, CMD_ADDR(16, 24)      # v0 = meta_planar RDRAM ptr
    lw   t0, CMD_ADDR(20, 24)      # t0 = sum_a (32-bit signed scalar)

    # Precompute scalars from sum_a:
    # q = sum_a >> 11 (arithmetic shift)
    # r_sh5 = (sum_a & 2047) << 5
    sra  t3, t0, 11                # t3 = q
    andi t2, t0, 2047
    sll  t2, t2, 5                 # t2 = r_sh5

    # DMA in activation (128 B, blocking)
    move s0, a1
    li   s4, GV_ACT
    li   t0, 127
    move t1, zero
    jal  DMAIn
    nop

    # Load unpack constants into v24..v27
    li   t0, GV_CONSTS
    lqv  $v24, 0, 0x00, t0
    lqv  $v25, 0, 0x10, t0
    lqv  $v26, 0, 0x20, t0
    lqv  $v27, 0, 0x30, t0

    # Load activations into v16..v23
    li   t0, GV_ACT
    lqv  $v16, 0, 0x00, t0
    lqv  $v17, 0, 0x10, t0
    lqv  $v18, 0, 0x20, t0
    lqv  $v19, 0, 0x30, t0
    lqv  $v20, 0, 0x40, t0
    lqv  $v21, 0, 0x50, t0
    lqv  $v22, 0, 0x60, t0
    lqv  $v23, 0, 0x70, t0

    # Prefetch chunk 0 weights into GV_W0 (1024 B)
    move s0, s5
    li   s4, GV_W0
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024

    # Prefetch chunk 0 metadata into GV_M0 (128 B)
    move s0, v0
    li   s4, GV_M0
    li   t0, 127
    move t1, zero
    jal  DMAInAsync
    nop
    addiu v0, 128

    li   s3, GV_W0                 # s3 = current weight buffer
    li   s1, GV_W1                 # s1 = prefetch weight buffer
    li   t4, GV_M0                 # t4 = current metadata buffer
    li   v1, GV_M1                 # v1 = prefetch metadata buffer

.Lv_epi_chunk:
    jal  DMAWaitIdle               # wait for current weights/meta & prev output DMA
    nop
    addiu t1, s6, -1
    beqz t1, .Lv_epi_no_prefetch
    nop
    # Prefetch next weights chunk into s1 (1024 B)
    move s0, s5
    move s4, s1
    li   t0, 1023
    move t1, zero
    jal  DMAInAsync
    nop
    addiu s5, 1024
    # Prefetch next metadata chunk into v1 (128 B)
    move s0, v0
    move s4, v1
    li   t0, 127
    move t1, zero
    jal  DMAInAsync
    nop
    addiu v0, 128
.Lv_epi_no_prefetch:
    move t8, s3                    # weight block pointer
    move t5, t4                    # metadata block pointer
    li   t9, GV_OUT                # output block pointer (int16 per row)
    li   t6, 4                     # 4 blocks of 8 rows per chunk

.Lv_epi_block:
    # ===== 64-column INT4 Dot Product =====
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
    # Result of dot product is in v29 (lo) and v30 (hi)

    # ===== Vector Epilogue for 8 rows =====
    # Load planar metadata for these 8 rows
    lqv   $v02, 0, 0x00, t5        # v02 = scale_q15[0..7]
    lqv   $v03, 0, 0x10, t5        # v03 = zero_q11[0..7]

    # Load epilogue constants:
    # v01: [1, 1, 1, 1, 1, 1, 1, 1]
    # v15: [2, -32768, 16384, 0, 0, 0, 0, 0]
    li    t0, GV_CONSTS
    lqv   $v01, 0, 0x40, t0        # v01: all 1s
    lqv   $v15, 0, 0x50, t0        # v15: e0=2, e1=-32768, e2=16384

    # Setup scalar operands
    mtc2  t2, $v04.e0              # v04.e0 = r_sh5
    mtc2  t3, $v05.e0              # v05.e0 = q

    # 1. Term 2: (Z * r_sh5 + 0x8000) >> 16
    vmudm $v06, $v03, $v04.e0      # ACC = Z * r_sh5
    vmadn $v06, $v01, $v15.e1      # ACC += 1 * 0x8000
    vsar  $v06, COP2_ACC_MD        # v06 = term2

    # 2. Bias term: Z * q + term2
    vmudh $v07, $v03, $v05.e0      # ACC = Z * q
    vmadh $v07, $v06, $v01.e0      # ACC += term2 * 1
    vsar  $v07, COP2_ACC_MD        # v07 = bias_lo
    vsar  $v08, COP2_ACC_HI        # v08 = bias_hi

    # 3. Centered dot: dot - bias_term
    vsubc $v09, $v29, $v07         # v09 = c_lo
    vsub  $v10, $v30, $v08         # v10 = c_hi

    # 4. Multiply by scale: P = centered_dot * scale_q15 + 2^17
    vmudn $v11, $v09, $v02         # ACC = c_lo * scale (unsigned x signed)
    vmadh $v11, $v10, $v02         # ACC += c_hi * scale (signed x signed)
    vmadh $v11, $v01, $v15.e0      # ACC += 1 * 2 to ACC_MD (+2^17 rounding)
    vsar  $v11, COP2_ACC_MD        # v11 = vm2
    vsar  $v12, COP2_ACC_HI        # v12 = vh2

    # 5. Extract out = (vh2 << 14) | (vm2 >> 2)
    vmudl $v13, $v11, $v15.e2      # v13 = vm2 * 16384 >> 16 = vm2 >> 2
    vmudn $v14, $v12, $v15.e2      # v14 = 16384 * vh2 & 0xFFFF = vh2 << 14
    vor   $v15, $v13, $v14         # v15 = int16 out[0..7]

    # Store 16 bytes (8 int16 values) into DMEM output buffer
    sqv   $v15, 0, 0x00, t9
    addiu t8, 256                  # advance weight pointer
    addiu t9, 16                   # advance output pointer (16 B per 8 rows)
    addiu t5, 32                   # advance metadata pointer (32 B per 8 rows)
    addiu t6, -1
    bnez  t6, .Lv_epi_block
    nop

    # DMA out 64 bytes of output (async, overlaps next chunk)
    move s0, s2
    li   s4, GV_OUT
    li   t0, 63
    move t1, zero
    jal  DMAOutAsync
    nop
    addiu s2, 64

    # Swap double buffers:
    move t0, s3                    # swap weights
    move s3, s1
    move s1, t0

    move t0, t4                    # swap metadata
    move t4, v1
    move v1, t0

    addiu s6, -1
    bnez  s6, .Lv_epi_chunk
    nop

    jal  DMAWaitIdle
    nop
    move ra, s7
    jr   ra
    nop
#endif


