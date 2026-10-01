#include <rsp_queue.inc>

#define GEMV_WEIGHT   (%lo(GEMV_STATE) + 0x000)
#define GEMV_ACT      (%lo(GEMV_STATE) + 0x800)
#define GEMV_OUTPUT   (%lo(GEMV_STATE) + 0xC00)

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvCmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
GEMV_STATE: .ds.b 0xC40
RSPQ_EndSavedState

    .text

GemvCmd_Run:
    # a0: signed INT8 values widened to int16, row-major matrix in RDRAM
    # a1: signed INT8 values widened to int16, input vector in RDRAM
    # a2: int32 output vector in RDRAM
    # a3[31:16]: K, a3[15:0]: total output rows.
    # K must be 64/128/256/512; rows must be a multiple of the selected tile.
    move s5, a0
    move s1, a1
    move s2, a2
    move s7, ra                    # DMA helper calls overwrite the link register
    srl  s3, a3, 16
    andi t3, a3, 0xFFFF            # remaining output rows
    sll  t5, s3, 1                 # K bytes

    # Keep the weight tile at 2048 bytes. The activation vector stays resident
    # in DMEM and is reused for each output row in the tile.
    li   s6, 16
    li   t0, 64
    beq  s3, t0, .Lgemv_tile_64
    nop
    li   s6, 8
    li   t0, 128
    beq  s3, t0, .Lgemv_tile_128
    nop
    li   s6, 4
    li   t0, 256
    beq  s3, t0, .Lgemv_tile_256
    nop
    li   s6, 2
    srl  t3, t3, 1
    b    .Lgemv_tile_ready
    nop

.Lgemv_tile_64:
    srl  t3, t3, 4
    b    .Lgemv_tile_ready
    nop
.Lgemv_tile_128:
    srl  t3, t3, 3
    b    .Lgemv_tile_ready
    nop
.Lgemv_tile_256:
    srl  t3, t3, 2

.Lgemv_tile_ready:
    # Load the activation once; K is a multiple of 8 halfwords and therefore
    # its byte count is 16-byte aligned.
    move s0, s1
    li   s4, GEMV_ACT
    addiu t0, t5, -1
    move t1, zero
    jal  DMAIn
    nop

.Lgemv_output_tile:
    # Each 2048-byte weight tile contains s6 rows of K int16 values.
    move s0, s5
    li   s4, GEMV_WEIGHT
    li   t0, 2047
    move t1, zero
    jal  DMAIn
    nop

    li   t7, GEMV_WEIGHT          # current row in the DMEM weight tile
    move t6, zero                 # row index within this tile

.Lgemv_row:
    move t8, t7
    li   t9, GEMV_ACT
    lqv  $v01, 0x0, 0x00, t8
    lqv  $v02, 0x0, 0x00, t9
    vmudh $v03, $v01, $v02       # signed int16 product, accumulated << 16
    addiu t8, 16
    addiu t9, 16
    li   t4, 16

.Lgemv_mac:
    lqv  $v01, 0x0, 0x00, t8
    lqv  $v02, 0x0, 0x00, t9
    vmadh $v03, $v01, $v02
    addiu t8, 16
    addiu t9, 16
    addiu t4, 16
    nop                              # RSP scalar result latency before branch compare
    nop
    bne  t4, t5, .Lgemv_mac
    nop

    # Each VU lane holds a signed 32-bit partial sum split across ACC_HI/MD.
    # Reduce all eight lane partials on the RSP scalar unit, then write one
    # exact int32 result per row to the local output tile.
    vsar $v04, COP2_ACC_MD
    vsar $v05, COP2_ACC_HI
    move t0, zero

    mfc2 t1, $v04.e0
    mfc2 t2, $v05.e0
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e1
    mfc2 t2, $v05.e1
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e2
    mfc2 t2, $v05.e2
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e3
    mfc2 t2, $v05.e3
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e4
    mfc2 t2, $v05.e4
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e5
    mfc2 t2, $v05.e5
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e6
    mfc2 t2, $v05.e6
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1
    mfc2 t1, $v04.e7
    mfc2 t2, $v05.e7
    sll  t2, 16
    andi t1, 0xFFFF
    or   t1, t1, t2
    addu t0, t0, t1

    sll  t1, t6, 2
    li   t2, GEMV_OUTPUT
    addu t2, t2, t1
    sw   t0, 0(t2)

    addiu t6, 1
    addu t7, t7, t5
    nop                              # RSP scalar result latency before branch compare
    nop
    bne  t6, s6, .Lgemv_row
    nop

    # Store this output tile to RDRAM. All selected tile sizes yield an
    # 8-byte-aligned transfer (64, 32, 16, or 8 bytes).
    move s0, s2
    li   s4, GEMV_OUTPUT
    sll  t0, s6, 2
    addiu t0, -1
    move t1, zero
    jal  DMAOut
    nop

    addiu s5, 2048
    sll  t0, s6, 2
    addu s2, s2, t0
    addiu t3, -1
    nop
    nop
    bnez t3, .Lgemv_output_tile
    nop

    move ra, s7
    jr ra
    nop
