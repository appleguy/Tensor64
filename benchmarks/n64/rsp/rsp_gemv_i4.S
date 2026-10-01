#include <rsp_queue.inc>

#define GEMV_I4_WEIGHT   (%lo(GEMV_I4_STATE) + 0x000)
#define GEMV_I4_ACT      (%lo(GEMV_I4_STATE) + 0x800)
#define GEMV_I4_OUTPUT  (%lo(GEMV_I4_STATE) + 0xC00)
#define GEMV_I4_SIGN_MASK (%lo(GEMV_I4_STATE) + 0xC40)
#define GEMV_I4_THRESHOLD (%lo(GEMV_I4_STATE) + 0xC50)

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand GemvI4Cmd_Run, 16
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
GEMV_I4_STATE: .ds.b 0xC40
RSPQ_EndSavedState

    .align 4
GEMV_I4_SIGN_MASK_DATA: .half -16, -16, -16, -16, -16, -16, -16, -16
GEMV_I4_THRESHOLD_DATA: .half 8, 8, 8, 8, 8, 8, 8, 8

    .text

GemvI4Cmd_Run:
    # a0: row-major signed INT4 weights; lower column occupies low nibble.
    # a1: signed INT8 activations widened to int16 in RDRAM.
    # a2: int32 output vector in RDRAM.
    # a3[31:16]: K, a3[15:0]: total output rows.
    # K must be 64/128/256/512; rows must be a multiple of the selected tile.
    move s5, a0
    move s1, a1
    move s2, a2
    move s7, ra                    # DMA helper calls overwrite the link register
    srl  s3, a3, 16                # K
    andi t3, a3, 0xFFFF            # remaining output tiles
    srl  t5, s3, 1                 # packed bytes per row (K/2)

    # Load constants for a VOR/VLT/VMRG sign extension. These operations may
    # write ACC_LO on some implementations, but this kernel accumulates and
    # reduces only ACC_MD and ACC_HI.
    li   t0, GEMV_I4_SIGN_MASK
    lqv  $v08, 0x0, 0x00, t0
    li   t0, GEMV_I4_THRESHOLD
    lqv  $v09, 0x0, 0x00, t0
    ctc2 zero, COP2_CTRL_VCO

    # Preserve the same logical 2 KiB INT16 tile dimensions as the matched
    # kernel. Its packed representation is exactly 512 bytes for each shape.
    li   s6, 16
    li   t0, 64
    beq  s3, t0, .Li4_tile_64
    nop
    li   s6, 8
    li   t0, 128
    beq  s3, t0, .Li4_tile_128
    nop
    li   s6, 4
    li   t0, 256
    beq  s3, t0, .Li4_tile_256
    nop
    li   s6, 2
    srl  t3, t3, 1
    b    .Li4_tile_ready
    nop

.Li4_tile_64:
    srl  t3, t3, 4
    b    .Li4_tile_ready
    nop
.Li4_tile_128:
    srl  t3, t3, 3
    b    .Li4_tile_ready
    nop
.Li4_tile_256:
    srl  t3, t3, 2

.Li4_tile_ready:
    # Activation stays resident in DMEM and is reused across output tiles.
    move s0, s1
    li   s4, GEMV_I4_ACT
    sll  t0, s3, 1
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop
    move s1, t3                    # output tiles remaining

.Li4_output_tile:
    # Four packed bytes hold eight signed weights. Keep the packed tile in the
    # existing weight scratch and decode each group directly into v01.
    move s0, s5
    li   s4, GEMV_I4_WEIGHT
    li   t0, 511                   # 512-byte packed tile
    move t1, zero
    jal  DMAIn
    nop

    li   t7, GEMV_I4_WEIGHT        # packed row offset in the local tile
    move s0, zero                  # output row within this tile

.Li4_row:
    move t8, t7                    # current packed row
    li   t9, GEMV_I4_ACT
    sll  t0, s3, 1
    li   t4, GEMV_I4_ACT
    addu t4, t4, t0               # activation end pointer
    move t6, zero                  # first-product flag

.Li4_group:
    lbu  t0, 0(t8)
    lbu  t1, 1(t8)
    lbu  t2, 2(t8)
    lbu  s4, 3(t8)
    nop

    andi t3, t0, 0x000F
    mtc2 t3, $v01.e0
    srl  t3, t0, 4
    mtc2 t3, $v01.e1
    andi t3, t1, 0x000F
    mtc2 t3, $v01.e2
    srl  t3, t1, 4
    mtc2 t3, $v01.e3
    andi t3, t2, 0x000F
    mtc2 t3, $v01.e4
    srl  t3, t2, 4
    mtc2 t3, $v01.e5
    andi t3, s4, 0x000F
    mtc2 t3, $v01.e6
    srl  t3, s4, 4
    mtc2 t3, $v01.e7
    nop
    nop

    # x | 0xFFF0 is x-16; VCC selects it for raw nibble values x >= 8.
    vor  $v10, $v01, $v08
    vlt  $v11, $v01, $v09
    vmrg $v01, $v01, $v10
    lqv  $v02, 0x0, 0x00, t9
    beq  t6, zero, .Li4_first_product
    nop
    vmadh $v03, $v01, $v02
    b    .Li4_product_done
    nop
.Li4_first_product:
    vmudh $v03, $v01, $v02
.Li4_product_done:
    addiu t8, 4
    addiu t9, 16
    addiu t6, 1
    nop
    nop
    bne  t9, t4, .Li4_group
    nop

    # Reduce eight signed 32-bit lane accumulators into one exact int32 sum.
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

    sll  t1, s0, 2
    li   t2, GEMV_I4_OUTPUT
    addu t2, t2, t1
    sw   t0, 0(t2)

    addiu s0, 1
    addu t7, t7, t5
    nop
    nop
    bne  s0, s6, .Li4_row
    nop

    # Return the whole output tile to RDRAM once.
    move s0, s2
    li   s4, GEMV_I4_OUTPUT
    sll  t0, s6, 2
    addiu t0, -1
    move t1, zero
    jal  DMAOut
    nop

    addiu s5, 512
    sll  t0, s6, 2
    addu s2, s2, t0
    addiu s1, -1
    bnez s1, .Li4_output_tile
    nop

    move ra, s7
    jr ra
    nop
