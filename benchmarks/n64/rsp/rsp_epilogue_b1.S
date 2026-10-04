#include <rsp_queue.inc>

# Candidate B1 Chained RSP Row-Tile Epilogue (Item 3)
# Operates on an 8-row tile across multiple 64-column groups.
#
# Command EpilogueB1Cmd_Run:
#   Arguments:
#     a0: dots RDRAM ptr (stride = rows * 4 bytes per group)
#     a1: meta RDRAM ptr (stride = rows * 4 bytes per group)
#     a2: gsum RDRAM ptr (int32_t gsum[groups])
#     a3: out RDRAM ptr (6 vectors = 96 bytes per 8-row tile)
#     CMD_ADDR(16, 24): rows (multiple of 8)
#     CMD_ADDR(20, 24): groups (e.g. 8, 12, 22)
#
# Output layout per 8-row tile (96 bytes):
#   Offset 0x00: acc_dot_lo[8]  (uint16_t x 8 = 16 B)
#   Offset 0x10: acc_dot_md[8]  (uint16_t x 8 = 16 B)
#   Offset 0x20: acc_dot_hi[8]  (int16_t x 8  = 16 B)
#   Offset 0x30: acc_bias_lo[8] (uint16_t x 8 = 16 B)
#   Offset 0x40: acc_bias_md[8] (uint16_t x 8 = 16 B)
#   Offset 0x50: acc_bias_hi[8] (int16_t x 8  = 16 B)

#define E_DOTS  (%lo(E_SAVED_STATE) + 0x000)   # up to 36 * 32 = 1152 B
#define E_META  (%lo(E_SAVED_STATE) + 0x480)   # up to 36 * 32 = 1152 B
#define E_GSUM  (%lo(E_SAVED_STATE) + 0x900)   # up to 36 * 4  = 144 B
#define E_TMP   (%lo(E_SAVED_STATE) + 0x990)   # temp unpack buffer (32 B)
#define E_OUT   (%lo(E_SAVED_STATE) + 0x9B0)   # output buffer (96 B)

    .set noreorder
    .set noat

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand EpilogueB1Cmd_Run, 24
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
E_SAVED_STATE: .ds.b 0xA20
RSPQ_EndSavedState

    .text

EpilogueB1Cmd_Run:
    move s7, ra

    # Clean 24-bit physical RDRAM addresses (stripping any overlay/cmd bits from a0)
    sll  s5, a0, 8
    srl  s5, s5, 8                 # s5 = dots RDRAM base
    sll  s6, a1, 8
    srl  s6, s6, 8                 # s6 = meta RDRAM base
    sll  s2, a3, 8
    srl  s2, s2, 8                 # s2 = out RDRAM base
    sll  a2, a2, 8
    srl  a2, a2, 8                 # a2 = gsum RDRAM base

    lw   t6, CMD_ADDR(16, 24)      # t6 = rows
    lw   s1, CMD_ADDR(20, 24)      # s1 = groups
    move s3, t6                    # s3 = rows

    # Calculate pitch in RDRAM between groups: rows * 4 bytes
    sll  t8, s3, 2                 # t8 = pitch = rows * 4

    # 1. DMA in gsum (groups * 4 bytes, 1D transfer)
    move s0, a2                    # gsum RDRAM ptr
    li   s4, E_GSUM
    sll  t0, s1, 2                 # groups * 4 bytes
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop

    # Loop over 8-row tiles (num_tiles = rows / 8)
    srl  t9, s3, 3                 # t9 = num_tiles = rows / 8
    move k0, zero                  # k0 = tile index (0 .. num_tiles - 1)

.Ltile_loop:
    # Tile offset in RDRAM for current tile = k0 * 32 bytes
    sll  k1, k0, 5                 # k1 = k0 * 32

    # 2. DMA in dots for this tile across all groups:
    # (Use 1D async DMAs to prevent 12-bit hardware skip overflow when pitch = rows * 4 > 4095 bytes)
    addu s0, s5, k1                # dots RDRAM address for group 0, tile k0
    li   s4, E_DOTS
    move t3, s1                    # group counter = groups
.Ldma_dots_loop:
    li   t0, 31                    # 32 bytes (height = 1)
    move t1, zero
    jal  DMAInAsync
    nop
    addu s0, s0, t8                # s0 += pitch (rows * 4)
    addiu s4, s4, 32               # s4 += 32
    addiu t3, -1
    bnez t3, .Ldma_dots_loop
    nop

    # 3. DMA in meta for this tile across all groups:
    addu s0, s6, k1                # meta RDRAM address for group 0, tile k0
    li   s4, E_META
    move t3, s1                    # group counter = groups
.Ldma_meta_loop:
    li   t0, 31                    # 32 bytes (height = 1)
    move t1, zero
    jal  DMAInAsync
    nop
    addu s0, s0, t8                # s0 += pitch (rows * 4)
    addiu s4, s4, 32               # s4 += 32
    addiu t3, -1
    bnez t3, .Ldma_meta_loop
    nop

    # Wait for all tile DMAs to finish before starting computation
    jal  DMAWaitIdle
    nop

    # ===== Part A: Accumulate acc_dot across all groups =====
    li   t2, E_DOTS                # ptr to dots in DMEM
    li   t3, E_META                # ptr to meta in DMEM
    move t4, s1                    # group counter (groups .. 1)
    li   t5, E_TMP                 # temp unpack buffer

    # Group 0:
    lqv  $v02, 0, 0x00, t2         # dots_lo (8 x u16)
    lqv  $v03, 0, 0x10, t2         # dots_hi (8 x s16)

    # Unpack 8 signed q_sc from meta words into $v04 using only $1 and $2
    lw   $1, 0(t3)
    sra  $2, $1, 16
    sh   $2, 0(t5)
    lw   $1, 4(t3)
    sra  $2, $1, 16
    sh   $2, 2(t5)
    lw   $1, 8(t3)
    sra  $2, $1, 16
    sh   $2, 4(t5)
    lw   $1, 12(t3)
    sra  $2, $1, 16
    sh   $2, 6(t5)
    lw   $1, 16(t3)
    sra  $2, $1, 16
    sh   $2, 8(t5)
    lw   $1, 20(t3)
    sra  $2, $1, 16
    sh   $2, 10(t5)
    lw   $1, 24(t3)
    sra  $2, $1, 16
    sh   $2, 12(t5)
    lw   $1, 28(t3)
    sra  $2, $1, 16
    sh   $2, 14(t5)
    lqv  $v04, 0, 0, t5            # $v04 = q_sc[0..7]

    vmudn $v00, $v02, $v04         # ACC = dots_lo (unsigned) * q_sc (signed)
    vmadh $v00, $v03, $v04         # ACC += (dots_hi (signed) * q_sc (signed)) << 16

    addiu t2, 32
    addiu t3, 32
    addiu t4, -1
    beqz  t4, .Ldot_done
    nop

.Ldot_loop:
    lqv  $v02, 0, 0x00, t2
    lqv  $v03, 0, 0x10, t2

    lw   $1, 0(t3)
    sra  $2, $1, 16
    sh   $2, 0(t5)
    lw   $1, 4(t3)
    sra  $2, $1, 16
    sh   $2, 2(t5)
    lw   $1, 8(t3)
    sra  $2, $1, 16
    sh   $2, 4(t5)
    lw   $1, 12(t3)
    sra  $2, $1, 16
    sh   $2, 6(t5)
    lw   $1, 16(t3)
    sra  $2, $1, 16
    sh   $2, 8(t5)
    lw   $1, 20(t3)
    sra  $2, $1, 16
    sh   $2, 10(t5)
    lw   $1, 24(t3)
    sra  $2, $1, 16
    sh   $2, 12(t5)
    lw   $1, 28(t3)
    sra  $2, $1, 16
    sh   $2, 14(t5)
    lqv  $v04, 0, 0, t5

    vmadn $v00, $v02, $v04
    vmadh $v00, $v03, $v04

    addiu t2, 32
    addiu t3, 32
    addiu t4, -1
    bnez  t4, .Ldot_loop
    nop

.Ldot_done:
    # Extract 48-bit acc_dot: LO, MD, HI
    vsar $v06, COP2_ACC_LO
    vsar $v07, COP2_ACC_MD
    vsar $v08, COP2_ACC_HI
    li   t7, E_OUT
    sqv  $v06, 0, 0x00, t7         # acc_dot_lo[8]
    sqv  $v07, 0, 0x10, t7         # acc_dot_md[8]
    sqv  $v08, 0, 0x20, t7         # acc_dot_hi[8]

    # ===== Part B: Accumulate acc_bias across all groups =====
    li   t2, E_GSUM                # ptr to gsum in DMEM
    li   t3, E_META                # ptr to meta in DMEM
    move t4, s1                    # group counter (groups .. 1)

    # Group 0:
    lw   $1, 0(t2)                 # gsum[0] (int32)
    andi $2, $1, 0xFFFF            # unsigned low half (glo)
    sra  $3, $1, 16                # signed high half (ghi)
    mtc2 $2, $v09.e0               # glo in $v09.e0
    mtc2 $3, $v10.e0               # ghi in $v10.e0

    # Unpack 8 signed q_bi from meta words into $v05 using only $1
    lw   $1, 0(t3)
    sh   $1, 16(t5)
    lw   $1, 4(t3)
    sh   $1, 18(t5)
    lw   $1, 8(t3)
    sh   $1, 20(t5)
    lw   $1, 12(t3)
    sh   $1, 22(t5)
    lw   $1, 16(t3)
    sh   $1, 24(t5)
    lw   $1, 20(t3)
    sh   $1, 26(t5)
    lw   $1, 24(t3)
    sh   $1, 28(t5)
    lw   $1, 28(t3)
    sh   $1, 30(t5)
    lqv  $v05, 0, 16, t5           # $v05 = q_bi[0..7]

    vmudm $v00, $v05, $v09.e0      # ACC = q_bi (signed) * glo (unsigned)
    vmadh $v00, $v05, $v10.e0      # ACC += (q_bi (signed) * ghi (signed)) << 16

    addiu t2, 4
    addiu t3, 32
    addiu t4, -1
    beqz  t4, .Lbias_done
    nop

.Lbias_loop:
    lw   $1, 0(t2)
    andi $2, $1, 0xFFFF
    sra  $3, $1, 16
    mtc2 $2, $v09.e0
    mtc2 $3, $v10.e0

    lw   $1, 0(t3)
    sh   $1, 16(t5)
    lw   $1, 4(t3)
    sh   $1, 18(t5)
    lw   $1, 8(t3)
    sh   $1, 20(t5)
    lw   $1, 12(t3)
    sh   $1, 22(t5)
    lw   $1, 16(t3)
    sh   $1, 24(t5)
    lw   $1, 20(t3)
    sh   $1, 26(t5)
    lw   $1, 24(t3)
    sh   $1, 28(t5)
    lw   $1, 28(t3)
    sh   $1, 30(t5)
    lqv  $v05, 0, 16, t5

    vmadm $v00, $v05, $v09.e0
    vmadh $v00, $v05, $v10.e0

    addiu t2, 4
    addiu t3, 32
    addiu t4, -1
    bnez  t4, .Lbias_loop
    nop

.Lbias_done:
    # Extract 48-bit acc_bias: LO, MD, HI
    vsar $v11, COP2_ACC_LO
    vsar $v12, COP2_ACC_MD
    vsar $v13, COP2_ACC_HI
    li   t7, E_OUT
    sqv  $v11, 0, 0x30, t7         # acc_bias_lo[8]
    sqv  $v12, 0, 0x40, t7         # acc_bias_md[8]
    sqv  $v13, 0, 0x50, t7         # acc_bias_hi[8]

    # 4. DMA out 96 bytes of output to out RDRAM
    move s0, s2                    # out RDRAM address
    li   s4, E_OUT
    li   t0, 95                    # 96 bytes - 1
    move t1, zero
    jal  DMAOut
    nop

    # Advance out pointer by 96 bytes for next tile
    addiu s2, 96

    addiu k0, 1                    # next tile
    addiu t9, -1
    bnez  t9, .Ltile_loop
    nop

.Lexit:
    jal  DMAWaitIdle
    nop
    move ra, s7
    jr   ra
    nop
