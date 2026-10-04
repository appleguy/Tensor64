#include <rsp_queue.inc>

# Candidate B1 Chained RSP Row-Tile Epilogue (Item 3)
# Operates on an 8-row tile across multiple 64-column groups.
#
# Command EpilogueB1Cmd_Run:
#   Arguments:
#     a0: dots RDRAM ptr (lo/hi halves per 8-row block per group)
#     a1: meta RDRAM ptr (32 bytes per 8 rows/group: 16 bytes q_sc, 16 bytes q_bi)
#     a2: gsum RDRAM ptr (int32_t gsum[groups])
#     a3: out RDRAM ptr (acc_dot int32[8], acc_bias int32[8] per row tile)
#     CMD_ADDR(16, 24): rows (multiple of 8)
#     CMD_ADDR(20, 24): groups (e.g. 8, 12, 22)

# DMEM State Layout
# 0x000: Dots input buffer (groups * 32 bytes, up to 1024 B)
# 0x400: Meta staging buffer (groups * 32 bytes, up to 1024 B)
# 0x800: Gsum input buffer (groups * 4 bytes, up to 128 B)
# 0x880: Output accumulator storage (acc_dot[8] lo/hi, acc_bias[8] lo/hi: 64 B)

#define E_DOTS  (%lo(E_SAVED_STATE) + 0x000)
#define E_META  (%lo(E_SAVED_STATE) + 0x400)
#define E_GSUM  (%lo(E_SAVED_STATE) + 0x800)
#define E_OUT   (%lo(E_SAVED_STATE) + 0x880)

    .set noreorder
    .set at

    .data

RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand EpilogueB1Cmd_Run, 24
RSPQ_EndOverlayHeader

RSPQ_BeginSavedState
    .align 4
E_SAVED_STATE: .ds.b 0x900
RSPQ_EndSavedState

    .text

EpilogueB1Cmd_Run:
    # a0: dots RDRAM ptr
    # a1: meta RDRAM ptr
    # a2: gsum RDRAM ptr
    # a3: out RDRAM ptr
    # CMD_ADDR(16, 24): rows
    # CMD_ADDR(20, 24): groups
    move s5, a0                    # dots ptr
    move s6, a1                    # meta ptr
    move s4, a2                    # gsum ptr
    move s2, a3                    # out ptr
    move s7, ra

    lw   t6, 16(sp)                # rows
    lw   t7, 20(sp)                # groups

    # Clear accumulator control
    ctc2 zero, COP2_CTRL_VCO

    # Loop over 8-row tiles (rows / 8)
    srl  t8, t6, 3                 # num_tiles = rows / 8
    beqz t8, .Lexit
    nop

.Ltile_loop:
    # 1. DMA in gsum (groups * 4 bytes)
    move s0, s4                    # gsum RDRAM ptr
    li   s4, E_GSUM
    sll  t0, t7, 2                 # groups * 4
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop

    # 2. DMA in dots for this tile (groups * 32 bytes)
    move s0, s5                    # dots RDRAM ptr
    li   s4, E_DOTS
    sll  t0, t7, 5                 # groups * 32
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop

    # 3. DMA in meta for this tile (groups * 32 bytes)
    move s0, s6                    # meta RDRAM ptr
    li   s4, E_META
    sll  t0, t7, 5                 # groups * 32
    addiu t0, -1
    move t1, zero
    jal  DMAIn
    nop

    # ===== Accumulate acc_dot across all groups =====
    li   t0, E_DOTS                # dots pointer in DMEM
    li   t1, E_META                # meta pointer in DMEM
    move t2, t7                    # group counter

    # Group 0:
    lqv  $v02, 0, 0x00, t0         # dots_lo (8 x u16)
    lqv  $v03, 0, 0x10, t0         # dots_hi (8 x s16)
    lqv  $v04, 0, 0x00, t1         # q_sc (8 x s16)
    vmudn $v00, $v02, $v04         # ACC = dots_lo * q_sc (unsigned x signed)
    vmadh $v00, $v03, $v04         # ACC += dots_hi * q_sc (signed x signed)
    addiu t0, 32
    addiu t1, 32
    addiu t2, -1
    beqz t2, .Ldot_done
    nop

.Ldot_loop:
    lqv  $v02, 0, 0x00, t0
    lqv  $v03, 0, 0x10, t0
    lqv  $v04, 0, 0x00, t1
    vmadn $v00, $v02, $v04
    vmadh $v00, $v03, $v04
    addiu t0, 32
    addiu t1, 32
    addiu t2, -1
    bnez t2, .Ldot_loop
    nop

.Ldot_done:
    # Extract 32-bit acc_dot:
    vsar $v06, COP2_ACC_LO        # v06 = acc_dot_lo[0..7]
    vsar $v07, COP2_ACC_MD        # v07 = acc_dot_hi[0..7]

    # Store acc_dot to E_OUT
    li   t3, E_OUT
    sqv  $v06, 0, 0x00, t3         # lo halves
    sqv  $v07, 0, 0x10, t3         # hi halves

    # ===== Accumulate acc_bias across all groups =====
    li   t1, E_META                # meta pointer in DMEM
    li   t0, E_GSUM                # gsum pointer in DMEM
    move t2, t7                    # group counter

    # Group 0:
    lw   t4, 0(t0)                 # gsum[0] (int32)
    sll  t5, t4, 16
    sra  t5, t5, 16                # gsum_lo (s16)
    sra  t4, t4, 16                # gsum_hi (s16)
    mtc2 t5, $v09.e0
    mtc2 t4, $v10.e0
    lqv  $v05, 0, 0x10, t1         # q_bi (8 x s16)
    vmudn $v00, $v05, $v09.e0      # ACC = q_bi * gsum_lo
    vmadh $v00, $v05, $v10.e0      # ACC += q_bi * gsum_hi
    addiu t0, 4
    addiu t1, 32
    addiu t2, -1
    beqz t2, .Lbias_done
    nop

.Lbias_loop:
    lw   t4, 0(t0)
    sll  t5, t4, 16
    sra  t5, t5, 16
    sra  t4, t4, 16
    mtc2 t5, $v09.e0
    mtc2 t4, $v10.e0
    lqv  $v05, 0, 0x10, t1
    vmadn $v00, $v05, $v09.e0
    vmadh $v00, $v05, $v10.e0
    addiu t0, 4
    addiu t1, 32
    addiu t2, -1
    bnez t2, .Lbias_loop
    nop

.Lbias_done:
    # Extract 32-bit acc_bias:
    vsar $v11, COP2_ACC_LO
    vsar $v12, COP2_ACC_MD
    sqv  $v11, 0, 0x20, t3         # acc_bias_lo[0..7]
    sqv  $v12, 0, 0x30, t3         # acc_bias_hi[0..7]

    # 4. DMA out 64 bytes of output to out RDRAM
    move s0, s2
    li   s4, E_OUT
    li   t0, 63                    # 64 bytes
    move t1, zero
    jal  DMAOut
    nop

    # Advance pointers for next 8-row tile:
    addiu s2, 64                   # out ptr advances by 64 bytes
    sll   t0, t7, 5                # groups * 32
    addu  s5, t0                   # dots ptr advances
    addu  s6, t0                   # meta ptr advances

    addiu t8, -1
    bnez  t8, .Ltile_loop
    nop

.Lexit:
    jal  DMAWaitIdle
    nop
    move ra, s7
    jr   ra
    nop
