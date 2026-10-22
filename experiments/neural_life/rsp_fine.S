#include <rsp_queue.inc>
/* Scalar RSP correctness-first excitable cellular update.
 * 512 cells (64x8), 8-neighbor 16-phase cyclic medium and afterglow.
 * Input: DMA 1824 bytes: phase halo 10x80, seed 512, old energy 512.
 * Output: DMA 1024 bytes: new phase 512, next energy 512.
 * Stable RSPQ command descriptor: exactly 8 bytes (two pointer args).
 * Unlike synthetic RSP probes this writes real cell state, not a marker.
 * No claim of acceleration, vectorization or CPU overlap until measured.
 */
#define LF_IN (%lo(LF_INPUT))
#define LF_SEED (%lo(LF_SEEDS))
#define LF_ENERGY (%lo(LF_OLD_E))
#define LF_NEW (%lo(LF_NEW_PHASE))
#define LF_NEXT (%lo(LF_NEW_E))
.set noreorder
.set at

.data
RSPQ_BeginOverlayHeader
RSPQ_DefineCommand LifeFine_Run, 8
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState

.bss
.align 4
LF_INPUT:    .space 800
LF_SEEDS:    .space 512
LF_OLD_E:    .space 512
LF_NEW_PHASE:.space 512
LF_NEW_E:    .space 512

.text
LifeFine_Run:
    move s7, ra
    move s5, a1

    # DMA in the complete immutable stage, no RDRAM pointer aliases in RSP.
    move s0, a0
    li s4, LF_IN
    li t0, DMA_SIZE(1824, 1)
    move t1, zero
    jal DMAIn
    nop

    li t2, LF_IN
    addiu t2, t2, 81   # top-left of first 64x8 interior cell
    li t3, LF_SEED
    li t4, LF_ENERGY
    li t5, LF_NEW
    li t6, LF_NEXT
    li s1, 8
LF_Row:
    li s2, 64
LF_Cell:
    lbu s0, 0(t2)       # old phase, mask to four bits
    andi s0, s0, 15
    addiu t7, s0, 1
    andi t7, t7, 15
    move t8, zero       # adjacent phase match count

    # eight neighbors, source is an 80-byte-stride halo.
    lbu t9, -81(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, -80(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, -79(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, -1(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, 1(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, 79(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, 80(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2
    lbu t9, 81(t2)
    xor a2, t9, t7
    sltiu a2, a2, 1
    addu t8, t8, a2

    lbu a0, 0(t3)     # precomputed macro-chemical nucleation condition
    or a2, t8, a0
    beqz a2, LF_NoGrow
    nop
    move s0, t7
LF_NoGrow:
    sb s0, 0(t5)

    # kick = matches ? 45 + 20 * matches : 0
    beqz t8, LF_NoMatchKick
    nop
    sll a3, t8, 4
    sll a2, t8, 2
    addu a3, a3, a2
    addiu a3, a3, 45
    b LF_HaveKick
    nop
LF_NoMatchKick:
    move a3, zero
LF_HaveKick:
    # nucleation ensures kick >= 140
    beqz a0, LF_NoSeedKick
    nop
    sltiu a2, a3, 140
    beqz a2, LF_NoSeedKick
    nop
    li a3, 140
LF_NoSeedKick:
    lbu t9, 0(t4)
    # next_energy = (old * 13 + kick * 3 + 8) >> 4
    sll a2, t9, 3
    sll a1, t9, 2
    addu a2, a2, a1
    addu a2, a2, t9
    sll a1, a3, 1
    addu a1, a1, a3
    addu a2, a2, a1
    addiu a2, a2, 8
    srl a2, a2, 4
    sltiu a1, a2, 256
    bnez a1, LF_EnergyInRange
    nop
    li a2, 255
LF_EnergyInRange:
    sb a2, 0(t6)

    addiu t2, t2, 1
    addiu t3, t3, 1
    addiu t4, t4, 1
    addiu t5, t5, 1
    addiu t6, t6, 1
    addiu s2, s2, -1
    bnez s2, LF_Cell
    nop

    addiu t2, t2, 16  # skip right halo+padding and next-row left halo
    addiu s1, s1, -1
    bnez s1, LF_Row
    nop

    # DMA out both 512-byte arrays, contiguous in DMEM.
    move s0, s5
    li s4, LF_NEW
    li t0, DMA_SIZE(1024, 1)
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop
