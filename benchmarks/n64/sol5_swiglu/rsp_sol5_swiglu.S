#include <rsp_queue.inc>

#define SG_G8      (%lo(SG_G8_DMEM))
#define SG_G14     (%lo(SG_G14_DMEM))
#define SG_U14     (%lo(SG_U14_DMEM))
#define SG_SIGQ    (%lo(SG_SIGQ_DMEM))
#define SG_SIGE    (%lo(SG_SIGE_DMEM))
#define SG_OUTQ    (%lo(SG_OUTQ_DMEM))
#define SG_OUTE    (%lo(SG_OUTE_DMEM))
#define SG_GATE_E  (%lo(SG_GATE_EXP_DMEM))
#define SG_UP_E    (%lo(SG_UP_EXP_DMEM))
#define SG_REMAIN  (%lo(SG_REMAIN_DMEM))

    .set noreorder
    .set at

.data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand Sol5Swiglu_Run, 32
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
#include "sol5_swiglu_lut_rsp.inc"

.bss
.align 4
SG_G8_DMEM:       .space 128
SG_G14_DMEM:      .space 128
SG_U14_DMEM:      .space 128
SG_SIGQ_DMEM:     .space 128
SG_SIGE_DMEM:     .space 64
SG_OUTQ_DMEM:     .space 256
SG_OUTE_DMEM:     .space 64
SG_GATE_EXP_DMEM: .space 4
SG_UP_EXP_DMEM:   .space 4
SG_REMAIN_DMEM:   .space 4

.text

/* One block is 64 elements so every RDRAM/SP-DMA size is a multiple of 8. */
Sol5Swiglu_Run:
    move s7, ra
    move s1, a0                  # gate Q8.8 RDRAM base
    move s2, a1                  # gate Q14 RDRAM base
    move s3, a2                  # up Q14 RDRAM base
    move s5, a3                  # output signed32 mantissa RDRAM base
    lw s6, CMD_ADDR(16,32)       # output exponent RDRAM base
    lw k1, CMD_ADDR(20,32)       # remaining count
    lw t8, CMD_ADDR(24,32)       # gate BFP exponent
    lw t9, CMD_ADDR(28,32)       # up BFP exponent
    li t0, SG_GATE_E
    sw t8, 0(t0)
    li t0, SG_UP_E
    sw t9, 0(t0)
    li t0, SG_REMAIN
    sw k1, 0(t0)

SG_Block:
    li t0, SG_REMAIN
    lw k1, 0(t0)
    beqz k1, SG_Done
    nop

    move s0, s1
    li s4, SG_G8
    li t0, 127
    move t1, zero
    jal DMAIn
    nop
    move s0, s2
    li s4, SG_G14
    li t0, 127
    move t1, zero
    jal DMAIn
    nop
    move s0, s3
    li s4, SG_U14
    li t0, 127
    move t1, zero
    jal DMAIn
    nop

    addiu s1, s1, 128
    addiu s2, s2, 128
    addiu s3, s3, 128
    addiu k1, k1, -64
    li t0, SG_REMAIN
    sw k1, 0(t0)

    /* Scalar indexed LUT and block-float interpolation, one fetch per lane. */
    li s0, SG_G8
    li t0, SG_SIGQ
    li t1, SG_SIGE
    li k0, 64
SG_Sigmoid_Lane:
    lh t2, 0(s0)
    move v0, zero                # sign: 0 => 1 - sigmoid(-abs(g)); 1 => tail
    bgez t2, SG_Gate_Abs_Ready
    nop
    li v0, 1
    subu t2, zero, t2
SG_Gate_Abs_Ready:
    srl t3, t2, 4                # LUT index (gate Q8.8, table step 1/16)
    andi t4, t2, 15             # interpolation fraction / 16
    sll t5, t3, 2
    li t6, sol5_swiglu_sigmoid_neg_lut
    addu t6, t6, t5
    lhu t7, 0(t6)                # first normalized Q15 mantissa
    lh t8, 2(t6)                 # first exponent
    beqz t4, SG_Lut_Single
    nop
    li t2, 256
    beq t3, t2, SG_Lut_Single
    nop
    addiu t6, t6, 4
    lhu a0, 0(t6)                # second mantissa
    lh a1, 2(t6)                 # second exponent
    move a2, t8
    slt a3, a2, a1
    beqz a3, SG_Common_Exp_Ready
    nop
    move a2, a1
SG_Common_Exp_Ready:
    subu a3, a2, t8
    srlv t7, t7, a3              # table exponents differ by at most one
    subu a3, a2, a1
    srlv a0, a0, a3
    subu a3, a0, t7              # signed mantissa delta
    move t2, a3
    move t3, t4
    move t6, zero                # delta * fraction, shift-add
SG_Interp_Multiply:
    beqz t3, SG_Interp_Product_Ready
    nop
    andi a3, t3, 1
    beqz a3, SG_Interp_Multiply_Skip
    nop
    addu t6, t6, t2
SG_Interp_Multiply_Skip:
    sll t2, t2, 1
    srl t3, t3, 1
    bnez t3, SG_Interp_Multiply
    nop
SG_Interp_Product_Ready:
    sra t6, t6, 4              # floor(delta * fraction / 16)
    addu t7, t7, t6
    move t8, a2
SG_Lut_Normalize:
    slti t2, t7, 16384
    beqz t2, SG_Lut_High_Check
    nop
    sll t7, t7, 1
    addiu t8, t8, -1
    b SG_Lut_Normalize
    nop
SG_Lut_High_Check:
    # SLTI sign-extends its immediate: literal 32768 would mean -32768.
    li t2, 32768
    sltu t2, t7, t2
    bnez t2, SG_Lut_Ready
    nop
    srl t7, t7, 1
    addiu t8, t8, 1
    b SG_Lut_Ready
    nop
SG_Lut_Single:
    move t8, t8
SG_Lut_Ready:
    bnez v0, SG_Store_Sigmoid
    nop
    /* sigmoid(g) = 1 - sigmoid(-g), keeping a BF tail until subtraction. */
    move t6, t7
    li t2, 1
    subu t2, t2, t8
    srlv t6, t6, t2
    li t7, 16384
    subu t7, t7, t6
    li t8, 1
SG_Positive_Normalize:
    slti t2, t7, 16384
    beqz t2, SG_Positive_High_Check
    nop
    sll t7, t7, 1
    addiu t8, t8, -1
    b SG_Positive_Normalize
    nop
SG_Positive_High_Check:
    li t2, 32768
    sltu t2, t7, t2
    bnez t2, SG_Store_Sigmoid
    nop
    srl t7, t7, 1
    addiu t8, t8, 1
SG_Store_Sigmoid:
    sh t7, 0(t0)
    sb t8, 0(t1)
    addiu s0, s0, 2
    addiu t0, t0, 2
    addiu t1, t1, 1
    addiu k0, k0, -1
    bnez k0, SG_Sigmoid_Lane
    nop

    /* Preserve all gate*up product bits, then floor(product*sigmoid / 32768). */
    li t0, SG_G14
    li t1, SG_U14
    li t2, SG_SIGQ
    li t3, SG_OUTQ
    li t4, 8
    li t5, 2
    mtc2 t5, $v15.e0
    nop
    nop
    nop
SG_Product_Vector:
    lqv $v01, 0, 0, t0
    lqv $v02, 0, 0, t1
    lqv $v03, 0, 0, t2
    addiu t0, t0, 16
    addiu t1, t1, 16
    addiu t2, t2, 16
    nop
    vmudh $v04, $v01, $v02
    vsar $v06, COP2_ACC_MD
    vsar $v07, COP2_ACC_HI
    nop
    nop
    vmudn $v04, $v06, $v03
    vmadh $v04, $v07, $v03
    vsar $v08, COP2_ACC_LO
    vsar $v09, COP2_ACC_MD
    vsar $v10, COP2_ACC_HI
    nop
    nop
    vmudn $v11, $v09, $v15.e0
    vsar $v11, COP2_ACC_LO
    vmudl $v12, $v08, $v15.e0
    vmudn $v13, $v10, $v15.e0
    vsar $v13, COP2_ACC_LO
    vmudl $v14, $v09, $v15.e0
    vor $v11, $v11, $v12
    vor $v13, $v13, $v14
    nop
    nop
    nop
    ssv $v13, 0, 0, t3
    ssv $v11, 0, 2, t3
    ssv $v13, 2, 4, t3
    ssv $v11, 2, 6, t3
    ssv $v13, 4, 8, t3
    ssv $v11, 4, 10, t3
    ssv $v13, 6, 12, t3
    ssv $v11, 6, 14, t3
    ssv $v13, 8, 16, t3
    ssv $v11, 8, 18, t3
    ssv $v13, 10, 20, t3
    ssv $v11, 10, 22, t3
    ssv $v13, 12, 24, t3
    ssv $v11, 12, 26, t3
    ssv $v13, 14, 28, t3
    ssv $v11, 14, 30, t3
    addiu t3, t3, 32
    addiu t4, t4, -1
    bnez t4, SG_Product_Vector
    nop

    /* Compose one signed 8-bit output exponent per element. */
    li t0, SG_SIGE
    li t1, SG_OUTE
    li t2, 64
    li t3, SG_GATE_E
    lw k0, 0(t3)
    li t3, SG_UP_E
    lw k1, 0(t3)
SG_Exponent_Lane:
    lb a0, 0(t0)
    addu a0, a0, k0
    addu a0, a0, k1
    addiu a0, a0, -28
    /* Metadata/table ranges prove this is [-73,-7], so signed byte is exact. */
    sb a0, 0(t1)
    addiu t0, t0, 1
    addiu t1, t1, 1
    addiu t2, t2, -1
    bnez t2, SG_Exponent_Lane
    nop

    move s0, s5
    li s4, SG_OUTQ
    li t0, 255
    move t1, zero
    jal DMAOut
    nop
    move s0, s6
    li s4, SG_OUTE
    li t0, 63
    move t1, zero
    jal DMAOut
    nop
    addiu s5, s5, 256
    addiu s6, s6, 64
    b SG_Block
    nop

SG_Done:
    jr s7
    nop
