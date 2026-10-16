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
    RSPQ_DefineCommand Sol5SwigluDirect_Run, 32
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

.align 4
SG_FP_G: .space 256
SG_FP_U: .space 256
SG_PARAMS: .space 32
SG_STATUS: .space 8
.text

/* One block is 64 elements so every RDRAM/SP-DMA size is a multiple of 8. */
#define SG_FG (%lo(SG_FP_G))
#define SG_FU (%lo(SG_FP_U))
#define SG_P (%lo(SG_PARAMS))
#define SG_ST (%lo(SG_STATUS))
/* RNE(mantissa / 2^shift), preserving the IEEE sign bit in `bits`. */
.macro RNE_SIGNED bits, shift, result
    beqz \shift, .Lr_unshifted\@
    nop
    sltiu a0, \shift, 25
    beqz a0, .Lr_zero\@
    nop
    srlv \result, t3, \shift
    addiu t4, \shift, -1
    li t5, 1
    sllv t5, t5, t4
    li t6, 1
    sllv t6, t6, \shift
    addiu t6, t6, -1
    and t6, t3, t6
    sltu t7, t5, t6
    bnez t7, .Lr_increment\@
    nop
    bne t5, t6, .Lr_round_done\@
    nop
    andi t7, \result, 1
    beqz t7, .Lr_round_done\@
    nop
.Lr_increment\@:
    addiu \result, \result, 1
.Lr_round_done\@:
    b .Lr_apply_sign\@
    nop
.Lr_unshifted\@:
    move \result, t3
.Lr_apply_sign\@:
    srl t7, \bits, 31
    beqz t7, .Lr_signed_done\@
    nop
    subu \result, zero, \result
    b .Lr_signed_done\@
    nop
.Lr_zero\@:
    move \result, zero
.Lr_signed_done\@:
.endm

/* Inputs FP32 gate/up; output FP32 is reconstructed as integer bits.
 * a0 gate, a1 up, a2 output, a3 aligned status, extra n. */
Sol5SwigluDirect_Run:
 move s7, ra
 li t0, SG_P
 sw a0, 0(t0)
 sw a1, 4(t0)
 sw a2, 8(t0)
 sw a3, 12(t0)
 lw t1, CMD_ADDR(16,32)
 sw t1, 16(t0)
 move t8, a0
 move t9, a1
 srl a3, t1, 6
 li s5, -1000
 li s6, -1000
SGD_Analyze_Block:
 move s0, t8
 li s4, SG_FG
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 move s0, t9
 li s4, SG_FU
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 addiu t8, t8, 256
 addiu t9, t9, 256
 li s0, SG_FG
 li s1, SG_FU
 li a2, 64
SGD_Analyze_Lane:
 lw t0, 0(s0)
 li t1, 0x7fffffff
 and t2, t0, t1
 li t3, 0x41800000
 sltu t3, t3, t2
 bnez t3, SGD_Invalid
 nop
 srl t1, t2, 23
 beqz t1, SGD_Gate_Zero
 nop
 addiu t1, t1, -127
 slt t2, s5, t1
 beqz t2, SGD_Analyze_Up
 nop
 move s5, t1
 b SGD_Analyze_Up
 nop
SGD_Gate_Zero:
 bnez t2, SGD_Invalid       # nonzero subnormal is outside prepared ABI
 nop
SGD_Analyze_Up:
 lw t0, 0(s1)
 li t1, 0x7fffffff
 and t2, t0, t1
 srl t1, t2, 23
 li t3, 255
 beq t1, t3, SGD_Invalid
 nop
 beqz t1, SGD_Up_Zero
 nop
 addiu t1, t1, -127
 slt t2, s6, t1
 beqz t2, SGD_Analyze_Next
 nop
 move s6, t1
 b SGD_Analyze_Next
 nop
SGD_Up_Zero:
 bnez t2, SGD_Invalid
 nop
SGD_Analyze_Next:
 addiu s0, s0, 4
 addiu s1, s1, 4
 addiu a2, a2, -1
 bnez a2, SGD_Analyze_Lane
 nop
 addiu a3, a3, -1
 bnez a3, SGD_Analyze_Block
 nop
 li t0, -1000
 bne s5, t0, SGD_Check_Gate
 nop
 li s5, -1                # zero vector uses stored exponent0
 b SGD_Check_Up_Zero
 nop
SGD_Check_Gate:
 slti t1, s5, -12
 bnez t1, SGD_Invalid
 nop
 slti t1, s5, 5
 beqz t1, SGD_Invalid
 nop
SGD_Check_Up_Zero:
 bne s6, t0, SGD_Check_Up
 nop
 li s6, -1
 b SGD_Exponents_Ready
 nop
SGD_Check_Up:
 slti t1, s6, -12
 bnez t1, SGD_Invalid
 nop
 slti t1, s6, 15
 beqz t1, SGD_Invalid
 nop
SGD_Exponents_Ready:
 addiu s5, s5, 1
 addiu s6, s6, 1
 li t0, SG_GATE_E
 sw s5, 0(t0)
 li t0, SG_UP_E
 sw s6, 0(t0)

SG_Block:
 li t0, SG_P
 lw t1, 16(t0)
 beqz t1, SGD_Done
 nop
 addiu t1, t1, -64
 sw t1, 16(t0)
 lw s0, 0(t0)
 li s4, SG_FG
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 li t0, SG_P
 lw s0, 4(t0)
 li s4, SG_FU
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 li t0, SG_P
 lw t1, 0(t0)
 addiu t1, t1, 256
 sw t1, 0(t0)
 lw t1, 4(t0)
 addiu t1, t1, 256
 sw t1, 4(t0)
 li t0, SG_GATE_E
 lw t8, 0(t0)
 li t0, SG_UP_E
 lw t9, 0(t0)
 li s0, SG_FG
 li s1, SG_FU
 li s2, SG_G8
 li s3, SG_G14
 li s4, SG_U14
 li k1, 64
SGD_Convert_Lane:
 lw t0, 0(s0)
 srl t1, t0, 23
 andi t1, t1, 255
 beqz t1, SGD_Gate_Convert_Zero
 nop
 li t4, 0x7fffff
 and t3, t0, t4
 li t4, 0x800000
 or t3, t3, t4
 li t2, 142
 subu t2, t2, t1
 RNE_SIGNED t0, t2, v0
 sh v0, 0(s2)
 addiu t2, t8, 136           #9 + gate_exp - (field-127)
 subu t2, t2, t1
 RNE_SIGNED t0, t2, v0
 sh v0, 0(s3)
 b SGD_Up_Convert
 nop
SGD_Gate_Convert_Zero:
 sh zero, 0(s2)
 sh zero, 0(s3)
SGD_Up_Convert:
 lw t0, 0(s1)
 srl t1, t0, 23
 andi t1, t1, 255
 beqz t1, SGD_Up_Convert_Zero
 nop
 li t4, 0x7fffff
 and t3, t0, t4
 li t4, 0x800000
 or t3, t3, t4
 addiu t2, t9, 136
 subu t2, t2, t1
 RNE_SIGNED t0, t2, v0
 sh v0, 0(s4)
 b SGD_Convert_Next
 nop
SGD_Up_Convert_Zero:
 sh zero, 0(s4)
SGD_Convert_Next:
 addiu s0, s0, 4
 addiu s1, s1, 4
 addiu s2, s2, 2
 addiu s3, s3, 2
 addiu s4, s4, 2
 addiu k1, k1, -1
 bnez k1, SGD_Convert_Lane
 nop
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

/* Reconstruct float bits exactly as (float)m * 2^e, without a CPU loop. */
 li s0, SG_OUTQ
 li s1, SG_SIGE
 li s2, 64
 li t0, SG_GATE_E
 lw k0, 0(t0)
 li t0, SG_UP_E
 lw k1, 0(t0)
 addu k0, k0, k1
 addiu k0, k0, -28
SGD_Restore_Lane:
 lw t0, 0(s0)
 lb t9, 0(s1)
 addu t9, t9, k0
 bgez t0, SGD_Restore_Magnitude
 move t3, t0
 subu t3, zero, t0
SGD_Restore_Magnitude:
 beqz t3, SGD_Restore_Zero
 nop
 move t4, t3
 move t8, zero
SGD_Restore_Find_Bit:
 srl t4, t4, 1
 beqz t4, SGD_Restore_Bit_Ready
 nop
 addiu t8, t8, 1
 b SGD_Restore_Find_Bit
 nop
SGD_Restore_Bit_Ready:
 addiu t2, t8, -23
 bgtz t2, SGD_Restore_Round
 nop
 subu t2, zero, t2
 sllv v0, t3, t2
 b SGD_Restore_Normalized
 nop
SGD_Restore_Round:
 RNE_SIGNED zero, t2, v0
 li t4, 0x1000000
 bne v0, t4, SGD_Restore_Normalized
 nop
 srl v0, v0, 1
 addiu t8, t8, 1
SGD_Restore_Normalized:
 addu t8, t8, t9
#ifdef SOL5_SWIGLU_BFP_OUTPUT
 /* RNE-normalized integer BFP24: signed significand, unbiased exponent.
  * Normalize once here; both quantizer passes reuse these integer values. */
 bgez t0, SGD_Bfp_Signed
 nop
 subu v0, zero, v0
SGD_Bfp_Signed:
 li t4, SG_OUTE
 li t5, SG_OUTQ
 subu t5, s0, t5
 srl t5, t5, 2
 addu t4, t4, t5
 sb t8, 0(t4)
 b SGD_Restore_Store
 nop
#else
 addiu t8, t8, 127
 sll t8, t8, 23
 li t4, 0x7fffff
 and v0, v0, t4
 or v0, v0, t8
 li t4, 0x80000000
 and t0, t0, t4
 or v0, v0, t0
 b SGD_Restore_Store
 nop
#endif
SGD_Restore_Zero:
#ifdef SOL5_SWIGLU_BFP_OUTPUT
 li t4, SG_OUTE
 li t5, SG_OUTQ
 subu t5, s0, t5
 srl t5, t5, 2
 addu t4, t4, t5
 sb zero, 0(t4)
#endif
 move v0, zero
SGD_Restore_Store:
 sw v0, 0(s0)
 addiu s0, s0, 4
 addiu s1, s1, 1
 addiu s2, s2, -1
 bnez s2, SGD_Restore_Lane
 nop
 li t0, SG_P
 lw s0, 8(t0)
 li s4, SG_OUTQ
 li t0, 255
 move t1, zero
 jal DMAOut
 nop
#ifdef SOL5_SWIGLU_BFP_OUTPUT
 li t0, SG_P
 lw s0, 8(t0)
 addiu s0, s0, 256
 li s4, SG_OUTE
 li t0, 63
 move t1, zero
 jal DMAOut
 nop
#endif
 li t0, SG_P
 lw t1, 8(t0)
#ifdef SOL5_SWIGLU_BFP_OUTPUT
 addiu t1, t1, 320
#else
 addiu t1, t1, 256
#endif
 sw t1, 8(t0)
 b SG_Block
 nop
SGD_Done:
 move t1, zero
 b SGD_Status
 nop
SGD_Invalid:
 li t1, 2
SGD_Status:
 li t0, SG_ST
 sw t1, 0(t0)
 sw zero, 4(t0)
 li t0, SG_P
 lw s0, 12(t0)
 li s4, SG_ST
 li t0, 7
 move t1, zero
 jal DMAOut
 nop
 jr s7
 nop
