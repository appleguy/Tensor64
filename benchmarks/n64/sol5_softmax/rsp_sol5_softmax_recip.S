#include <rsp_queue.inc>

#define SOL5_TOKEN_BYTES 8
#define SOL5_INPUT_BYTES 1040
#define SOL5_OUTPUT_BYTES 272
#define SOL5_INPUT_TOKEN_OFFSET 16
#define SOL5_OUTPUT_WEIGHT_OFFSET 16

    .set noreorder
    .set at

    .data
RSPQ_BeginOverlayHeader
    RSPQ_DefineCommand Sol5Cmd_Run, 8
RSPQ_EndOverlayHeader

#include "sol5_softmax_lut_rsp.inc"

RSPQ_EmptySavedState

    .bss
    .align 4
Sol5InputBuffer:
    .ds.b SOL5_INPUT_BYTES
Sol5OutputBuffer:
    .ds.b SOL5_OUTPUT_BYTES

    .text

    .func Sol5Cmd_Run
Sol5Cmd_Run:
    move s7, ra
    # rspq packs the first argument into the command word: two args = 8 bytes.
    move s0, a0
    move s1, a1

    # Clear all result fields so error, empty and padded cases are zero-filled.
    la a0, Sol5OutputBuffer
    move t0, a0
    li t1, SOL5_OUTPUT_BYTES / 4
Sol5_ClearOutput:
    sw zero, 0(t0)
    addiu t0, t0, 4
    addiu t1, t1, -1
    bgtz t1, Sol5_ClearOutput
    nop

    # Read one aligned input block from RDRAM. This is 130 * 8 bytes.
    la s4, Sol5InputBuffer
    li t0, DMA_SIZE(SOL5_INPUT_BYTES, 1)
    move t1, zero
    jal DMAIn
    nop

    la a0, Sol5OutputBuffer
    la s4, Sol5InputBuffer
    lhu s2, 0(s4)
    sltiu t0, s2, 129
    beqz t0, Sol5_BadLength
    nop

    # Validate all active slots and find the score maximum. Vscale zero does
    # not remove a score from the softmax denominator.
    move s3, zero
    addiu s3, s3, -32768
    move s5, zero
    move t7, zero
    addiu s4, s4, SOL5_INPUT_TOKEN_OFFSET
Sol5_ValidateLoop:
    sltu t0, s5, s2
    beqz t0, Sol5_ValidateDone
    nop
    lhu t0, 6(s4)
    andi t1, t0, 0xfffe
    bnez t1, Sol5_BadToken
    nop
    andi t0, t0, 1
    beqz t0, Sol5_ValidateNext
    nop
    addiu t7, t7, 1
    lhu t2, 2(s4)
    beqz t2, Sol5_ValidateScore
    nop
    li t3, 0x8000
    sltu t4, t2, t3
    bnez t4, Sol5_BadToken
    nop
    lh t3, 4(s4)
    slti t4, t3, -32000
    bnez t4, Sol5_BadScaleExp
    nop
    slti t4, t3, 32001
    beqz t4, Sol5_BadScaleExp
    nop
Sol5_ValidateScore:
    lh t1, 0(s4)
    slt t2, s3, t1
    beqz t2, Sol5_ValidateNext
    nop
    move s3, t1
Sol5_ValidateNext:
    addiu s4, s4, SOL5_TOKEN_BYTES
    addiu s5, s5, 1
    b Sol5_ValidateLoop
    nop

Sol5_ValidateDone:
    beqz t7, Sol5_Empty
    nop

    # First numeric pass: sum exp(score-max) in unsigned Q9.23 and find the
    # maximum exp(score-max)*Vscale in block-floating form.
    move s6, zero
    move t8, zero
    move t9, zero
    move a3, zero
    move s5, zero
    la s4, Sol5InputBuffer
    addiu s4, s4, SOL5_INPUT_TOKEN_OFFSET
Sol5_SumLoop:
    sltu t0, s5, s2
    beqz t0, Sol5_SumDone
    nop
    lhu t1, 6(s4)
    andi t1, t1, 1
    beqz t1, Sol5_SumNext
    nop
    lh t0, 0(s4)
    subu t0, t0, s3
    jal Sol5_ExpDelta
    nop
    jal Sol5_ExpToQ23
    nop
    addu s6, s6, t2

    lhu t2, 2(s4)
    beqz t2, Sol5_SumNext
    nop
    lh t3, 4(s4)
    jal Sol5_MultiplyVscale
    nop
    beqz a3, Sol5_SetMaxWeight
    nop
    slt t4, t1, t9
    bnez t4, Sol5_SumNext
    nop
    slt t4, t9, t1
    bnez t4, Sol5_SetMaxWeight
    nop
    slt t4, t8, t0
    beqz t4, Sol5_SumNext
    nop
Sol5_SetMaxWeight:
    move t8, t0
    move t9, t1
    li a3, 1
Sol5_SumNext:
    addiu s4, s4, SOL5_TOKEN_BYTES
    addiu s5, s5, 1
    b Sol5_SumLoop
    nop

Sol5_SumDone:
    sw s6, 0(a0)
    beqz a3, Sol5_WriteOutput
    nop

    # Exact reciprocal, once per head: R=floor(2^31 / maximum_mantissa).
    # 0x4000<=d<=0x7fff; R fits 18 bits, its high half is positive signed16.
    move t1, t8
    li t2, 1
    move t3, zero
    li t5, 31
Sol5_ReciprocalLoop:
    sll t2, t2, 1
    sll t3, t3, 1
    sltu t4, t2, t1
    bnez t4, Sol5_ReciprocalNext
    nop
    subu t2, t2, t1
    ori t3, t3, 1
Sol5_ReciprocalNext:
    addiu t5, t5, -1
    bgtz t5, Sol5_ReciprocalLoop
    nop
    mtc2 t3, $v16.e0
    srl t4, t3, 16
    mtc2 t4, $v17.e0
    mtc2 t8, $v18.e0

    # Second numeric pass: quantize ratios to Q0.15. The ratio helper uses
    # a shared exact reciprocal; exponent tails below half a code become 0.
    move s5, zero
    la s4, Sol5InputBuffer
    addiu s4, s4, SOL5_INPUT_TOKEN_OFFSET
Sol5_WeightLoop:
    sltu t0, s5, s2
    beqz t0, Sol5_WeightDone
    nop
    lhu t1, 6(s4)
    andi t1, t1, 1
    beqz t1, Sol5_WeightNext
    nop
    lhu t2, 2(s4)
    beqz t2, Sol5_WeightNext
    nop
    lh t0, 0(s4)
    subu t0, t0, s3
    jal Sol5_ExpDelta
    nop
    lhu t2, 2(s4)
    lh t3, 4(s4)
    jal Sol5_MultiplyVscale
    nop
    subu t7, t1, t9
    bgtz t7, Sol5_BadToken
    nop
    slti t2, t7, -16
    bnez t2, Sol5_WeightNext
    nop
    move t1, t8
    jal Sol5_RatioQ15
    nop
    beqz t7, Sol5_WeightClamp
    nop
    subu t2, zero, t7
    addiu t3, t2, -1
    li t4, 1
    sllv t4, t4, t3
    addu t0, t0, t4
    srlv t0, t0, t2
Sol5_WeightClamp:
    li t1, 32767
    sltu t2, t1, t0
    beqz t2, Sol5_WeightStore
    nop
    move t0, t1
Sol5_WeightStore:
    sll t2, s5, 1
    la t3, Sol5OutputBuffer
    addiu t3, t3, SOL5_OUTPUT_WEIGHT_OFFSET
    addu t3, t3, t2
    sh t0, 0(t3)
Sol5_WeightNext:
    addiu s4, s4, SOL5_TOKEN_BYTES
    addiu s5, s5, 1
    b Sol5_WeightLoop
    nop

Sol5_WeightDone:
    # Public BF numerator is unsigned [1,2); the RSP arithmetic uses signed
    # Q1.15 [0.5,1). Divide by 2 and decrement the exponent to convert back.
    sll t0, t8, 1
    sh t0, 4(a0)
    addiu t1, t9, -1
    sh t1, 6(a0)
    sh zero, 8(a0)
    b Sol5_WriteOutput
    nop

Sol5_Empty:
    li t0, 1
    sh t0, 8(a0)
    b Sol5_WriteOutput
    nop

Sol5_BadLength:
    li t0, 2
    b Sol5_WriteError
    nop
Sol5_BadToken:
    li t0, 3
    b Sol5_WriteError
    nop
Sol5_BadScaleExp:
    li t0, 4
Sol5_WriteError:
    move t5, t0
    move t1, a0
    li t2, SOL5_OUTPUT_BYTES / 4
Sol5_ClearErrorOutput:
    sw zero, 0(t1)
    addiu t1, t1, 4
    addiu t2, t2, -1
    bgtz t2, Sol5_ClearErrorOutput
    nop
    sh t5, 8(a0)
    b Sol5_WriteOutput
    nop

Sol5_WriteOutput:
    move s0, s1
    la s4, Sol5OutputBuffer
    li t0, DMA_SIZE(SOL5_OUTPUT_BYTES, 1)
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop
    .endfunc

    .func Sol5_ExpDelta
Sol5_ExpDelta:
    # Input: t0 = signed Q8.8 delta <= 0. Output: t0/t1 = signed Q1.15 BF.
    subu t2, zero, t0
    srl t3, t2, 8
    andi t4, t2, 0x00ff
    sll t3, t3, 2
    la t5, sol5_exp_integer
    addu t5, t5, t3
    lhu t0, 0(t5)
    lh t1, 2(t5)
    beqz t4, Sol5_ExpDeltaReturn
    nop
    sll t6, t4, 1
    la t5, sol5_exp_fraction
    addu t5, t5, t6
    lhu t6, 0(t5)
    mtc2 t0, $v01.e0
    mtc2 t6, $v02.e0
    vmulf $v03, $v01, $v02
    nop
    nop
    nop
    mfc2 t0, $v03.e0
Sol5_ExpNormalize:
    # exp(-fraction/256) can be < 0.5: up to TWO shifts are necessary.
    slti t6, t0, 16384
    beqz t6, Sol5_ExpDeltaReturn
    nop
    sll t0, t0, 1
    addiu t1, t1, -1
    b Sol5_ExpNormalize
    nop
Sol5_ExpDeltaReturn:
    jr ra
    nop
    .endfunc

    .func Sol5_ExpToQ23
Sol5_ExpToQ23:
    # Input t0/t1 = BF exp, output t2 = round(exp*2^23), preserving t0/t1.
    addiu t3, t1, 8
    bltz t3, Sol5_ExpToQ23Right
    nop
    sllv t2, t0, t3
    jr ra
    nop
Sol5_ExpToQ23Right:
    subu t3, zero, t3
    sltiu t4, t3, 16
    beqz t4, Sol5_ExpToQ23Zero
    nop
    addiu t4, t3, -1
    li t5, 1
    sllv t5, t5, t4
    addu t2, t0, t5
    srlv t2, t2, t3
    jr ra
    nop
Sol5_ExpToQ23Zero:
    move t2, zero
    jr ra
    nop
    .endfunc

    .func Sol5_MultiplyVscale
Sol5_MultiplyVscale:
    # Inputs t0/t1 = exp BF; t2/t3 = unsigned [1,2) Vscale BF.
    # Output t0/t1 = signed [0.5,1) BF.
    srl t2, t2, 1
    addiu t3, t3, 1
    mtc2 t0, $v01.e0
    mtc2 t2, $v02.e0
    vmulf $v03, $v01, $v02
    nop
    nop
    nop
    mfc2 t0, $v03.e0
    addu t1, t1, t3
    slti t4, t0, 16384
    beqz t4, Sol5_MultiplyReturn
    nop
    sll t0, t0, 1
    addiu t1, t1, -1
Sol5_MultiplyReturn:
    jr ra
    nop
    .endfunc

    .func Sol5_RatioQ15
Sol5_RatioQ15:
    # Exact original half-up quotient. q0=floor(n*R/65536) underestimates
    # floor(n*32768/d) by at most one for n<32768. The residual is <1.5*d
    # (<65536), so its low16 product is sufficient for a single correction.
    # v16/v17 hold Rlo/Rhi and v18 d; exp helpers use only v01..v03.
    # t7 (the caller's exponent delta), t8/t9 and all s registers survive.
    mtc2 t0, $v01.e0
    sll t2, t0, 15
    andi t2, t2, 65535
    nop
    vmudl $v04, $v01, $v16.e0
    vmadn $v04, $v01, $v17.e0
    vsar $v04, COP2_ACC_LO
    nop
    nop
    nop
    mfc2 t3, $v04.e0
    nop
    andi t3, t3, 65535
    vmudn $v05, $v04, $v18.e0
    vsar $v05, COP2_ACC_LO
    nop
    nop
    nop
    mfc2 t4, $v05.e0
    nop
    subu t2, t2, t4
    andi t2, t2, 65535
    sltu t4, t2, t1
    bnez t4, Sol5_RatioCorrected
    nop
    subu t2, t2, t1
    addiu t3, t3, 1
Sol5_RatioCorrected:
    sll t4, t2, 1
    sltu t5, t4, t1
    bnez t5, Sol5_RatioDone
    nop
    addiu t3, t3, 1
Sol5_RatioDone:
    move t0, t3
    jr ra
    nop
    .endfunc
