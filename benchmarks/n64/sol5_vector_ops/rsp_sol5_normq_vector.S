#include <rsp_queue.inc>

/*
 * SOL5 experimental exact vector shared-reciprocal RMSNorm+quantization.
 *
 * Inputs are binary32 in RDRAM. The RSP reads float bit patterns as integers,
 * converts x and gamma to signed Q14 with round-to-nearest-even, forms
 * VU-round((x_q14 * gamma_q14) / 2^14) using VMULF, and quantizes the vector
 * to +/-8191. RMS uses VU-rounded x_q14 squares and affects only the scale.
 * All per-element conversion, products, reductions, quantization and group
 * sums run on the RSP. The CPU converts only the returned Q31/exponent pair.
 *
 * The command is intentionally single-call and stateless. Its transient
 * buffers are BSS and are reused across three passes within the command.
 */

#define NQ_XBUF  (%lo(NQ_XBUF_DMEM))
#define NQ_GBUF  (%lo(NQ_GBUF_DMEM))
#define NQ_TBUF  (%lo(NQ_TBUF_DMEM))
#define NQ_CBUF  (%lo(NQ_CBUF_DMEM))
#define NQ_SBUF  (%lo(NQ_SBUF_DMEM))
#define NQ_MBUF  (%lo(NQ_MBUF_DMEM))

.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand Sol5NormQ_Run, 32
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
.align 4
NQ_EPSILON_Q28:
 .word 1125899907,281474977,70368744,17592186,4398047,1099512
 .word 274878,68719,17180,4295,1074,268,67,17,4,1
 .word 0,0,0,0,0,0,0,0,0,0,0
.bss
.align 4
NQ_XBUF_DMEM:  .space 256
NQ_GBUF_DMEM:  .space 256
NQ_XQBUF_DMEM: .space 128
NQ_GQBUF_DMEM: .space 128
NQ_TBUF_DMEM:  .space 1024
NQ_SQBUF_DMEM: .space 128
NQ_CBUF_DMEM:  .space 128
NQ_SBUF_DMEM:  .space 32
NQ_MBUF_DMEM:  .space 8
NQ_MAX_DMEM:   .space 4
NQ_SUMSQ_DMEM: .space 4
NQ_BLOCK_DMEM: .space 4

.text

/* RNE(mantissa / 2^shift), preserving the IEEE sign bit in `bits`. */
.macro RNE_SIGNED bits, shift, result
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

.macro X_TO_Q14
    srl t1, t0, 23
    andi t1, t1, 255
    beqz t1, .Lx_zero\@
    nop
    addiu t1, t1, -127
    subu t2, s6, t1
    addiu t2, t2, 10
    li t4, 0x7fffff
    and t3, t0, t4
    li t4, 0x800000
    or t3, t3, t4
    RNE_SIGNED t0, t2, v0
    slt t4, v0, zero
    beqz t4, .Lx_positive\@
    nop
    li t5, -16383
    slt t6, v0, t5
    beqz t6, .Lx_clamped\@
    nop
    move v0, t5
    b .Lx_clamped\@
    nop
.Lx_positive\@:
    li t5, 16383
    slt t6, t5, v0
    beqz t6, .Lx_clamped\@
    nop
    move v0, t5
.Lx_clamped\@:
    b .Lx_done\@
    nop
.Lx_zero\@:
    move v0, zero
.Lx_done\@:
.endm

.macro GAMMA_TO_Q14
    srl t1, k0, 23
    andi t1, t1, 255
    beqz t1, .Lg_zero\@
    nop
    li t2, 136
    subu t2, t2, t1
    li t4, 0x7fffff
    and t3, k0, t4
    li t4, 0x800000
    or t3, t3, t4
    RNE_SIGNED k0, t2, v1
    b .Lg_done\@
    nop
.Lg_zero\@:
    move v1, zero
.Lg_done\@:
.endm

Sol5NormQ_Run:
    move s7, ra
    move s2, a2                 # activation output
    move s3, a3                 # per-64 sums output
    lw s5, CMD_ADDR(16,32)      # n
    li s6, -1000                # maximum unbiased x exponent; sentinel=zero
    move t8, a0                 # x input cursor
    move t9, a1                 # gamma input cursor
    srl t6, s5, 6               # block count

    # Pass 1: validate all binary32 inputs, find max x exponent, and audit
    # gamma against the signed-Q14 representable range before writing outputs.
NQ_Analyze_Block:
    move s0, t8
    li s4, NQ_XBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    move s0, t9
    li s4, NQ_GBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    li s0, NQ_XBUF
    li s1, NQ_GBUF
    li a3, 64
NQ_Analyze_Element:
    lw t0, 0(s0)
    srl t1, t0, 23
    andi t1, t1, 255
    li t2, 255
    beq t1, t2, NQ_Invalid
    nop
    beqz t1, NQ_Analyze_Gamma
    nop
    addiu t1, t1, -127
    slt t2, s6, t1
    beqz t2, NQ_Analyze_Gamma
    nop
    move s6, t1
NQ_Analyze_Gamma:
    lw t0, 0(s1)
    srl t1, t0, 23
    andi t1, t1, 255
    li t2, 255
    beq t1, t2, NQ_Invalid
    nop
    sll t1, t0, 1
    srl t1, t1, 1             # abs(binary32 bits)
    li t2, 0x3ffffe00         # largest signed-Q14 binary32 magnitude
    sltu t7, t2, t1
    bnez t7, NQ_Invalid
    nop
    addiu s0, s0, 4
    addiu s1, s1, 4
    addiu a3, a3, -1
    bnez a3, NQ_Analyze_Element
    nop
    addiu t8, t8, 256
    addiu t9, t9, 256
    addiu t6, t6, -1
    bnez t6, NQ_Analyze_Block
    nop

    # The nonzero x range contract is max floor(log2(abs(x))) in [-12,14].
    li t0, -1000
    beq s6, t0, NQ_Empty_X
    nop
    slti t0, s6, -12
    bnez t0, NQ_Invalid
    nop
    slti t0, s6, 15
    beqz t0, NQ_Invalid
    nop

    # Pass 2: decode Q14 operands, use VU multiplies for x*gamma and x*x,
    # store t in DMEM, and reduce the rounded square products.
    move t8, a0
    move t9, a1
    srl t6, s5, 6
    li t0, NQ_BLOCK_DMEM
    sw t6, 0(t0)
    li k1, NQ_TBUF
    li t0, NQ_MAX_DMEM
    sw zero, 0(t0)              # max(abs(t_q14))
    li t0, NQ_SUMSQ_DMEM
    sw zero, 0(t0)              # sum of VU rounded x_q14^2 / 2^15
NQ_Stats_Block:
    move s0, t8
    li s4, NQ_XBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    move s0, t9
    li s4, NQ_GBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    li s0, NQ_XBUF
    li s1, NQ_GBUF
    li a2, NQ_XQBUF_DMEM
    li a3, NQ_GQBUF_DMEM
    li a1, 64
NQ_Stats_Convert:
    lw t0, 0(s0)
    lw k0, 0(s1)
    X_TO_Q14
    GAMMA_TO_Q14
    sh v0, 0(a2)
    sh v1, 0(a3)
    addiu s0, s0, 4
    addiu s1, s1, 4
    addiu a2, a2, 2
    addiu a3, a3, 2
    addiu a1, a1, -1
    bnez a1, NQ_Stats_Convert
    nop

    # Eight VU lanes at a time. VMULF(x,x) produces round((x_q14^2)/2^15);
    # VMULF(2*x,gamma) produces the Q14 x*gamma product.
    li s0, NQ_XQBUF_DMEM
    li s1, NQ_GQBUF_DMEM
    li s4, NQ_SQBUF_DMEM
    li t7, 8
    ctc2 zero, COP2_CTRL_VCO
NQ_Stats_Vector:
    lqv $v02, 0, 0, s0
    lqv $v03, 0, 0, s1
    addiu s0, s0, 16
    addiu s1, s1, 16
    vadd $v04, $v02, $v02
    nop
    nop
    vmulf $v05, $v04, $v03
    vmulf $v06, $v02, $v02
    nop
    nop
    nop
    sqv $v05, 0, 0, k1
    sqv $v06, 0, 0, s4
    addiu k1, k1, 16
    addiu s4, s4, 16
    addiu t7, t7, -1
    bnez t7, NQ_Stats_Vector
    nop

    # Scalar integer max and sum reductions consume the VU products.
    addiu s0, k1, -128
    li s1, NQ_SQBUF_DMEM
    li a1, 64
NQ_Stats_Reduce:
    lh t0, 0(s0)
    slt t1, t0, zero
    move t2, t0
    beqz t1, NQ_Stats_Abs
    nop
    subu t2, zero, t2
NQ_Stats_Abs:
    li t3, NQ_MAX_DMEM
    lw t4, 0(t3)
    sltu t5, t4, t2
    beqz t5, NQ_Stats_Square_Sum
    nop
    sw t2, 0(t3)
NQ_Stats_Square_Sum:
    lh t2, 0(s1)
    li t3, NQ_SUMSQ_DMEM
    lw t4, 0(t3)
    addu t4, t4, t2
    sw t4, 0(t3)
    addiu s0, s0, 2
    addiu s1, s1, 2
    addiu a1, a1, -1
    bnez a1, NQ_Stats_Reduce
    nop
    addiu t8, t8, 256
    addiu t9, t9, 256
    li t0, NQ_BLOCK_DMEM
    lw t6, 0(t0)
    addiu t6, t6, -1
    sw t6, 0(t0)
    bnez t6, NQ_Stats_Block
    nop
    li t0, NQ_MAX_DMEM
    lw k0, 0(t0)

    # The square pass holds sum(VU_round(x_q14^2 / 2^15)). Shift by
    # 15-log2(n) to form Q28 mean-square without first discarding fractions.
    li t0, NQ_SUMSQ_DMEM
    lw t4, 0(t0)
    li t0, 128
    beq s5, t0, NQ_Mean_128
    nop
    li t0, 256
    beq s5, t0, NQ_Mean_256
    nop
    # n == 512, log2(n) = 9.
    sll t0, t4, 6
    b NQ_Mean_Done
    nop
NQ_Mean_128:
    sll t0, t4, 8
    b NQ_Mean_Done
    nop
NQ_Mean_256:
    sll t0, t4, 7
NQ_Mean_Done:
    # Add round-even(epsilon * 2^(28 - 2*E)); epsilon table index is E+11.
    addiu t2, s6, 12
    sll t2, t2, 2
    li t3, NQ_EPSILON_Q28
    addu t3, t3, t2
    lw t3, 0(t3)
    addu t0, t0, t3

    # Restoring integer square root of the positive 32-bit Q28 mean.
    move t5, t0                  # radicand/remainder
    move t1, zero                # root
    li t2, 0x40000000
NQ_Sqrt_Find_Bit:
    sltu t4, t5, t2
    beqz t4, NQ_Sqrt_Loop
    nop
    srl t2, t2, 2
    bnez t2, NQ_Sqrt_Find_Bit
    nop
NQ_Sqrt_Loop:
    beqz t2, NQ_Sqrt_Done
    nop
    addu t3, t1, t2
    sltu t4, t5, t3
    bnez t4, NQ_Sqrt_Skip
    nop
    subu t5, t5, t3
    srl t1, t1, 1
    addu t1, t1, t2
    b NQ_Sqrt_Next
    nop
NQ_Sqrt_Skip:
    srl t1, t1, 1
NQ_Sqrt_Next:
    srl t2, t2, 2
    b NQ_Sqrt_Loop
    nop
NQ_Sqrt_Done:
    move a1, t1                 # rms_q14

    # scale = max(abs(t_q14)) / (rms_q14 * 8191), as Q31 mantissa + exponent.
    beqz k0, NQ_Empty_Scale
    nop
    sll t7, a1, 13
    subu t7, t7, a1            # denominator = rms_q14 * (2^13 - 1)
    move t0, k0                # numerator
    move t1, zero              # exponent2
NQ_Scale_Normalize:
    sltu t2, t0, t7
    beqz t2, NQ_Scale_Normalized
    nop
    sll t0, t0, 1
    addiu t1, t1, -1
    b NQ_Scale_Normalize
    nop
NQ_Scale_Normalized:
    subu t4, t0, t7            # fractional remainder after the leading 1
    li t6, 0x80000000
    li t2, 0x40000000
    li a2, 31
NQ_Scale_Divide:
    sll t3, t4, 1
    sltu t5, t3, t7
    bnez t5, NQ_Scale_Bit_Zero
    nop
    subu t4, t3, t7
    or t6, t6, t2
    b NQ_Scale_Next_Bit
    nop
NQ_Scale_Bit_Zero:
    move t4, t3
NQ_Scale_Next_Bit:
    srl t2, t2, 1
    addiu a2, a2, -1
    bnez a2, NQ_Scale_Divide
    nop
    sll t3, t4, 1
    sltu t5, t7, t3
    bnez t5, NQ_Scale_Round
    nop
    bne t3, t7, NQ_Scale_Rounded
    nop
    andi t5, t6, 1
    beqz t5, NQ_Scale_Rounded
    nop
NQ_Scale_Round:
    addiu t6, t6, 1
    bnez t6, NQ_Scale_Rounded
    nop
    li t6, 0x80000000
    addiu t1, t1, 1
NQ_Scale_Rounded:
    li t0, NQ_MBUF
    sw t6, 0(t0)
    sh t1, 4(t0)
    sh zero, 6(t0)
    b NQ_Encode
    nop

NQ_Empty_Scale:
    li t0, NQ_MBUF
    li t1, 0xabd1d5a0
    sw t1, 0(t0)
    li t1, -40
    sh t1, 4(t0)
    li t1, 1
    sh t1, 6(t0)

NQ_Encode:
    # Exact shared reciprocal for quantization; empty vectors bypass it.
    beqz k0, NQ_Reciprocal_Ready
    nop
    li t4, 1
    move t6, zero
    # For d=1 the leading reciprocal quotient bit is already one.
    # Other denominators start with remainder 1 strictly below d.
    li t7, 1
    bne k0, t7, NQ_Reciprocal_General
    nop
    move t4, zero
    li t6, 1
NQ_Reciprocal_General:
    li t7, 31
NQ_Reciprocal_Bit:
    sll t4, t4, 1
    sll t6, t6, 1
    sltu t5, t4, k0
    bnez t5, NQ_Reciprocal_Next
    nop
    subu t4, t4, k0
    ori t6, t6, 1
NQ_Reciprocal_Next:
    addiu t7, t7, -1
    bnez t7, NQ_Reciprocal_Bit
    nop
    mtc2 t6, $v16.e0
    srl t7, t6, 16
    mtc2 t7, $v17.e0
    mtc2 k0, $v18.e0
    li t7, 16382
    mtc2 t7, $v19.e0
NQ_Reciprocal_Ready:
    # Eight independent quotients per VU pass. The d=1 endpoint is clipped
    # after the first product exactly as in the scalar reciprocal version.
    vxor $v31, $v31, $v31
    ctc2 zero, COP2_CTRL_VCO
    li t0, 1
    mtc2 t0, $v30.e0
    li t0, 0x8000
    mtc2 t0, $v29.e0
    li t0, 32767
    mtc2 t0, $v27.e0
    li t0, 8191
    mtc2 t0, $v25.e0
    vor $v30, $v31, $v30.e0
    vor $v29, $v31, $v29.e0
    vor $v27, $v31, $v27.e0
    vor $v18, $v31, $v18.e0
    vnor $v13, $v31, $v31
    vxor $v28, $v29, $v18
    li t8, NQ_TBUF
    move t9, s2
    li s1, NQ_SBUF
    srl a3, s5, 6
NQ_Encode_Group:
    li t3, NQ_CBUF
    li a1, 8
    move a2, zero
    vxor $v10, $v10, $v10
    vxor $v11, $v11, $v11
NQ_Encode_Vector:
    lqv $v20, 0, 0, t8
    addiu t8, t8, 16
    beqz k0, NQ_Encode_Vector_Zero
    nop
    vabs $v21, $v20, $v20
    nop
    nop
    nop
    vmudl $v12, $v21, $v16.e0
    vmadm $v12, $v21, $v17.e0
    vsar $v22, COP2_ACC_LO
    nop
    nop
    nop
    vlt $v05, $v22, $v31
    vmrg $v22, $v27, $v22
    nop
    nop
    nop
    vmudm $v23, $v22, $v19.e0
    # Preserve both modular low products explicitly; ignore clamped VD.
    vmudn $v12, $v21, $v25.e0
    vsar $v24, COP2_ACC_LO
    nop
    vmudn $v12, $v23, $v18.e0
    vsar $v00, COP2_ACC_LO
    nop
    nop
    nop
    vsubc $v01, $v24, $v00
    ctc2 zero, COP2_CTRL_VCO
    nop
    nop
    vxor $v02, $v01, $v29
    nop
    nop
    nop
    vge $v05, $v02, $v28
    vmrg $v03, $v18, $v31
    vmrg $v04, $v30, $v31
    nop
    nop
    nop
    vsubc $v01, $v01, $v03
    ctc2 zero, COP2_CTRL_VCO
    vadd $v23, $v23, $v04
    nop
    vaddc $v06, $v01, $v01
    ctc2 zero, COP2_CTRL_VCO
    nop
    nop
    vxor $v02, $v06, $v29
    vand $v08, $v23, $v30
    nop
    nop
    vlt $v05, $v28, $v02
    vmrg $v04, $v30, $v31
    veq $v05, $v06, $v18
    vmrg $v07, $v08, $v31
    nop
    nop
    nop
    vor $v04, $v04, $v07
    nop
    nop
    nop
    vadd $v23, $v23, $v04
    nop
    nop
    nop
    vabs $v23, $v20, $v23
    b NQ_Encode_Vector_Store
    nop
NQ_Encode_Vector_Zero:
    vxor $v23, $v23, $v23
    nop
    nop
    nop
NQ_Encode_Vector_Store:
    sqv $v23, 0, 0, t3
    # Signed32 lane sums over eight vectors, retaining the unsigned carry.
    vlt $v05, $v23, $v31
    vmrg $v09, $v13, $v31
    nop
    nop
    vaddc $v10, $v10, $v23
    vadd $v11, $v11, $v09
    addiu t3, t3, 16
    addiu a1, a1, -1
    bnez a1, NQ_Encode_Vector
    nop
    mfc2 t0, $v10.e0
    mfc2 t1, $v11.e0
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e1
    mfc2 t1, $v11.e1
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e2
    mfc2 t1, $v11.e2
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e3
    mfc2 t1, $v11.e3
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e4
    mfc2 t1, $v11.e4
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e5
    mfc2 t1, $v11.e5
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e6
    mfc2 t1, $v11.e6
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    mfc2 t0, $v10.e7
    mfc2 t1, $v11.e7
    andi t0, t0, 65535
    sll t1, t1, 16
    or t0, t0, t1
    addu a2, a2, t0
    sw a2, 0(s1)
    addiu s1, s1, 4
    move s0, t9
    li s4, NQ_CBUF
    li t0, 127
    move t1, zero
    jal DMAOut
    nop
    addiu t9, t9, 128
    addiu a3, a3, -1
    bnez a3, NQ_Encode_Group
    nop

    # Each supported n has an even number of groups, so sums are 8-byte DMA-safe.
    move s0, s3
    li s4, NQ_SBUF
    srl t0, s5, 4               # n/16 == (n/64)*4 bytes
    addiu t0, t0, -1
    move t1, zero
    jal DMAOut
    nop
    lw s0, CMD_ADDR(20,32)
    li s4, NQ_MBUF
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop

NQ_Empty_X:
    # A zero vector maps to the baseline 1e-8/8191 scale floor and zero codes.
    li t0, NQ_TBUF
    move t1, s5
NQ_Empty_Zero_T:
    sh zero, 0(t0)
    addiu t0, t0, 2
    addiu t1, t1, -1
    bnez t1, NQ_Empty_Zero_T
    nop
    move k0, zero
    b NQ_Empty_Scale
    nop

NQ_Invalid:
    # Validation precedes all result writes; report a stable invalid status.
    li t0, NQ_MBUF
    sw zero, 0(t0)
    sh zero, 4(t0)
    li t1, 2
    sh t1, 6(t0)
    lw s0, CMD_ADDR(20,32)
    li s4, NQ_MBUF
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop
