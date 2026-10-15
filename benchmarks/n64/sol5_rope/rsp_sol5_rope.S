#include <rsp_queue.inc>

#define ROPE_XBUF     (%lo(ROPE_XBUF_DMEM))
#define ROPE_COSBUF   (%lo(ROPE_COSBUF_DMEM))
#define ROPE_SINBUF   (%lo(ROPE_SINBUF_DMEM))
#define ROPE_XQBUF    (%lo(ROPE_XQBUF_DMEM))
#define ROPE_ROTBUF   (%lo(ROPE_ROTBUF_DMEM))
#define ROPE_OUTBUF   (%lo(ROPE_OUTBUF_DMEM))
#define ROPE_C2BUF    (%lo(ROPE_C2BUF_DMEM))
#define ROPE_S2BUF    (%lo(ROPE_S2BUF_DMEM))
#define ROPE_EBUF     (%lo(ROPE_EBUF_DMEM))
#define ROPE_STATUS  (%lo(ROPE_STATUS_DMEM))

.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand Sol5RoPE_Run, 24
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState

.bss
.align 4
ROPE_XBUF_DMEM:     .space 256
ROPE_COSBUF_DMEM:   .space 64
ROPE_SINBUF_DMEM:   .space 64
ROPE_XQBUF_DMEM:    .space 128
ROPE_ROTBUF_DMEM:   .space 128
ROPE_OUTBUF_DMEM:   .space 256
ROPE_C2BUF_DMEM:    .space 64
ROPE_S2BUF_DMEM:    .space 64
ROPE_EBUF_DMEM:     .space 16
ROPE_STATUS_DMEM:   .space 8

.text

/* Decode binary32 to RNE signed Q14 using s6=max unbiased exponent. */
.macro ROPE_RNE bits, shift, result
    sltiu a0, \shift, 25
    beqz a0, .Lrope_r_zero\@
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
    bnez t7, .Lrope_r_inc\@
    nop
    bne t5, t6, .Lrope_r_done\@
    nop
    andi t7, \result, 1
    beqz t7, .Lrope_r_done\@
    nop
.Lrope_r_inc\@:
    addiu \result, \result, 1
.Lrope_r_done\@:
    srl t7, \bits, 31
    beqz t7, .Lrope_r_exit\@
    nop
    subu \result, zero, \result
    b .Lrope_r_exit\@
    nop
.Lrope_r_zero\@:
    move \result, zero
.Lrope_r_exit\@:
.endm

.macro ROPE_FLOAT_TO_Q14 bits, result
    srl t1, \bits, 23
    andi t1, t1, 255
    beqz t1, .Lrope_x_zero\@
    nop
    addiu t1, t1, -127
    subu t2, s6, t1
    addiu t2, t2, 10
    li t4, 0x7fffff
    and t3, \bits, t4
    li t4, 0x800000
    or t3, t3, t4
    ROPE_RNE \bits, t2, \result
    b .Lrope_x_done\@
    nop
.Lrope_x_zero\@:
    move \result, zero
.Lrope_x_done\@:
.endm

Sol5RoPE_Run:
    move s7, ra
    move k0, a0                 # preserve x base; scalar RNE uses a0
    move s1, a1                 # cos Q15 source
    move s2, a2                 # sin Q15 source
    move s3, a3                 # output source
    lw s5, CMD_ADDR(16,24)      # head count, validated by C wrapper

    # Load and validate caller-owned fixed Q15 sine/cosine tables once.
    move s0, s1
    li s4, ROPE_COSBUF
    li t0, 63
    move t1, zero
    jal DMAIn
    nop
    move s0, s2
    li s4, ROPE_SINBUF
    li t0, 63
    move t1, zero
    jal DMAIn
    nop

    li t0, ROPE_COSBUF
    li t1, ROPE_SINBUF
    li t2, ROPE_C2BUF
    li t3, ROPE_S2BUF
    li t4, 4
    ctc2 zero, COP2_CTRL_VCO
ROPE_Trig_Vector:
    lqv $v02, 0, 0, t0
    lqv $v03, 0, 0, t1
    addiu t0, t0, 16
    addiu t1, t1, 16
    vmulf $v04, $v02, $v02
    vmulf $v05, $v03, $v03
    nop
    nop
    nop
    sqv $v04, 0, 0, t2
    sqv $v05, 0, 0, t3
    addiu t2, t2, 16
    addiu t3, t3, 16
    addiu t4, t4, -1
    bnez t4, ROPE_Trig_Vector
    nop

    li t0, ROPE_C2BUF
    li t1, ROPE_S2BUF
    li a1, 32
ROPE_Trig_Check:
    lh t2, 0(t0)
    lh t3, 0(t1)
    addu t4, t2, t3
    li t5, 32700
    sltu t6, t4, t5
    bnez t6, ROPE_Invalid
    nop
    li t5, 32800
    sltu t6, t5, t4
    bnez t6, ROPE_Invalid
    nop
    addiu t0, t0, 2
    addiu t1, t1, 2
    addiu a1, a1, -1
    bnez a1, ROPE_Trig_Check
    nop

    # Pass 1 validates all heads and their Q14 representability before any
    # output DMA can occur. It stores one binary exponent per head in DMEM.
    move s0, k0
    move t8, s5                 # heads remaining
    move t9, zero               # head index
ROPE_Analyze_Head:
    move s4, zero
    li s4, ROPE_XBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    li s1, ROPE_XBUF
    li s6, -1000
    li a1, 64
ROPE_Analyze_Element:
    lw t0, 0(s1)
    srl t1, t0, 23
    andi t1, t1, 255
    li t2, 255
    beq t1, t2, ROPE_Invalid
    nop
    beqz t1, ROPE_Analyze_Next
    nop
    addiu t1, t1, -127
    slt t2, s6, t1
    beqz t2, ROPE_Analyze_Next
    nop
    move s6, t1
ROPE_Analyze_Next:
    addiu s1, s1, 4
    addiu a1, a1, -1
    bnez a1, ROPE_Analyze_Element
    nop

    li t0, -1000
    beq s6, t0, ROPE_Analyze_Zero_Head
    nop
    slti t0, s6, -12
    bnez t0, ROPE_Invalid
    nop
    slti t0, s6, 15
    beqz t0, ROPE_Invalid
    nop
    # Save E=maxExponent+1; RNE conversion below uses maxExponent itself.
    sll t0, t9, 1
    li t1, ROPE_EBUF
    addu t1, t1, t0
    addiu t2, s6, 1
    sh t2, 0(t1)
    li s1, ROPE_XBUF
    li a1, 64
ROPE_Validate_Q14:
    lw t0, 0(s1)
    ROPE_FLOAT_TO_Q14 t0, v0
    li t2, -16384
    slt t3, v0, t2
    bnez t3, ROPE_Invalid
    nop
    li t2, 16384
    slt t3, t2, v0
    bnez t3, ROPE_Invalid
    nop
    addiu s1, s1, 4
    addiu a1, a1, -1
    bnez a1, ROPE_Validate_Q14
    nop
    b ROPE_Analyze_Next_Head
    nop
ROPE_Analyze_Zero_Head:
    sll t0, t9, 1
    li t1, ROPE_EBUF
    addu t1, t1, t0
    sh zero, 0(t1)
ROPE_Analyze_Next_Head:
    addiu s0, s0, 256
    addiu t9, t9, 1
    addiu t8, t8, -1
    bnez t8, ROPE_Analyze_Head
    nop

    # Pass 2 converts each head, rotates 8 pairs per vector instruction group,
    # then packs restored values to IEEE binary32 entirely on the RSP.
    move s0, k0
    move t8, s5
    move t9, zero
ROPE_Compute_Head:
    li s4, ROPE_XBUF
    li t0, 255
    move t1, zero
    jal DMAIn
    nop
    sll t0, t9, 1
    li t1, ROPE_EBUF
    addu t1, t1, t0
    lh s6, 0(t1)                # E
    addiu s6, s6, -1            # max unbiased exponent for converter
    li s1, ROPE_XBUF
    li s2, ROPE_XQBUF
    li a1, 64
ROPE_Convert_Head:
    lw t0, 0(s1)
    ROPE_FLOAT_TO_Q14 t0, v0
    sh v0, 0(s2)
    addiu s1, s1, 4
    addiu s2, s2, 2
    addiu a1, a1, -1
    bnez a1, ROPE_Convert_Head
    nop

    li t0, ROPE_XQBUF
    addiu t1, t0, 64
    li t2, ROPE_COSBUF
    li t3, ROPE_SINBUF
    li t4, ROPE_ROTBUF
    addiu t5, t4, 64
    li t6, 4
    ctc2 zero, COP2_CTRL_VCO
ROPE_Rotate_Vector:
    lqv $v02, 0, 0, t0
    lqv $v03, 0, 0, t1
    lqv $v04, 0, 0, t2
    lqv $v05, 0, 0, t3
    addiu t0, t0, 16
    addiu t1, t1, 16
    addiu t2, t2, 16
    addiu t3, t3, 16
    vmulf $v06, $v02, $v04
    vmulf $v07, $v03, $v05
    vmulf $v08, $v03, $v04
    vmulf $v09, $v02, $v05
    nop
    nop
    nop
    vsub $v10, $v06, $v07
    ctc2 zero, COP2_CTRL_VCO
    nop
    nop
    vadd $v11, $v08, $v09
    nop
    nop
    sqv $v10, 0, 0, t4
    sqv $v11, 0, 0, t5
    addiu t4, t4, 16
    addiu t5, t5, 16
    addiu t6, t6, -1
    bnez t6, ROPE_Rotate_Vector
    nop

    # Restore E and map each signed integer to the exactly representable
    # binary32 value q * 2^(E-14) by constructing IEEE sign/exponent/fraction.
    sll t0, t9, 1
    li t1, ROPE_EBUF
    addu t1, t1, t0
    lh s6, 0(t1)                # E
    li s1, ROPE_ROTBUF
    li s2, ROPE_OUTBUF
    li a1, 64
ROPE_Pack_Element:
    lh t2, 0(s1)
    beqz t2, ROPE_Pack_Zero
    nop
    move t3, zero               # sign bit flag
    move t4, t2                 # abs(q)
    bgez t2, ROPE_Pack_Find_Top
    nop
    li t3, 1
    subu t4, zero, t2
ROPE_Pack_Find_Top:
    move t5, zero               # top bit index
    move t6, t4
ROPE_Pack_Find_Loop:
    srl t7, t6, 1
    beqz t7, ROPE_Pack_Found_Top
    nop
    move t6, t7
    addiu t5, t5, 1
    b ROPE_Pack_Find_Loop
    nop
ROPE_Pack_Found_Top:
    li t7, 1
    sllv t7, t7, t5
    subu t7, t4, t7
    li t6, 23
    subu t6, t6, t5
    sllv t7, t7, t6             # fraction bits
    addu t6, s6, t5
    addiu t6, t6, 113            # E - 14 + top + 127
    sll t6, t6, 23
    or t6, t6, t7
    beqz t3, ROPE_Pack_Store
    nop
    lui t7, 0x8000
    or t6, t6, t7
ROPE_Pack_Store:
    sw t6, 0(s2)
    b ROPE_Pack_Next
    nop
ROPE_Pack_Zero:
    sw zero, 0(s2)
ROPE_Pack_Next:
    addiu s1, s1, 2
    addiu s2, s2, 4
    addiu a1, a1, -1
    bnez a1, ROPE_Pack_Element
    nop

    move k1, s0                 # keep next input head across output DMA
    move s0, s3
    li s4, ROPE_OUTBUF
    li t0, 255
    move t1, zero
    jal DMAOut
    nop
    move s0, k1
    addiu s0, s0, 256
    addiu s3, s3, 256
    addiu t9, t9, 1
    addiu t8, t8, -1
    bnez t8, ROPE_Compute_Head
    nop

    b ROPE_Write_Status_OK
    nop

ROPE_Invalid:
    li t0, ROPE_STATUS
    li t1, 1
    sw t1, 0(t0)
    sw zero, 4(t0)
    lw s0, CMD_ADDR(20,24)
    li s4, ROPE_STATUS
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop

ROPE_Write_Status_OK:
    li t0, ROPE_STATUS
    sw zero, 0(t0)
    sw zero, 4(t0)
    lw s0, CMD_ADDR(20,24)
    li s4, ROPE_STATUS
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop
