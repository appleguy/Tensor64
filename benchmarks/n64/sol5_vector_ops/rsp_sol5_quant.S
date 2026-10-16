#include <rsp_queue.inc>
/* Standalone Q24 block quantization. Two streamed passes, no FP32 CPU loop.
 * Scalar exact 13-bit quotient over aligned 24-bit significands.
 * Validation of the entire input precedes code/sum writes. */
#define NQ_XBUF (%lo(Q_XBUF))
#define NQ_TBUF (%lo(Q_TBUF))
#define NQ_CBUF (%lo(Q_CBUF))
#define NQ_SBUF (%lo(Q_SBUF))
#define NQ_MBUF (%lo(Q_MBUF))
#define Q_PARAM (%lo(Q_PARAMS))
.set noreorder
.set at
.data
RSPQ_BeginOverlayHeader
 RSPQ_DefineCommand Sol5Quant_Run, 32
RSPQ_EndOverlayHeader
RSPQ_EmptySavedState
.bss
.align 4
Q_XBUF: .space 256
Q_TBUF: .space 128
Q_CBUF: .space 128
Q_SBUF: .space 256
Q_MBUF: .space 8
Q_PARAMS: .space 32
#ifdef SOL5_QUANT_BFP_INPUT
Q_EBUF: .space 64
#endif
.text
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

Sol5Quant_Run:
 move s7, ra
 move s2, a2
 move s3, a3
 move s5, a1
 move t8, a0
 li t0, Q_PARAM
 sw a0, 0(t0)
 sw zero, 4(t0)
 sw zero, 8(t0)
#ifdef SOL5_QUANT_BFP_INPUT
 /* Producer status is consumed on RSP before publishing codes or sums. */
 lw s0, CMD_ADDR(20,32)
 li s4, %lo(Q_EBUF)
 li t0, 7
 move t1, zero
 jal DMAIn
 nop
 li t0, %lo(Q_EBUF)
 lw t1, 0(t0)
 bnez t1, NQ_Invalid
 nop
#endif
 li k0, 0x322bcc77             # binary32 1e-8 floor
 srl a3, s5, 6
Q_Analyze_Block:
 move s0, t8
#ifdef SOL5_QUANT_BFP_INPUT
 jal Q_Load_Bfp
 nop
 addiu t8, t8, 320
#else
 li s4, NQ_XBUF
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 addiu t8, t8, 256
#endif
 li s0, NQ_XBUF
 li a2, 64
Q_Analyze_Lane:
 lw t0, 0(s0)
 li t1, 0x7fffffff
 and t0, t0, t1
 li t1, 0x7f800000
 sltu t2, t0, t1
 beqz t2, NQ_Invalid
 nop
 sltu t2, k0, t0
 beqz t2, Q_Analyze_Next
 nop
 move k0, t0
Q_Analyze_Next:
 addiu s0, s0, 4
 addiu a2, a2, -1
 bnez a2, Q_Analyze_Lane
 nop
 addiu a3, a3, -1
 bnez a3, Q_Analyze_Block
 nop
 li t0, 0x322bcc77
 bne k0, t0, Q_Dynamic_Maximum
 nop
 li t0, Q_PARAM
 li t1, 1
 sw t1, 8(t0)
 li t0, NQ_MBUF
 li t1, 0xabd1d600
 sw t1, 0(t0)
 li t1, -40
 sh t1, 4(t0)
 sh zero, 6(t0)
 move k0, zero
 b NQ_Encode
 nop
Q_Dynamic_Maximum:
 srl s6, k0, 23
 addiu s6, s6, -127
 slti t0, s6, 101
 beqz t0, NQ_Invalid
 nop
 move t0, k0
 li t1, 0x7fffff
 and t3, t0, t1
 li t1, 0x800000
 or t3, t3, t1
 move k0, t3               # exact maximum 24-bit significand
 li t7, 8191
 addiu t1, s6, -23
Q_Scale_Normalize:
 sll t0, t7, 1
 sltu t2, k0, t0
 bnez t2, Q_Scale_Ratio_Ready
 nop
 move t7, t0
 addiu t1, t1, 1
 b Q_Scale_Normalize
 nop
Q_Scale_Ratio_Ready:
 move t0, k0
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

NQ_Encode:
 move t9, s2
 srl a3, s5, 6
NQ_Encode_Group:
 li t0, Q_PARAM
 lw s0, 0(t0)
#ifdef SOL5_QUANT_BFP_INPUT
 jal Q_Load_Bfp
 nop
#else
 li s4, NQ_XBUF
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
#endif
 li t0, Q_PARAM
 lw t1, 0(t0)
#ifdef SOL5_QUANT_BFP_INPUT
 addiu t1, t1, 320
#else
 addiu t1, t1, 256
#endif
 sw t1, 0(t0)
 lw t1, 4(t0)
 sll t2, t1, 2
 li s1, NQ_SBUF
 addu s1, s1, t2
 addiu t1, t1, 1
 sw t1, 4(t0)
 li s0, NQ_XBUF
 lw t1, 8(t0)
 bnez t1, Q_Floor_Group
 nop
 li s4, NQ_CBUF
 li a1, 64
 move a2, zero
Q_Convert_Lane:
 lw t0, 0(s0)
 srl t1, t0, 23
 andi t1, t1, 255
 beqz t1, Q_Code_Zero
 nop
 addiu t1, t1, -127
 subu t2, s6, t1
 li t4, 0x7fffff
 and t3, t0, t4
 li t4, 0x800000
 or t3, t3, t4
 RNE_SIGNED t0, t2, v0
 move t0, v0                 # retain sign while dividing magnitude
 bgez t0, Q_Magnitude_Ready
 move t1, t0
 subu t1, zero, t0
Q_Magnitude_Ready:
 beq t1, k0, Q_Code_Endpoint
 nop
 move t4, t1                 # remainder begins with n<d
 move t5, zero               # q=floor(8192*n/d), built over 13 bits
 li t6, 13
Q_Quotient_Bit:
 sll t4, t4, 1
 sll t5, t5, 1
 sltu t7, t4, k0
 bnez t7, Q_Quotient_Next
 nop
 subu t4, t4, k0
 ori t5, t5, 1
Q_Quotient_Next:
 addiu t6, t6, -1
 bnez t6, Q_Quotient_Bit
 nop
 subu t4, t4, t1             # convert 8192 numerator to 8191 numerator
 bgez t4, Q_Quotient_Round
 nop
 addiu t5, t5, -1
 addu t4, t4, k0
Q_Quotient_Round:
 sll t4, t4, 1
 sltu t7, k0, t4
 bnez t7, Q_Code_Increment
 nop
 bne t4, k0, Q_Code_Sign
 nop
 andi t7, t5, 1
 beqz t7, Q_Code_Sign
 nop
Q_Code_Increment:
 addiu t5, t5, 1
 b Q_Code_Sign
 nop
Q_Code_Endpoint:
 li t5, 8191
Q_Code_Sign:
 bgez t0, Q_Code_Store
 move v0, t5
 subu v0, zero, t5
 b Q_Code_Store
 nop
Q_Code_Zero:
 move v0, zero
Q_Code_Store:
 sh v0, 0(s4)
 addu a2, a2, v0
 addiu s0, s0, 4
 addiu s4, s4, 2
 addiu a1, a1, -1
 bnez a1, Q_Convert_Lane
 nop
 b Q_Group_Sum_Ready
 nop
Q_Group_Sum_Ready:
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
    lw s0, CMD_ADDR(16,32)
    li s4, NQ_MBUF
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop

/* Exact legacy floor path. Binary32 inv(1e-8/8191)=0x533eb62a.
 * Form the unsigned 24x24 product in a 64-bit scalar pair, round it to
 * binary32's 24 significant bits, then round that float to signed integer.
 * This rare tiny-vector path avoids the relative error of two Q14 rounds. */
Q_Floor_Group:
 li s4, NQ_CBUF
 li a1, 64
 move a2, zero
Q_Floor_Lane:
 lw t0, 0(s0)
 srl t1, t0, 23
 andi t1, t1, 255
 addiu t1, t1, -127
 slti t2, t1, -41
 bnez t2, Q_Floor_Zero
 nop
 li t3, 0x7fffff
 and t3, t0, t3
 li t4, 0x800000
 or t7, t3, t4
 move t8, zero
 li t4, 0xbeb62a
 move t5, zero
 move t6, zero
Q_Floor_Multiply:
 andi v0, t4, 1
 beqz v0, Q_Floor_Multiply_Next
 nop
 addu v1, t5, t7
 sltu v0, v1, t5
 addu t6, t6, t8
 addu t6, t6, v0
 move t5, v1
Q_Floor_Multiply_Next:
 srl v0, t7, 31
 sll t7, t7, 1
 sll t8, t8, 1
 or t8, t8, v0
 srl t4, t4, 1
 bnez t4, Q_Floor_Multiply
 nop
 li a0, 46
 li t2, 23
 li t3, 32768
 sltu t3, t6, t3
 bnez t3, Q_Floor_Product_Shift
 nop
 li a0, 47
 li t2, 24
Q_Floor_Product_Shift:
 li t3, 32
 subu t3, t3, t2
 sllv t6, t6, t3
 srlv t3, t5, t2
 or t3, t3, t6             # top 24 product bits
 li t4, 1
 sllv t4, t4, t2
 addiu t6, t4, -1
 and t5, t5, t6
 srl t4, t4, 1
 sltu t6, t4, t5
 bnez t6, Q_Floor_Product_Up
 nop
 bne t4, t5, Q_Floor_Product_Rounded
 nop
 andi t6, t3, 1
 beqz t6, Q_Floor_Product_Rounded
 nop
Q_Floor_Product_Up:
 addiu t3, t3, 1
Q_Floor_Product_Rounded:
 li t4, 0x1000000
 bne t3, t4, Q_Floor_Product_Normal
 nop
 srl t3, t3, 1
 addiu a0, a0, 1
Q_Floor_Product_Normal:
 li t2, 30
 subu t2, t2, a0
 subu t2, t2, t1
 RNE_SIGNED t0, t2, v0
 b Q_Floor_Store
 nop
Q_Floor_Zero:
 move v0, zero
Q_Floor_Store:
 sh v0, 0(s4)
 addu a2, a2, v0
 addiu s0, s0, 4
 addiu s4, s4, 2
 addiu a1, a1, -1
 bnez a1, Q_Floor_Lane
 nop
 b Q_Group_Sum_Ready
 nop

#ifdef SOL5_QUANT_BFP_INPUT
/* Pack the normalized integer BFP24 as binary32 in DMEM only, preserving the existing Q24 numerical contract.
 * Clobbers the same scratch registers as DMAIn, plus s1/s4/k1; callers set
 * their lane pointers afterwards. t8/t9 and the nested return are saved. */
Q_Load_Bfp:
 li t0, Q_PARAM
 sw ra, 16(t0)
 sw t8, 20(t0)
 sw t9, 24(t0)
 sw s0, 12(t0)
 li s4, NQ_XBUF
 li t0, 255
 move t1, zero
 jal DMAIn
 nop
 li t0, Q_PARAM
 lw s0, 12(t0)
 addiu s0, s0, 256
 li s4, %lo(Q_EBUF)
 li t0, 63
 move t1, zero
 jal DMAIn
 nop
 li s0, NQ_XBUF
 li s1, %lo(Q_EBUF)
 li k1, 64
Q_Bfp_Restore:
 lw t0, 0(s0)
 lb t9, 0(s1)
 bgez t0, Q_Bfp_Magnitude
 move t3, t0
 subu t3, zero, t0
Q_Bfp_Magnitude:
 beqz t3, Q_Bfp_Zero
 nop
 move v0, t3
 addiu t8, t9, 127
 sll t8, t8, 23
 li t4, 0x7fffff
 and v0, v0, t4
 or v0, v0, t8
 li t4, 0x80000000
 and t0, t0, t4
 or v0, v0, t0
 b Q_Bfp_Store
 nop
Q_Bfp_Zero:
 move v0, zero
Q_Bfp_Store:
 sw v0, 0(s0)
 addiu s0, s0, 4
 addiu s1, s1, 1
 addiu k1, k1, -1
 bnez k1, Q_Bfp_Restore
 nop
 li t0, Q_PARAM
 lw ra, 16(t0)
 lw t8, 20(t0)
 lw t9, 24(t0)
 jr ra
 nop
#endif

NQ_Invalid:
    # Validation precedes all result writes; report a stable invalid status.
    li t0, NQ_MBUF
    sw zero, 0(t0)
    sh zero, 4(t0)
    li t1, 2
    sh t1, 6(t0)
    lw s0, CMD_ADDR(16,32)
    li s4, NQ_MBUF
    li t0, 7
    move t1, zero
    jal DMAOut
    nop
    jr s7
    nop
