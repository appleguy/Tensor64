/* Three FP32 rows, stride = ceil(live/8)*32 bytes. PC-relative task
 * loaded at IMEM 0x800 beside the QK/AV image. DMEM 000..5ff in/out,
 * 600..a0f exp2 table, a10..a2f product scratch, fc0 live -> status. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start

.macro pair i, byte
    lsv $v00, \byte, 4*\i, a0
    lsv $v01, \byte, 4*\i+2, a0
.endm
_start:
    lw s1, 0xfc0(zero)
    move s0, zero
    ori s3, zero, 3
    ori s7, zero, 0x5101
    sll s1, s1, 2
    addiu s2, s1, 31
    andi s2, s2, 0xffe0
    ori t1, zero, 511
    mtc2 t1, $v31.e2
.Lrow:
    move a0, s0
    lui s4, 0x8000
    lui a1, 0x4000
    ori a2, zero, 135
    /* First pass: convert finite |logit| < 512 to signed Q21, nearest
     * with ties away from zero. Scan only live entries for the max. */
.Lconvert:
    lw t0, 0(a0)
    addiu a0, a0, 4
    sll t1, t0, 1
    srl t1, t1, 24
    sltiu t2, t1, 136
    beqz t2, .Llarge
    sltiu t2, t1, 105
    bnez t2, .Lrecord
    move t3, zero
    sll t3, t0, 9
    srl t3, t3, 2
    or t3, t3, a1
    subu t1, a2, t1
    srlv t3, t3, t1
    addiu t3, t3, 1
    srl t3, t3, 1
    sra t0, t0, 31
    xor t3, t3, t0
    subu t3, t3, t0
.Lrecord:
    slt t4, s4, t3
    beqz t4, .Lcontinue
    sw t3, -4(a0)
    move s4, t3
.Lcontinue:
    bne a0, s1, .Lconvert
    nop
    ori t1, zero, 0x5102
    beq s7, t1, .Lnextrow
    move a0, s0
    move s5, zero
    lui a1, 0x04a0
    /* Gap d in [0,37) Q21. Form d*log2(e) by shifts, retaining four
     * guard bits. exp(-37) is below the AV operand's 2^-52 cutoff. */
.Lexp:
    lw t0, 0(a0)
    addiu a0, a0, 4
    subu t0, s4, t0
    sltu t1, t0, a1
    beqz t1, .Ltail
    sll t0, t0, 4
    srl t1, t0, 1
    addu t1, t0, t1
    srl t2, t0, 4
    subu t1, t1, t2
    srl t2, t0, 2
    addu t2, t2, t0
    srl t3, t2, 4
    addu t2, t2, t3
    srl t2, t2, 8
    addu t1, t1, t2
    srl t2, t0, 17
    addu t1, t1, t2
    srl t2, t0, 21
    subu t1, t1, t2
    srl t2, t0, 23
    subu t1, t1, t2
    addiu t1, t1, 8
    srl t1, t1, 4
    /* Linear interpolation over 256 intervals of 2^-f in Q24. */
    srl t2, t1, 11
    andi t2, t2, 1020
    lw t3, 0x600(t2)
    lw t4, 0x604(t2)
    sll t5, t1, 3
    subu t4, t3, t4
    mtc2 t5, $v02.e0
    mtc2 t4, $v03.e0
    srl t6, t1, 21
    sll t7, t6, 25
    vmudl $v04, $v02, $v03
    sltiu t8, t6, 26
    nop
    nop
    mfc2 t4, $v04.e0
    nop
    andi t4, t4, 65535
    subu t3, t3, t4
    or t7, t7, t3
    sw t7, -4(a0)
    beqz t8, .Lexpend
    sll t3, t3, 1
    srlv t3, t3, t6
    addiu t3, t3, 1
    srl t3, t3, 1
    addu s5, s5, t3
.Lexpend:
    bne a0, s1, .Lexp
    nop

    /* 2^24 <= sum <= 2^31 (unsigned). e=floor(log2(sum))-24.
     * R = nearest(2^(47+e)/sum), between 2^22 and 2^23 inclusive.
     * One restoring division per head. No scalar multiply or FPU. */
    lui t0, 0x0100
    srl t1, s5, 1
    move s6, zero
.Lscale:
    sltu t2, t1, t0
    bnez t2, .Ldivide
    ori t3, zero, 24
    sll t0, t0, 1
    b .Lscale
    addiu s6, s6, 1
.Ldivide:
    move t4, zero
.Lbit:
    sltu t2, t0, s5
    bnez t2, .Lskip
    sll t4, t4, 1
    subu t0, t0, s5
    ori t4, t4, 1
.Lskip:
    addiu t3, t3, -1
    bnez t3, .Lbit
    sll t0, t0, 1
    sltu t2, t0, s5
    xori t2, t2, 1
    addu t4, t4, t2
    srl t3, t4, 16
    mtc2 t3, $v31.e0
    mtc2 t4, $v31.e1
    move a0, s0
    ori a1, zero, 0xa10
    ori a2, zero, 125
    subu a2, a2, s6
    lui a3, 0x4000
    /* Return mantissa*R in eight lanes. Retain the upper 32 product
     * bits, then form positive normal binary32 results, or exact zero. */
.Lvector:
    pair 0, 0
    pair 1, 2
    pair 2, 4
    pair 3, 6
    pair 4, 8
    pair 5, 10
    pair 6, 12
    pair 7, 14
    vand $v05, $v00, $v31.e2
    vmudl $v06, $v01, $v31.e1
    vmadn $v06, $v01, $v31.e0
    vmadm $v06, $v05, $v31.e1
    vmadh $v06, $v05, $v31.e0
    vsar $v07, COP2_ACC_MD
    vsar $v08, COP2_ACC_LO
    move t9, a1
    addiu t8, a1, 16
    sqv $v07, 0, 0, a1
    sqv $v08, 0, 16, a1
.Lpack:
    lhu t0, 0(t9)
    lhu t1, 16(t9)
    lbu t2, 0(a0)
    sll t0, t0, 16
    or t0, t0, t1
    beqz t0, .Lput
    srl t2, t2, 1
    subu t2, a2, t2
    sltu t3, t0, a3
    subu t2, t2, t3
    sllv t0, t0, t3
    addiu t0, t0, 64
    srl t0, t0, 7
    sll t2, t2, 23
    addu t0, t0, t2
.Lput:
    sw t0, 0(a0)
    addiu a0, a0, 4
    beq a0, s1, .Lnextrow
    addiu t9, t9, 2
    bne t9, t8, .Lpack
    nop
    b .Lvector
    nop
.Lnextrow:
    addu s0, s0, s2
    addiu s3, s3, -1
    bnez s3, .Lrow
    addu s1, s1, s2
.Lexit:
    sw s7, 0xfc0(zero)
    break
    nop
.Ltail:
    b .Lexpend
    sw zero, -4(a0)
.Llarge:
    ori t2, zero, 255
    beq t1, t2, .Lexit
    ori s7, zero, 0x5103
    ori s7, zero, 0x5102
    b .Lrecord
    move t3, zero
.balign 8
