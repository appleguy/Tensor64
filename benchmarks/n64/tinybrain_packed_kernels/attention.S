/* Bare-SP variant of sc64/n1/rsp_attn.S (96caeb40b). Three consecutive
 * Q heads share each 8-lane cache tile. Both operations now use the same
 * signed halfword operand, and the same reduction loop and slice shift.
 * Command at fc0: operand, cache, output, tiles, depth, stride, xor, outbase.
 * K: 384 B queries, banks 400/600, results 800..dff.
 * V: <=768 B probabilities, banks 400/800, results c00..eff. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
.macro fence
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
.endm
_start:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s2, 0xfc8(zero)
    lw s3, 0xfcc(zero)
    lw s4, 0xfd0(zero)
    lw s5, 0xfd4(zero)
    lw s6, 0xfd8(zero)
    lw s7, 0xfdc(zero)
    sll t1, s4, 1
    sll t2, s4, 2
    addu t2, t2, t1
    addiu t2, t2, -1
    mtc0 zero, $0
    mtc0 s0, $1
    mtc0 t2, $2
    ori t3, zero, 128
    mtc2 t3, $v31.e0
    vxor $v30, $v30, $v30
    sll t7, s4, 3
    addiu t7, t7, -1
    ori t8, zero, 0x400
    move t9, s7
    fence
    mtc0 t8, $0
    mtc0 s1, $1
    mtc0 t7, $2
.Ltile:
    fence
    move a0, t8
    addiu s3, s3, -1
    beqz s3, .Llast
    addu s1, s1, s5
    xor t8, t8, s6
    mtc0 t8, $0
    mtc0 s1, $1
    mtc0 t7, $2
.Llast:
    move a1, zero
    ori a2, zero, 3
.Lquery:
    move t2, a0
    move t3, s4
    vmudn $v29, $v30, $v30
.Linner:
    lqv $v00, 0, 0, a1
    lpv $v08, 0, 0, t2
    lpv $v09, 0, 8, t2
    lpv $v10, 0, 16, t2
    lpv $v11, 0, 24, t2
    vmacf $v29, $v08, $v00.e0
    lpv $v12, 0, 32, t2
    vmacf $v29, $v09, $v00.e1
    lpv $v13, 0, 40, t2
    vmacf $v29, $v10, $v00.e2
    lpv $v14, 0, 48, t2
    vmacf $v29, $v11, $v00.e3
    lpv $v15, 0, 56, t2
    vmacf $v29, $v12, $v00.e4
    addiu t3, t3, -8
    vmacf $v29, $v13, $v00.e5
    addiu a1, a1, 16
    vmacf $v29, $v14, $v00.e6
    addiu t2, t2, 64
    bnez t3, .Linner
    vmacf $v29, $v15, $v00.e7

    /* As in N1 finish, recover the exact dot from ACC = dot * 512. */
    vsar $v24, COP2_ACC_HI
    vsar $v25, COP2_ACC_MD
    vsar $v26, COP2_ACC_LO
    addiu a2, a2, -1
    vmudn $v27, $v25, $v31.e0
    vmudl $v26, $v26, $v31.e0
    vmudn $v28, $v24, $v31.e0
    vmudl $v25, $v25, $v31.e0
    vor $v27, $v27, $v26
    vor $v28, $v28, $v25
    sqv $v27, 0, 0, t9
    sqv $v28, 0, 16, t9
    bnez a2, .Lquery
    addiu t9, t9, 32
    bnez s3, .Ltile
    nop
    subu t1, t9, s7
    addiu t1, t1, -1
    mtc0 s7, $0
    mtc0 s2, $1
    mtc0 t1, $3
    fence
    break
    nop
.balign 8
