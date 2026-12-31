/* Haidass attention on the RSP, all eight heads in one start. The inner loop and
 * the exact sum are tinybrain_packed_kernels/attention.S with one operand row a head.
 * For each head and tile: out[lane] = sum over d of operand[d] * tile[d][lane].
 * Scores: a tile is 8 positions of 64 dimensions. Values: 8 dimensions of all positions.
 * Command at fc0: operand, cache, output, tiles, depth, tile stride, head stride,
 * operand stride. Output: 32 B a tile, eight low halves then eight high ones.
 * DMEM: operand 000, results 200 and c00 in turn, tiles 400 and 800 in turn. */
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
    ori t3, zero, 128
    mtc2 t3, $v31.e0
    vxor $v30, $v30, $v30
    sll t6, s4, 1
    addiu t6, t6, -1
    sll t7, s4, 3
    addiu t7, t7, -1
    ori a3, zero, 8
    ori v0, zero, 0x200
.Lhead:
    fence
    mtc0 zero, $0
    mtc0 s0, $1
    mtc0 t6, $2
    fence
    ori t8, zero, 0x400
    mtc0 t8, $0
    mtc0 s1, $1
    mtc0 t7, $2
    move t1, s1
    move t4, s3
    move t9, v0
.Ltile:
    fence
    move t2, t8
    addiu t4, t4, -1
    beqz t4, .Llast
    addu t1, t1, s5
    xori t8, t8, 0xc00
    mtc0 t8, $0
    mtc0 t1, $1
    mtc0 t7, $2
.Llast:
    move a1, zero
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

    vsar $v24, COP2_ACC_HI
    vsar $v25, COP2_ACC_MD
    vsar $v26, COP2_ACC_LO
    vmudn $v27, $v25, $v31.e0
    vmudl $v26, $v26, $v31.e0
    vmudn $v28, $v24, $v31.e0
    vmudl $v25, $v25, $v31.e0
    vor $v27, $v27, $v26
    vor $v28, $v28, $v25
    sqv $v27, 0, 0, t9
    sqv $v28, 0, 16, t9
    bnez t4, .Ltile
    addiu t9, t9, 32

    fence
    subu t5, t9, v0
    addiu t3, t5, -1
    mtc0 v0, $0
    mtc0 s2, $1
    mtc0 t3, $3
    addu s2, s2, t5
    addu s0, s0, s7
    addu s1, s1, s6
    addiu a3, a3, -1
    bnez a3, .Lhead
    xori v0, v0, 0xe00
    fence
    break
    nop
.balign 8
