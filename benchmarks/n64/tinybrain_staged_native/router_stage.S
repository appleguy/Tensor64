/* RSP router. fc8 activation, fcc output, fd0 nonzero retains steps.
 * Four-weight lead. The 8/4/2/1 normalization preserves all 48 bits.
 * Codex GPT-6 · rsp-moves · 01a2cd09-4ef9-7771-b952-2640331c5670 */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
_start:
    lw s0, 0xfc0(zero)
    lw t1, 0xfc8(zero)
    lw t2, 0xfd0(zero)
    ori t3, zero, 1535
    mtc0 zero, $0
    mtc0 t1, $1
    mtc0 t3, $2
    bnez t2, resident
    ori t1, zero, 0x9000
    addu t1, s0, t1
    ori t2, zero, 0xe00
    ori t3, zero, 47
    mtc0 t2, $0
    mtc0 t1, $1
    mtc0 t3, $2
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
resident:
    ori s1, zero, 0x600
    ori s2, zero, 1023
    mtc0 s1, $0
    mtc0 s0, $1
    mtc0 s2, $2
    ori s3, zero, 36
    ori s4, zero, 0xe90
    vxor $v30, $v30, $v30
.Lgroup:
    move a1, zero
    ori a2, zero, 12
    vmudn $v29, $v30, $v30
.Lpage:
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
    move a0, s1
    addiu s3, s3, -1
    beqz s3, .Llast
    addiu s0, s0, 1024
    xori s1, s1, 0xc00
    mtc0 s1, $0
    mtc0 s0, $1
    mtc0 s2, $2
.Llast:
    lqv $v00, 0, 0, a1
    lqv $v08, 0, 0, a0
    lqv $v09, 0, 16, a0
    lqv $v10, 0, 32, a0
    lqv $v11, 0, 48, a0
    lqv $v12, 0, 64, a0
    vmacf $v29, $v08, $v00.e0
    lqv $v13, 0, 80, a0
    vmacf $v29, $v09, $v00.e1
    lqv $v14, 0, 96, a0
    vmacf $v29, $v10, $v00.e2
    lqv $v15, 0, 112, a0
    vmacf $v29, $v11, $v00.e3
    lqv $v01, 0, 16, a1
    lqv $v16, 0, 128, a0
    vmacf $v29, $v12, $v00.e4
    lqv $v17, 0, 144, a0
    vmacf $v29, $v13, $v00.e5
    lqv $v18, 0, 160, a0
    vmacf $v29, $v14, $v00.e6
    lqv $v19, 0, 176, a0
    vmacf $v29, $v15, $v00.e7
    lqv $v08, 0, 192, a0
    vmacf $v29, $v16, $v01.e0
    lqv $v09, 0, 208, a0
    vmacf $v29, $v17, $v01.e1
    lqv $v10, 0, 224, a0
    vmacf $v29, $v18, $v01.e2
    lqv $v11, 0, 240, a0
    vmacf $v29, $v19, $v01.e3
    lqv $v02, 0, 32, a1
    lqv $v12, 0, 256, a0
    vmacf $v29, $v08, $v01.e4
    lqv $v13, 0, 272, a0
    vmacf $v29, $v09, $v01.e5
    lqv $v14, 0, 288, a0
    vmacf $v29, $v10, $v01.e6
    lqv $v15, 0, 304, a0
    vmacf $v29, $v11, $v01.e7
    lqv $v16, 0, 320, a0
    vmacf $v29, $v12, $v02.e0
    lqv $v17, 0, 336, a0
    vmacf $v29, $v13, $v02.e1
    lqv $v18, 0, 352, a0
    vmacf $v29, $v14, $v02.e2
    lqv $v19, 0, 368, a0
    vmacf $v29, $v15, $v02.e3
    lqv $v03, 0, 48, a1
    lqv $v08, 0, 384, a0
    vmacf $v29, $v16, $v02.e4
    lqv $v09, 0, 400, a0
    vmacf $v29, $v17, $v02.e5
    lqv $v10, 0, 416, a0
    vmacf $v29, $v18, $v02.e6
    lqv $v11, 0, 432, a0
    vmacf $v29, $v19, $v02.e7
    lqv $v12, 0, 448, a0
    vmacf $v29, $v08, $v03.e0
    lqv $v13, 0, 464, a0
    vmacf $v29, $v09, $v03.e1
    lqv $v14, 0, 480, a0
    vmacf $v29, $v10, $v03.e2
    lqv $v15, 0, 496, a0
    vmacf $v29, $v11, $v03.e3
    lqv $v04, 0, 64, a1
    lqv $v16, 0, 512, a0
    vmacf $v29, $v12, $v03.e4
    lqv $v17, 0, 528, a0
    vmacf $v29, $v13, $v03.e5
    lqv $v18, 0, 544, a0
    vmacf $v29, $v14, $v03.e6
    lqv $v19, 0, 560, a0
    vmacf $v29, $v15, $v03.e7
    lqv $v08, 0, 576, a0
    vmacf $v29, $v16, $v04.e0
    lqv $v09, 0, 592, a0
    vmacf $v29, $v17, $v04.e1
    lqv $v10, 0, 608, a0
    vmacf $v29, $v18, $v04.e2
    lqv $v11, 0, 624, a0
    vmacf $v29, $v19, $v04.e3
    lqv $v05, 0, 80, a1
    lqv $v12, 0, 640, a0
    vmacf $v29, $v08, $v04.e4
    lqv $v13, 0, 656, a0
    vmacf $v29, $v09, $v04.e5
    lqv $v14, 0, 672, a0
    vmacf $v29, $v10, $v04.e6
    lqv $v15, 0, 688, a0
    vmacf $v29, $v11, $v04.e7
    lqv $v16, 0, 704, a0
    vmacf $v29, $v12, $v05.e0
    lqv $v17, 0, 720, a0
    vmacf $v29, $v13, $v05.e1
    lqv $v18, 0, 736, a0
    vmacf $v29, $v14, $v05.e2
    lqv $v19, 0, 752, a0
    vmacf $v29, $v15, $v05.e3
    lqv $v06, 0, 96, a1
    lqv $v08, 0, 768, a0
    vmacf $v29, $v16, $v05.e4
    lqv $v09, 0, 784, a0
    vmacf $v29, $v17, $v05.e5
    lqv $v10, 0, 800, a0
    vmacf $v29, $v18, $v05.e6
    lqv $v11, 0, 816, a0
    vmacf $v29, $v19, $v05.e7
    lqv $v12, 0, 832, a0
    vmacf $v29, $v08, $v06.e0
    lqv $v13, 0, 848, a0
    vmacf $v29, $v09, $v06.e1
    lqv $v14, 0, 864, a0
    vmacf $v29, $v10, $v06.e2
    lqv $v15, 0, 880, a0
    vmacf $v29, $v11, $v06.e3
    lqv $v07, 0, 112, a1
    lqv $v16, 0, 896, a0
    vmacf $v29, $v12, $v06.e4
    lqv $v17, 0, 912, a0
    vmacf $v29, $v13, $v06.e5
    lqv $v18, 0, 928, a0
    vmacf $v29, $v14, $v06.e6
    lqv $v19, 0, 944, a0
    vmacf $v29, $v15, $v06.e7
    lqv $v08, 0, 960, a0
    vmacf $v29, $v16, $v07.e0
    lqv $v09, 0, 976, a0
    vmacf $v29, $v17, $v07.e1
    lqv $v10, 0, 992, a0
    vmacf $v29, $v18, $v07.e2
    lqv $v11, 0, 1008, a0
    vmacf $v29, $v19, $v07.e3
    vmacf $v29, $v08, $v07.e4
    addiu a1, a1, 128
    vmacf $v29, $v09, $v07.e5
    vmacf $v29, $v10, $v07.e6
    vmacf $v29, $v11, $v07.e7
    addiu a2, a2, -1
    bnez a2, .Lpage
    nop
    vsar $v24, COP2_ACC_HI
    vsar $v25, COP2_ACC_MD
    vsar $v26, COP2_ACC_LO
    nop
    nop
    sqv $v24, 0, 0, s4
    sqv $v25, 0, 16, s4
    sqv $v26, 0, 32, s4
    bnez s3, .Lgroup
    addiu s4, s4, 48
    lw s0, 0xfc4(zero)
    ori s1, zero, 0xe00
    ori s2, zero, 0xe30
    ori s3, zero, 0xe90
    lui s4, 0x8000
    lui s5, 0x007f
    ori s5, s5, 0xffff
    lui s6, 1
.Lnext8:
    ori s7, zero, 8
.Lscore:
    lh t0, 0(s3)
    lhu t1, 16(s3)
    lhu t2, 32(s3)
    lh t3, 0(s1)
    sll t0, t0, 16
    or t0, t0, t1
    and t4, t0, s4
    beqz t4, .Lpos
    addu t3, t3, s0
    sltu t1, zero, t2
    subu t0, zero, t0
    subu t0, t0, t1
    subu t2, zero, t2
    andi t2, t2, 0xffff
.Lpos:
    or t1, t0, t2
    beqz t1, .Lstore
    nop
.Lcoarse:
    sltu t1, t0, s6
    beqz t1, .Lfine
    nop
    sll t0, t0, 16
    or t0, t0, t2
    move t2, zero
    b .Lcoarse
    addiu t3, t3, -16
.Lfine:
    srl t1, t0, 30
    bnez t1, rt2
    srl t1, t0, 24
    bnez t1, rt8
    srl t1, t2, 8
    sll t0, t0, 8
    or t0, t0, t1
    sll t2, t2, 8
    andi t2, t2, 0xffff
    addiu t3, t3, -8
rt8:
    srl t1, t0, 28
    bnez t1, rt4
    srl t1, t2, 12
    sll t0, t0, 4
    or t0, t0, t1
    sll t2, t2, 4
    andi t2, t2, 0xffff
    addiu t3, t3, -4
rt4:
    srl t1, t0, 30
    bnez t1, rt2
    srl t1, t2, 14
    sll t0, t0, 2
    or t0, t0, t1
    sll t2, t2, 2
    andi t2, t2, 0xffff
    addiu t3, t3, -2
rt2:
    srl t1, t0, 31
    bnez t1, rt1
    srl t1, t2, 15
    sll t0, t0, 1
    or t0, t0, t1
    sll t2, t2, 1
    andi t2, t2, 0xffff
    addiu t3, t3, -1
rt1:
.Lrounded:
    andi t1, t0, 255
    sll t1, t1, 16
    or t1, t1, t2
    srl t0, t0, 8
    andi t2, t0, 1
    addu t1, t1, s5
    addu t1, t1, t2
    srl t1, t1, 24
    addu t1, t1, t0
    addiu t3, t3, -1
    sll t3, t3, 23
    addu t1, t1, t3
    or t1, t1, t4
.Lstore:
    sw t1, 0(s2)
    addiu s1, s1, 2
    addiu s2, s2, 4
    addiu s7, s7, -1
    bnez s7, .Lscore
    addiu s3, s3, 2
    sltiu t0, s2, 0xe90
    bnez t0, .Lnext8
    addiu s3, s3, 32
    lw t1, 0xfcc(zero)
    ori t2, zero, 0xe30
    ori t3, zero, 95
    mtc0 t2, $0
    mtc0 t1, $1
    mtc0 t3, $3
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
    break
    nop
    .balign 8
