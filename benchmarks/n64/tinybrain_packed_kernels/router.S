/* Bare RSP. DMEM: x 000..5ff, streamed W banks 600..9ff and a00..dff,
 * row shifts e00..e2f, logits e30..e8f, three accumulator snapshots
 * e90..f1f, command fc0 (W physical address), fc4 (173 + x shift).
 * VMACF updates all 48 bits. Only its discarded vector output saturates.
 * Never issue a vector logic op while an accumulator is live. */
#include <rsp.inc>
.set noreorder
.set noat
.text
.globl _start
.macro rt_fence
1:
    mfc0 t0, $4
    andi t0, t0, 0x0c
    bnez t0, 1b
    nop
.endm
_start:
    lw s0, 0xfc0(zero)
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
    rt_fence
    move a0, s1
    addiu s3, s3, -1
    beqz s3, .Llast
    addiu s0, s0, 1024
    xori s1, s1, 0xc00
    mtc0 s1, $0
    mtc0 s0, $1
    mtc0 s2, $2
.Llast:
    ori a3, zero, 8
.Linner:
    lqv $v00, 0, 0, a1
    lqv $v08, 0, 0, a0
    lqv $v09, 0, 16, a0
    lqv $v10, 0, 32, a0
    lqv $v11, 0, 48, a0
    vmacf $v29, $v08, $v00.e0
    lqv $v12, 0, 64, a0
    vmacf $v29, $v09, $v00.e1
    lqv $v13, 0, 80, a0
    vmacf $v29, $v10, $v00.e2
    lqv $v14, 0, 96, a0
    vmacf $v29, $v11, $v00.e3
    lqv $v15, 0, 112, a0
    vmacf $v29, $v12, $v00.e4
    addiu a0, a0, 128
    vmacf $v29, $v13, $v00.e5
    addiu a1, a1, 16
    vmacf $v29, $v14, $v00.e6
    addiu a3, a3, -1
    bnez a3, .Linner
    vmacf $v29, $v15, $v00.e7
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

    /* Form IEEE binary32 from signed 2*dot = hi:mid:lo. The binary
     * point is fixed during normalization. The first exponent assumes
     * bit 47 is set, subtracting one for the factor of two. */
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
    bltz t0, .Lrounded
    srl t1, t2, 15
    sll t0, t0, 1
    or t0, t0, t1
    sll t2, t2, 1
    andi t2, t2, 0xffff
    b .Lfine
    addiu t3, t3, -1
.Lrounded:
    /* 24 significant bits and 24 discarded bits. Carry at a binade
     * boundary increments the exponent by direct integer addition. */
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
    break
    nop
.balign 8
