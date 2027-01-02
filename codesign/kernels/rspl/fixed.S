/* a0: OR of sign-folded words, a1: maximum shift. Return max(0, min(a1, 30-bits)) in v0. */
fixed_shift:
    move v0, zero
1:
    srl v1, a0, 29
    bnez v1, 2f
    nop
    beq v0, a1, 2f
    sll a0, a0, 1
    b 1b
    addiu v0, v0, 1
2:
    jr ra
    nop

/* a0: nonnegative denominator, a1: numerator. Floor division capped at 32767. */
fixed_recip:
    beqz a0, 4f
    move v0, zero
    sll v1, a0, 15
    sltu v1, a1, v1
    beqz v1, 3f
    sll v1, a0, 14
    addiu t9, zero, 15
1:
    sltu t8, a1, v1
    bnez t8, 2f
    sll v0, v0, 1
    subu a1, a1, v1
    addiu v0, v0, 1
2:
    addiu t9, t9, -1
    bnez t9, 1b
    srl v1, v1, 1
    jr ra
    nop
3:
    addiu v0, zero, 32767
4:
    jr ra
    nop

/* a0: int32 inputs (consumed), a1: int16 output, a2: element count (multiple of eight),
 * a3: two receipt words (shift, reciprocal). Uses scalar and vector temporaries. */
fixed_q12:
    move k0, ra
    move t0, a0
    sll t1, a2, 2
    addu t1, t1, a0
    move t2, zero
1:
    lw t3, 0(t0)
    addiu t0, t0, 4
    sra t4, t3, 31
    xor t3, t3, t4
    bne t0, t1, 1b
    or t2, t2, t3
    move t0, a0
    move t5, a1
    move a0, t2
    bgezal zero, fixed_shift
    addiu a1, zero, 14
    sw v0, 0(a3)
    move t6, t0
    move t2, zero
2:
    lw t3, 0(t0)
    addiu t0, t0, 4
    sllv t3, t3, v0
    sra t3, t3, 16
    sra t4, t3, 31
    xor t7, t3, t4
    subu t7, t7, t4
    sltu t4, t2, t7
    beqz t4, 3f
    sh t3, 0(t6)
    move t2, t7
3:
    bne t0, t1, 2b
    addiu t6, t6, 2
    sll t0, a2, 1
    subu t0, t6, t0
    move a0, t2
    lui a1, 0x03ff
    bgezal zero, fixed_recip
    ori a1, a1, 0x8000
    sw v0, 4(a3)
    mtc2 v0, $v02.e0
4:
    lqv $v01, 0, 0, t0
    addiu t0, t0, 16
    vmulf $v01, $v01, $v02.e0
    sqv $v01, 0, 0, t5
    bne t0, t6, 4b
    addiu t5, t5, 16
    jr k0
    nop
