/* a0 = aligned int32 input, also int16 output. a1 = shift limit.
 * Uses s6/s7 for lengths, returns shift in v0. */
normalize_block:
    move k0, ra
    move t0, a0
    addu t1, a0, s6
    move t2, zero
block_fold:
    lw t3, 0(t0)
    addiu t0, t0, 4
    sra t4, t3, 31
    xor t3, t3, t4
    bne t0, t1, block_fold
    or t2, t2, t3
    subu t0, t1, s6
    bgezal zero, fixed_shift
    move a0, t2
    move t2, t0
normalize:
    lw t3, 0(t0)
    addiu t0, t0, 4
    sllv t3, t3, v0
    sra t3, t3, 16
    sh t3, 0(t2)
    bne t0, t1, normalize
    addiu t2, t2, 2
    jr k0
    nop
