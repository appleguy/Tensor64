/* Inputs: the CPU has joined the first weight and activation. Its four
 * config words hold the first physical weight and result pointers, the
 * tile count, and a fixed activation pointer. S registers are private to
 * this driver. The imported tile math clobbers T0..T6 and vector registers. */
.balign 8
pipeline_entry:
    lw s0, 0xfc0(zero)
    lw s1, 0xfc4(zero)
    lw s4, 0xfc8(zero)
    lw s6, 0xfcc(zero)
    addiu s2, zero, 0x240
    addiu s3, zero, 0xf40
    move s5, zero

pipeline_loop:
    addiu t7, s4, -1
    beqz t7, pipeline_previous
    xori s7, s2, 0xa80
    mtc0 s7, COP0_DMA_SPADDR
    addiu t8, s0, 1680
    mtc0 t8, COP0_DMA_RAMADDR
    addiu t9, zero, 1663
    mtc0 t9, COP0_DMA_READ

pipeline_previous:
    beqz s5, pipeline_run
    nop
1:
    mfc0 t7, COP0_DMA_FULL
    nop
    bnez t7, 1b
    nop
    xori t8, s3, 0x20
    mtc0 t8, COP0_DMA_SPADDR
    addiu t8, s1, -96
    mtc0 t8, COP0_DMA_RAMADDR
    addiu t9, zero, 31
    mtc0 t9, COP0_DMA_WRITE

pipeline_run:
    jal pipeline_tile
    nop
    jal pipeline_join
    nop
    /* At tile 4 the previous return (3) is joined, and at tile 9
     * the previous return (8) is joined. Signal only completed prefixes. */
    addiu t8, s4, -9
    beqz t8, pipeline_signal
    addiu t9, zero, SP_WSTATUS_SET_SIG0
    addiu t8, s4, -4
    bnez t8, pipeline_advance
    addiu t9, zero, SP_WSTATUS_SET_SIG1
pipeline_signal:
    mtc0 t9, COP0_SP_STATUS
pipeline_advance:
    addiu s4, s4, -1
    beqz s4, pipeline_final
    nop
    addiu s0, s0, 1680
    addiu s1, s1, 96
    move s2, s7
    xori s3, s3, 0x20
    b pipeline_loop
    addiu s5, zero, 1

pipeline_final:
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 31
    mtc0 t9, COP0_DMA_WRITE
    jal pipeline_join
    nop
    break
    nop

pipeline_join:
    mfc0 t7, COP0_DMA_BUSY
    nop
    bnez t7, pipeline_join
    nop
    mfc0 t7, COP0_DMA_FULL
    nop
    bnez t7, pipeline_join
    nop
    jr ra
    nop
.balign 8
