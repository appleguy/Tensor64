/* One exclusive raw job. The CPU supplies physical K/Q, activation and raw
 * bases. The borrowed tile math uses t0..t7 and no s registers. */
.org 0x200
.globl raw_entry
raw_entry:
    lw s0, 0xfc0(zero)
    lw s5, 0xfc4(zero)
    lw s1, 0xfc8(zero)
    addiu s2, zero, 0x640
    addiu s3, zero, 0x460
    addiu s4, zero, 0x010
    addiu s6, zero, 24
    move s7, zero
    mtc0 s2, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    addiu t9, zero, 1151
    mtc0 t9, COP0_DMA_READ
    jal raw_join
    nop

raw_loop:
    andi t8, s6, 7
    bnez t8, raw_prefetch
    nop
    /* At the first tile of a slab, load that slab's activation. */
    mtc0 s4, COP0_DMA_SPADDR
    mtc0 s5, COP0_DMA_RAMADDR
    addiu t9, zero, 527
    mtc0 t9, COP0_DMA_READ
    jal raw_join
    nop

raw_prefetch:
    addiu t8, s6, -1
    beqz t8, raw_previous
    nop
    xori t8, s2, 0xc90  /* 0x640 ^ 0xad0 */
    mtc0 t8, COP0_DMA_SPADDR
    addiu t8, s0, 1184
    mtc0 t8, COP0_DMA_RAMADDR
    addiu t9, zero, 1151
    mtc0 t9, COP0_DMA_READ

raw_previous:
    beqz s7, raw_compute
    nop
1:
    mfc0 t9, COP0_DMA_FULL
    nop
    bnez t9, 1b
    nop
    xori t8, s3, 0x0d0  /* 0x460 ^ 0x4b0 */
    mtc0 t8, COP0_DMA_SPADDR
    addiu t8, s1, -96
    mtc0 t8, COP0_DMA_RAMADDR
    addiu t9, zero, 63
    mtc0 t9, COP0_DMA_WRITE

raw_compute:
    sw s4, 0xfc0(zero)
    sw s2, 0xfc4(zero)
    sw s3, 0xfc8(zero)
    addiu t9, zero, 8
    sw t9, 0xfcc(zero)
    jal raw_tile
    nop
    jal raw_join
    nop
    addiu s6, s6, -1
    beqz s6, raw_last
    nop
    andi t8, s6, 7
    bnez t8, raw_advance
    nop
    addiu s5, s5, 528
    xori s4, s4, 0x220  /* 0x010 ^ 0x230 */

raw_advance:
    addiu s0, s0, 1184
    addiu s1, s1, 96
    xori s2, s2, 0xc90
    xori s3, s3, 0x0d0
    b raw_loop
    addiu s7, zero, 1

raw_last:
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu t9, zero, 63
    mtc0 t9, COP0_DMA_WRITE
    jal raw_join
    nop
    break
    nop

raw_join:
    mfc0 t7, COP0_DMA_BUSY
    nop
    bnez t7, raw_join
    nop
    mfc0 t7, COP0_DMA_FULL
    nop
    bnez t7, raw_join
    nop
    jr ra
    nop
