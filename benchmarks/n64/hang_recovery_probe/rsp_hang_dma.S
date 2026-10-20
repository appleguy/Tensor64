#include <rsp.inc>

# Hang probe ucode: loops forever issuing SP DMA RDRAM->DMEM (4 KiB) whenever
# the DMA queue has room. Reads RDRAM at physical 0x00100000 (never written by
# this ROM); DMEM destination offset 0 (IMEM is not touched).
    .set noreorder
    .set at
    .text
    .globl _start
_start:
    li      t0, 0
    li      t1, 0x00100000
    li      t2, 0x0FFF
1:  mfc0    t3, COP0_DMA_FULL
    bnez    t3, 1b
    nop
    mtc0    t0, COP0_DMA_SPADDR
    mtc0    t1, COP0_DMA_RAMADDR
    mtc0    t2, COP0_DMA_READ
    j       1b
    nop

    .data
    .align 3
    .word 0x48414E47, 0
