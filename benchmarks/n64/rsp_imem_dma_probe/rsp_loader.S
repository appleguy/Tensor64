#include <rsp.inc>
.set noreorder
.set noat

.section .text
.globl _start
_start:
1:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 1b
    nop
    lw a0, 0(zero)       /* physical RDRAM address of page */
    lw a1, 4(zero)       /* length minus 1 */
    li t0, -1            /* control: execute preloaded page without DMA */
    beq a1, t0, 3f
    nop
    li t0, 0x1100        /* IMEM SPADDR: bit 12=IMEM, offset 0x100 */
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 a0, COP0_DMA_RAMADDR
    mtc0 a1, COP0_DMA_READ
2:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 2b
    nop
3:  li t1, 0x0100        /* PC in IMEM: 0x0100 */
    jr t1
    nop
.globl page_return
page_return:
    break
    nop

#include <rsp_dma.inc>
.data
.align 3
.word 0,0
