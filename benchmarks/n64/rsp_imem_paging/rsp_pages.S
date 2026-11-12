#include <rsp.inc>
.set noreorder
.set noat

/* BUILD-ONLY fixture, not a runnable ROM or a production loader.
 * CPU supplies a validated, immutable DMEM descriptor before starting:
 * [0] physical RDRAM page address; [4] aligned page byte count minus one.
 * CPU relinquishes SP DMA ownership. Both pages link to the same IMEM slot.
 * Page padding demonstrates aggregate storage, not useful optimized code.
 */
.section .resident,"ax",@progbits
.globl _start, page_return
_start:
    /* Drain BOTH slots before changing DMA address registers. */
1:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 1b
    nop
    lw a0, 0(zero)
    lw a1, 4(zero)
    li t0, 0x1100
    mtc0 t0, COP0_DMA_SPADDR
    mtc0 a0, COP0_DMA_RAMADDR
    mtc0 a1, COP0_DMA_READ
    /* A free queue slot is not a completion fence. */
2:  mfc0 t0, COP0_SP_STATUS
    andi t0, t0, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
    bnez t0, 2b
    nop
    li t0, 0x1100
    jr t0
    nop
page_return:
    break
    nop
    .balign 8
#ifdef BAD_RESIDENT
    .space 256
#endif

.section .page_a,"ax",@progbits
.globl page_a_entry
page_a_entry:
#ifdef BAD_CROSSREF
    jal page_b_entry
    nop
#endif
    li t0, 0x0a
    sw t0, 0x20(zero)
    j page_return
    nop
    .space 2304 - (. - page_a_entry)

.section .page_b,"ax",@progbits
.globl page_b_entry
page_b_entry:
    li t0, 0x0b
    sw t0, 0x20(zero)
    j page_return
    nop
    .space 2304 - (. - page_b_entry)
