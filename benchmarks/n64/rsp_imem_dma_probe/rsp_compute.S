#include <rsp.inc>
.set noreorder
.set noat

.section .text
.globl _start
_start:
/* b-rx1p.2 v5 compute-overlap pages: 128 B each at offsets 0x000/0x080/0x100
 * (each page begins with .align 7). Shared prefix: when DMEM 0x30 is 1 the
 * RSP issues a disjoint IMEM prefetch (dst IMEM 0x800 via SPADDR 0x1800, src
 * physical addr from DMEM 0x34, 1024 B) that then overlaps the compute below.
 * Results: DMEM 0x20..0x2F (vector/GEMV) or 0x20 word (scalar), progress
 * count DMEM 0x38. */

/* --- page 0: register-only scalar progress loop --- */
    lw    t0, 0x30(zero)
    beq   t0, zero, 2f
    nop
    li    t1, 0x1800
    mtc0  t1, COP0_DMA_SPADDR
    lw    t1, 0x34(zero)
    mtc0  t1, COP0_DMA_RAMADDR
    li    t1, 1023
    mtc0  t1, COP0_DMA_READ
2:
    li    t2, 0
    li    t3, 4096
1:  addiu t2, t2, 1
    bne   t2, t3, 1b
    nop
    sw    t2, 0x20(zero)
    sw    t2, 0x38(zero)
    break
    nop

.align 7
/* --- page 1: vector MAC chain (VU), symmetric row/vector data --- */
    lw    t0, 0x30(zero)
    beq   t0, zero, 2f
    nop
    li    t1, 0x1800
    mtc0  t1, COP0_DMA_SPADDR
    lw    t1, 0x34(zero)
    mtc0  t1, COP0_DMA_RAMADDR
    li    t1, 1023
    mtc0  t1, COP0_DMA_READ
2:
    lqv   $v04, 0, 0x40, zero
    lqv   $v08, 0, 0x50, zero
    vmudn $v00, $v04, $v08, 0
    vmadn $v00, $v04, $v08, 0
    vmadn $v00, $v04, $v08, 0
    vmadn $v00, $v04, $v08, 0
    li    t2, 0
    li    t3, 2048
1:  addiu t2, t2, 1
    bne   t2, t3, 1b
    nop
    sqv   $v00, 0, 0x20, zero
    li    t2, 2048
    sw    t2, 0x38(zero)
    break
    nop

.align 7
/* --- page 2: GEMV inner-loop body, 4 rows accumulated --- */
    lw    t0, 0x30(zero)
    beq   t0, zero, 2f
    nop
    li    t1, 0x1800
    mtc0  t1, COP0_DMA_SPADDR
    lw    t1, 0x34(zero)
    mtc0  t1, COP0_DMA_RAMADDR
    li    t1, 1023
    mtc0  t1, COP0_DMA_READ
2:
    lqv   $v09, 0, 0x50, zero
    vmudn $v00, $v04, $v09, 0
    vmadn $v00, $v04, $v09, 0
    lqv   $v04, 0, 0x60, zero
    vmadn $v00, $v04, $v09, 0
    lqv   $v05, 0, 0x80, zero
    vmadn $v00, $v05, $v09, 0
    lqv   $v06, 0, 0xA0, zero
    vmadn $v00, $v06, $v09, 0
    li    t2, 0
    li    t3, 1024
1:  addiu t2, t2, 1
    bne   t2, t3, 1b
    nop
    sqv   $v00, 0, 0x20, zero
    li    t2, 1024
    sw    t2, 0x38(zero)
    break
    nop

#include <rsp_dma.inc>
.data
.align 3
.word 0,0
