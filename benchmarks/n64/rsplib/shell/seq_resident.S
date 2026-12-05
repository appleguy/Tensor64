/* rsplib sequencer shell: the resident code of a paged payload.
 *
 * Walks a list of 32 B records in RDRAM.  Each record names a page and an
 * entry PC; the page is DMA'd into the IMEM window only when it is not the one
 * already there.  A unit returns with `jr ra`, as it would under rspq, and
 * gets DMAIn/DMAOut with libdragon's register convention, so drivers are the
 * same under both shells.  Units may clobber every register: all sequencer
 * state is in DMEM.
 */
#include <rsp.inc>
#include "rsplib_abi.inc"

    .set noreorder
    .section .resident,"ax",@progbits
    .globl _start, DMAIn, DMAOut

_start:
    li    t0, -1
    sw    t0, SEQ_CUR($0)
    sw    $0, SEQ_IDX($0)
    sw    $0, SEQ_LOADS($0)
.Lnext:
    lw    t3, SEQ_IDX($0)
    lw    t4, SEQ_COUNT($0)
    lw    s0, SEQ_LIST($0)
    beq   t3, t4, .Ldone
    sll   t5, t3, 5
    addu  s0, s0, t5
    addiu t3, t3, 1
    sw    t3, SEQ_IDX($0)
    li    s4, SEQ_REC
    li    t0, 31
    jal   DMAIn
    li    t1, 0
    lhu   t3, SEQ_REC+0($0)          /* page index */
    lw    t4, SEQ_CUR($0)
    beq   t3, t4, .Lenter
    sll   t5, t3, 4
    sw    t3, SEQ_CUR($0)
    lw    s0, SEQ_DESC+0(t5)         /* blob offset */
    lw    t6, SEQ_BLOB($0)
    lhu   s4, SEQ_DESC+4(t5)         /* IMEM target, bit 12 set */
    lhu   t0, SEQ_DESC+6(t5)         /* bytes - 1 */
    addu  s0, s0, t6
    jal   DMAIn                      /* returns after the load completes */
    li    t1, 0
    lw    t6, SEQ_LOADS($0)
    addiu t6, t6, 1
    sw    t6, SEQ_LOADS($0)
.Lenter:
    lhu   t3, SEQ_REC+2($0)          /* entry PC */
    li    ra, %lo(.Lnext)
    jr    t3
    nop
.Ldone:
    li    t0, 1
    sw    t0, SEQ_STATUS($0)
    break
    nop

/* rsp_dma.inc defines these without .globl; drivers in a page need them. */
    .globl DMAInAsync, DMAOutAsync, DMAWaitIdle
#include <rsp_dma.inc>
    .balign 8
